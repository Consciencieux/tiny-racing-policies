import json
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np

from .env import RacingEnv
from .scenarios import COURSES, draw_scenario, evaluation_cases


def straight_checks(cfg, project, predict, *, on_progress=None):
    """Test an unassisted launch and a 3-second rolling handover on each Street 1 straight."""
    cases = []
    if on_progress:
        on_progress(0, 6)
    with RacingEnv(cfg, project) as env:
        gas = np.array([1, 2]) if env.keyboard else np.array([0., 1.], np.float32)
        for origin in (0.30, 0.55, 0.975):
            for rolling in (False, True):
                scene = draw_scenario(cfg, "solo", 17, "train", "policy", track="street_1")
                scene["origin"] = origin
                obs, info = env.reset(options={"scenario": scene})
                if rolling:
                    for _ in range(90):
                        obs, _, done, truncated, info = env.step(gas)
                        if done or truncated:
                            raise RuntimeError("Straight approach ended before handover")
                start = info
                lateral = peak = 0.
                pedals = dict(gas=0, release=0, brake=0)
                first_gas = None
                steering = []
                for step in range(90):
                    obs, _, done, truncated, info = env.step(predict(obs[None])[0])
                    steer, pedal = info["player_input"]
                    steering.append(steer)
                    pedals["gas" if pedal > 0 else "brake" if pedal < 0 else "release"] += 1
                    if pedal > 0 and first_gas is None:
                        first_gas = step / 30
                    offset = info.get("lateral_metres")
                    if offset is None:
                        offset = float(obs[13] * obs[75] * 10)
                    lateral = max(lateral, abs(offset))
                    peak = max(peak, abs(info["executed_action"][0]))
                    if done or truncated:
                        break
                progress = info["legal_metres"] - start["legal_metres"]
                hits = info["contacts"] - start["contacts"]
                outside = info["offtrack_seconds"] - start["offtrack_seconds"]
                cases.append(dict(origin=origin, rolling=rolling, decisions=len(steering) + (90 if rolling else 0),
                                  legal_metres=progress, contacts=hits,
                                  offtrack_seconds=outside, peak_lateral_metres=lateral, peak_steer=peak,
                                  first_gas_seconds=first_gas, pedals=pedals, steer=steering,
                                  passed=progress >= (20 if rolling else 3) and hits == 0 and outside == 0))
                if on_progress:
                    on_progress(len(cases), 6)
    return cases


class SectorClock:
    """Start on release for standing trials, on the line for flying laps, and at handover for corners."""
    def __init__(self, scene, start):
        self.corner = scene["task"] == "slow_corner"
        self.offset = start["track_metres"] if self.corner else 0.
        length = scene["distance"] if self.corner else start["track_length"]
        fractions = (0.30, 0.65, 1.) if self.corner else (0.25, 0.5, 0.75, 1.)
        self.ends = [length * f for f in fractions]
        self.rows = []
        self.since = None if scene["task"] == "flying_lap" else 0.
        self.last_distance = start["track_metres"] - self.offset
        self.last_time = start["elapsed"]
        self.entry = self.minimum = start["forward_speed"]
        self.brake = None

    def update(self, info):
        pos = info["track_metres"] - self.offset
        now, speed = info["elapsed"], info["forward_speed"]
        if self.since is None and info["lap_started"]:
            self.since = info["lap_start"]
            self.entry = self.minimum = speed
        if self.since is not None and len(self.rows) < len(self.ends):
            self.minimum = min(self.minimum, speed)
            if self.brake is None and info["executed_action"][1] < -0.05:
                self.brake = max(0., self.last_distance)
            end = self.ends[len(self.rows)]
            final_segment = len(self.rows) + 1 == len(self.ends)
            finish = final_segment and info["success"]
            if (pos >= end and (self.corner or not final_segment)) or finish:
                fraction = np.clip((end - self.last_distance) / max(pos - self.last_distance, 1e-6), 0., 1.)
                crossing = self.last_time + float(fraction) * (now - self.last_time)
                if finish and not self.corner and info["best_lap"] is not None:
                    crossing = info["lap_start"] + info["best_lap"]
                self.rows.append(dict(end_metres=end, seconds=crossing - self.since, entry_mps=self.entry,
                                      minimum_mps=self.minimum, exit_mps=speed, first_brake_metres=self.brake))
                self.since, self.entry, self.minimum, self.brake = crossing, speed, speed, None
        self.last_distance, self.last_time = pos, now


def _replay_cases(env, cases, rows):
    for index, spec in cases:
        obs, start = env.reset(options={"scenario": spec})
        timed = spec["task"] in ("lap", "flying_lap", "slow_corner") and "track_metres" in start
        sectors = SectorClock(spec, start) if timed else None
        launch_metres = None
        total, steps = 0., 0
        parts = np.zeros(7)
        while True:
            action = yield obs
            obs, reward, terminated, truncated, info = env.step(action)
            if sectors is not None:
                sectors.update(info)
            if spec["start"] == "stationary" and launch_metres is None and info["elapsed"] >= 3 - 1e-5:
                launch_metres = info["legal_metres"] - start["legal_metres"]
            parts += info["reward_parts"]
            total += reward
            steps += 1
            if terminated or truncated:
                break
        trial_seconds = (sum(s["seconds"] for s in sectors.rows) if sectors and info["success"]
                         and len(sectors.rows) == len(sectors.ends) else None)
        rows[index] = dict(scenario=spec, **info, decisions=steps, episode_return=total, launch_metres=launch_metres,
                         trial_seconds=trial_seconds, episode_reward_parts=parts.tolist(),
                         handover_mps=start.get("forward_speed"), sectors=sectors.rows if sectors else [])


def quick_cases(cases):
    first = {}
    for scene in cases:
        if scene["task"] in ("lap", "flying_lap"):
            first.setdefault((scene["track"], scene["task"]), scene)
    return list(first.values())


DEFAULT_VALIDATION_BLOCK_SIZE = 8


def validation_block_size(cfg):
    default = DEFAULT_VALIDATION_BLOCK_SIZE if cfg.get("validation_workers", 1) > 1 else None
    return cfg.get("validation_block_size", default)


def _case_blocks(cfg, cases, control):
    size = validation_block_size(cfg)
    if size is None:
        return [cases]
    # Godot's physical trajectory can depend on earlier episodes in the same world.
    # Keep that history fixed when changing worker count or promoting a quick check.
    quick_seeds = set()
    if any(s.get("split") == "validation" for _, s in cases):
        fixed = evaluation_cases(cfg, "validation", cfg["validation_episodes"], control)
        quick_seeds = {s["seed"] for s in quick_cases(fixed)}
    blocks = defaultdict(list)
    for index, scene in cases:
        split = scene.get("split")
        start = cfg.get(f"{split}_seed", 0)
        group = (scene["seed"] - start) // size
        if split == "train" and "corner_slot" in scene:
            group = scene["corner_slot"]
        key = (split, "quick" if split == "validation" and scene["seed"] in quick_seeds else group)
        blocks[key].append((index, scene))
    return list(blocks.values())


def _replay_lane(env, blocks, rows):
    for i, block in enumerate(blocks):
        if i:
            env.close()
        yield from _replay_cases(env, block, rows)


def run_cases(cfg, project, control, predict, cases, *, usage=None, on_progress=None):
    """Each lane owns a Godot process and frame history. Only inference is shared."""
    cases = list(enumerate(cases))
    if not cases:
        return []
    blocks = _case_blocks(cfg, cases, control)
    count = min(cfg.get("validation_workers", 1), len(blocks))
    if usage is not None:
        usage["workers"] = max(count, usage.get("workers", 0))
    if count < 1:
        raise ValueError("validation_workers must be positive")
    rows = {}
    reported = 0
    if on_progress:
        on_progress(0, len(cases))

    def advance(lane, action):
        try:
            return lane.send(action)
        except StopIteration:
            return None

    with ExitStack() as stack:
        envs = []
        for _ in range(count):
            env = RacingEnv(cfg, project, control)
            stack.callback(env.close)
            envs.append(env)
        pool = stack.enter_context(ThreadPoolExecutor(count)) if count > 1 else None
        lanes = [_replay_lane(env, blocks[i::count], rows) for i, env in enumerate(envs)]
        active = list(range(count))
        actions = [None] * count
        while active:
            work = [lanes[i] for i in active]
            observed = list(pool.map(advance, work, actions) if pool else map(advance, work, actions))
            if on_progress and len(rows) != reported:
                reported = len(rows)
                on_progress(reported, len(cases))
            live = [(i, obs) for i, obs in zip(active, observed, strict=True) if obs is not None]
            active = [i for i, _ in live]
            if active:
                actions = (list(predict(np.stack([obs for _, obs in live]))) if predict
                           else [envs[i].neutral_action for i in active])
                if len(actions) != len(active):
                    raise ValueError("Policy returned an unexpected action batch size")
    return [rows[i] for i in range(len(cases))]


def evaluate(cfg, project, control, predict, split, episodes, *, solo_only=False, usage=None, on_progress=None):
    cases = evaluation_cases(cfg, split, episodes, control)
    if solo_only:
        cases = (s for s in cases if s["task"] in ("lap", "flying_lap"))
    return run_cases(cfg, project, control, predict, cases, usage=usage, on_progress=on_progress)


def corner_probes(cfg, project, control, predict, slots, *, on_progress=None):
    cases = []
    for track in COURSES["train"]:
        for slot in slots:
            scene = draw_scenario(cfg, "corner", cfg["env_seed"] + slot, "train", control, track=track)
            scene["corner_slot"] = slot
            cases.append(scene)
    return run_cases(cfg, project, control, predict, cases, on_progress=on_progress)


def update_corner_practice(history, rows, teacher):
    """Rank only training corners with a clean reference. Failed sections take precedence."""
    def key(row):
        scene = row["scenario"]
        return scene["track"], scene["corner_slot"]
    targets = {key(r): r for r in teacher if r["success"] and r["contacts"] == 0 and not r["offtrack_seconds"]}
    for row in rows:
        track, slot = key(row)
        if row["scenario"]["split"] != "train" or track not in COURSES["train"]:
            raise ValueError("Corner practice must use training courses")
        ref = targets.get((track, slot))
        if ref is None:
            continue
        clean = row["success"] and not row["contacts"] and not row["offtrack_seconds"]
        history[f"{track}/{slot}"] = dict(track=track, slot=slot, clean=clean,
                completion=min(1., row["legal_metres"] / row["scenario"]["distance"]),
                time_ratio=row["trial_seconds"] / ref["trial_seconds"] if clean else None,
                sector_gaps_seconds=[s["seconds"] - t["seconds"] for s, t in zip(row["sectors"], ref["sectors"])])
    weak = [v for v in history.values() if not v["clean"] or v["time_ratio"] > 1.]
    weak.sort(key=lambda v: (not v["clean"], 1. - v["completion"] if not v["clean"] else v["time_ratio"]), reverse=True)
    return [(v["track"], v["slot"]) for v in weak[:3]]


def time_trial_score(pace):
    groups = [g for track in pace["tracks"].values() for g in track["by_task"].values()]
    if not groups or any(not g["clean_paired_laps"] for g in groups):
        return None
    reliability = min(g["clean_paired_laps"] / g["cases"] for g in groups)
    return (min(reliability, pace["thresholds"]["min_clean_lap_fraction"]),
            -max(g["lap_ratio"] for g in groups), -mean(g["lap_ratio"] for g in groups))


def clean_pass_counts(rows):
    attempts = [r for r in rows if r["scenario"].get("pass_opportunity")
                and r["scenario"]["task"] in ("pass_straight", "pass_bend")]
    return sum(bool(r["clean_pass"]) for r in attempts), len(attempts)


def summary(rows):
    def metrics(group):
        laps = [r["best_lap"] for r in group if r["success"] and r["best_lap"] is not None]
        distance = sum(r["legal_metres"] for r in group)
        passed, chances = clean_pass_counts(group)
        return dict(clean_passes=passed, pass_opportunities=chances, clean_pass_rate=passed / chances if chances else None,
                    episodes=len(group), success=mean(float(r["success"]) for r in group),
                    lap_median=median(laps) if laps else None,
                    contacts_per_100km=100000 * sum(r["contacts"] for r in group) / distance if distance else None,
                    major_contacts=sum(r["major_contacts"] for r in group),
                    offtrack_seconds=sum(r["offtrack_seconds"] for r in group))
    strata = defaultdict(list)
    for row in rows:
        spec = row["scenario"]
        strata[(spec["track"], spec["task"])].append(row)
    return dict(overall=metrics(rows), groups=[dict(track=track, task=task, **metrics(group))
                                              for (track, task), group in strata.items()])


def selection_score(rows):
    traffic = [r for r in rows if len(r["scenario"]["grid"]) > 1]
    laps = [r["best_lap"] for r in rows if r["success"] and r["best_lap"] is not None]
    return (mean(float(r["success"]) for r in rows), -sum(r["major_contacts"] for r in rows),
            mean(float(r["success"] and r["rank"] == 1) for r in traffic) if traffic else 0.,
            -median(laps) if laps else -1e9, mean(r["legal_metres"] for r in rows))


def pace_report(rows, teacher, thresholds, *, expected_tracks=None, straights=None):
    def key(row):
        s = row["scenario"]
        return s["track"], s["task"], s["seed"]
    reference = {key(r): r for r in teacher}
    types = ["lap", "flying_lap"] if "max_flying_ratio" in thresholds else ["lap"]
    by_track = defaultdict(list)
    for row in rows:
        if row["scenario"]["task"] in types:
            by_track[key(row)[0]].append(row)
    tracks = {}
    for track in sorted(expected_tracks or by_track):
        runs = by_track[track]
        groups, launches = {}, []
        for task in types:
            cases = [r for r in runs if r["scenario"]["task"] == task]
            ratios, split_gaps = [], defaultdict(list)
            for r in cases:
                target = reference.get(key(r))
                if target is None:
                    continue
                if task == "lap" and target["launch_metres"] and target["launch_metres"] > 0:
                    launches.append((r["launch_metres"] or 0) / target["launch_metres"])
                clock = "trial_seconds" if "max_flying_ratio" in thresholds else "best_lap"
                if not all(trial["success"] and trial.get(clock) and trial["contacts"] == 0
                           and not trial.get("offtrack_seconds", 0) for trial in (r, target)):
                    continue
                ratios.append(r[clock] / target[clock])
                for i, (ours, theirs) in enumerate(zip(r.get("sectors", []), target.get("sectors", []))):
                    split_gaps[i].append(ours["seconds"] - theirs["seconds"])
            ratio = median(ratios) if ratios else None
            limit = thresholds["max_lap_ratio" if task == "lap" else "max_flying_ratio"]
            groups[task] = dict(cases=len(cases), clean_paired_laps=len(ratios), lap_ratio=ratio,
                                sector_gaps_seconds=[median(v) for v in split_gaps.values()],
                                passed=bool(cases and ratio is not None and ratio <= limit and
                                            len(ratios) / len(cases) >= thresholds["min_clean_lap_fraction"]))
        launch = median(launches) if launches else None
        passed = (all(g["passed"] for g in groups.values()) and len(launches) == groups["lap"]["cases"]
                  and launch is not None and launch >= thresholds["min_launch_ratio"])
        ratios = [g["lap_ratio"] for g in groups.values()]
        tracks[track] = dict(cases=len(runs), clean_paired_laps=sum(g["clean_paired_laps"] for g in groups.values()),
                             launch_ratio=launch, lap_ratio=max(ratios) if all(ratios) else None, by_task=groups, passed=passed)
    lap_pace_passed = bool(tracks) and all(x["passed"] for x in tracks.values())
    straight_passed = None if straights is None else bool(straights) and all(case["passed"] for case in straights)
    return dict(ready=lap_pace_passed and straight_passed is not False, lap_pace_passed=lap_pace_passed,
                straight_checks_passed=straight_passed, tracks=tracks, thresholds=thresholds)


def paired_laps(rows, baseline):
    def index(group):
        return {(r["scenario"]["track"], r["scenario"]["task"], r["scenario"]["seed"]): r for r in group}
    first, second = index(rows), index(baseline)
    if first.keys() != second.keys():
        raise ValueError("Paired evaluation needs the same scenarios")
    delta = []
    for key, row in first.items():
        other = second[key]
        if row["success"] and other["success"] and row["best_lap"] and other["best_lap"]:
            delta.append((other["best_lap"] - row["best_lap"]) / other["best_lap"])
    return dict(paired_episodes=len(first), paired_valid_laps=len(delta),
                median_fraction_faster=median(delta) if delta else None)


def write_evaluation(output, rows, baseline=None, straights=None, pace=None, corner_practice=None, *, kind="full", timing=None, identity=None):
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = dict(kind=kind, results=summary(rows), episodes=rows)
    if identity is not None:
        payload["validation_identity"] = identity
    if timing is not None:
        payload["timing"] = timing
    if corner_practice is not None:
        payload["corner_practice"] = corner_practice
    if pace is not None:
        payload["pace"] = pace
    if straights is not None:
        payload["straight_checks"] = straights
    if baseline:
        payload["paired_laps"] = paired_laps(rows, baseline)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False))
    os.replace(tmp, path)

