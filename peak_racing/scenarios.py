import json
from pathlib import Path
import tomllib
from typing import NotRequired, TypedDict

import numpy as np

from .prepare import ROOT, SIM

CONTRACT = json.loads((SIM / "observation.json").read_text())
VISION = json.loads((SIM / "vision.json").read_text())
IMAGE_SHAPE = (VISION["history"] * 3, VISION["height"], VISION["width"])
COURSES = json.loads((SIM / "courses.json").read_text())
TASKS = {
    "solo": ("lap",), "flying": ("flying_lap",), "corner": ("slow_corner",), "recovery": ("recovery",),
    "duel": ("pass_straight", "pass_bend", "follow", "side_by_side"),
    "four": ("traffic",), "eight": ("race8",), "start_obstacle": ("start", "obstacle"),
}
VALIDATION_GROUPS = ("solo", "duel", "four", "recovery")


def config(path=None, *, observation=None, all_widths=False):
    with Path(path or ROOT / "experiment.toml").open("rb") as file:
        cfg = tomllib.load(file)
    if observation is not None:
        cfg["observation"] = observation
    widths = cfg["envs"]
    if not isinstance(widths, dict):
        widths = dict(state=widths, vision=widths)
    if set(widths) != {"state", "vision"} or any(type(n) is not int or n < 1 or cfg["rollout"] % n for n in widths.values()):
        raise ValueError("envs must specify positive state and vision widths that divide rollout")
    kind = cfg.get("observation", "state")
    if kind not in ("state", "vision", "both"):
        raise ValueError(f"Unknown observation: {kind}")
    if all_widths:
        cfg["observation"] = kind
    cfg["envs"] = widths if all_widths or kind == "both" else widths[kind]
    cfg.setdefault("input_mode", "gamepad")
    if cfg["input_mode"] not in ("keyboard", "gamepad"):
        raise ValueError("Expected keyboard or gamepad input")
    if not 0 <= cfg.get("bc_launch_fraction", 0) < 1:
        raise ValueError("bc_launch_fraction must be in [0,1)")
    gate = cfg.get("pace_gate")
    if cfg["mix"].get("speed", {}).get("flying") and not (gate and gate.get("max_flying_ratio", 0) >= 1):
        raise ValueError("Flying laps need a pace gate with max_flying_ratio >= 1")
    if gate and "max_flying_ratio" in gate:
        for stage in ("basic", "speed", "demos"):
            if cfg["mix"][stage].keys() - {"solo", "flying", "corner", "recovery"}:
                raise ValueError(f"{stage} must contain only solo driving before the pace gate")
    if gate and not (0 < gate["min_launch_ratio"] <= 1 and gate["max_lap_ratio"] >= 1
                     and 0 < gate["min_clean_lap_fraction"] <= 1):
        raise ValueError("Invalid pace gate thresholds")
    for name in ("sampling_env_budget", "validation_workers", "validation_block_size", "ppo_full_every", "bc_full_every", "validation_interval"):
        if type(cfg.get(name, 1)) is not int or cfg.get(name, 1) < 1:
            raise ValueError(f"{name} must be a positive integer")
    for name in ("adaptive_m2", "vision_shared_encoder"):
        if type(cfg.get(name, False)) is not bool:
            raise ValueError(f"{name} must be true or false")
    target = cfg.get("stop_clean_pass_rate")
    if target is not None and not (type(target) in (int, float) and 0 < target <= 1 and gate):
        raise ValueError("stop_clean_pass_rate needs a pace gate and a fraction in (0,1]")
    batch = cfg["ppo"]["batch_size"]
    if cfg["rollout"] % batch:
        raise ValueError("rollout must be divisible by envs and batch_size")
    for key in ("updates", "pilot_updates"):
        a, b, c = cfg[key]
        if not 0 < a < b < c:
            raise ValueError(f"{key} must contain three increasing update boundaries")
    for mix in cfg["mix"].values():
        if not np.isclose(sum(mix.values()), 1) or min(mix.values()) <= 0 or not mix.keys() <= TASKS.keys():
            raise ValueError(f"Invalid sampling mixture: {mix}")
    return cfg


def dimension(residual):
    groups = CONTRACT["groups"]
    return (len(groups["ego"]) * CONTRACT["history"] + len(groups["road"]) * len(CONTRACT["lookahead_metres"])
            + len(groups["opponent"]) * CONTRACT["opponent_slots"] + len(groups["task"])
            + (len(groups["expert"]) if residual else 0))


class GridSlot(TypedDict):
    along: float
    lane: float
    yaw: float
    pace: float
    margin: float
    lane_rate: float
    control: str


class Scenario(TypedDict):
    input_mode: str
    track: str
    split: str
    seed: int
    task: str
    grid: list[GridSlot]
    laps: int
    origin: float
    distance: float
    seconds: float
    start: str
    surface: str
    corner_slot: NotRequired[int]
    fixed_opponents: NotRequired[bool]
    pass_opportunity: bool


def draw_scenario(cfg, group, seed, split, control, *, paired_slot=0, track=None, task=None) -> Scenario:
    rng = np.random.default_rng(seed)
    track = track or str(rng.choice(list(COURSES[split])))
    task = task or str(rng.choice(TASKS[group]))
    count = {"traffic": 4, "start": 4, "race8": 8, "lap": 1, "flying_lap": 1, "slow_corner": 1, "recovery": 1}.get(task, 2)
    if task in ("pass_straight", "pass_bend", "follow", "obstacle"):
        positions = [(-19, 0), (-4, float(rng.choice([-1, 1])))]
    else:
        positions = [(-4 - (i // 2) * 12 - (i % 2) * 3,
                      0 if count == 1 else (-2 if i % 2 == 0 else 2)) for i in range(count)]
        if split == "train":
            rng.shuffle(positions)
        elif paired_slot and count > 1:
            positions[0], positions[1] = positions[1], positions[0]
    grid: list[GridSlot] = []
    for i, (along, lane) in enumerate(positions):
        style = "normal" if i == 0 else str(rng.choice(list(cfg["styles"])))
        pace, margin, lane_rate = cfg["styles"][style]
        if i == 1 and task in ("follow", "pass_straight", "pass_bend"):
            pace *= 0.65
        yaw = 0.
        if task == "recovery":
            lane = float(rng.choice([-1, 1]) * rng.uniform(1, 2.5))
            yaw = float(rng.uniform(-0.16, 0.16))
        slot: GridSlot = {
            "along": float(along), "lane": float(lane), "yaw": float(yaw), "pace": float(pace),
            "margin": float(margin), "lane_rate": float(lane_rate),
            "control": str(control) if i == 0 else ("parked" if task == "obstacle" else "expert"),
        }
        grid.append(slot)
    local = task in ("pass_straight", "pass_bend", "follow", "side_by_side", "recovery", "obstacle")
    scenario: Scenario = {
        "input_mode": cfg["input_mode"], "track": str(track), "split": str(split), "seed": int(seed), "task": str(task), "grid": grid, "laps": 1,
        "origin": float(rng.random()) if local or split == "train" else 0.,
        "distance": 180. if local else 0., "seconds": 60. if local else 0.,
        "start": "stationary", "surface": "dry",
        "pass_opportunity": bool(task in ("pass_straight", "pass_bend", "obstacle")),
    }
    if task in ("flying_lap", "slow_corner"):
        scenario["start"] = "rolling"
    if task == "slow_corner":
        scenario.update(corner_slot=int(rng.integers(3)), distance=100., seconds=30.)
    return scenario


class Sampler:
    """Repay deficits in actual decision frames when a worker starts an episode."""
    def __init__(self, cfg, seed, stages, stage_steps):
        self.cfg, self.stages, self.ends = cfg, stages, np.cumsum(stage_steps).tolist()
        self.rng = np.random.default_rng(seed)
        self.steps = 0
        self.stage = 0
        self.counts = {}
        self.group = None
        self.weak_corners = []
        self.pace_ready = not bool(cfg.get("pace_gate"))
        self.fast_track = False

    def active_stage(self):
        stage = self.stages[self.stage]
        if self.fast_track and stage in ("basic", "speed", "traffic"):
            return "traffic" if self.pace_ready else "speed"
        return "speed" if stage in ("traffic", "branch") and not self.pace_ready else stage

    def sample(self, control):
        mix = self.cfg["mix"][self.active_stage()]
        total = sum(self.counts.values()) + 1
        self.group = max(mix, key=lambda g: total * mix[g] - self.counts.get(g, 0))
        seed = int(self.rng.integers(2**31))
        if self.group == "corner" and self.weak_corners and self.rng.random() < 0.5:
            track, slot = self.weak_corners[int(self.rng.integers(len(self.weak_corners)))]
            scene = draw_scenario(self.cfg, self.group, seed, "train", control, track=track)
            scene["corner_slot"] = slot
            return scene
        return draw_scenario(self.cfg, self.group, seed, "train", control)

    def advance(self):
        self.counts[self.group] = self.counts.get(self.group, 0) + 1
        self.steps += 1
        if self.stage + 1 < len(self.stages) and self.steps == self.ends[self.stage]:
            previous = self.active_stage()
            self.stage += 1
            if self.fast_track and self.active_stage() == previous:
                return False
            self.counts = {}
            return True
        return False

    def set_pace_ready(self, ready, weak_corners=None, fast_track=None):
        previous = self.active_stage()
        if fast_track is not None:
            self.fast_track = fast_track
        if weak_corners is not None:
            self.weak_corners = weak_corners
        self.pace_ready = ready
        if self.active_stage() != previous:
            self.counts = {}
            if self.group is not None:
                self.counts[self.group] = 0

    def state(self):
        return dict(steps=self.steps, stage=self.stage, counts=self.counts, pace_ready=self.pace_ready, fast_track=self.fast_track, weak_corners=self.weak_corners, rng=self.rng.bit_generator.state)

    def restore(self, state):
        self.steps, self.stage, self.counts = state["steps"], state["stage"], state["counts"]
        self.pace_ready = state.get("pace_ready", self.pace_ready)
        self.weak_corners = state.get("weak_corners", [])
        self.fast_track = state.get("fast_track", False)
        self.rng.bit_generator.state = state["rng"]


def evaluation_cases(cfg, split, episodes, control):
    if split not in ("validation", "test") or episodes < 1:
        raise ValueError("Use a positive validation or test episode count")
    tracks = list(COURSES[split])
    groups = VALIDATION_GROUPS
    if cfg["mix"]["speed"].get("flying"):
        groups = ("solo", "flying", "corner", "solo", "flying", "duel", "four", "recovery")
    for i in range(episodes):
        group = groups[i % len(groups)]
        j = i // len(groups)
        task = TASKS[group][(j // len(tracks)) % len(TASKS[group])]
        scene = draw_scenario(cfg, group, cfg[f"{split}_seed"] + i, split, control,
                            track=tracks[j % len(tracks)], task=task, paired_slot=j % 2)
        if cfg["mix"]["speed"].get("flying") and scene["task"] in ("lap", "flying_lap"):
            # Paired seeds vary the starting lane, while every attempt uses the course's official timing line.
            grid_rng = np.random.default_rng(scene["seed"])
            scene["grid"][0]["lane"] = float(grid_rng.uniform(-1.5, 1.5))
            if scene["start"] == "stationary":
                scene["grid"][0]["along"] = float(grid_rng.uniform(-6., -3.))
        scene["fixed_opponents"] = True
        yield scene

