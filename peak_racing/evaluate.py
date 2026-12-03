import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np

from .env import RacingEnv
from .scenarios import evaluation_cases


def evaluate(cfg, project, control, predict, split, episodes):
    rows = []
    with RacingEnv(cfg, project, control) as env:
        for spec in evaluation_cases(cfg, split, episodes, control):
            obs, _ = env.reset(options={"scenario": spec})
            total, steps = 0., 0
            while True:
                action = predict(obs[None])[0] if predict else np.zeros(2, np.float32)
                obs, reward, terminated, truncated, info = env.step(action)
                total += reward
                steps += 1
                if terminated or truncated:
                    break
            rows.append(dict(scenario=spec, **info, decisions=steps, episode_return=total))
    return rows


def summary(rows):
    def metrics(group):
        laps = [r["best_lap"] for r in group if r["success"] and r["best_lap"] is not None]
        distance = sum(r["legal_metres"] for r in group)
        return dict(episodes=len(group), success=mean(float(r["success"]) for r in group),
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


def write_evaluation(output, rows, baseline=None):
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = dict(results=summary(rows), episodes=rows)
    if baseline:
        payload["paired_laps"] = paired_laps(rows, baseline)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False))

