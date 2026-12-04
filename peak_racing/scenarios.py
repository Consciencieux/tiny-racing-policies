import json
from pathlib import Path
import tomllib
from typing import TypedDict

import numpy as np

from .prepare import ROOT, SIM

METHODS = ("m0_bc", "m1_ppo", "m2_bc_ppo", "m3_residual_ppo")
CONTRACT = json.loads((SIM / "observation.json").read_text())
COURSES = json.loads((SIM / "courses.json").read_text())
TASKS = {
    "solo": ("lap",), "recovery": ("recovery",),
    "duel": ("pass_straight", "pass_bend", "follow", "side_by_side"),
    "four": ("traffic",), "eight": ("race8",), "start_obstacle": ("start", "obstacle"),
}
VALIDATION_GROUPS = ("solo", "duel", "four", "recovery")


def config(path=None):
    with Path(path or ROOT / "experiment.toml").open("rb") as file:
        cfg = tomllib.load(file)
    cfg.setdefault("input_mode", "gamepad")
    if cfg["input_mode"] not in ("keyboard", "gamepad"):
        raise ValueError("Expected keyboard or gamepad input")
    batch = cfg["ppo"]["batch_size"]
    if cfg["envs"] <= 0 or cfg["rollout"] % cfg["envs"] or cfg["rollout"] % batch:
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
    pass_opportunity: bool


def draw_scenario(cfg, group, seed, split, control, *, paired_slot=0, track=None, task=None) -> Scenario:
    rng = np.random.default_rng(seed)
    track = track or str(rng.choice(list(COURSES[split])))
    task = task or str(rng.choice(TASKS[group]))
    count = {"traffic": 4, "start": 4, "race8": 8, "lap": 1, "recovery": 1}.get(task, 2)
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

    def sample(self, control):
        mix = self.cfg["mix"][self.stages[self.stage]]
        total = sum(self.counts.values()) + 1
        self.group = max(mix, key=lambda g: total * mix[g] - self.counts.get(g, 0))
        return draw_scenario(self.cfg, self.group, int(self.rng.integers(2**31)), "train", control)

    def advance(self):
        self.counts[self.group] = self.counts.get(self.group, 0) + 1
        self.steps += 1
        if self.stage + 1 < len(self.stages) and self.steps == self.ends[self.stage]:
            self.stage += 1
            self.counts = {}
            return True
        return False

    def state(self):
        return dict(steps=self.steps, stage=self.stage, counts=self.counts, rng=self.rng.bit_generator.state)

    def restore(self, state):
        self.steps, self.stage, self.counts = state["steps"], state["stage"], state["counts"]
        self.rng.bit_generator.state = state["rng"]


def evaluation_cases(cfg, split, episodes, control):
    if split not in ("validation", "test") or episodes < 1:
        raise ValueError("Use a positive validation or test episode count")
    tracks = list(COURSES[split])
    for i in range(episodes):
        group = VALIDATION_GROUPS[i % len(VALIDATION_GROUPS)]
        j = i // len(VALIDATION_GROUPS)
        task = TASKS[group][(j // len(tracks)) % len(TASKS[group])]
        yield draw_scenario(cfg, group, cfg[f"{split}_seed"] + i, split, control,
                            track=tracks[j % len(tracks)], task=task, paired_slot=j % 2)

