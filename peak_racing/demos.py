import json
import time
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

from .terminal import console
from .env import RacingEnv
from .prepare import REVISION
from .scenarios import IMAGE_SHAPE, VISION, Sampler, dimension


def collect(cfg, project, output, target):
    if target < 1:
        raise ValueError("Demo decision budget must be positive")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    sampler = Sampler(cfg, cfg["demo_seed"], ["demos"], [target])
    vision = cfg.get("observation") == "vision"

    records = []
    frames = 0
    started = time.perf_counter()
    with console.session():
        console.progress(0, target, "启动模拟器")
        with RacingEnv(cfg, project, "expert", sampler) as env:
            # Finish the last episode, so a trajectory is never split at the budget boundary.
            while frames < target or len(records) < 2:
                obs, _ = env.reset()
                observations, actions = [], []
                stage = f"采集示范 · 第 {len(records) + 1} 回合"
                while True:
                    observations.append(obs[-3:].copy() if vision else obs)
                    obs, _, terminated, truncated, info = env.step(env.neutral_action)
                    actions.append(info["player_input"])
                    count = frames + len(actions)
                    if count <= target:
                        console.progress(count, target, stage)
                    elif count == target + 1:
                        console.status("采集示范 · 跑完当前回合")
                    if terminated or truncated:
                        break
                idx = len(records)
                name = f"episode_{idx:05d}.npz"
                if vision:
                    np.save(output / f"frames_{idx:05d}.npy", np.stack(observations))
                np.savez_compressed(output / name, obs=np.empty(0) if vision else np.asarray(observations, np.float32),
                                    player_input=np.asarray(actions, np.float32), step=np.arange(len(actions)))
                records.append(dict(episode_id=idx, file=name, scenario_id=env.scenario["seed"],
                                    scenario=env.scenario, success=info["success"], contacts=info["contacts"], steps=len(actions), end_reason=info["end_reason"]))
                frames += len(actions)
    rng = np.random.default_rng(cfg["demo_seed"])
    holdout = set(rng.permutation(len(records))[:max(1, round(len(records) * 0.1))])
    for row in records:
        row["partition"] = "holdout" if row["episode_id"] in holdout else "train"
    tasks = {}
    for row in records:
        totals = tasks.setdefault(row["scenario"]["task"], dict(episodes=0, successes=0))
        totals["episodes"] += 1
        totals["successes"] += int(row["success"])
    manifest = dict(collection_seconds=time.perf_counter() - started, mixture=cfg["mix"]["demos"], teacher_results=tasks, observation=cfg.get("observation", "state"), game_revision=REVISION, input_mode=cfg["input_mode"], expert="normal", steps=frames, episodes=records)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))


class VisualSamples(Dataset[tuple[np.ndarray, np.ndarray]]):
    """Keep one memory map per episode and assemble only the requested frame stacks."""
    def __init__(self, episodes):
        self.frames = [frames for frames, _ in episodes]
        self.ends = np.cumsum([len(frames) for frames in self.frames])
        self.actions = np.concatenate([actions for _, actions in episodes])

    def __len__(self):
        return len(self.actions)

    def __getitem__(self, index):
        episode = self.ends.searchsorted(index, side="right")
        first = 0 if episode == 0 else self.ends[episode - 1]
        local = index - first
        steps = np.maximum(0, np.arange(local - VISION["history"] + 1, local + 1))
        return self.frames[episode][steps].reshape(IMAGE_SHAPE), self.actions[index]


def load_dataset(path, input_mode, observation="state"):
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest.get("game_revision") != REVISION:
        raise ValueError(f"Demonstrations in {path} belong to a different Peak Racing release")
    if manifest.get("input_mode") != input_mode:
        raise ValueError("Demonstrations must match the player input device")
    if manifest.get("observation", "state") != observation:
        raise ValueError("Demonstration observation type differs")
    sets = {"train": [], "holdout": []}
    seen = set()
    for row in manifest["episodes"]:
        if row["scenario"]["split"] != "train" or row["episode_id"] in seen:
            raise ValueError("Demo episode leakage or duplicate episode ID")
        seen.add(row["episode_id"])
        with np.load(path / row["file"], allow_pickle=False) as data:
            x, y = data["obs"], data["player_input"]
        if observation == "vision":
            x = np.load(path / f"frames_{row['episode_id']:05d}.npy", mmap_mode="r")
            valid = x.shape == (row["steps"], 3, *IMAGE_SHAPE[1:]) and x.dtype == np.uint8
        else:
            valid = x.shape == (row["steps"], dimension(False)) and np.isfinite(x).all()
        if (not valid or y.shape != (len(x), 2)
                or not np.isfinite(y).all() or np.abs(y).max() > 1):
            raise ValueError(f"Invalid demonstration: {row['file']}")
        if input_mode == "keyboard":
            if not np.array_equal(y, np.rint(y)):
                raise ValueError("Keyboard demonstrations need discrete keys")
            y = y.astype(np.int64) + 1
        sets[row["partition"]].append((x, y))
    if not all(sets.values()):
        raise ValueError("Both episode partitions must contain observations")
    if observation == "vision":
        return {key: VisualSamples(pairs) for key, pairs in sets.items()}
    return {key: tuple(np.concatenate(parts) for parts in zip(*pairs, strict=True)) for key, pairs in sets.items()}

