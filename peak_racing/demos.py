import json
from pathlib import Path

import numpy as np

from .env import RacingEnv
from .prepare import REVISION
from .scenarios import Sampler, dimension


def collect(cfg, project, output, target):
    if target < 1:
        raise ValueError("Demo decision budget must be positive")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    sampler = Sampler(cfg, cfg["demo_seed"], ["demos"], [target])
    records = []
    frames = 0
    with RacingEnv(cfg, project, "expert", sampler) as env:
        # Finish the last episode, so a trajectory is never split at the budget boundary.
        while frames < target or len(records) < 2:
            obs, _ = env.reset()
            observations, actions = [], []
            while True:
                observations.append(obs)
                obs, _, terminated, truncated, info = env.step(env.neutral_action)
                actions.append(info["player_input"])
                if terminated or truncated:
                    break
            idx = len(records)
            name = f"episode_{idx:05d}.npz"
            np.savez_compressed(output / name, obs=np.asarray(observations, np.float32),
                                player_input=np.asarray(actions, np.float32), step=np.arange(len(actions)))
            records.append(dict(episode_id=idx, file=name, scenario_id=env.scenario["seed"],
                                scenario=env.scenario, steps=len(actions), end_reason=info["end_reason"]))
            frames += len(actions)
    rng = np.random.default_rng(cfg["demo_seed"])
    holdout = set(rng.permutation(len(records))[:max(1, round(len(records) * 0.1))])
    for row in records:
        row["partition"] = "holdout" if row["episode_id"] in holdout else "train"
    manifest = dict(game_revision=REVISION, input_mode=cfg["input_mode"], expert="normal", steps=frames, episodes=records)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))


def load_dataset(path, input_mode):
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest.get("game_revision") != REVISION:
        raise ValueError(f"Demonstrations in {path} belong to a different Peak Racing release")
    if manifest.get("input_mode") != input_mode:
        raise ValueError("Demonstrations must match the player input device")
    sets = {"train": [], "holdout": []}
    seen = set()
    for row in manifest["episodes"]:
        if row["scenario"]["split"] != "train" or row["episode_id"] in seen:
            raise ValueError("Demo episode leakage or duplicate episode ID")
        seen.add(row["episode_id"])
        with np.load(path / row["file"], allow_pickle=False) as data:
            x, y = data["obs"], data["player_input"]
        if (x.shape != (row["steps"], dimension(False)) or y.shape != (len(x), 2)
                or not np.isfinite(x).all() or not np.isfinite(y).all() or np.abs(y).max() > 1):
            raise ValueError(f"Invalid demonstration: {row['file']}")
        if input_mode == "keyboard":
            if not np.array_equal(y, np.rint(y)):
                raise ValueError("Keyboard demonstrations need discrete keys")
            y = y.astype(np.int64) + 1
        sets[row["partition"]].append((x, y))
    if not all(sets.values()):
        raise ValueError("Both episode partitions must contain observations")
    return {key: tuple(np.concatenate(parts) for parts in zip(*pairs, strict=True)) for key, pairs in sets.items()}

