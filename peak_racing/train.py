import csv
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import cast
import pickle
import platform
import random
import time
from collections import Counter
from functools import partial
from importlib.metadata import version

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import FloatSchedule
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from .demos import load_dataset
from .env import RacingEnv
from .evaluate import evaluate, selection_score, write_evaluation
from .prepare import REVISION, read_simulation
from .models import copy_actor, export_actor, new_ppo
from .scenarios import Sampler


class TrainedPPO(PPO):
    """PPO plus the run state stored in each checkpoint."""

    epoch: int
    bad_epochs: int
    best_score: list | None
    selected_at: int
    saved_rng: bytes
    worker_states: list
    pool: list
    anchors: list
    results: dict
    losses: dict


def read_run(path):
    path = Path(path)
    if json.loads((path / "environment.json").read_text())["simulation"]["revision"] != REVISION:
        raise ValueError(f"Run {path} belongs to a different Peak Racing release")
    spec = json.loads((path / "experiment.json").read_text())
    if spec["cfg"].get("input_mode") not in ("keyboard", "gamepad"):
        raise ValueError("This run predates player inputs. Start a new player-input run.")
    return spec


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    os.replace(tmp, path)


def demonstration_id(path, input_mode):
    manifest = (Path(path) / "manifest.json").read_bytes()
    if json.loads(manifest).get("input_mode") != input_mode:
        raise ValueError("Collect demonstrations for the selected input device")
    return hashlib.sha256(manifest).hexdigest()


def check_bc_source(path, spec):
    if not (path / "complete.json").is_file() or not (path / "checkpoints/selected.zip").is_file():
        raise ValueError(f"M2 requires a completed M0 run: {path}")
    bc = read_run(path)
    if (bc["method"] != "m0_bc" or bc["seed"] != spec["seed"]
            or bc["cfg"]["input_mode"] != spec["cfg"]["input_mode"] or bc["dataset_id"] != spec["dataset_id"]):
        raise ValueError(f"M2 needs the same device, seed and demonstrations as M0: {path}")


def initialize(path, cfg, project, method, seed, data, pilot=False, branch=None, parent=None,
               *, batch_id=None, bc_run=None, dataset_id=None):
    spec = dict(cfg=cfg, project=str(Path(project).resolve()), method=method, seed=seed, data=str(Path(data).resolve()),
                pilot=pilot, branch=branch, parent=str(parent.resolve()) if parent else None)
    if batch_id is not None:
        spec["batch_id"] = batch_id
    if bc_run is not None:
        spec["bc_run"] = str(Path(bc_run).resolve())
    if method in ("m0_bc", "m2_bc_ppo"):
        spec["dataset_id"] = demonstration_id(data, cfg["input_mode"])
        if dataset_id is not None and spec["dataset_id"] != dataset_id:
            raise ValueError("The demonstration manifest changed since the batch was created")
        if bc_run is not None:
            check_bc_source(Path(bc_run), spec)
    simulator = read_simulation(project)
    path.mkdir(parents=True, exist_ok=False)
    (path / "checkpoints").mkdir()
    save_json(path / "experiment.json", spec)
    save_json(path / "environment.json", dict(python=platform.python_version(), platform=platform.platform(),
              simulation=simulator,
              dependencies={name: version(name) for name in ("torch", "stable-baselines3", "gymnasium", "numpy")}))
    return spec


def export_run(run, output, name="selected"):
    spec = read_run(run)
    model = cast(TrainedPPO, PPO.load(run / "checkpoints" / f"{name}.zip", device="cpu"))
    capability = {}
    if name == "selected":
        report = run / "evaluation" / f"validation_{model.selected_at:05d}.json"
        capability = json.loads(report.read_text())["results"]
    export_actor(model.policy, spec["method"], output, capability, batch_id=spec.get("batch_id"))


def mark_rng(model: TrainedPPO):
    states = (random.getstate(), np.random.get_state(), torch.get_rng_state(),
              torch.cuda.get_rng_state_all() if model.device.type == "cuda" else [])
    model.saved_rng = pickle.dumps(states)


def restore_rng(model: PPO):
    py, np_state, cpu, cuda = pickle.loads(getattr(model, "saved_rng"))
    random.setstate(py)
    np.random.set_state(np_state)
    torch.set_rng_state(cpu)
    if cuda and model.device.type == "cuda":
        torch.cuda.set_rng_state_all(cuda)


def checkpoint(model, run, name):
    mark_rng(model)
    dest = run / "checkpoints" / f"{name}.zip"
    tmp = dest.with_suffix(".tmp.zip")
    model.save(tmp)
    os.replace(tmp, dest)


_progress_width = 0


def _display_width(text):
    return sum(2 if ord(char) > 127 else 1 for char in text)


def _bar(ratio, width=28):
    filled = int(round(min(1.0, max(0.0, ratio)) * width))
    if filled <= 0:
        return "-" * width
    if filled >= width:
        return "#" * width
    return "#" * (filled - 1) + ">" + "-" * (width - filled)


def show_progress(current, total, detail):
    """Refresh one console line. A pipe still receives a full line per change."""
    global _progress_width
    ratio = 0 if total <= 0 else min(1.0, current / total)
    line = f"{current}/{total} [{_bar(ratio)}] {ratio * 100:5.1f}%  {detail}"
    stream = sys.stdout
    if stream.isatty():
        width = _display_width(line)
        print("\r" + line + " " * max(0, _progress_width - width), end="", flush=True)
        _progress_width = width
    else:
        print(line, flush=True)
    path = os.environ.get("PEAK_RACING_LOG")
    if path:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def end_progress():
    global _progress_width
    if _progress_width and sys.stdout.isatty():
        print(flush=True)
    _progress_width = 0


def metrics(run, row):
    with (run / "metrics.csv").open("a", newline="") as file:
        writer = csv.DictWriter(file, list(row))
        if file.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


def rewind_metrics(run, key, limit):
    path = run / "metrics.csv"
    if not path.exists():
        return
    with path.open(newline="") as old:
        reader = csv.DictReader(old)
        fields = list(reader.fieldnames or [])
        rows = [row for row in reader if int(row[key]) <= limit]
    if not fields:
        return
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as new:
        writer = csv.DictWriter(new, fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def assess(run, spec, model: TrainedPPO, update):
    cfg, project = spec["cfg"], spec["project"]
    control = "residual" if spec["method"] == "m3_residual_ppo" else "policy"
    rows = evaluate(cfg, project, control, lambda x: model.predict(x, deterministic=True)[0],
                    "validation", cfg["validation_episodes"])
    write_evaluation(run / "evaluation" / f"validation_{update:05d}.json", rows)
    score = selection_score(rows)
    if model.best_score is not None and tuple(model.best_score) >= score:
        return False
    model.best_score = list(score)
    model.selected_at = update
    checkpoint(model, run, "selected")
    return True


def check_data(spec):
    path = Path(spec["data"])
    digest = hashlib.sha256((path / "manifest.json").read_bytes()).hexdigest()
    if digest != spec["dataset_id"]:
        raise ValueError("The demonstration manifest changed since the run was created")
    return path


def train_bc(run, spec, device, resume):
    cfg = spec["cfg"]
    data = load_dataset(check_data(spec), cfg["input_mode"])
    x, y = [torch.from_numpy(a) for a in data["train"]]
    vx, vy = [torch.from_numpy(a) for a in data["holdout"]]
    with RacingEnv(cfg, spec["project"]) as env:
        if resume:
            model = cast(TrainedPPO, PPO.load(run / "checkpoints/latest.zip", env=env, device=device))
            restore_rng(model)
            rewind_metrics(run, "epoch", model.epoch)
        else:
            model = cast(TrainedPPO, new_ppo(env, cfg, spec["seed"], device, spec["method"]))
            model.epoch, model.bad_epochs, model.best_score = 0, 0, None
            for group in model.policy.optimizer.param_groups:
                group["lr"] = cfg["bc_lr"]
            checkpoint(model, run, "latest")
        while model.epoch < cfg["bc_epochs"] and model.bad_epochs < cfg["bc_patience"]:
            model.policy.set_training_mode(True)
            start = time.monotonic()
            total_loss = 0.
            for ids in torch.randperm(len(x)).split(cfg["bc_batch"]):
                dist = model.policy.get_distribution(x[ids].to(device))
                loss = -dist.log_prob(y[ids].to(device)).mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite BC likelihood")
                model.policy.optimizer.zero_grad()
                loss.backward()
                model.policy.optimizer.step()
                total_loss += float(loss.detach()) * len(ids)
            model.epoch += 1
            model.policy.set_training_mode(False)
            with torch.no_grad():
                squared = 0.
                for bx, by in zip(vx.split(cfg["bc_batch"]), vy.split(cfg["bc_batch"]), strict=True):
                    prediction = model.policy._predict(bx.to(device), deterministic=True)
                    if not env.keyboard:
                        prediction = prediction.clamp(-1, 1)
                    squared += float((prediction - by.to(device)).square().sum())
            show_progress(model.epoch, cfg["bc_epochs"], "验证")
            improved = assess(run, spec, model, model.epoch)
            model.bad_epochs = 0 if improved else model.bad_epochs + 1
            checkpoint(model, run, "latest")
            elapsed = time.monotonic() - start
            metrics(run, dict(epoch=model.epoch, frames=len(x), loss=total_loss / len(x),
                              holdout_mse=squared / vy.numel(), seconds=elapsed))
            show_progress(model.epoch, cfg["bc_epochs"], f"损失 {total_loss / len(x):.4f}  {elapsed:.1f}秒")
        end_progress()
        checkpoint(model, run, "final")
        save_json(run / "complete.json", dict(epochs=model.epoch, selected=model.selected_at))


class RolloutStats(BaseCallback):
    def __init__(self):
        super().__init__()
        self.parts = np.zeros(7)
        self.physics_steps = self.saturated = 0
        self.results = Counter()
        self.losses = Counter()

    def _on_step(self):
        for info in self.locals["infos"]:
            self.parts += info["reward_parts"]
            self.physics_steps += info["physics_steps"]
            self.saturated += int(max(abs(a) for a in info["executed_action"]) >= 0.99999)
            if info["end_reason"] and info["end_reason"] != "curriculum":
                for path in info.get("opponents", []):
                    self.results[path] += 1
                    self.losses[path] += int(not info["success"] or info["rank"] != 1)
        return True


def worker(cfg, project, control, seed, stages, sizes, state):
    sampler = Sampler(cfg, seed, stages, sizes)
    if state is not None:
        sampler.restore(state)
    return RacingEnv(cfg, project, control, sampler)


def make_vector(spec, states=None):
    cfg = spec["cfg"]
    stages = ["basic", "speed", "traffic"]
    ends = cfg["pilot_updates" if spec["pilot"] else "updates"]
    if spec["branch"]:
        stages, ends = ["branch"], [cfg["branch_updates"]]
    sizes = np.diff([0, *ends]) * (cfg["rollout"] // cfg["envs"])
    control = "residual" if spec["method"] == "m3_residual_ppo" else "policy"
    makers = []
    for i in range(cfg["envs"]):
        seed = np.random.SeedSequence([cfg["env_seed"], spec["seed"], i, int(bool(spec["branch"]))])
        makers.append(partial(worker, cfg, spec["project"], control, seed, stages, sizes,
                              states[i] if states else None))
    return DummyVecEnv(makers) if len(makers) == 1 else SubprocVecEnv(makers, start_method="spawn")


def history_snapshot(model, method, folder):
    if not folder.exists():
        export_actor(model.policy, method, folder)
    return str(folder.resolve())


def train_ppo(run, spec, device, resume):
    cfg, method = spec["cfg"], spec["method"]
    ends = cfg["pilot_updates" if spec["pilot"] else "updates"]
    offset = ends[-1] if spec["branch"] else 0
    length = cfg["branch_updates"] if spec["branch"] else ends[-1]
    parent = Path(spec["parent"]) if spec["parent"] else None
    source = run / "checkpoints/latest.zip" if resume else (parent / "checkpoints/final.zip" if parent else None)
    model = cast(TrainedPPO, PPO.load(source, device=device)) if source else None
    print(f"启动 {cfg['envs']} 个环境", flush=True)
    env = make_vector(spec, model.worker_states if model is not None and resume else None)
    try:
        if model:
            model.set_env(env)
            restore_rng(model)
        else:
            model = cast(TrainedPPO, new_ppo(env, cfg, spec["seed"], device, method))
            if method == "m2_bc_ppo":
                bc = Path(spec["bc_run"]) if "bc_run" in spec else run.parent.parent / "m0_bc" / run.name
                check_bc_source(bc, spec)
                copy_actor(PPO.load(bc / "checkpoints/selected.zip", device=device).policy, model.policy)
        if not resume:
            model.best_score = None
            model.pool, model.anchors = [], []
            model.results, model.losses = {}, {}
            if spec["branch"] == "history":
                if parent is None:
                    raise ValueError("A history branch requires its parent run")
                for step in ends:
                    anchor = PPO.load(parent / "checkpoints" / f"update_{step}.zip", device="cpu")
                    model.anchors.append(history_snapshot(anchor, method, run / "opponents" / f"anchor_{step}"))
                model.pool = model.anchors.copy()
                restore_rng(model)
            model.worker_states = env.env_method("sampler_state")
            checkpoint(model, run, "latest")
        batch = cfg["rollout"]
        update = model.num_timesteps // batch
        if resume:
            rewind_metrics(run, "update", update)
        if model.num_timesteps % batch or not offset <= update <= offset + length:
            raise ValueError("Checkpoint does not correspond to a complete rollout in this experiment")
        def set_pool():
            played = [p for p in model.pool if model.results.get(p, 0)]
            weak = sorted(played, key=lambda p: model.losses.get(p, 0) / model.results[p], reverse=True)[:3]
            env.env_method("set_pool", model.pool, weak)

        if model.pool:
            set_pool()
        goal = offset + length
        for current in range(update + 1, offset + length + 1):
            fraction = (current - offset - 1) / max(length - 1, 1)
            first, last = (cfg["lr_end"], cfg["branch_lr_end"]) if parent else (cfg["lr_start"], cfg["lr_end"])
            lr = first + (last - first) * fraction
            model.lr_schedule = FloatSchedule(lr)
            show_progress(current, goal, "采集")
            stats = RolloutStats()
            start = time.monotonic()
            model.learn(batch, reset_num_timesteps=False, callback=stats)
            seconds = time.monotonic() - start
            model.results = dict(Counter(model.results) + stats.results)
            model.losses = dict(Counter(model.losses) + stats.losses)
            metrics(run, dict(update=current, decisions=model.num_timesteps, physics_steps=stats.physics_steps,
                    seconds=seconds, lr=lr, kl=float(model.logger.name_to_value.get("train/approx_kl", np.nan)),
                    saturation=stats.saturated / batch,
                    **dict(zip(("progress", "time", "offtrack", "contact", "action_change", "completion", "failure"),
                               stats.parts, strict=True))))
            show_progress(current, goal, f"{model.num_timesteps} 决策  {seconds:.1f}秒")
            k = current - offset
            boundary = k == length or (not parent and current in ends)
            save = boundary or k % cfg["save_interval"] == 0
            validate = boundary or k % cfg["validation_interval"] == 0
            if spec["branch"] == "history" and save:
                snap = history_snapshot(model, method, run / "opponents" / f"update_{current}")
                recent = [p for p in model.pool if p not in model.anchors] + [snap]
                model.pool = model.anchors + recent[-(16 - len(model.anchors)):]
                set_pool()
            if save or validate:
                model.worker_states = env.env_method("sampler_state")
                if validate:
                    show_progress(current, goal, "验证")
                improved = assess(run, spec, model, current) if validate else False
                if save:
                    checkpoint(model, run, f"update_{current}")
                if save or improved:
                    checkpoint(model, run, "latest")
        show_progress(goal, goal, "完成")
        end_progress()
        checkpoint(model, run, "final")
        save_json(run / "complete.json", dict(decisions=model.num_timesteps, selected=model.selected_at))
    finally:
        end_progress()
        env.close()


def execute(run, device, resume=False):
    from filelock import FileLock
    run = Path(run)
    spec = read_run(run)
    torch.set_num_threads(1)
    with FileLock(str(run / ".training.lock"), timeout=0):
        if (run / "complete.json").exists():
            raise FileExistsError(f"Already completed: {run}")
        environment = run / "environment.json"
        metadata = json.loads(environment.read_text())
        metadata["last_device"] = dict(type=device, name=torch.cuda.get_device_name() if device == "cuda" else "CPU",
                                       cuda_runtime=torch.version.cuda if device == "cuda" else None)
        save_json(environment, metadata)
        resume = resume and (run / "checkpoints/latest.zip").exists()
        if spec["method"] == "m0_bc":
            train_bc(run, spec, device, resume)
        else:
            train_ppo(run, spec, device, resume)

