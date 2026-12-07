import hashlib
import json
import os
from pathlib import Path
import platform
import time
from collections import Counter
from filelock import FileLock
from functools import partial
from importlib.metadata import version

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import FloatSchedule
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnvWrapper

from .terminal import console
from .demos import VisualSamples, load_dataset
from .env import RacingEnv
from .validation import assess, basic_driving, matches_pretraining, validation_kind
from .checkpoints import checkpoint, metrics, rewind_metrics, restore_rng, save_json
from .prepare import REVISION, read_simulation
from .models import TrainedPPO, copy_actor, export_actor, new_ppo
from .scenarios import Sampler


class BasicDrivingFailed(ValueError):
    """The initial policy has not passed the closed-loop driving checks."""


def read_run(path):
    path = Path(path)
    if json.loads((path / "environment.json").read_text())["simulation"]["revision"] != REVISION:
        raise ValueError(f"Run {path} belongs to a different Peak Racing release")
    spec = json.loads((path / "experiment.json").read_text())
    if spec["cfg"].get("input_mode") not in ("keyboard", "gamepad"):
        raise ValueError("This run predates player inputs. Start a new player-input run.")
    return spec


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
            or bc["cfg"].get("observation", "state") != spec["cfg"].get("observation", "state")
            or bc["cfg"]["input_mode"] != spec["cfg"]["input_mode"] or bc["dataset_id"] != spec["dataset_id"]):
        raise ValueError(f"M2 needs the same device, seed and demonstrations as M0: {path}")


def initialize(path, cfg, project, method, seed, data, pilot=False, branch=None, parent=None,
               *, batch_id=None, bc_run=None, dataset_id=None):
    if cfg.get("observation") == "vision" and method == "m3_residual_ppo":
        raise ValueError("M3 requires state observations")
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
    model = TrainedPPO.load(run / "checkpoints" / f"{name}.zip", device="cpu")
    capability = {}
    if name in ("selected", "time_trial"):
        index = model.selected_at if name == "selected" else model.time_trial_at
        report = run / "evaluation" / f"validation_{index:05d}.json"
        validation = json.loads(report.read_text())
        if validation.get("kind", "full") != "full":
            raise ValueError("Export requires a complete validation report")
        capability = dict(validation["results"])
        for key in ("pace", "straight_checks"):
            if key in validation:
                capability[key] = validation[key]
    export_actor(model.policy, spec["method"], output, capability, batch_id=spec.get("batch_id"))


def check_data(spec):
    path = Path(spec["data"])
    digest = hashlib.sha256((path / "manifest.json").read_bytes()).hexdigest()
    if digest != spec["dataset_id"]:
        raise ValueError("The demonstration manifest changed since the run was created")
    return path


def train_bc(run, spec, device, resume):
    timer_start = time.perf_counter()
    cfg = spec["cfg"]
    console.status("加载示范数据")
    partitions = load_dataset(check_data(spec), cfg["input_mode"], cfg.get("observation", "state"))
    data = {
        key: samples if isinstance(samples, VisualSamples) else torch.utils.data.TensorDataset(
            *(torch.from_numpy(array) for array in samples))
        for key, samples in partitions.items()
    }
    sampler = None
    launch_fraction = cfg.get("bc_launch_fraction", 0.)
    if launch_fraction:
        manifest = json.loads((Path(spec["data"]) / "manifest.json").read_text())
        starts = np.concatenate([(np.arange(r["steps"]) < 90) & (r["scenario"].get("start", "stationary") == "stationary")
                                 for r in manifest["episodes"] if r["partition"] == "train"])
        if starts.any() and not starts.all():
            # Give launches a fixed share of imitation updates, independent of episode length.
            weights = np.where(starts, launch_fraction / starts.sum(), (1 - launch_fraction) / (~starts).sum())
            sampler = torch.utils.data.WeightedRandomSampler(weights, len(starts), replacement=True)
    training = torch.utils.data.DataLoader(data["train"], batch_size=cfg["bc_batch"],
                                          shuffle=sampler is None, sampler=sampler)
    holdout = torch.utils.data.DataLoader(data["holdout"], batch_size=cfg["bc_batch"])
    with RacingEnv(cfg, spec["project"]) as env:
        if resume:
            model = TrainedPPO.load(run / "checkpoints/latest.zip", env=env, device=device)
            restore_rng(model)
            rewind_metrics(run, "epoch", model.epoch)
            rewind_metrics(run, "step", model.epoch, filename="checkpoint_times.csv")
        else:
            model = new_ppo(env, cfg, spec["seed"], device, spec["method"])
            model.epoch, model.bad_epochs, model.best_score = 0, 0, None
            for group in model.policy.optimizer.param_groups:
                group["lr"] = cfg["bc_lr"]
            checkpoint(model, run, "latest")
        elapsed_before = getattr(model, "active_seconds", 0.) if resume else 0.
        while model.epoch < cfg["bc_epochs"] and model.bad_epochs < cfg["bc_patience"]:
            stage = f"模仿预训练：第 {model.epoch + 1}/{cfg['bc_epochs']} 轮"
            console.progress(0, len(training), stage)
            model.policy.set_training_mode(True)
            start = time.perf_counter()
            total_loss = 0.
            for index, (bx, by) in enumerate(training, 1):
                dist = model.policy.get_distribution(bx.to(device))
                loss = -dist.log_prob(by.to(device)).mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite BC likelihood")
                model.policy.optimizer.zero_grad()
                loss.backward()
                model.policy.optimizer.step()
                total_loss += float(loss.detach()) * len(bx)
                console.progress(index, len(training), stage)
            fit_seconds = time.perf_counter() - start
            holdout_start = time.perf_counter()
            model.epoch += 1
            model.policy.set_training_mode(False)
            with torch.no_grad():
                squared = 0.
                for bx, by in holdout:
                    prediction = model.policy._predict(bx.to(device), deterministic=True)
                    if not env.keyboard:
                        prediction = prediction.clamp(-1, 1)
                    squared += float((prediction - by.to(device)).square().sum())
            holdout_seconds = time.perf_counter() - holdout_start
            cadence = cfg.get("bc_full_every", 1)
            kind = "full" if model.epoch in (1, cfg["bc_epochs"]) or model.epoch % cadence == 0 else "quick"
            validation_start = time.perf_counter()
            improved = assess(run, spec, model, model.epoch, kind=kind)
            validation_seconds = time.perf_counter() - validation_start
            progress = improved or model.last_quick_improved
            model.bad_epochs = 0 if progress else model.bad_epochs + 1
            model.active_seconds = elapsed_before + time.perf_counter() - timer_start
            if getattr(model, "first_pace_update", None) == model.epoch:
                model.first_pace_seconds = model.active_seconds
            elapsed = time.perf_counter() - start
            metrics(run, dict(epoch=model.epoch, frames=len(data["train"]), loss=total_loss / len(data["train"]),
                              holdout_mse=squared / (2 * len(data["holdout"])), seconds=elapsed,
                              fit_seconds=fit_seconds, holdout_seconds=holdout_seconds, validation_seconds=validation_seconds))
            checkpoint(model, run, "latest")
            console.log(f"模仿预训练 第 {model.epoch}/{cfg['bc_epochs']} 轮完成：损失 {total_loss / len(data['train']):.4f}，耗时 {elapsed:.1f} 秒")
        checkpoint(model, run, "final")
        save_json(run / "complete.json", dict(epochs=model.epoch, selected=model.selected_at,
                  quick_checks=getattr(model, "quick_checks", 0), last_full_epoch=getattr(model, "last_full_update", None),
                  first_pace_epoch=getattr(model, "first_pace_update", None),
                  first_pace_seconds=getattr(model, "first_pace_seconds", None),
                  stop_reason="budget" if model.epoch >= cfg["bc_epochs"] else "patience",
                  active_seconds=elapsed_before + time.perf_counter() - timer_start))


class TimedVector(VecEnvWrapper):
    def __init__(self, venv):
        super().__init__(venv)
        self.step_seconds = 0.
        self.started = 0.

    def reset(self):
        return self.venv.reset()

    def step_async(self, actions):
        self.started = time.perf_counter()
        self.venv.step_async(actions)

    def step_wait(self):
        result = self.venv.step_wait()
        self.step_seconds += time.perf_counter() - self.started
        return result


class RolloutStats(BaseCallback):
    def __init__(self, current, goal, budget):
        super().__init__()
        self.stage = f"第 {current}/{goal} 轮：采集驾驶对局"
        self.budget = budget
        self.parts = np.zeros(7)
        self.physics_steps = self.saturated = 0
        self.results = Counter()
        self.losses = Counter()

    def _on_rollout_start(self):
        self.start_step = self.model.num_timesteps
        console.progress(0, self.budget, self.stage)
        self.started = time.perf_counter()

    def _on_rollout_end(self):
        console.status(self.stage.replace("采集驾驶对局", "更新模型"))
        if self.model.device.type == "cuda":
            torch.cuda.synchronize(self.model.device)
        self.rollout_seconds = time.perf_counter() - self.started

    def _on_step(self):
        console.progress(self.num_timesteps - self.start_step, self.budget, self.stage)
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


def prepare_ppo(run, spec, device, env, model, resume, parent, ends, timer_start):
    cfg, method = spec["cfg"], spec["method"]
    pretraining_report = None
    if model:
        model.set_env(env)
        restore_rng(model)
    else:
        model = new_ppo(env, cfg, spec["seed"], device, method)
        if method == "m2_bc_ppo":
            bc = Path(spec["bc_run"]) if "bc_run" in spec else run.parent.parent / "m0_bc" / run.name
            check_bc_source(bc, spec)
            pretrained = PPO.load(bc / "checkpoints/selected.zip", device=device)
            pretraining_report = bc / "evaluation" / f"validation_{getattr(pretrained, 'selected_at'):05d}.json"
            copy_actor(pretrained.policy, model.policy)
            probe = np.stack([env.observation_space.sample() for _ in range(2)])
            np.testing.assert_allclose(pretrained.predict(probe, deterministic=True)[0],
                                       model.predict(probe, deterministic=True)[0], atol=1e-5)
    if spec.get("baseline_source") and not resume:
        source = Path(spec["baseline_source"]) / "checkpoints/final.zip"
        model = TrainedPPO.load(source, env=env, device=device)
        model.num_timesteps = 0
        model._last_obs = None
    if resume:
        return model
    model.best_score = model.first_pace_update = model.first_pace_seconds = None
    model.best_quick_score = []
    model.quick_checks = model.pass_streak = 0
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
    if (method == "m2_bc_ppo" or spec.get("baseline_source")) and parent is None:
        console.status("验证初始模仿模型" if method == "m2_bc_ppo" else "验证基准模型")
        assess(run, spec, model, 0)
        fast_track = False
        if method == "m2_bc_ppo" and cfg.get("straight_validation", False):
            report = run / "evaluation" / "validation_00000.json"
            initial = json.loads(report.read_text())
            if not basic_driving(initial):
                raise BasicDrivingFailed(f"示范模型尚未通过起步、直道和单车完圈验证，请查看 {report}")
            fast_track = cfg.get("adaptive_m2", False) and matches_pretraining(pretraining_report, initial)
        if cfg.get("pace_gate"):
            env.env_method("set_pace_ready", model.pace_ready, getattr(model, "weak_corners", None), fast_track)
            model.worker_states = env.env_method("sampler_state")
    model.active_seconds = time.perf_counter() - timer_start
    if model.first_pace_update == 0:
        model.first_pace_seconds = model.active_seconds
    checkpoint(model, run, "latest")
    return model


def learn_rollout(run, env, model, current, goal, batch, lr):
    model.lr_schedule = FloatSchedule(lr)
    stats = RolloutStats(current, goal, batch)
    env.step_seconds = 0.
    start = time.perf_counter()
    model.learn(batch, reset_num_timesteps=False, callback=stats)
    seconds = time.perf_counter() - start
    model.results = dict(Counter(model.results) + stats.results)
    model.losses = dict(Counter(model.losses) + stats.losses)
    metrics(run, dict(update=current, decisions=model.num_timesteps, physics_steps=stats.physics_steps,
            seconds=seconds, rollout_seconds=stats.rollout_seconds, env_step_seconds=env.step_seconds,
            optimizer_seconds=model.optimizer_seconds, decisions_per_second=batch / seconds, lr=lr, kl=float(model.logger.name_to_value.get("train/approx_kl", np.nan)),
            saturation=stats.saturated / batch,
            **dict(zip(("progress", "time", "offtrack", "contact", "action_change", "completion", "failure"),
                       stats.parts, strict=True))))
    console.log(f"第 {current}/{goal} 轮更新完成（累计 {model.num_timesteps} 步，耗时 {seconds:.1f} 秒）")


def train_ppo(run, spec, device, resume):
    cfg, method = spec["cfg"], spec["method"]
    ends = cfg["pilot_updates" if spec["pilot"] else "updates"]
    offset = ends[-1] if spec["branch"] else 0
    length = cfg["branch_updates"] if spec["branch"] else ends[-1]
    parent = Path(spec["parent"]) if spec["parent"] else None
    source = run / "checkpoints/latest.zip" if resume else (parent / "checkpoints/final.zip" if parent else None)
    model = TrainedPPO.load(source, device=device) if source else None
    timer_start = time.perf_counter()
    elapsed_before = getattr(model, "active_seconds", 0.) if resume else 0.
    goal = offset + length
    done = model.num_timesteps // cfg["rollout"] if model is not None else offset
    console.progress(done, goal, f"启动 {cfg['envs']} 个环境")
    env = TimedVector(make_vector(spec, model.worker_states if model is not None and resume else None))
    try:
        model = prepare_ppo(run, spec, device, env, model, resume, parent, ends, timer_start)
        batch = cfg["rollout"]
        update = model.num_timesteps // batch
        if resume:
            rewind_metrics(run, "update", update)
            rewind_metrics(run, "step", model.num_timesteps, filename="checkpoint_times.csv")
        if model.num_timesteps % batch or not offset <= update <= offset + length:
            raise ValueError("Checkpoint does not correspond to a complete rollout in this experiment")
        def set_pool():
            played = [p for p in model.pool if model.results.get(p, 0)]
            weak = sorted(played, key=lambda p: model.losses.get(p, 0) / model.results[p], reverse=True)[:3]
            env.env_method("set_pool", model.pool, weak)

        if model.pool:
            set_pool()
        can_stop = bool(cfg.get("stop_clean_pass_rate") and spec.get("batch_id") and method == "m2_bc_ppo"
                        and not spec.get("baseline_source") and parent is None)
        for current in range(update + 1, offset + length + 1):
            if can_stop and getattr(model, "pass_streak", 0) >= 2:
                break
            fraction = (current - offset - 1) / max(length - 1, 1)
            first, last = (cfg["lr_end"], cfg["branch_lr_end"]) if parent else (cfg["lr_start"], cfg["lr_end"])
            lr = first + (last - first) * fraction
            learn_rollout(run, env, model, current, goal, batch, lr)
            k = current - offset
            boundary = k == length or (not parent and current in ends)
            save = boundary or k % cfg["save_interval"] == 0
            kind = validation_kind(k, [length] if parent else ends, cfg["validation_interval"], cfg.get("ppo_full_every", 1))
            if spec["branch"] == "history" and save:
                snap = history_snapshot(model, method, run / "opponents" / f"update_{current}")
                recent = [p for p in model.pool if p not in model.anchors] + [snap]
                model.pool = model.anchors + recent[-(16 - len(model.anchors)):]
                set_pool()
            if save or kind:
                model.worker_states = env.env_method("sampler_state")
                if kind:
                    assess(run, spec, model, current, kind=kind)
                if kind and getattr(model, "last_full_update", None) == current and cfg.get("pace_gate"):
                    env.env_method("set_pace_ready", model.pace_ready, getattr(model, "weak_corners", None))
                    model.worker_states = env.env_method("sampler_state")
                model.active_seconds = elapsed_before + time.perf_counter() - timer_start
                if getattr(model, "first_pace_update", None) == current:
                    model.first_pace_seconds = model.active_seconds
                if save:
                    checkpoint(model, run, f"update_{current}")
                checkpoint(model, run, "latest")
        actual = model.num_timesteps // batch
        console.status("保存最终检查点")
        checkpoint(model, run, "final")
        first_pace = getattr(model, "first_pace_update", None)
        result = dict(decisions=model.num_timesteps, selected=model.selected_at,
                      quick_checks=getattr(model, "quick_checks", 0), last_full_update=getattr(model, "last_full_update", None),
                      stop_reason="budget" if actual == goal else "clean_pass_target",
                      pace_ready=getattr(model, "pace_ready", None), first_pace_update=first_pace,
                      clean_pass_target=cfg.get("stop_clean_pass_rate"), qualifying_full_checks=getattr(model, "pass_streak", 0),
                      first_pace_decisions=first_pace * batch if first_pace is not None else None,
                      first_pace_seconds=getattr(model, "first_pace_seconds", None),
                      active_seconds=elapsed_before + time.perf_counter() - timer_start)
        if method == "m2_bc_ppo" and parent is None:
            bc_path = Path(spec.get("bc_run", run.parent.parent / "m0_bc" / run.name))
            bc_cost = json.loads((bc_path / "complete.json").read_text()).get("active_seconds")
            demo_cost = json.loads((Path(spec["data"]) / "manifest.json").read_text()).get("collection_seconds")
            result.update(demonstration_seconds=demo_cost, pretraining_seconds=bc_cost)
        save_json(run / "complete.json", result)
    finally:
        env.close()


def execute(run, device, resume=False):
    run = Path(run)
    spec = read_run(run)
    torch.set_num_threads(1)
    with FileLock(str(run / ".training.lock"), timeout=0), console.session():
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
        console.status("训练检查点已保存")

