import csv
import hashlib
import json
import os
import sys
import warnings
from pathlib import Path
import pickle
import platform
import random
import time
from collections import Counter
from contextlib import ExitStack
from filelock import FileLock
from functools import partial
from importlib.metadata import version

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import FloatSchedule
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnvWrapper

from .demos import VisualSamples, load_dataset
from .env import RacingEnv
from .evaluate import (clean_pass_counts, corner_probes, evaluate, pace_report, quick_cases, run_cases, straight_checks, selection_score,
                       time_trial_score, update_corner_practice, validation_block_size, write_evaluation)
from .prepare import REVISION, read_simulation
from .models import TrainedPPO, copy_actor, export_actor, new_ppo
from .scenarios import COURSES, Sampler, evaluation_cases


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
    started = time.perf_counter()
    mark_rng(model)
    dest = run / "checkpoints" / f"{name}.zip"
    tmp = dest.with_suffix(".tmp.zip")
    model.save(tmp)
    os.replace(tmp, dest)
    duration = time.perf_counter() - started
    metrics(run, dict(step=getattr(model, "epoch", model.num_timesteps), name=name, seconds=duration),
            filename="checkpoint_times.csv")


_progress_width = 0
_progress_line = ""
_progress_pinned = False


def _display_width(text):
    return sum(2 if ord(char) > 127 else 1 for char in text)


def _bar(ratio, width=28):
    filled = int(round(min(1.0, max(0.0, ratio)) * width))
    if filled <= 0:
        return "-" * width
    if filled >= width:
        return "#" * width
    return "#" * (filled - 1) + ">" + "-" * (width - filled)


def _write_log(text):
    path = os.environ.get("PEAK_RACING_LOG")
    if path:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(text + "\n")


def show_progress(current, total, detail):
    """Refresh one console line. A pipe or a parallel driver still receives a full line per change."""
    global _progress_width, _progress_line, _progress_pinned
    ratio = 0 if total <= 0 else min(1.0, current / total)
    line = f"{current}/{total} [{_bar(ratio)}] {ratio * 100:5.1f}%  {detail}"
    stream = sys.stdout
    label = os.environ.get("PEAK_RACING_DRIVER")
    if label:
        line = f"[{label}] {line}"
    _progress_line = line
    if stream.isatty() and not label:
        width = _display_width(line)
        pad = " " * max(0, _progress_width - width)
        stream.write("\r" + line + pad)
        stream.flush()
        _progress_width = width
        _progress_pinned = True
    else:
        if _progress_pinned:
            stream.write("\n")
            stream.flush()
        _progress_pinned = False
        _progress_width = 0
        print(line, flush=True)
    _write_log(line)


def log(message):
    """Print a log line above the pinned progress bar, then draw the bar again."""
    text = str(message).rstrip("\n")
    stream = sys.stdout
    if _progress_pinned:
        pad = " " * max(0, _progress_width - _display_width(_progress_line))
        stream.write("\r" + _progress_line + pad + "\n")
        stream.write(text + "\n")
        stream.write("\r" + _progress_line + pad)
        stream.flush()
    else:
        print(text, flush=True)
    _write_log(text)


def end_progress():
    global _progress_width, _progress_line, _progress_pinned
    if _progress_pinned:
        sys.stdout.write("\n")
        sys.stdout.flush()
    _progress_pinned = False
    _progress_width = 0
    _progress_line = ""


def _show_warning(message, category, filename, lineno, file=None, line=None):
    text = warnings.formatwarning(message, category, filename, lineno, line).rstrip()
    if file is not None and file not in (sys.stderr, sys.stdout):
        file.write(text + "\n")
        return
    log(text)


warnings.showwarning = _show_warning


def metrics(run, row, *, filename="metrics.csv"):
    path = run / filename
    fields = list(row)
    if path.exists() and path.stat().st_size:
        tmp = path.with_suffix(".tmp")
        with path.open(newline="") as old:
            reader = csv.DictReader(old)
            header = list(reader.fieldnames or [])
            fields = header + [key for key in row if key not in header]
            if fields != header:
                with tmp.open("w", newline="") as new:
                    writer = csv.DictWriter(new, fields)
                    writer.writeheader()
                    writer.writerows(reader)
        if fields != header:
            os.replace(tmp, path)
    with path.open("a", newline="") as file:
        writer = csv.DictWriter(file, fields)
        if file.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


def validation_kind(step, boundaries, interval, full_every):
    if step in boundaries:
        return "full"
    if step % interval or step + 1 in boundaries:
        return None
    return "full" if (step // interval) % full_every == 0 else "quick"


def rewind_metrics(run, key, limit, *, filename="metrics.csv"):
    path = run / filename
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


def validation_identity(cfg, project, cases, device):
    world = Path(project)
    simulation = read_simulation(world)
    signature = dict(schema=1, inference_device=str(device), simulation={k: v for k, v in simulation.items() if k != "source"},
                     observation=cfg.get("observation", "state"), gate=cfg.get("pace_gate"), cases=cases,
                     validation_block_size=validation_block_size(cfg),
                     straight_validation=cfg.get("straight_validation", False))
    digest = hashlib.sha256(json.dumps(signature, sort_keys=True).encode())
    training_files = [p for p in (world / "game/training").glob("*") if p.suffix in (".cs", ".tscn", ".json")]
    assemblies = (world / "game/.godot/mono/temp/bin").glob("*/Racing.Game.dll")
    for path in sorted([*training_files, *assemblies]):
        digest.update(path.relative_to(world).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def basic_driving(report):
    checks = report.get("straight_checks", [])
    required = {(origin, rolling) for origin in (.30, .55, .975) for rolling in (False, True)}
    return (report.get("kind", "full") == "full" and len(checks) == len(required)
            and {(s["origin"], s["rolling"]) for s in checks if s["passed"]} == required
            and any(r["success"] for r in report["episodes"] if r["scenario"]["task"] == "lap"))


def matches_pretraining(report_path, initial):
    if not report_path or not report_path.is_file():
        return False
    report = json.loads(report_path.read_text())
    return bool(initial.get("validation_identity") and report.get("validation_identity") == initial["validation_identity"]
                and basic_driving(initial) and basic_driving(report))


def driving_score(rows, straights, pace):
    score = selection_score(rows)
    basic = basic_driving(dict(straight_checks=straights, episodes=rows)) if straights is not None else None
    if basic is not None:
        score = (int(basic), *score)
    if pace is None:
        return score
    if pace["ready"]:
        return (1, *score)
    groups = list(pace["tracks"].values())
    clean = min((g["clean_paired_laps"] / max(1, g["cases"]) for g in groups), default=0.)
    launch = min((min(g["launch_ratio"] or 0., 1.) for g in groups), default=0.)
    slowest = max((g["lap_ratio"] or 1e6 for g in groups), default=1e6)
    straight_count = sum(case["passed"] for case in straights or [])
    qualified = basic if basic is not None else any(r["success"] for r in rows if r["scenario"]["task"] == "lap")
    return (0, int(qualified), clean, straight_count, -slowest, launch, *score)


def teacher_reference(cache, source, collect):
    if cache.exists():
        return json.loads(cache.read_text()), "cache"
    origin = source / cache.name if source is not None else None
    if origin is not None and origin.exists():
        rows, kind = json.loads(origin.read_text()), "source_run"
    else:
        rows, kind = collect(), "simulator"
    cache.parent.mkdir(exist_ok=True)
    save_json(cache, rows)
    return rows, kind


def next_pass_streak(previous, pace_ready, rows, target):
    passed, chances = clean_pass_counts(rows)
    return previous + 1 if pace_ready and chances and passed / chances >= target else 0


def assess(run, spec, model: TrainedPPO, update, *, kind="full"):
    with ExitStack() as stack:
        return _assess(run, spec, model, update, kind, stack)


def _claim_validation_slot(cfg, stack):
    if not cfg.get("validation_lock"):
        return 0.
    before = time.perf_counter()
    stack.enter_context(FileLock(cfg["validation_lock"]))
    return time.perf_counter() - before


def _assess(run, spec, model: TrainedPPO, update, kind, stack):
    wait_seconds = _claim_validation_slot(spec["cfg"], stack) if kind == "full" else 0.
    started = time.perf_counter()
    cfg, project = spec["cfg"], spec["project"]
    control = "residual" if spec["method"] == "m3_residual_ppo" else "policy"
    predict = lambda x: model.predict(x, deterministic=True)[0]
    cases = list(evaluation_cases(cfg, "validation", cfg["validation_episodes"], control))
    identity = validation_identity(cfg, project, cases, model.device)
    folder = run / "evaluation"
    straight_start = time.perf_counter()
    straights = (straight_checks(cfg, project, predict)
                 if control == "policy" and cfg.get("straight_validation") else None)
    straight_seconds = time.perf_counter() - straight_start
    teacher_start = time.perf_counter()
    teacher_runs = []
    gate = cfg.get("pace_gate")
    timed = bool(gate and "max_flying_ratio" in gate)
    teacher = []
    teacher_source = None
    source_run = spec.get("parent") or spec.get("bc_run")
    if source_run is None and spec["method"] == "m2_bc_ppo":
        source_run = run.parent.parent / "m0_bc" / run.name
    source_folder = Path(source_run) / "evaluation" if source_run else None
    cache = folder / f"pace_teacher_{identity}.json"
    if gate:
        reference_cfg = dict(cfg, observation="state")
        teacher, teacher_source = teacher_reference(cache, source_folder, lambda: evaluate(
            reference_cfg, project, "expert", None, "validation", cfg["validation_episodes"], solo_only=True))
        if teacher_source == "simulator":
            teacher_runs.extend(teacher)

    teacher_seconds = time.perf_counter() - teacher_start
    model_seconds = 0.
    model_decisions = model_episodes = 0
    corner_runs = []
    corner_seconds = 0.
    usage = {}

    def replay(scenes):
        nonlocal model_seconds, model_decisions, model_episodes
        before = time.perf_counter()
        result = run_cases(cfg, project, control, predict, scenes, usage=usage)
        model_seconds += time.perf_counter() - before
        model_decisions += sum(r["decisions"] for r in result)
        model_episodes += len(result)
        return result

    def pace_for(rows):
        return pace_report(rows, teacher, gate, expected_tracks=COURSES["validation"] if timed else None,
                           straights=straights) if gate else None

    def timing(rows):
        probes = list(straights or []) + corner_runs + teacher_runs
        return dict(seconds=time.perf_counter() - started, wait_seconds=wait_seconds,
                    episodes=len(rows), decisions=sum(r["decisions"] for r in rows),
                    workers=usage.get("workers", 0), case_seconds=model_seconds, straight_seconds=straight_seconds,
                    teacher_seconds=teacher_seconds, teacher_source=teacher_source, corner_seconds=corner_seconds,
                    total_episodes=model_episodes + len(probes),
                    total_decisions=model_decisions + sum(r.get("decisions", 0) for r in probes))

    completed = {}
    model.last_quick_improved = False
    if kind == "quick":
        fixed = quick_cases(cases)
        if fixed:
            quick = replay(fixed)
            completed = {r["scenario"]["seed"]: r for r in quick}
            hint = pace_for(quick)
            quick_score = (sum(s["passed"] for s in straights or []), *selection_score(quick))
            model.quick_checks = getattr(model, "quick_checks", 0) + 1
            model.last_quick_improved = quick_score > tuple(getattr(model, "best_quick_score", []))
            if model.last_quick_improved:
                model.best_quick_score = list(quick_score)
            write_evaluation(folder / f"quick_{update:05d}.json", quick, straights=straights,
                             pace=hint, kind="quick", timing=timing(quick), identity=identity)
            about_to_stop = (spec["method"] == "m0_bc" and not model.last_quick_improved
                             and model.bad_epochs + 1 >= cfg["bc_patience"])
            basic_changed = bool(straights and basic_driving(dict(straight_checks=straights, episodes=quick))
                                 and not getattr(model, "basic_ready", False))
            gate_changed = hint is not None and hint["ready"] != getattr(model, "pace_ready", False)
            if model.best_score is not None and not (about_to_stop or gate_changed or basic_changed):
                return False
            if validation_block_size(cfg) is None:
                completed.clear()
        wait_seconds = _claim_validation_slot(cfg, stack)
        started += wait_seconds
    remaining = [s for s in cases if s["seed"] not in completed]
    completed.update((r["scenario"]["seed"], r) for r in replay(remaining))
    rows = [completed[s["seed"]] for s in cases]
    if straights is not None:
        model.basic_ready = basic_driving(dict(straight_checks=straights, episodes=rows))
    pace = pace_for(rows)
    corner_practice = trial_score = None
    if pace is not None:
        if timed:
            trial_score = time_trial_score(pace)
            if spec["method"] != "m0_bc":
                reference = cache.with_name(f"corner_teacher_{identity}.json")
                before = time.perf_counter()
                teacher_corners, corner_source = teacher_reference(reference, source_folder, lambda: corner_probes(
                    dict(cfg, observation="state"), project, "expert", None, range(3)))
                if corner_source == "simulator":
                    teacher_runs.extend(teacher_corners)
                teacher_seconds += time.perf_counter() - before
                before = time.perf_counter()
                slot = getattr(model, "corner_probe_index", 0) % 3
                probes = corner_probes(cfg, project, control, predict, [slot])
                corner_seconds = time.perf_counter() - before
                corner_runs.extend(probes)
                model.corner_history = getattr(model, "corner_history", {})
                model.weak_corners = update_corner_practice(model.corner_history, probes, teacher_corners)
                model.corner_probe_index = slot + 1
                corner_practice = dict(episodes=probes, comparisons=model.corner_history, weak_corners=model.weak_corners)
        model.pace_ready = pace["ready"]
        log("配速验证 " + ("达标 " if model.pace_ready else "继续基础驾驶 ") + str(pace["tracks"]))
    score = driving_score(rows, straights, pace)
    report_timing = timing(rows)
    report_timing["reused_quick_episodes"] = len(cases) - len(remaining)
    write_evaluation(folder / f"validation_{update:05d}.json", rows, straights=straights, identity=identity,
                     pace=pace, corner_practice=corner_practice, timing=report_timing)
    model.last_full_update = update
    if pace and pace["ready"] and getattr(model, "first_pace_update", None) is None:
        model.first_pace_update = update
    target = cfg.get("stop_clean_pass_rate")
    if target and spec["method"] == "m2_bc_ppo" and update > 0:
        model.pass_streak = next_pass_streak(getattr(model, "pass_streak", 0), bool(pace and pace["ready"]), rows, target)
    if trial_score is not None and (not (run / "checkpoints/time_trial.zip").exists()
                                    or trial_score > tuple(getattr(model, "best_time_trial_score", []))):
        model.best_time_trial_score = list(trial_score)
        model.time_trial_at = update
        checkpoint(model, run, "time_trial")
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
    timer_start = time.perf_counter()
    cfg = spec["cfg"]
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
            show_progress(model.epoch, cfg["bc_epochs"], "行为克隆")
            model.policy.set_training_mode(True)
            start = time.perf_counter()
            total_loss = 0.
            for bx, by in training:
                dist = model.policy.get_distribution(bx.to(device))
                loss = -dist.log_prob(by.to(device)).mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite BC likelihood")
                model.policy.optimizer.zero_grad()
                loss.backward()
                model.policy.optimizer.step()
                total_loss += float(loss.detach()) * len(bx)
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
            show_progress(model.epoch, cfg["bc_epochs"], "验证")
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
            show_progress(model.epoch, cfg["bc_epochs"], f"损失 {total_loss / len(data['train']):.4f}  {elapsed:.1f}秒")
        end_progress()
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
    def __init__(self):
        super().__init__()
        self.parts = np.zeros(7)
        self.physics_steps = self.saturated = 0
        self.results = Counter()
        self.losses = Counter()

    def _on_rollout_start(self):
        self.started = time.perf_counter()

    def _on_rollout_end(self):
        if self.model.device.type == "cuda":
            torch.cuda.synchronize(self.model.device)
        self.rollout_seconds = time.perf_counter() - self.started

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
    model = TrainedPPO.load(source, device=device) if source else None
    pretraining_report = None
    timer_start = time.perf_counter()
    elapsed_before = getattr(model, "active_seconds", 0.) if resume else 0.
    goal = offset + length
    done = model.num_timesteps // cfg["rollout"] if model is not None else offset
    show_progress(done, goal, f"启动 {cfg['envs']} 个环境")
    env = TimedVector(make_vector(spec, model.worker_states if model is not None and resume else None))
    try:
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
        if not resume:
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
        goal = offset + length
        can_stop = bool(cfg.get("stop_clean_pass_rate") and spec.get("batch_id") and method == "m2_bc_ppo"
                        and not spec.get("baseline_source") and parent is None)
        for current in range(update + 1, offset + length + 1):
            if can_stop and getattr(model, "pass_streak", 0) >= 2:
                break
            fraction = (current - offset - 1) / max(length - 1, 1)
            first, last = (cfg["lr_end"], cfg["branch_lr_end"]) if parent else (cfg["lr_start"], cfg["lr_end"])
            lr = first + (last - first) * fraction
            model.lr_schedule = FloatSchedule(lr)
            show_progress(current, goal, "采集")
            stats = RolloutStats()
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
            show_progress(current, goal, f"{model.num_timesteps} 决策  {seconds:.1f}秒")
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
                    show_progress(current, goal, "验证")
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
        show_progress(actual, goal, "完成")
        end_progress()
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
        end_progress()
        env.close()


def execute(run, device, resume=False):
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

