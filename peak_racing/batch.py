"""Schedule independent drivers under one saved training configuration."""
import gc
import json
import multiprocessing
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import torch
from filelock import FileLock, Timeout

from . import demos, train
from .models import model_name
from .prepare import ROOT
from .train import execute, export_run


def reference_run(batch, observation, mode):
    mixed = Path(batch).resolve() / observation / mode
    return mixed if (mixed / "experiment.json").is_file() else Path(batch).resolve() / mode


def _driver_sources(cfg, method, seed, obs, mode, bc_batch, baseline_batch):
    baseline_width = None
    dataset_root = ROOT / "data/demos"
    data = (dataset_root / "vision" if obs == "vision" else dataset_root) / mode
    pretraining = reference_run(bc_batch, obs, mode) if bc_batch else None
    if pretraining is not None:
        data = Path(train.read_run(pretraining)["data"])
    driver = dict(data=str(data), observation=obs, input_mode=mode)
    if method in ("m0_bc", "m2_bc_ppo") and (data / "manifest.json").exists():
        manifest = json.loads((data / "manifest.json").read_text())
        if bc_batch or not cfg["mix"]["demos"].get("flying") or manifest.get("mixture") == cfg["mix"]["demos"]:
            if manifest.get("observation", "state") != obs:
                raise ValueError("Demonstration observation type differs")
            driver["dataset_id"] = train.demonstration_id(data, mode)
    if pretraining is not None:
        if "dataset_id" not in driver:
            raise ValueError(f"Missing demonstration manifest in {data}")
        train.check_bc_source(pretraining, dict(cfg=dict(input_mode=mode, observation=obs), seed=seed,
                                           dataset_id=driver["dataset_id"]))
        driver["bc_run"] = str(pretraining)
    if baseline_batch:
        source = reference_run(baseline_batch, obs, mode)
        old = train.read_run(source)
        if (old["method"] != "m1_ppo" or old["seed"] != seed or old["cfg"]["input_mode"] != mode
                or any(old["cfg"][k] != cfg[k] for k in ("rollout", "ppo"))
                or old["cfg"].get("observation", "state") != obs or not (source / "complete.json").exists()):
            raise ValueError("Baseline must be a completed M1 from the same device, observation and seed")
        baseline_width = old["cfg"]["envs"]
        driver["baseline"] = str(source)
    return driver, baseline_width


def create_batch(root, cfg, project, method, seed, modes, *, pilot=False, bc_batch=None, baseline_batch=None,
                 jobs=None, inherit_baseline_width=False):
    project = Path(project).resolve()
    if (bc_batch or baseline_batch) and method != "m2_bc_ppo":
        raise ValueError("Pretraining and baseline batches require M2")
    observation = cfg.get("observation", "state")
    observations = ("state", "vision") if observation == "both" else (observation,)
    if "vision" in observations and method == "m3_residual_ppo":
        raise ValueError("M3 requires state observations")
    widths = cfg["envs"] if isinstance(cfg["envs"], dict) else {obs: cfg["envs"] for obs in observations}
    budget = cfg.get("sampling_env_budget", max(widths.values()))
    if jobs is not None and jobs not in (1, 2, 4):
        raise ValueError("Choose 1, 2 or 4 training processes")
    train.read_simulation(project)
    devices = {}
    baseline_widths = {}
    for mode in modes:
        for obs in observations:
            key = f"{obs}/{mode}" if observation == "both" else mode
            driver, baseline_width = _driver_sources(cfg, method, seed, obs, mode, bc_batch, baseline_batch)
            if baseline_width is not None:
                baseline_widths[key] = baseline_width
            devices[key] = driver

    concurrency = min(jobs or 4, len(devices), budget)
    if inherit_baseline_width and baseline_widths:
        largest = max(baseline_widths.values())
        if largest > budget:
            raise ValueError(f"The baseline needs {largest} sampling environments, budget is {budget}")
        concurrency = min(concurrency, budget // largest)
    for key, driver in devices.items():
        limit = min(widths[driver["observation"]], budget // concurrency)
        width = next(n for n in range(limit, 0, -1) if cfg["rollout"] % n == 0)
        if key in baseline_widths:
            if not inherit_baseline_width and width != baseline_widths[key]:
                raise ValueError("Comparison requires the same sampling width as the baseline")
            width = baseline_widths[key]
        driver["envs"] = width

    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    prefix = f"{datetime.now():%Y-%m-%d}_{method}_seed{seed}_"
    batch = Path(tempfile.mkdtemp(prefix=prefix, dir=root))
    shared = dict(cfg, observation=observation)
    shared.pop("input_mode", None)
    train.save_json(batch / "experiment.json", dict(batch_id=batch.name, cfg=shared, project=str(project),
                    method=method, seed=seed, pilot=pilot, devices=devices, jobs=concurrency))
    print(f"训练批次：{batch}", flush=True)
    return batch


def run_stage(path, cfg, batch, device_spec, method, device):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=path.parent) as stage:
            pending = Path(stage) / path.name
            train.initialize(pending, cfg, batch["project"], method, batch["seed"], device_spec["data"],
                             pilot=batch["pilot"])
            if method == "m1_ppo" and device_spec.get("baseline"):
                spec = json.loads((pending / "experiment.json").read_text())
                spec["baseline_source"] = device_spec["baseline"]
                train.save_json(pending / "experiment.json", spec)
            pending.rename(path)
    if not (path / "complete.json").exists():
        execute(path, device, resume=(path / "checkpoints/latest.zip").exists())


def write_comparison(run, baseline, saved, cfg):
    results = {}
    for label, path in (("bc_ppo", run), ("continued_ppo", baseline)):
        complete = json.loads((path / "complete.json").read_text())
        update = complete["decisions"] // cfg["rollout"]
        final = json.loads((path / "evaluation" / f"validation_{update:05d}.json").read_text())
        results[label] = dict(added_decisions=complete["decisions"], selected_update=complete["selected"],
                              first_pace_decisions=complete.get("first_pace_decisions"),
                              first_pace_seconds=complete.get("first_pace_seconds"), active_seconds=complete.get("active_seconds"),
                              final_results=final["results"], final_pace=final.get("pace"),
                              straight_passes=sum(case["passed"] for case in final.get("straight_checks", [])))
    if results["bc_ppo"]["added_decisions"] != results["continued_ppo"]["added_decisions"]:
        raise ValueError("Comparison budgets differ")
    results["demonstration_steps"] = json.loads((Path(saved["data"]) / "manifest.json").read_text())["steps"]
    original = Path(saved["baseline"]) / "complete.json"
    results["previous_ppo_decisions"] = json.loads(original.read_text())["decisions"]
    train.save_json(run / "comparison.json", results)


def persist_driver(batch, key, saved):
    path = batch / "experiment.json"
    with FileLock(str(batch / ".manifest.lock")):
        spec = json.loads(path.read_text())
        spec["devices"][key] = saved
        train.save_json(path, spec)


def driver_finished(batch, spec, key):
    """A driver is finished once its run completed and the model package was exported."""
    driver = spec["devices"][key]
    obs = driver.get("observation", spec.get("cfg", {}).get("observation", "state"))
    mode = driver.get("input_mode", key)
    exported = model_folder(spec, obs, mode) / "policy.onnx"
    compared = not driver.get("baseline") or (Path(batch) / key / "comparison.json").is_file()
    return (Path(batch) / key / "complete.json").is_file() and exported.is_file() and compared


def latest_batch(root):
    """Return the newest batch directory and its experiment, ignoring other run folders."""
    root = Path(root)
    if not root.is_dir():
        return None
    found = []
    for path in root.iterdir():
        manifest = path / "experiment.json"
        if not manifest.is_file():
            continue
        try:
            spec = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if "batch_id" not in spec or "devices" not in spec:
            continue
        found.append((manifest.stat().st_mtime, path, spec))
    if not found:
        return None
    _, path, spec = max(found, key=lambda item: item[0])
    return path, spec


def latest_unfinished(root):
    pending = latest_batch(root)
    if pending is None:
        return None
    path, spec = pending
    if all(driver_finished(path, spec, key) for key in spec["devices"]):
        return None
    return pending


def batch_running(batch):
    try:
        with FileLock(str(Path(batch) / ".batch.lock"), timeout=0):
            return False
    except Timeout:
        return True


def model_folder(spec, observation, mode):
    models = ROOT / "models"
    batch_id = spec["batch_id"]
    name = model_name(batch_id, observation, mode)
    path = models / batch_id / name
    if not path.exists():
        for previous in (models / name, models / observation / batch_id / mode):
            if (previous / "policy.onnx").is_file():
                return previous
    return path


def run_driver(batch, spec, key, device):
    saved = spec["devices"][key]
    mode = saved.get("input_mode", key)
    obs = saved.get("observation", spec["cfg"].get("observation", "state"))
    cfg = dict(spec["cfg"], input_mode=mode, observation=obs, envs=saved.get("envs", spec["cfg"]["envs"]))
    if spec.get("jobs", 1) > 1:
        cfg["validation_lock"] = str(batch / ".validation.lock")
    if saved.get("baseline"):
        cfg.pop("stop_clean_pass_rate", None)
    run = batch / key
    model = model_folder(spec, obs, mode)
    # Also protects against a surviving worker if the coordinator was interrupted.
    with FileLock(str(batch / (key.replace("/", "-") + ".driver.lock")), timeout=0):
        if spec["method"] in ("m0_bc", "m2_bc_ppo") and not saved.get("dataset_id"):
            data = batch / "demonstrations" / key
            data.parent.mkdir(parents=True, exist_ok=True)
            if not data.exists():
                with tempfile.TemporaryDirectory(dir=data.parent) as staging:
                    pending = Path(staging) / "episodes"
                    budget = cfg.get("pilot_demo_steps", cfg["demo_steps"]) if spec["pilot"] else cfg["demo_steps"]
                    demos.collect(cfg, spec["project"], pending, budget)
                    pending.rename(data)
            saved.update(data=str(data), dataset_id=train.demonstration_id(data, mode))
            persist_driver(batch, key, saved)
        if spec["method"] == "m2_bc_ppo" and not saved.get("bc_run"):
            source = batch / "pretraining" / key
            run_stage(source, cfg, spec, saved, "m0_bc", device)
            saved["bc_run"] = str(source)
            persist_driver(batch, key, saved)
        if saved.get("baseline"):
            run_stage(batch / "baseline" / key, cfg, spec, saved, "m1_ppo", device)
        if not run.exists():
            run.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=f".{mode}-", dir=run.parent) as staging:
                pending = Path(staging) / mode
                train.initialize(pending, cfg, spec["project"], spec["method"], spec["seed"], saved["data"],
                                 pilot=spec["pilot"], batch_id=spec["batch_id"], bc_run=saved.get("bc_run"),
                                 dataset_id=saved.get("dataset_id"))
                pending.rename(run)
        if not (run / "complete.json").is_file():
            previous_log = os.environ.get("PEAK_RACING_LOG")
            os.environ["PEAK_RACING_LOG"] = str(run / "training.log")
            try:
                execute(run, device, resume=(run / "checkpoints/latest.zip").is_file())
            finally:
                if previous_log is None:
                    os.environ.pop("PEAK_RACING_LOG", None)
                else:
                    os.environ["PEAK_RACING_LOG"] = previous_log
        if not model.exists():
            export_run(run, model)
        if saved.get("baseline"):
            write_comparison(run, batch / "baseline" / key, saved, cfg)
        print(f"{obs}/{mode} 模型：{model}", flush=True)


def _run_parallel_driver(batch, spec, key, device):
    os.environ["PEAK_RACING_DRIVER"] = key
    try:
        run_driver(batch, spec, key, device)
    finally:
        gc.collect()
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()


def run_batch(batch, device, modes=None, *, observation=None, jobs=None):
    batch = Path(batch).resolve()
    failures = []

    def failed(key, error):
        print(f"{key} 训练失败：{error}", flush=True)
        error.add_note(f"车手 {key}，训练目录 {batch / key}")
        failures.append((key, error))

    with FileLock(str(batch / ".batch.lock"), timeout=0):
        spec = json.loads((batch / "experiment.json").read_text(encoding="utf-8"))
        if "batch_id" not in spec:
            raise ValueError("Select a batch directory containing the shared experiment.json")
        selected = []
        available = set()
        for key, driver in spec["devices"].items():
            obs = driver.get("observation", spec["cfg"].get("observation", "state"))
            mode = driver.get("input_mode", key)
            if observation in (None, "both", obs) and (modes is None or mode in modes):
                available.add((obs, mode))
                if driver_finished(batch, spec, key):
                    print(f"{key} 已完成", flush=True)
                else:
                    selected.append(key)
        if (not available or (modes and set(modes) - {m for _, m in available})
                or (observation == "both" and len({o for o, _ in available}) != 2)):
            raise ValueError("This batch does not contain every requested driver")
        planned = spec.get("jobs", 1)
        if jobs is not None and jobs > planned:
            raise ValueError(f"This batch was prepared for at most {planned} simultaneous drivers")
        if not selected:
            return
        concurrency = min(jobs or planned, len(selected))
        print(f"同时训练 {concurrency} 个车手进程", flush=True)
        for key in selected:
            n = spec["devices"][key].get("envs", spec["cfg"]["envs"])
            print(f"  {key}  {n} 个采样环境", flush=True)
        if concurrency == 1:
            for key in selected:
                try:
                    run_driver(batch, spec, key, device)
                except Exception as error:
                    failed(key, error)
        else:
            with ProcessPoolExecutor(max_workers=concurrency, mp_context=multiprocessing.get_context("spawn")) as pool:
                futures = {pool.submit(_run_parallel_driver, batch, spec, key, device): key for key in selected}
                for future in as_completed(futures):
                    key = futures[future]
                    try:
                        future.result()
                    except Exception as error:
                        failed(key, error)
    if len(failures) == 1:
        raise failures[0][1]
    if failures:
        if all(isinstance(error, train.BasicDrivingFailed) for _, error in failures):
            raise train.BasicDrivingFailed("\n".join(f"{key}：{error}" for key, error in failures))
        raise ExceptionGroup("部分车手训练失败", [error for _, error in failures])
