"""Group device-specific runs under one saved training configuration."""
import json
import os
import tempfile
from datetime import datetime
from pathlib import Path

from filelock import FileLock

from . import demos, train
from .prepare import ROOT
from .train import execute, export_run


def create_batch(root, cfg, project, method, seed, modes, *, pilot=False, bc_batch=None, baseline_batch=None):
    project = Path(project).resolve()
    if bc_batch and method != "m2_bc_ppo":
        raise ValueError("BC batch can only initialize M2")
    observation = cfg.get("observation", "state")
    if method == "m3_residual_ppo" and observation == "vision":
        raise ValueError("M3 requires state observations")
    if baseline_batch and method != "m2_bc_ppo":
        raise ValueError("A baseline comparison requires M2")
    train.read_simulation(project)
    devices = {}
    for mode in modes:
        dataset_root = ROOT / "data/demos"
        data = (dataset_root / "vision" if observation == "vision" else dataset_root) / mode
        if bc_batch:
            data = Path(train.read_run(Path(bc_batch) / mode)["data"])
        device = dict(data=str(data))
        if method in ("m0_bc", "m2_bc_ppo") and (data / "manifest.json").exists():
            manifest = json.loads((data / "manifest.json").read_text())
            if bc_batch or not cfg["mix"]["demos"].get("flying") or manifest.get("mixture") == cfg["mix"]["demos"]:
                if manifest.get("observation", "state") != observation:
                    raise ValueError("Demonstration observation type differs")
                device["dataset_id"] = train.demonstration_id(data, mode)
        if method == "m2_bc_ppo" and bc_batch is not None:
            if "dataset_id" not in device:
                raise ValueError(f"Missing demonstration manifest in {data}")
            source = Path(bc_batch).resolve() / mode
            train.check_bc_source(source, dict(cfg=dict(input_mode=mode, observation=observation), seed=seed, dataset_id=device["dataset_id"]))
            device["bc_run"] = str(source)
        if baseline_batch:
            source = Path(baseline_batch).resolve() / mode
            old = train.read_run(source)
            if (old["method"] != "m1_ppo" or old["seed"] != seed or old["cfg"]["input_mode"] != mode
                    or any(old["cfg"][key] != cfg[key] for key in ("envs", "rollout", "ppo"))
                    or old["cfg"].get("observation", "state") != observation
                    or not (source / "complete.json").exists()):
                raise ValueError("Baseline must be a completed M1 from the same device, observation and seed")
            device["baseline"] = str(source)
        devices[mode] = device

    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    prefix = f"{datetime.now():%Y-%m-%d}_{method}_seed{seed}_"
    batch = Path(tempfile.mkdtemp(prefix=prefix, dir=root))
    shared = dict(cfg)
    shared.pop("input_mode", None)
    shared.setdefault("observation", observation)
    train.save_json(batch / "experiment.json", dict(batch_id=batch.name, cfg=shared, project=str(project),
                    method=method, seed=seed, pilot=pilot, devices=devices))
    print(f"训练批次：{batch}", flush=True)
    return batch


def run_stage(path, cfg, batch, device_spec, method, device):
    path.parent.mkdir(exist_ok=True)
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


def run_batch(batch, device, modes=None):
    batch = Path(batch).resolve()
    spec = json.loads((batch / "experiment.json").read_text(encoding="utf-8"))
    if "batch_id" not in spec:
        raise ValueError("Select a batch directory containing the shared experiment.json")
    devices = spec["devices"]
    chosen = tuple(devices) if modes is None else modes
    if any(mode not in devices for mode in chosen):
        raise ValueError("This batch does not contain every requested device")

    models = ROOT / "models" / spec["cfg"].get("observation", "state") / spec["batch_id"]
    failures = []
    with FileLock(str(batch / ".batch.lock"), timeout=0):
        for mode in chosen:
            run = batch / mode
            model = models / mode
            saved = spec["devices"][mode]
            cfg = dict(spec["cfg"], input_mode=mode)
            if saved.get("baseline"):
                cfg.pop("stop_clean_pass_rate", None)
            if spec["method"] in ("m0_bc", "m2_bc_ppo") and not saved.get("dataset_id"):
                data = batch / "demonstrations" / mode
                data.parent.mkdir(exist_ok=True)
                if not data.exists():
                    with tempfile.TemporaryDirectory(dir=data.parent) as staging:
                        pending = Path(staging) / "episodes"
                        budget = cfg.get("pilot_demo_steps", cfg["demo_steps"]) if spec["pilot"] else cfg["demo_steps"]
                        demos.collect(cfg, spec["project"], pending, budget)
                        pending.rename(data)
                saved.update(data=str(data), dataset_id=train.demonstration_id(data, mode))
                train.save_json(batch / "experiment.json", spec)
            if spec["method"] == "m2_bc_ppo" and not saved.get("bc_run"):
                source = batch / "pretraining" / mode
                run_stage(source, cfg, spec, saved, "m0_bc", device)
                saved["bc_run"] = str(source)
                train.save_json(batch / "experiment.json", spec)
            if saved.get("baseline"):
                run_stage(batch / "baseline" / mode, cfg, spec, saved, "m1_ppo", device)
            if not run.exists():
                with tempfile.TemporaryDirectory(prefix=f".{mode}-", dir=batch) as staging:
                    pending = Path(staging) / mode
                    train.initialize(pending, cfg, spec["project"], spec["method"], spec["seed"], saved["data"],
                                     pilot=spec["pilot"], batch_id=spec["batch_id"], bc_run=saved.get("bc_run"),
                                     dataset_id=saved.get("dataset_id"))
                    pending.rename(run)
            print(f"{mode}：{run}", flush=True)
            if not (run / "complete.json").is_file():
                previous_log = os.environ.get("PEAK_RACING_LOG")
                os.environ["PEAK_RACING_LOG"] = str(run / "training.log")
                try:
                    execute(run, device, resume=(run / "checkpoints/latest.zip").is_file())
                except train.BasicDrivingFailed as error:
                    failures.append(f"{mode}：{error}")
                    print(failures[-1], flush=True)
                    continue
                finally:
                    if previous_log is None:
                        os.environ.pop("PEAK_RACING_LOG", None)
                    else:
                        os.environ["PEAK_RACING_LOG"] = previous_log
            if not model.exists():
                export_run(run, model)
            if saved.get("baseline"):
                write_comparison(run, batch / "baseline" / mode, saved, cfg)
            print(f"模型：{model}", flush=True)
    if failures:
        raise train.BasicDrivingFailed("\n".join(failures))
