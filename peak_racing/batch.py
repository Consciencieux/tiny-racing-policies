"""Group device-specific runs under one saved training configuration."""
import json
import os
import tempfile
from datetime import datetime
from pathlib import Path

from filelock import FileLock

from . import train
from .prepare import ROOT
from .train import execute, export_run


def create_batch(root, cfg, project, method, seed, modes, *, pilot=False, bc_batch=None):
    project = Path(project).resolve()
    if method == "m2_bc_ppo" and bc_batch is None:
        raise ValueError("M2 requires --bc-batch with completed M0 models for the selected devices")
    train.read_simulation(project)
    devices = {}
    for mode in modes:
        data = ROOT / "data/demos" / mode
        device = dict(data=str(data))
        if method in ("m0_bc", "m2_bc_ppo"):
            device["dataset_id"] = train.demonstration_id(data, mode)
        if method == "m2_bc_ppo" and bc_batch is not None:
            source = Path(bc_batch).resolve() / mode
            train.check_bc_source(source, dict(cfg=dict(input_mode=mode), seed=seed, dataset_id=device["dataset_id"]))
            device["bc_run"] = str(source)
        devices[mode] = device

    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    prefix = f"{datetime.now():%Y-%m-%d}_{method}_seed{seed}_"
    batch = Path(tempfile.mkdtemp(prefix=prefix, dir=root))
    shared = dict(cfg)
    shared.pop("input_mode", None)
    train.save_json(batch / "experiment.json", dict(batch_id=batch.name, cfg=shared, project=str(project),
                    method=method, seed=seed, pilot=pilot, devices=devices))
    print(f"训练批次：{batch}", flush=True)
    return batch


def run_batch(batch, device, modes=None):
    batch = Path(batch).resolve()
    spec = json.loads((batch / "experiment.json").read_text(encoding="utf-8"))
    if "batch_id" not in spec:
        raise ValueError("Select a batch directory containing the shared experiment.json")
    devices = spec["devices"]
    chosen = tuple(devices) if modes is None else modes
    if any(mode not in devices for mode in chosen):
        raise ValueError("This batch does not contain every requested device")

    models = ROOT / "models" / spec["batch_id"]
    with FileLock(str(batch / ".batch.lock"), timeout=0):
        for mode in chosen:
            run = batch / mode
            model = models / mode
            saved = spec["devices"][mode]
            cfg = dict(spec["cfg"], input_mode=mode)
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
                finally:
                    if previous_log is None:
                        os.environ.pop("PEAK_RACING_LOG", None)
                    else:
                        os.environ["PEAK_RACING_LOG"] = previous_log
            if not model.exists():
                export_run(run, model)
            print(f"模型：{model}", flush=True)
