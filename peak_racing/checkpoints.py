"""Atomic training checkpoints, RNG state and their metrics."""
import csv
import json
import os
import pickle
import random
import time
from zipfile import BadZipFile, ZipFile

import numpy as np
import torch
from stable_baselines3 import PPO
from .models import TrainedPPO


def saved_step(run, field):
    path = run / "checkpoints/latest.zip"
    if not path.is_file():
        return None
    try:
        with ZipFile(path) as archive, archive.open("data") as data:
            return int(json.load(data)[field])
    except (BadZipFile, KeyError, TypeError, ValueError, OSError):
        return None


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    os.replace(tmp, path)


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
