"""Resolve one training request for the command line or the settings panel."""
import json
import sys
from pathlib import Path

from filelock import Timeout

from . import DEFAULT_METHOD, batch, check, panel
from .models import training_device
from .prepare import DEFAULT_PROJECT, ROOT, find_peak_racing, prepare
from .scenarios import config


def input_modes(value):
    return ("keyboard", "gamepad") if value == "both" else (value,) if value else ()


def resume_spec(args):
    if (any(v is not None for v in (args.config, args.project, args.runs, args.method, args.seed, args.bc_batch, args.baseline_batch))
            or args.pilot):
        raise ValueError("继续训练会沿用原批次配置，请不要同时传入 --config、--method、--seed 等新建参数")
    manifest = Path(args.resume) / "experiment.json"
    if not manifest.is_file():
        raise ValueError(f"找不到这个训练批次：{args.resume}")
    spec = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(spec, dict) or not all(k in spec for k in ("cfg", "devices", "batch_id", "project")):
        raise ValueError(f"该目录不是有效的训练批次（缺少 experiment.json）：{args.resume}")
    return spec


def launch_batch(args, cfg, project):
    """Create or resume a batch. Shared by the `batch` command and the start panel."""
    modes = input_modes(args.input_mode)
    if args.resume:
        path = args.resume
        filters = dict(modes=modes, observation=args.observation, jobs=args.jobs)
    else:
        seed = args.seed if args.seed is not None else (7 if args.pilot else 11)
        if seed < 0:
            raise ValueError("--seed must be non-negative")
        cfg["observation"] = args.observation or cfg.get("observation", "state")
        method = args.method or DEFAULT_METHOD
        if args.bc_batch and method != "m2_bc_ppo":
            raise ValueError("--bc-batch is only used by m2_bc_ppo")
        path = batch.create_batch(args.runs or ROOT / "runs", cfg, project, method, seed,
                             modes or (cfg["input_mode"],), pilot=args.pilot, bc_batch=args.bc_batch, baseline_batch=args.baseline_batch,
                             jobs=args.jobs, inherit_baseline_width=bool(args.baseline_batch and args.config is None))
        filters = {}
    try:
        batch.run_batch(path, args.device, **filters)
    except Timeout:
        raise ValueError(f"该批次正在另一个窗口中训练，请先关闭后再试：{path}") from None


def start(args):
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if not callable(reconfigure):
            continue
        try:
            reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    devices = panel.accelerators()
    args.device = panel.resolve_device(args.device, devices)
    # Explicit new-run settings should never be discarded by the resume prompt.
    new_settings = (args.method, args.config, args.project, args.seed, args.bc_batch, args.baseline_batch)
    offer = args.choose and not any((args.resume, args.pilot, args.check)) and all(v is None for v in new_settings)
    if offer:
        pending = batch.latest_unfinished(args.runs or ROOT / "runs")
        if pending:
            path, spec = pending
            if batch.batch_running(path):
                raise ValueError(f"这个批次正在训练：{path}")
            answer = panel.ask_resume(path, spec)
            if answer == "cancel":
                print("已取消。")
                return
            if answer == "resume":
                args.resume, args.runs = path, None

    if args.resume:
        spec = resume_spec(args)
        modes = input_modes(args.input_mode)
        drivers = batch.selected_drivers(spec, modes, args.observation)
        print(f"{'检查' if args.check else '继续训练'}批次 {args.resume}：{', '.join(drivers)}")
        args.device = training_device(args.device)
        if args.check:
            for key, (obs, mode) in drivers.items():
                driver = spec["devices"][key]
                cfg = dict(spec["cfg"], observation=obs, input_mode=mode, envs=driver.get("envs", spec["cfg"]["envs"]))
                check.check(cfg, Path(spec["project"]), args.device)
        else:
            launch_batch(args, {}, Path(spec["project"]))
        return

    cfg = config(args.config, observation=args.observation, all_widths=True)
    selected = dict(observation=cfg["observation"], input_mode=args.input_mode or cfg["input_mode"],
                    method=args.method or DEFAULT_METHOD, device=args.device, jobs=str(args.jobs or "auto"))
    if args.choose and panel.run_panel(selected, devices) is None:
        print("已取消。")
        return
    args.observation, args.input_mode, args.method = selected["observation"], selected["input_mode"], selected["method"]
    args.jobs = None if selected["jobs"] == "auto" else int(selected["jobs"])
    args.device = training_device(selected["device"])
    cfg.update(observation=args.observation, input_mode=args.input_mode)
    project = Path(args.project or DEFAULT_PROJECT)
    if not (project / "simulation.json").exists():
        prepare(find_peak_racing(), project)
    print(f"{panel.choice_text('observation', args.observation)}，{panel.TEXTS[args.input_mode]}，计算设备 {args.device}")
    if args.check:
        for obs in ("state", "vision") if args.observation == "both" else (args.observation,):
            for mode in input_modes(args.input_mode):
                print(f"检查模拟器：{panel.TEXTS[obs]} / {panel.TEXTS[mode]}")
                check.check(dict(cfg, observation=obs, input_mode=mode, envs=cfg["envs"][obs]), project, args.device)
    else:
        print(f"{panel.TEXTS[args.method]}，{'试训' if args.pilot else '正式训练'}")
        launch_batch(args, cfg, project)
