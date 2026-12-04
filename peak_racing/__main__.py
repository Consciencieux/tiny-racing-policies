import argparse
import json
import time
from pathlib import Path

from .prepare import DEFAULT_PROJECT, ROOT, prepare

METHODS = ("m0_bc", "m1_ppo", "m2_bc_ppo", "m3_residual_ppo")


def parser():
    cli = argparse.ArgumentParser(description="Peak Racing driver training")
    sub = cli.add_subparsers(dest="command", required=True)
    build = sub.add_parser("prepare", help="build the private headless Godot project")
    build.add_argument("--peak-racing", type=Path, required=True)
    build.add_argument("--output", type=Path, default=DEFAULT_PROJECT)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", type=Path, default=ROOT / "experiment.toml")
    common.add_argument("--input-mode", choices=["gamepad", "keyboard"])
    common.add_argument("--observation", choices=["state", "vision"])
    common.add_argument("--project", type=Path, help="prepared directory containing game/")
    device = argparse.ArgumentParser(add_help=False)
    device.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto",
                        help="auto uses CUDA or Metal when available, otherwise CPU")
    batch = sub.add_parser("batch", parents=[device], help="train one or both devices under one batch")
    batch.add_argument("--input-mode", choices=["gamepad", "keyboard", "both"])
    batch.add_argument("--observation", choices=["state", "vision", "both"])
    batch.add_argument("--jobs", type=int, choices=(1, 2, 4))
    batch.add_argument("--baseline-batch", type=Path)
    batch.add_argument("--method", choices=METHODS)
    batch.add_argument("--seed", type=int)
    batch.add_argument("--pilot", action="store_true")
    batch.add_argument("--config", type=Path)
    batch.add_argument("--project", type=Path)
    batch.add_argument("--runs", type=Path)
    batch.add_argument("--bc-batch", type=Path)
    batch.add_argument("--resume", type=Path, help="resume an existing batch directory")

    start = sub.add_parser("start", parents=[device], help="show the training panel, then train or check")
    start.add_argument("--observation", choices=["state", "vision", "both"])
    start.add_argument("--jobs", type=int, choices=(1, 2, 4))
    start.add_argument("--input-mode", choices=["gamepad", "keyboard", "both"])
    start.add_argument("--method", choices=METHODS)
    start.add_argument("--seed", type=int)
    start.add_argument("--baseline-batch", type=Path)
    start.add_argument("--bc-batch", type=Path)
    start.add_argument("--config", type=Path)
    start.add_argument("--project", type=Path)
    start.add_argument("--runs", type=Path)
    start.add_argument("--resume", type=Path, help="resume an existing batch directory")
    start.add_argument("--pilot", action="store_true")
    start.add_argument("--check", action="store_true")
    start.add_argument("--choose", action="store_true", help="always open the panel")

    sub.add_parser("check", parents=[common, device], help="exercise the policy device and real cars without optimization")
    demos = sub.add_parser("demos", parents=[common])
    demos.add_argument("--output", type=Path)
    demos.add_argument("--steps", type=int)
    train = argparse.ArgumentParser(parents=[common, device], add_help=False)
    train.add_argument("--data", type=Path)
    train.add_argument("--runs", type=Path)
    for name in ("train", "pilot"):
        p = sub.add_parser(name, parents=[train])
        p.add_argument("--method", choices=METHODS, required=name == "train")
        p.add_argument("--seed", type=int, default=7 if name == "pilot" else 11)
    matrix = sub.add_parser("run-matrix", parents=[train])
    matrix.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 37])
    for name in ("resume", "branch"):
        p = sub.add_parser(name, parents=[device])
        p.add_argument("--run", type=Path, required=True)
        if name == "branch":
            p.add_argument("--opponents", choices=["fixed", "history"], required=True)
    ev = sub.add_parser("evaluate", parents=[common])
    source = ev.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", type=Path)
    source.add_argument("--run", type=Path)
    source.add_argument("--t0", action="store_true")
    ev.add_argument("--split", choices=["validation", "test"], default="validation")
    ev.add_argument("--episodes", type=int)
    ev.add_argument("--workers", type=int, help="Number of parallel validation environments")
    ev.add_argument("--output", type=Path, required=True)
    ev.add_argument("--paired-t0", action="store_true")
    export = sub.add_parser("export")
    export.add_argument("--run", type=Path, required=True)
    export.add_argument("--checkpoint", default="selected")
    export.add_argument("--output", type=Path, required=True)
    verify = sub.add_parser("verify-export")
    verify.add_argument("--model", type=Path, required=True)
    return cli


def default_data(cfg):
    root = ROOT / "data/demos"
    return (root / "vision" if cfg.get("observation") == "vision" else root) / cfg["input_mode"]


def launch_batch(args, cfg, project):
    """Create or resume a batch. Shared by the `batch` command and the start panel."""
    from .batch import create_batch, run_batch

    modes = (("keyboard", "gamepad") if args.input_mode == "both"
             else (args.input_mode,) if args.input_mode else None)
    if args.resume:
        if (any(value is not None for value in (args.config, args.project, args.runs, args.method, args.seed, args.bc_batch, args.baseline_batch))
                or args.pilot):
            raise ValueError("--resume uses the existing batch configuration")
        run_batch(args.resume, args.device, modes, observation=args.observation, jobs=args.jobs)
        return
    seed = args.seed if args.seed is not None else (7 if args.pilot else 11)
    if seed < 0:
        raise ValueError("--seed must be non-negative")
    cfg["observation"] = args.observation or cfg.get("observation", "state")
    method = args.method or "m2_bc_ppo"
    if args.bc_batch and method != "m2_bc_ppo":
        raise ValueError("--bc-batch is only used by m2_bc_ppo")
    batch = create_batch(args.runs or ROOT / "runs", cfg, project, method, seed,
                         modes or (cfg["input_mode"],), pilot=args.pilot, bc_batch=args.bc_batch, baseline_batch=args.baseline_batch,
                         jobs=args.jobs, inherit_baseline_width=bool(args.baseline_batch and args.config is None))
    run_batch(batch, args.device)


def command_config(args):
    from .scenarios import config
    cfg = config(args.config, observation=args.observation)
    if args.input_mode:
        cfg["input_mode"] = args.input_mode
    return cfg


def main():
    cli = parser()
    args = cli.parse_args()
    if args.command == "prepare":
        prepare(args.peak_racing, args.output)
        return
    if args.command == "start":
        from .panel import start
        try:
            start(args)
        except ValueError as error:
            cli.error(str(error))
        return
    project: Path = getattr(args, "project", None) or DEFAULT_PROJECT
    if hasattr(args, "device"):
        from .models import training_device
        args.device = training_device(args.device)
    if args.command == "batch":
        from .scenarios import config
        cfg = {} if args.resume else config(args.config, observation=args.observation)
        try:
            launch_batch(args, cfg, project)
        except ValueError as error:
            cli.error(str(error))
        return

    if args.command == "check":
        from .check import check
        check(command_config(args), project, args.device)
    elif args.command == "demos":
        from .demos import collect
        cfg = command_config(args)
        output = args.output or default_data(cfg)
        collect(cfg, project, output, cfg["demo_steps"] if args.steps is None else args.steps)
    elif args.command in ("train", "pilot", "run-matrix"):
        from .train import initialize, execute, read_run
        cfg = command_config(args)
        args.data = args.data or default_data(cfg)
        pilot = args.command == "pilot"
        runs = (args.runs or ROOT / "runs" / ("pilot" if pilot else "main")) / cfg.get("observation", "state") / cfg["input_mode"]
        seeds = args.seeds if args.command == "run-matrix" else [args.seed]
        methods = [args.method] if getattr(args, "method", None) else tuple(m for m in METHODS if cfg.get("observation") != "vision" or m != "m3_residual_ppo")
        for seed in seeds:
            for method in methods:
                run = runs / method / f"seed_{seed}"
                if args.command == "run-matrix" and (run / "complete.json").exists():
                    spec = read_run(run)
                    if (spec["cfg"] != cfg or spec["project"] != str(project.resolve())
                            or spec["data"] != str(args.data.resolve()) or spec["pilot"]):
                        raise ValueError(f"Completed run used different settings: {run}")
                    if "dataset_id" in spec:
                        from .train import check_data
                        check_data(spec)
                    continue
                initialize(run, cfg, project, method, seed, args.data, pilot=pilot)
                execute(run, args.device)
    elif args.command == "resume":
        from .train import execute
        execute(args.run, args.device, resume=True)
    elif args.command == "branch":
        from .train import execute, initialize, read_run
        spec = read_run(args.run)
        if spec["method"] == "m0_bc" or spec["pilot"] or spec["branch"] or not (args.run / "complete.json").exists():
            raise ValueError("A branch starts at the completed main PPO budget")
        if json.loads((args.run / "complete.json").read_text())["decisions"] != spec["cfg"]["updates"][-1] * spec["cfg"]["rollout"]:
            raise ValueError("History and comparison branches require the full main PPO budget")
        run = args.run / "branches" / args.opponents
        initialize(run, spec["cfg"], spec["project"], spec["method"], spec["seed"], spec["data"],
                   branch=args.opponents, parent=args.run)
        execute(run, args.device)
    elif args.command == "verify-export":
        from .models import verify_export
        verify_export(args.model)
        print("ONNX actions agree with the PyTorch reference.")
    elif args.command == "export":
        from .train import export_run
        export_run(args.run, args.output, args.checkpoint)
    elif args.command == "evaluate":
        from .evaluate import DEFAULT_VALIDATION_BLOCK_SIZE, evaluate, write_evaluation
        cfg = command_config(args)
        predict, control = None, "expert"
        if args.run:
            from stable_baselines3 import PPO
            from .train import read_run
            spec = read_run(args.run)
            cfg = spec["cfg"]
            project = args.project or Path(spec["project"])
            control = "residual" if spec["method"] == "m3_residual_ppo" else "policy"
            model = PPO.load(args.run / "checkpoints/selected.zip", device="cpu")
            predict = lambda x: model.predict(x, deterministic=True)[0]
        else:
            if args.model:
                from .models import FrozenActor
                predict = FrozenActor(args.model)
                control = predict.control
                cfg["input_mode"] = predict.input_mode
                cfg["observation"] = "vision" if predict.vision else "state"
        if args.observation and cfg.get("observation", "state") != args.observation:
            raise ValueError("Requested observation differs from the saved policy")
        if args.input_mode and cfg["input_mode"] != args.input_mode:
            raise ValueError("Requested device differs from the saved policy")
        if args.workers is not None:
            if args.workers < 1:
                raise ValueError("--workers must be positive")
            cfg = dict(cfg, validation_workers=args.workers)
            cfg.setdefault("validation_block_size", DEFAULT_VALIDATION_BLOCK_SIZE)
        count = args.episodes if args.episodes is not None else (800 if args.split == "test" else cfg["validation_episodes"])
        started = time.perf_counter()
        usage = {}
        rows = evaluate(cfg, project, control, predict, args.split, count, usage=usage)
        case_seconds = time.perf_counter() - started
        baseline = evaluate(cfg, project, "expert", None, args.split, count) if args.paired_t0 else None
        from .evaluate import pace_report, straight_checks
        from .scenarios import COURSES
        straights = (straight_checks(cfg, project, predict) if predict and control == "policy" and
                     args.split == "validation" and cfg.get("straight_validation", False) else None)
        pace = None
        extra = list(baseline or []) + list(straights or [])
        if cfg.get("pace_gate") and predict:
            teacher = baseline or evaluate(dict(cfg, observation="state"), project, "expert", None,
                                           args.split, count, solo_only=True)
            if baseline is None:
                extra.extend(teacher)
            timed = "max_flying_ratio" in cfg["pace_gate"]
            pace = pace_report(rows, teacher, cfg["pace_gate"], expected_tracks=COURSES[args.split] if timed else None, straights=straights)
        timing = dict(seconds=time.perf_counter() - started, case_seconds=case_seconds, episodes=len(rows),
                      decisions=sum(r["decisions"] for r in rows), workers=usage["workers"],
                      total_episodes=len(rows) + len(extra), total_decisions=sum(r["decisions"] for r in rows + extra))
        write_evaluation(args.output, rows, baseline, straights, pace, timing=timing)


if __name__ == "__main__":
    main()

