import argparse
import json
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
    common.add_argument("--project", type=Path, help="prepared directory containing game/")
    device = argparse.ArgumentParser(add_help=False)
    device.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                        help="auto uses CUDA when available, otherwise CPU")
    sub.add_parser("check", parents=[common, device], help="exercise the policy device and real cars without optimization")
    demos = sub.add_parser("demos", parents=[common])
    demos.add_argument("--output", type=Path, default=ROOT / "data/demos")
    demos.add_argument("--steps", type=int)
    train = argparse.ArgumentParser(parents=[common, device], add_help=False)
    train.add_argument("--data", type=Path, default=ROOT / "data/demos")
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
    ev.add_argument("--output", type=Path, required=True)
    ev.add_argument("--paired-t0", action="store_true")
    export = sub.add_parser("export")
    export.add_argument("--run", type=Path, required=True)
    export.add_argument("--checkpoint", default="selected")
    export.add_argument("--output", type=Path, required=True)
    verify = sub.add_parser("verify-export")
    verify.add_argument("--model", type=Path, required=True)
    return cli


def main():
    args = parser().parse_args()
    if args.command == "prepare":
        prepare(args.peak_racing, args.output)
        return
    from .scenarios import config
    project: Path = getattr(args, "project", None) or DEFAULT_PROJECT
    if hasattr(args, "device"):
        from .models import training_device
        args.device = training_device(args.device)
    if args.command == "check":
        from .check import check
        check(config(args.config), project, args.device)
    elif args.command == "demos":
        from .demos import collect
        cfg = config(args.config)
        collect(cfg, project, args.output, cfg["demo_steps"] if args.steps is None else args.steps)
    elif args.command in ("train", "pilot", "run-matrix"):
        from .train import initialize, execute, read_run
        cfg = config(args.config)
        pilot = args.command == "pilot"
        runs = args.runs or ROOT / "runs" / ("pilot" if pilot else "main")
        seeds = args.seeds if args.command == "run-matrix" else [args.seed]
        methods = [args.method] if getattr(args, "method", None) else METHODS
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
        run = args.run / "branches" / args.opponents
        initialize(run, spec["cfg"], spec["project"], spec["method"], spec["seed"], spec["data"],
                   branch=args.opponents, parent=args.run)
        execute(run, args.device)
    elif args.command == "verify-export":
        from .models import verify_export
        verify_export(args.model)
        print("ONNX actions agree with the PyTorch reference.")
    elif args.command == "export":
        from stable_baselines3 import PPO
        from .models import export_actor
        from .train import read_run
        spec = read_run(args.run)
        model = PPO.load(args.run / "checkpoints" / f"{args.checkpoint}.zip", device="cpu")
        capability = {}
        if args.checkpoint == "selected":
            selected_at = getattr(model, "selected_at")
            report = args.run / "evaluation" / f"validation_{selected_at:05d}.json"
            capability = json.loads(report.read_text())["results"]
        export_actor(model.policy, spec["method"], args.output, capability)
    elif args.command == "evaluate":
        from .evaluate import evaluate, write_evaluation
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
            cfg = config(args.config)
            if args.model:
                from .models import FrozenActor
                predict = FrozenActor(args.model)
                control = predict.control
        count = args.episodes if args.episodes is not None else (800 if args.split == "test" else cfg["validation_episodes"])
        rows = evaluate(cfg, project, control, predict, args.split, count)
        baseline = evaluate(cfg, project, "expert", None, args.split, count) if args.paired_t0 else None
        write_evaluation(args.output, rows, baseline)


if __name__ == "__main__":
    main()

