"""Training-time validation, pace gates and checkpoint selection."""
import hashlib
import json
import time
from contextlib import ExitStack
from pathlib import Path

from filelock import FileLock, Timeout
from .checkpoints import checkpoint, save_json
from .models import TrainedPPO
from .prepare import read_simulation
from .scenarios import COURSES, evaluation_cases
from .terminal import console
from .evaluate import (clean_pass_counts, corner_probes, evaluate, pace_report, quick_cases, run_cases, straight_checks, selection_score,
                       time_trial_score, update_corner_practice, validation_block_size, write_evaluation)


def validation_kind(step, boundaries, interval, full_every):
    if step in boundaries:
        return "full"
    if step % interval or step + 1 in boundaries:
        return None
    return "full" if (step // interval) % full_every == 0 else "quick"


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


def confirm_quick_result(model, spec, quick, straights, hint):
    cfg = spec["cfg"]
    quick_score = (sum(s["passed"] for s in straights or []), *selection_score(quick))
    model.quick_checks = getattr(model, "quick_checks", 0) + 1
    model.last_quick_improved = quick_score > tuple(getattr(model, "best_quick_score", []))
    if model.last_quick_improved:
        model.best_quick_score = list(quick_score)
    about_to_stop = (spec["method"] == "m0_bc" and not model.last_quick_improved
                     and model.bad_epochs + 1 >= cfg["bc_patience"])
    basic_changed = bool(straights and basic_driving(dict(straight_checks=straights, episodes=quick))
                         and not getattr(model, "basic_ready", False))
    gate_changed = hint is not None and hint["ready"] != getattr(model, "pace_ready", False)
    return model.best_score is None or about_to_stop or gate_changed or basic_changed


def assess(run, spec, model: TrainedPPO, update, *, kind="full"):
    with ExitStack() as stack:
        return _assess(run, spec, model, update, kind, stack)


def _claim_validation_slot(cfg, stack):
    if not cfg.get("validation_lock"):
        return 0.
    before = time.perf_counter()
    lock = FileLock(cfg["validation_lock"])
    try:
        stack.enter_context(lock.acquire(timeout=0))
    except Timeout:
        console.status("等待其他车手完成验证")
        stack.enter_context(lock)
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
    def report(label, reused=0):
        def progress(done, total):
            console.progress(reused + done, reused + total, f"第 {update} 轮，{label}")
        return progress

    straight_start = time.perf_counter()
    straights = (straight_checks(cfg, project, predict, on_progress=report("直道检查"))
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
            reference_cfg, project, "expert", None, "validation", cfg["validation_episodes"], solo_only=True, on_progress=report("专家圈速基准")))
        if teacher_source == "simulator":
            teacher_runs.extend(teacher)

    teacher_seconds = time.perf_counter() - teacher_start
    model_seconds = 0.
    model_decisions = model_episodes = 0
    corner_runs = []
    corner_seconds = 0.
    usage = {}

    def replay(scenes, label, reused=0):
        nonlocal model_seconds, model_decisions, model_episodes
        before = time.perf_counter()
        result = run_cases(cfg, project, control, predict, scenes, usage=usage, on_progress=report(label, reused))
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
            quick = replay(fixed, "快速验证")
            completed = {r["scenario"]["seed"]: r for r in quick}
            hint = pace_for(quick)
            promote = confirm_quick_result(model, spec, quick, straights, hint)
            write_evaluation(folder / f"quick_{update:05d}.json", quick, straights=straights,
                             pace=hint, kind="quick", timing=timing(quick), identity=identity)
            if not promote:
                return False
            if validation_block_size(cfg) is None:
                completed.clear()
        wait_seconds = _claim_validation_slot(cfg, stack)
        started += wait_seconds
    remaining = [s for s in cases if s["seed"] not in completed]
    completed.update((r["scenario"]["seed"], r) for r in replay(remaining, "完整验证", len(completed)))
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
                    dict(cfg, observation="state"), project, "expert", None, range(3), on_progress=report("专家过弯基准")))
                if corner_source == "simulator":
                    teacher_runs.extend(teacher_corners)
                teacher_seconds += time.perf_counter() - before
                before = time.perf_counter()
                slot = getattr(model, "corner_probe_index", 0) % 3
                probes = corner_probes(cfg, project, control, predict, [slot], on_progress=report("慢弯验证"))
                corner_seconds = time.perf_counter() - before
                corner_runs.extend(probes)
                model.corner_history = getattr(model, "corner_history", {})
                model.weak_corners = update_corner_practice(model.corner_history, probes, teacher_corners)
                model.corner_probe_index = slot + 1
                corner_practice = dict(episodes=probes, comparisons=model.corner_history, weak_corners=model.weak_corners)
        model.pace_ready = pace["ready"]
        console.log("圈速验证：" + ("已达标" if model.pace_ready else "未达标（继续基础阶段训练）") + "  " + "  ".join(
            f"{track} " + ("无有效完圈" if block.get("lap_ratio") is None else f"圈速比 {block['lap_ratio']:.2f}")
            for track, block in pace["tracks"].items()))
    score = driving_score(rows, straights, pace)
    report_timing = timing(rows)
    report_timing["reused_quick_episodes"] = len(cases) - len(remaining)
    write_evaluation(folder / f"validation_{update:05d}.json", rows, straights=straights, identity=identity,
                     pace=pace, corner_practice=corner_practice, timing=report_timing)
    return record_full_result(run, spec, model, update, rows, pace, score, trial_score)


def record_full_result(run, spec, model, update, rows, pace, score, trial_score):
    model.last_full_update = update
    if pace and pace["ready"] and getattr(model, "first_pace_update", None) is None:
        model.first_pace_update = update
    target = spec["cfg"].get("stop_clean_pass_rate")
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
    console.log(f"第 {update} 轮评估：刷新最佳模型")
    return True
