import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

import numpy as np

from peak_racing import evaluate as evaluation
from peak_racing import validation as train
from peak_racing import checkpoints
from peak_racing.scenarios import Sampler, config, evaluation_cases


class Probe:
    def __init__(self, *args):
        self.closed = False
        self.neutral_action = np.zeros(2)

    def reset(self, *, options):
        self.seed = options["scenario"]["seed"]
        self.left = 1 + self.seed % 3
        return np.array([self.seed]), {"legal_metres": 0}

    def step(self, action):
        if int(action[0]) != self.seed:
            raise RuntimeError("crossed observations")
        self.left -= 1
        return np.array([self.seed]), 1., self.left == 0, False, dict(elapsed=1., success=True,
                                                                     reward_parts=[0.] * 7)
    def close(self):
        self.closed = True


class EfficiencyTests(unittest.TestCase):
    def test_parallel_cases_and_failure_cleanup(self):
        cases = [dict(seed=i, start="rolling", task="traffic") for i in range(5)]
        envs = []
        def create(*args):
            envs.append(Probe())
            return envs[-1]
        sizes = []
        def predict(obs):
            sizes.append(len(obs))
            return obs
        with patch.object(evaluation, "RacingEnv", side_effect=create):
            progress = []
            rows = evaluation.run_cases(dict(validation_workers=2, validation_block_size=1), ".", "policy", predict, cases,
                                        on_progress=lambda done, total: progress.append((done, total)))
            self.assertEqual(progress[0], (0, len(cases)))
            self.assertEqual(progress[-1], (len(cases), len(cases)))
            self.assertEqual(progress, sorted(set(progress)))
            self.assertEqual([r["scenario"] for r in rows], cases)
            self.assertEqual([r["decisions"] for r in rows], [1, 2, 3, 1, 2])
            self.assertIn(2, sizes)
            self.assertIn(1, sizes)
            self.assertEqual(len(envs), 2)
            with self.assertRaisesRegex(RuntimeError, "crossed observations"):
                evaluation.run_cases(dict(validation_workers=2, validation_block_size=1), ".", "policy", lambda obs: obs + 1, cases)
        self.assertTrue(all(e.closed for e in envs))

    def test_pass_target_requires_pace_and_two_unbroken_full_results(self):
        passes = [dict(scenario=dict(task="pass_bend", pass_opportunity=True), clean_pass=True),
                  dict(scenario=dict(task="obstacle", pass_opportunity=True), clean_pass=True)]
        streak = train.next_pass_streak(0, True, passes, 1.)
        self.assertEqual(streak, 1)
        self.assertEqual(train.next_pass_streak(streak, True, passes, 1.), 2)
        self.assertEqual(train.next_pass_streak(streak, False, passes, 1.), 0)
        self.assertEqual(train.next_pass_streak(streak, True, passes[1:], 1.), 0)
        self.assertEqual(train.next_pass_streak(streak, True, [dict(passes[0], clean_pass=False)], 1.), 0)

    def test_schedule_keeps_boundaries(self):
        cfg = config()
        ends = cfg["updates"]
        due = {i for i in range(1, ends[-1]+1) if train.validation_kind(i, ends, 61, 4)}
        self.assertEqual(len(due), 24)
        self.assertTrue(set(ends) <= due)
        self.assertTrue({244, 732, 1464}.isdisjoint(due))
        self.assertEqual(train.validation_kind(122, cfg["pilot_updates"], 61, 4), "full")

    def test_teacher_cache_reuses_only_a_matching_reference(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            old, new = root/"old", root/"new"
            old.mkdir()
            (old/"pace_teacher_abc.json").write_text("[1]")
            cache = new/"pace_teacher_abc.json"
            self.assertEqual(train.teacher_reference(cache, old, lambda: [2]), ([1], "source_run"))
            self.assertEqual(train.teacher_reference(cache, None, lambda: [2]), ([1], "cache"))
            self.assertEqual(train.teacher_reference(new/"pace_teacher_xyz.json", old, lambda: [2]), ([2], "simulator"))

    def test_csv_upgrade_on_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoints.metrics(root, dict(update=1, seconds=4))
            checkpoints.metrics(root, dict(update=2, seconds=3, rollout_seconds=2))
            checkpoints.rewind_metrics(root, "update", 1)
            checkpoints.metrics(root, dict(update=2, seconds=5, rollout_seconds=3))
            with (root/"metrics.csv").open(newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(rows[0]["rollout_seconds"], "")
            self.assertEqual(rows[1]["rollout_seconds"], "3")

    def test_quick_hint_cannot_promote_or_publish_without_full_confirmation(self):
        cfg = config()
        cases = list(evaluation_cases(cfg, "validation", 48, "policy"))
        fixed = {s["seed"] for s in evaluation.quick_cases(cases)}
        checks = [dict(origin=o, rolling=r, passed=True, decisions=90)
                  for o in (.30, .55, .975) for r in (False, True)]
        def row(scene, success):
            return dict(scenario=scene, success=success, launch_metres=12., best_lap=40., trial_seconds=40.,
                        contacts=0, offtrack_seconds=0., rank=1, legal_metres=100., major_contacts=0,
                        clean_pass=False, decisions=2)
        seen = []
        def replay(cfg, project, control, predict, scenes, *, usage, on_progress):
            from filelock import FileLock, Timeout
            probe = FileLock(cfg["validation_lock"], timeout=0)
            if any(s["seed"] not in fixed for s in scenes):
                with self.assertRaises(Timeout):
                    with probe:
                        pass
            else:
                with probe:
                    pass
            usage["workers"] = 1
            on_progress(0, len(scenes))
            on_progress(len(scenes), len(scenes))
            seen.extend(s["seed"] for s in scenes)
            return [row(s, s["seed"] in fixed) for s in scenes]
        model = cast(train.TrainedPPO, SimpleNamespace(device="cpu", best_score=[999], pace_ready=False, bad_epochs=0, basic_ready=True,
                                predict=lambda *a, **kw: None))
        spec = dict(cfg=cfg, method="m0_bc", project=".")
        with tempfile.TemporaryDirectory() as root, patch.object(train, "validation_identity", return_value="same"), \
                patch.object(train, "evaluate", return_value=[row(s, True) for s in cases]), \
                patch.object(train, "straight_checks", return_value=checks), \
                patch.object(train, "run_cases", side_effect=replay), patch.object(train.console, "progress") as progress, \
                patch.object(train, "checkpoint") as save:
            folder = Path(root)
            cfg["validation_lock"] = str(folder / ".validation.lock")
            train.assess(folder, spec, model, 1, kind="quick")
            quick = json.loads((folder / "evaluation/quick_00001.json").read_text())
            full = json.loads((folder / "evaluation/validation_00001.json").read_text())
            progress.assert_any_call(4, 48, "第 1 轮 · 完整验证")
            progress.assert_any_call(48, 48, "第 1 轮 · 完整验证")
            self.assertTrue(quick["pace"]["ready"])
            self.assertFalse(full["pace"]["ready"])
            self.assertFalse(model.pace_ready)
            self.assertEqual(full["timing"]["reused_quick_episodes"], 4)
            self.assertEqual([r["scenario"] for r in full["episodes"]], cases)
            self.assertEqual(len(set(seen)), len(seen))
            self.assertEqual(len(seen), 48)
            self.assertNotIn("selected", [call.args[-1] for call in save.call_args_list])
            self.assertTrue(train.matches_pretraining(folder / "evaluation/validation_00001.json", full))
            self.assertFalse(train.matches_pretraining(folder / "evaluation/quick_00001.json", full))
            self.assertFalse(train.matches_pretraining(folder / "evaluation/validation_00001.json",
                                                       dict(full, validation_identity="other")))
            # Only quick results suggest deterioration, so verify the whole candidate before BC stops.
            for s in checks:
                s["passed"] = False
            train.assess(folder, spec, model, 2, kind="quick")
            self.assertFalse((folder / "evaluation/validation_00002.json").exists())
            self.assertEqual(getattr(model, "last_full_update"), 1)
            model.bad_epochs = cfg["bc_patience"] - 1
            train.assess(folder, spec, model, 3, kind="quick")
            self.assertEqual(getattr(model, "last_full_update"), 3)
            train.assess(folder, spec, model, 4, kind="full")
            self.assertEqual(getattr(model, "last_full_update"), 4)

    def test_fixed_blocks_preserve_the_physics_history_on_promotion(self):
        cfg = config()
        cases = list(evaluation_cases(cfg, "validation", 48, "policy"))
        fixed = evaluation.quick_cases(cases)
        others = [s for s in cases if s not in fixed]
        def histories(group):
            blocks = evaluation._case_blocks(cfg, list(enumerate(group)), "policy")
            return {s["seed"]: [prev["seed"] for _, prev in block[:i]]
                    for block in blocks for i, (_, s) in enumerate(block)}
        self.assertEqual(histories(cases), histories(fixed) | histories(others))

        class PhysicsHistory(Probe):
            history = 0

            def reset(self, *, options):
                self.history = (self.history * 17 + options["scenario"]["seed"]) % 1009
                return super().reset(options=options)

            def step(self, action):
                obs, _, done, truncated, info = super().step(action)
                return obs, float(self.history), done, truncated, info

            def close(self):
                self.history = 0
                super().close()

        def replay(group, workers):
            rows = evaluation.run_cases(dict(cfg, validation_workers=workers), ".", "policy", lambda obs: obs, group)
            return {r["scenario"]["seed"]: r["episode_return"] for r in rows}
        with patch.object(evaluation, "RacingEnv", PhysicsHistory):
            serial = replay(cases, 1)
            self.assertEqual(serial, replay(cases, 4))
            self.assertEqual(serial, replay(fixed, 4) | replay(others, 4))

    def test_early_curriculum_restores_and_relapses(self):
        cfg = config()
        sampler = Sampler(cfg, 7, ["basic", "speed", "traffic"], [100, 100, 100])
        sampler.set_pace_ready(False, fast_track=True)
        self.assertEqual(sampler.active_stage(), "speed")
        sampler.set_pace_ready(True)
        self.assertEqual(sampler.active_stage(), "traffic")
        restored = Sampler(cfg, 8, ["basic", "speed", "traffic"], [100, 100, 100])
        restored.restore(sampler.state())
        self.assertEqual(restored.active_stage(), "traffic")
        restored.set_pace_ready(False)
        self.assertEqual(restored.active_stage(), "speed")
