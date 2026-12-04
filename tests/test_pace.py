import unittest

from peak_racing.evaluate import SectorClock, pace_report, time_trial_score, update_corner_practice
from peak_racing.scenarios import COURSES, Sampler, config, evaluation_cases


class PaceTests(unittest.TestCase):
    def test_slow_track_and_failed_laps_keep_traffic_closed(self):
        def result(track, seed, launch: float | None = 20., lap=40., success=True, task="lap"):
            return dict(scenario=dict(track=track, seed=seed, task=task), launch_metres=launch,
                        best_lap=lap, trial_seconds=lap, success=success, contacts=0)
        standing = [result("a", 1), result("b", 2), result("b", 3)]
        flying = [result(t, seed, launch=None, task="flying_lap") for t, seed in (("a", 4), ("b", 5))]
        teacher = standing + flying
        limits = config()["pace_gate"]
        self.assertTrue(pace_report(teacher, teacher, limits)["ready"])
        self.assertFalse(pace_report(standing, teacher, limits)["ready"])
        self.assertFalse(pace_report(teacher, teacher, limits, straights=[dict(passed=False)])["ready"])
        self.assertFalse(pace_report(teacher, teacher, limits, expected_tracks=["a", "b", "c"])["ready"])
        slow_flying = standing + [flying[0], dict(flying[1], trial_seconds=48.)]
        self.assertFalse(pace_report(slow_flying, teacher, limits)["ready"])
        reference_score = time_trial_score(pace_report(teacher, teacher, limits))
        slow_score = time_trial_score(pace_report(slow_flying, teacher, limits))
        assert reference_score is not None and slow_score is not None
        self.assertGreater(reference_score, slow_score)
        self.assertIsNone(time_trial_score(pace_report(standing, teacher, limits)))
        slow = [teacher[0], result("b", 2, launch=10., lap=60.), result("b", 3, success=False)] + flying
        report = pace_report(slow, teacher, limits)
        self.assertFalse(report["ready"])
        self.assertEqual(report["tracks"]["b"]["clean_paired_laps"], 2)
        self.assertEqual(report["tracks"]["b"]["lap_ratio"], 1.5)

    def test_sector_clocks_distinguish_launch_from_line_and_corner_handover(self):
        start = dict(track_metres=-4., track_length=100., elapsed=0., forward_speed=10.)
        def packet(distance, elapsed, *, success=False):
            return dict(track_metres=distance, elapsed=elapsed, forward_speed=12., lap_started=distance >= 0,
                        lap_start=0.5, best_lap=4. if success else None, success=success,
                        executed_action=(0, -1 if distance == 50 else 1))
        for task, duration in (("lap", 4.5), ("flying_lap", 4.)):
            clock = SectorClock(dict(task=task), start)
            for distance, elapsed in ((1, .55), (25, 1.5), (50, 2.5), (75, 3.5), (100, 4.5)):
                clock.update(packet(distance, elapsed, success=distance == 100))
            self.assertAlmostEqual(sum(s["seconds"] for s in clock.rows), duration)
            self.assertEqual(clock.rows[1]["first_brake_metres"], 25.)
        corner = SectorClock(dict(task="slow_corner", distance=100), start)
        for distance, elapsed in ((27, 3.1), (64, 6.8), (96, 10.)):
            corner.update(packet(distance, elapsed, success=distance == 96))
        self.assertEqual([round(s["seconds"], 3) for s in corner.rows], [3., 3.5, 3.5])

    def test_weak_corner_sampling_is_train_only_and_resumable(self):
        def probe(slot, *, split="train", clean=True, seconds=5., metres=100.):
            return dict(scenario=dict(track="meadow", split=split, corner_slot=slot, distance=100.),
                        success=clean, contacts=int(not clean), offtrack_seconds=0., trial_seconds=seconds,
                        legal_metres=metres, sectors=[dict(seconds=seconds)])
        refs = [probe(i) for i in range(3)]
        history = {}
        weak = update_corner_practice(history, [probe(0, seconds=8), probe(1, clean=False, metres=12), probe(2)], refs)
        self.assertEqual(weak, [("meadow", 1), ("meadow", 0)])
        self.assertEqual(update_corner_practice(history, [probe(1)], refs), [("meadow", 0)])
        with self.assertRaises(ValueError):
            update_corner_practice(history, [probe(0, split="validation")], refs)
        cfg = config()
        cfg["mix"]["speed"] = {"corner": 1.}
        first = Sampler(cfg, 42, ["speed"], [100])
        first.set_pace_ready(False, weak)
        other = Sampler(cfg, 11, ["speed"], [100])
        other.restore(first.state())
        self.assertEqual([first.sample("policy") for _ in range(12)], [other.sample("policy") for _ in range(12)])

    def test_fixed_validation_covers_both_lap_starts_on_each_course(self):
        cfg = config()
        for observation in ("state", "vision"):
            for mode in ("gamepad", "keyboard"):
                scenarios = list(evaluation_cases(dict(cfg, observation=observation, input_mode=mode),
                                                  "validation", cfg["validation_episodes"], "policy"))
                for track in COURSES["validation"]:
                    for task, start in (("lap", "stationary"), ("flying_lap", "rolling"), ("slow_corner", "rolling")):
                        cases = [s for s in scenarios if s["track"] == track and s["task"] == task]
                        self.assertGreaterEqual(len(cases), 3)
                        self.assertTrue(all(len(s["grid"]) == 1 and s["start"] == start for s in cases))

    def test_sampler_rechecks_pace_and_restores_it(self):
        cfg = config()
        cfg["mix"] = dict(cfg["mix"], traffic={"four": 1.}, speed={"solo": 1.})
        sampler = Sampler(cfg, 7, ["traffic"], [100])
        self.assertEqual(sampler.sample("policy")["task"], "lap")
        sampler.set_pace_ready(True)
        self.assertEqual(sampler.sample("policy")["task"], "traffic")
        sampler.advance()
        other = Sampler(cfg, 8, ["traffic"], [100])
        other.restore(sampler.state())
        self.assertEqual(other.sample("policy")["task"], "traffic")
        other.set_pace_ready(False)
        self.assertEqual(other.sample("policy")["task"], "lap")
