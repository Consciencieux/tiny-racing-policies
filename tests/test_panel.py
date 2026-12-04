import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from peak_racing.panel import accelerators, keep_valid, resolve_device, rows_for


class PanelContracts(unittest.TestCase):
    def test_only_available_accelerators_are_listed(self):
        with patch("torch.cuda.is_available", return_value=False), \
                patch("torch.backends.mps.is_available", return_value=False):
            devices = accelerators()
            self.assertEqual(devices, ["cpu"])
            self.assertEqual(resolve_device("auto", devices), "cpu")
            self.assertNotIn("device", dict(rows_for({"observation": "state", "input_mode": "gamepad"}, devices)))
            with self.assertRaisesRegex(ValueError, "Metal"):
                resolve_device("mps", devices)
        with patch("torch.cuda.is_available", return_value=True), \
                patch("torch.backends.mps.is_available", return_value=False):
            self.assertEqual(accelerators(), ["auto", "cuda", "cpu"])
        with patch("torch.cuda.is_available", return_value=False), \
                patch("torch.backends.mps.is_available", return_value=True):
            self.assertEqual(accelerators(), ["auto", "mps", "cpu"])

    def test_switching_from_state_to_vision_drops_the_residual_method(self):
        selected = dict(observation="state", input_mode="both", method="m3_residual_ppo")
        self.assertIn("m3_residual_ppo", dict(rows_for(selected, ["cpu"]))["method"])
        for observation in ("vision", "both"):
            selected.update(observation=observation, method="m3_residual_ppo")
            keep_valid(selected)
            self.assertEqual(selected["method"], "m2_bc_ppo")
        self.assertIn("4", dict(rows_for(selected, ["cpu"]))["jobs"])

    def test_start_honors_config_and_explicit_overrides(self):
        from peak_racing.__main__ import parser
        from peak_racing.launch import start
        from peak_racing.prepare import ROOT
        with tempfile.TemporaryDirectory() as work:
            project = Path(work)
            cfg = project / "custom.toml"
            defaults = (ROOT / "experiment.toml").read_text(encoding="utf-8")
            cfg.write_text('observation = "vision"\n' + defaults.replace('input_mode = "gamepad"', 'input_mode = "keyboard"'))
            (project / "simulation.json").touch()
            for overrides, expected in (([], ("vision", "keyboard")), (["--observation", "state"], ("state", "keyboard"))):
                args = parser().parse_args(["start", "--device", "cpu", "--project", work, "--config", str(cfg), *overrides])
                with patch("peak_racing.launch.launch_batch") as launch:
                    start(args)
                request, settings, _ = launch.call_args.args
                self.assertEqual((request.observation, request.input_mode), expected)
                self.assertEqual((settings["observation"], settings["input_mode"]), expected)

    def test_choose_custom_root_resumes_and_check_uses_saved_driver(self):
        from peak_racing.__main__ import parser
        from peak_racing.launch import start
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            batch = root / "latest"
            batch.mkdir()
            spec = dict(batch_id="latest", project=work, cfg=dict(envs=1),
                        devices={"vision/keyboard": dict(input_mode="keyboard", observation="vision"),
                                 "state/gamepad": dict(input_mode="gamepad", observation="state")})
            (batch / "experiment.json").write_text(json.dumps(spec))
            with (patch("peak_racing.panel.ask_resume", return_value="resume"),
                  patch("peak_racing.batch.run_driver") as run):
                start(parser().parse_args(["start", "--choose", "--runs", work, "--device", "cpu"]))
                self.assertCountEqual([call.args[2] for call in run.call_args_list], spec["devices"])
            with patch("peak_racing.check.check") as check:
                start(parser().parse_args(["start", "--resume", str(batch), "--check", "--device", "cpu",
                                           "--input-mode", "keyboard"]))
                cfg, project, _ = check.call_args.args
                self.assertEqual((cfg["observation"], cfg["input_mode"], project), ("vision", "keyboard", root))
                with self.assertRaisesRegex(ValueError, "找不到"):
                    start(parser().parse_args(["start", "--resume", str(root / "missing"), "--check"]))
                self.assertEqual(check.call_count, 1)

    @patch("peak_racing.models.FrozenActor")
    def test_resume_prompt_only_offers_the_latest_batch_until_it_finishes(self, actor):
        from peak_racing.batch import latest_unfinished

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name, created in (("latest", 2), ("older", 1)):
                batch = root / "runs" / name
                batch.mkdir(parents=True)
                spec = dict(batch_id=name, created_at=created, devices={"gamepad": {}})
                (batch / "experiment.json").write_text(json.dumps(spec))
            latest = root / "runs/latest"
            with patch("peak_racing.batch.ROOT", root):
                pending = latest_unfinished(root / "runs")
                assert pending is not None
                self.assertEqual(pending[0], latest)
                (latest / "gamepad").mkdir()
                (latest / "gamepad/complete.json").touch()
                model = root / "models/latest/latest_state_gamepad"
                model.mkdir(parents=True)
                for name in ("policy.onnx", "observation.json", "model.json"):
                    (model / name).touch()
                self.assertIsNone(latest_unfinished(root / "runs"))


if __name__ == "__main__":
    unittest.main()
