import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from peak_racing.panel import accelerators, keep_valid, methods_for, resolve_device, rows_for


class PanelContracts(unittest.TestCase):
    def test_only_available_accelerators_are_listed(self):
        with patch("torch.cuda.is_available", return_value=False), \
                patch("torch.backends.mps.is_available", return_value=False):
            self.assertEqual(accelerators(), ["cpu"])
        with patch("torch.cuda.is_available", return_value=True), \
                patch("torch.backends.mps.is_available", return_value=False):
            self.assertEqual(accelerators(), ["auto", "cuda", "cpu"])
        with patch("torch.cuda.is_available", return_value=False), \
                patch("torch.backends.mps.is_available", return_value=True):
            self.assertEqual(accelerators(), ["auto", "mps", "cpu"])

    def test_cpu_only_hides_the_device_row(self):
        selected = {"observation": "state", "input_mode": "gamepad", "method": "m2_bc_ppo", "device": "cpu"}
        keys = [key for key, _ in rows_for(selected, ["cpu"])]
        self.assertNotIn("device", keys)
        self.assertEqual(resolve_device("auto", ["cpu"]), "cpu")

    def test_vision_drops_the_residual_method(self):
        self.assertNotIn("m3_residual_ppo", methods_for("vision"))
        self.assertIn("m3_residual_ppo", methods_for("state"))
        selected = {"observation": "vision", "input_mode": "gamepad", "method": "m3_residual_ppo", "device": "cuda"}
        keep_valid(selected)
        self.assertEqual(selected["method"], "m2_bc_ppo")

    def test_resume_without_filters_runs_the_entire_batch(self):
        from peak_racing.__main__ import parser
        from peak_racing.panel import start
        args = parser().parse_args(["start", "--resume", "batch", "--device", "cpu"])
        with patch("peak_racing.__main__.launch_batch") as launch:
            start(args)
        request = launch.call_args.args[0]
        self.assertIsNone(request.input_mode)
        self.assertIsNone(request.observation)

    def test_unavailable_device_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Metal"):
            resolve_device("mps", ["auto", "cuda", "cpu"])

    def test_finished_batch_is_not_offered_again(self):
        from peak_racing.batch import latest_unfinished

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch("peak_racing.batch.ROOT", root):
                self._write_batch(root, "old-open", finished=False)
                self._write_batch(root, "new-done", finished=True)
                self.assertIsNone(latest_unfinished(root / "runs"))

    def test_newest_unfinished_batch_is_offered(self):
        from peak_racing.batch import latest_unfinished

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch("peak_racing.batch.ROOT", root):
                self._write_batch(root, "old-done", finished=True)
                self._write_batch(root, "new-open", finished=False)
                pending = latest_unfinished(root / "runs")
                assert pending is not None
                self.assertEqual(pending[0].name, "new-open")

    def _write_batch(self, root, name, *, finished):
        batch = root / "runs" / name
        batch.mkdir(parents=True)
        spec = {"batch_id": name, "devices": {"gamepad": {"observation": "state", "input_mode": "gamepad"}}}
        (batch / "experiment.json").write_text(json.dumps(spec), encoding="utf-8")
        stamp = 1 if name.startswith("old") else 2
        os.utime(batch / "experiment.json", (stamp, stamp))
        if not finished:
            return
        (batch / "gamepad").mkdir()
        (batch / "gamepad" / "complete.json").write_text("{}", encoding="utf-8")
        model = root / "models" / name / f"{name}_state_gamepad"
        model.mkdir(parents=True)
        (model / "policy.onnx").write_bytes(b"ok")


if __name__ == "__main__":
    unittest.main()
