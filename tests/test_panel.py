import unittest
from unittest.mock import patch

from peak_racing.panel import accelerators, keep_valid, methods_for, resolve_device, rows_for, run_panel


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

    def test_arrow_keys_move_between_rows_and_values(self):
        selected = {"observation": "state", "input_mode": "gamepad", "method": "m2_bc_ppo", "device": "auto"}
        reader = FakeKeys(["down", "right", "enter"])
        with patch("peak_racing.panel.sys.stdin.isatty", return_value=True), \
                patch("peak_racing.panel.key_reader", return_value=reader), \
                patch("peak_racing.panel.draw"):
            picked = run_panel(selected, ["auto", "cuda", "cpu"])
        assert picked is not None
        self.assertEqual(picked["input_mode"], "both")

    def test_escape_cancels(self):
        selected = {"observation": "state", "input_mode": "gamepad", "method": "m2_bc_ppo", "device": "auto"}
        with patch("peak_racing.panel.sys.stdin.isatty", return_value=True), \
                patch("peak_racing.panel.key_reader", return_value=FakeKeys(["escape"])), \
                patch("peak_racing.panel.draw"):
            self.assertIsNone(run_panel(selected, ["cpu"]))


class FakeKeys:
    def __init__(self, keys):
        self.keys = list(keys)

    def read(self):
        return self.keys.pop(0)

    def close(self):
        pass


if __name__ == "__main__":
    unittest.main()
