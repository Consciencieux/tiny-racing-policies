import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from peak_racing.batch import create_batch, run_batch
from peak_racing.scenarios import config


class BatchContracts(unittest.TestCase):
    def test_default_comparison_uses_original_sampler_width(self):
        from peak_racing.__main__ import launch_batch, parser
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            (root / "experiment.json").write_text(json.dumps(dict(cfg=dict(envs=4))))
            args = parser().parse_args(["batch", "--baseline-batch", str(root)])
            with patch("peak_racing.batch.create_batch", return_value=root) as create, patch("peak_racing.batch.run_batch"):
                launch_batch(args, dict(config(), envs=8), root)
                self.assertEqual(create.call_args.args[1]["envs"], 4)
                args.config = root / "custom.toml"
                launch_batch(args, dict(config(), envs=8), root)
                self.assertEqual(create.call_args.args[1]["envs"], 8)

    def test_both_devices_share_one_config_and_each_exports_once(self):
        with tempfile.TemporaryDirectory() as work, patch("peak_racing.train.read_simulation", return_value={}):
            root = Path(work)
            cfg = config()
            batch = create_batch(root, cfg, root, "m1_ppo", 11, ("keyboard", "gamepad"))
            another = create_batch(root, cfg, root, "m1_ppo", 11, ("keyboard", "gamepad"))
            self.assertNotEqual(batch, another)
            metadata = json.loads((batch / "experiment.json").read_text())
            self.assertEqual(metadata["seed"], 11)
            self.assertEqual(metadata["method"], "m1_ppo")
            self.assertEqual(metadata["cfg"]["rollout"], cfg["rollout"])
            visited = []

            def train(run, device, resume=False):
                visited.append((run.name, resume))
                self.assertEqual(run.parent, batch)
                (run / "complete.json").write_text("{}")

            def export(run, destination):
                destination.mkdir(parents=True)
                (destination / "policy.onnx").write_bytes(run.name.encode())

            with (patch("peak_racing.batch.ROOT", root), patch("peak_racing.batch.execute", side_effect=train),
                  patch("peak_racing.batch.export_run", side_effect=export)):
                run_batch(batch, "cpu")
                run_batch(batch, "cpu")
            self.assertEqual(visited, [("keyboard", False), ("gamepad", False)])
            for mode in ("keyboard", "gamepad"):
                self.assertEqual((root / "models/state" / batch.name / mode / "policy.onnx").read_bytes(), mode.encode())
                self.assertFalse((batch / mode / "model").exists())

    def test_timed_curriculum_recollects_old_automatic_demonstrations(self):
        with tempfile.TemporaryDirectory() as work, patch("peak_racing.train.read_simulation", return_value={}):
            root = Path(work)
            cfg = config()
            data = root / "data/demos/gamepad"
            data.mkdir(parents=True)
            manifest = dict(input_mode="gamepad")
            with patch("peak_racing.batch.ROOT", root):
                (data / "manifest.json").write_text(json.dumps(manifest))
                batch = create_batch(root, cfg, root, "m2_bc_ppo", 11, ("gamepad",))
                self.assertNotIn("dataset_id", json.loads((batch / "experiment.json").read_text())["devices"]["gamepad"])
                manifest["mixture"] = cfg["mix"]["demos"]
                (data / "manifest.json").write_text(json.dumps(manifest))
                other = create_batch(root, cfg, root, "m2_bc_ppo", 11, ("gamepad",))
                self.assertIn("dataset_id", json.loads((other / "experiment.json").read_text())["devices"]["gamepad"])

    def test_resume_only_named_device_and_recovers_an_unstarted_device(self):
        with tempfile.TemporaryDirectory() as work, patch("peak_racing.train.read_simulation", return_value={}):
            root = Path(work)
            batch = create_batch(root, config(), root, "m1_ppo", 11, ("keyboard", "gamepad"))
            with patch("peak_racing.batch.execute", side_effect=InterruptedError):
                with self.assertRaises(InterruptedError):
                    run_batch(batch, "cpu", ("keyboard",))
            (batch / "keyboard" / "checkpoints" / "latest.zip").touch()
            self.assertFalse((batch / "gamepad").exists())

            with patch("peak_racing.batch.execute", side_effect=InterruptedError) as execute:
                with self.assertRaises(InterruptedError):
                    run_batch(batch, "cpu", ("keyboard",))
                execute.assert_called_once_with(batch / "keyboard", "cpu", resume=True)

            with patch("peak_racing.batch.execute", side_effect=InterruptedError) as execute:
                with self.assertRaises(InterruptedError):
                    run_batch(batch, "cpu", ("gamepad",))
                execute.assert_called_once_with(batch / "gamepad", "cpu", resume=False)


    def test_m2_uses_the_m0_for_each_device_in_the_chosen_batch(self):
        from peak_racing.prepare import REVISION
        from peak_racing import train

        with tempfile.TemporaryDirectory() as work, patch("peak_racing.train.read_simulation", return_value={}):
            root = Path(work)
            cfg = config()
            with patch("peak_racing.batch.ROOT", root):
                for mode in ("keyboard", "gamepad"):
                    data = root / "data/demos" / mode
                    data.mkdir(parents=True)
                    (data / "manifest.json").write_text(json.dumps({"game_revision": REVISION, "input_mode": mode}))
                m0 = create_batch(root, cfg, root, "m0_bc", 11, ("keyboard", "gamepad"))
                for mode in ("keyboard", "gamepad"):
                    run = m0 / mode
                    train.initialize(run, dict(cfg, input_mode=mode), root, "m0_bc", 11, root / "data/demos" / mode)
                    environment = run / "environment.json"
                    environment.write_text(json.dumps({"simulation": {"revision": REVISION}}))
                    (run / "complete.json").write_text("{}")
                    (run / "checkpoints/selected.zip").touch()
                with self.assertRaisesRegex(ValueError, "same device, seed and demonstrations"):
                    create_batch(root, cfg, root, "m2_bc_ppo", 12, ("keyboard",), bc_batch=m0)
                m2 = create_batch(root, cfg, root, "m2_bc_ppo", 11, ("keyboard", "gamepad"), bc_batch=m0)
            spec = json.loads((m2 / "experiment.json").read_text())
            for mode in ("keyboard", "gamepad"):
                self.assertEqual(Path(spec["devices"][mode]["bc_run"]), m0 / mode)
