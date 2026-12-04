import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from peak_racing.batch import create_batch, run_batch
from peak_racing.scenarios import config


def stub_package(path, content):
    for name in ("model.json", "observation.json", "policy.onnx"):
        (path / name).write_bytes(content)


class BatchContracts(unittest.TestCase):
    def test_four_driver_plan_shares_sampling_budget(self):
        cfg = config(observation="both")
        with tempfile.TemporaryDirectory() as work, patch("peak_racing.train.read_simulation", return_value={}):
            root = Path(work)
            for jobs, width in ((4, 2), (2, 4)):
                batch = create_batch(root, cfg, root, "m1_ppo", 7, ("keyboard", "gamepad"), jobs=jobs)
                spec = json.loads((batch / "experiment.json").read_text())
                self.assertEqual(spec["jobs"], jobs)
                self.assertEqual(list(spec["devices"]), ["state/keyboard", "vision/keyboard", "state/gamepad", "vision/gamepad"])
                self.assertTrue(all(driver["envs"] == width for driver in spec["devices"].values()))

    def test_two_slots_finish_other_drivers_after_one_fails(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier, Lock
        from peak_racing import train
        cfg = config(observation="both")
        with tempfile.TemporaryDirectory() as work, patch("peak_racing.train.read_simulation", return_value={}):
            root = Path(work)
            batch = create_batch(root, cfg, root, "m1_ppo", 7, ("keyboard", "gamepad"), jobs=2)
            visited = []
            barrier, lock = Barrier(2, timeout=5), Lock()
            def worker(batch, spec, key, device):
                with lock:
                    visited.append(key)
                if key.endswith("keyboard"):
                    barrier.wait()
                if key == "vision/keyboard":
                    raise train.BasicDrivingFailed("failed driving check")
            with (patch("peak_racing.batch.ProcessPoolExecutor",
                        side_effect=lambda max_workers, **kw: ThreadPoolExecutor(max_workers)) as pool,
                  patch("peak_racing.batch._run_parallel_driver", side_effect=worker)):
                with self.assertRaisesRegex(train.BasicDrivingFailed, "failed driving check"):
                    run_batch(batch, "cpu")
            self.assertEqual(pool.call_args.kwargs["max_workers"], 2)
            self.assertEqual(len(set(visited)), 4)
            self.assertEqual(set(visited[:2]), {"state/keyboard", "vision/keyboard"})

    def test_concurrent_driver_metadata_is_merged(self):
        from concurrent.futures import ThreadPoolExecutor
        from peak_racing.batch import persist_driver
        with tempfile.TemporaryDirectory() as work, patch("peak_racing.train.read_simulation", return_value={}):
            batch = create_batch(Path(work), config(observation="both"), work, "m2_bc_ppo", 7, ("keyboard", "gamepad"))
            path = batch / "experiment.json"
            drivers = json.loads(path.read_text())["devices"]
            with ThreadPoolExecutor(4) as pool:
                futures = [pool.submit(persist_driver, batch, key, dict(driver, bc_run=key, dataset_id=key))
                           for key, driver in drivers.items()]
                for future in futures:
                    future.result()
            for key, driver in json.loads(path.read_text())["devices"].items():
                self.assertEqual((driver["bc_run"], driver["dataset_id"]), (key, key))

    def test_panel_offers_four_drivers_and_concurrency(self):
        from peak_racing.panel import rows_for, methods_for
        rows = dict(rows_for(dict(observation="both", input_mode="both", method="m2_bc_ppo", device="cpu"), ["cpu"]))
        self.assertIn("both", rows["observation"])
        self.assertIn("2", rows["jobs"])
        self.assertNotIn("m3_residual_ppo", methods_for("both"))

    def test_default_comparison_uses_original_sampler_width(self):
        from peak_racing.launch import launch_batch
        from peak_racing.__main__ import parser
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            from peak_racing.prepare import REVISION
            ref = root / "reference" / "state" / "gamepad"
            ref.mkdir(parents=True)
            source = dict(method="m1_ppo", seed=11, cfg=dict(config(), envs=4))
            (ref / "experiment.json").write_text(json.dumps(source))
            (ref / "environment.json").write_text(json.dumps(dict(simulation=dict(revision=REVISION))))
            (ref / "complete.json").write_text("{}")
            args = parser().parse_args(["batch", "--baseline-batch", str(root / "reference"), "--runs", str(root)])
            with patch("peak_racing.train.read_simulation", return_value={}), patch("peak_racing.batch.run_batch") as run:
                launch_batch(args, dict(config(), envs=8), root)
                batch = run.call_args.args[0]
                spec = json.loads((batch / "experiment.json").read_text())
                self.assertEqual(spec["devices"]["gamepad"]["envs"], 4)
                args.config = root / "custom.toml"
                with self.assertRaisesRegex(ValueError, "sampling width"):
                    launch_batch(args, dict(config(), envs=8), root)

    @patch("peak_racing.models.FrozenActor")
    def test_both_devices_share_one_config_and_each_exports_once(self, actor):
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
            # A saved batch from before parallel workers ran each device in order.
            metadata.pop("jobs")
            for driver in metadata["devices"].values():
                for field in ("observation", "input_mode", "envs"):
                    driver.pop(field)
            (batch / "experiment.json").write_text(json.dumps(metadata))
            visited = []

            def train(run, device, resume=False):
                visited.append((run.name, resume))
                self.assertEqual(run.parent, batch)
                (run / "complete.json").write_text("{}")

            def export(run, destination):
                destination.mkdir(parents=True)
                stub_package(destination, run.name.encode())

            with (patch("peak_racing.batch.ROOT", root), patch("peak_racing.batch.execute", side_effect=train),
                  patch("peak_racing.batch.export_run", side_effect=export)):
                run_batch(batch, "cpu")
                run_batch(batch, "cpu")
            self.assertEqual(visited, [("keyboard", False), ("gamepad", False)])
            for mode in ("keyboard", "gamepad"):
                package = root / "models" / batch.name / f"{batch.name}_state_{mode}"
                self.assertEqual((package / "policy.onnx").read_bytes(), mode.encode())
                self.assertFalse((batch / mode / "model").exists())

    @patch("peak_racing.models.FrozenActor")
    def test_resume_reuses_both_old_layouts_and_exports_into_batch_folder(self, actor):
        with tempfile.TemporaryDirectory() as work, patch("peak_racing.train.read_simulation", return_value={}):
            root = Path(work)
            with patch("peak_racing.batch.ROOT", root):
                batch = create_batch(root, config(observation="both"), root, "m1_ppo", 7, ("keyboard", "gamepad"), jobs=1)
                spec = json.loads((batch / "experiment.json").read_text())
                for key in spec["devices"]:
                    run = batch / key
                    run.mkdir(parents=True)
                    (run / "complete.json").write_text("{}")
                old = root / "models" / "state" / batch.name / "keyboard"
                old.mkdir(parents=True)
                stub_package(old, b"old")
                flat = root / "models" / f"{batch.name}_vision_gamepad"
                flat.mkdir()
                stub_package(flat, b"flat")
                broken = root / "models" / batch.name / f"{batch.name}_vision_keyboard"
                broken.mkdir(parents=True)
                (broken / "policy.onnx").write_bytes(b"incomplete")
                def export(run, destination):
                    self.assertEqual(destination.name, f"{batch.name}_{run.parent.name}_{run.name}")
                    destination.mkdir(parents=True)
                    stub_package(destination, b"new")
                with (patch("peak_racing.batch.execute") as train,
                      patch("peak_racing.batch.export_run", side_effect=export) as writer):
                    run_batch(batch, "cpu")
                    run_batch(batch, "cpu")
                    self.assertEqual(writer.call_count, 2)
                    train.assert_not_called()
                self.assertEqual((broken / "policy.onnx").read_bytes(), b"new")
                backup, = broken.parent.glob(broken.name + ".incomplete-*")
                self.assertEqual((backup / "policy.onnx").read_bytes(), b"incomplete")
                self.assertEqual((old / "policy.onnx").read_bytes(), b"old")
                self.assertEqual((flat / "policy.onnx").read_bytes(), b"flat")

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
