import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from stable_baselines3 import PPO

from peak_racing.demos import load_dataset
from peak_racing.env import RacingEnv
from peak_racing.models import FrozenActor, copy_actor, export_actor, new_ppo, training_device
from peak_racing.prepare import REVISION
from peak_racing.scenarios import COURSES, config, evaluation_cases
from peak_racing.checkpoints import checkpoint, restore_rng


class TrainingContracts(unittest.TestCase):
    def test_sampling_width_follows_observation_and_preserves_scalar_configs(self):
        from peak_racing.prepare import ROOT
        self.assertEqual(config(observation="state")["envs"], 8)
        self.assertEqual(config(observation="vision")["envs"], 4)
        with tempfile.TemporaryDirectory() as work:
            old = Path(work) / "old.toml"
            lines = (ROOT / "experiment.toml").read_text().splitlines()
            old.write_text("\n".join("envs = 2" if line.startswith("envs = ") else line for line in lines))
            self.assertEqual(config(old, observation="vision")["envs"], 2)

    def test_device_selection(self):
        with patch("torch.cuda.is_available", return_value=False), \
                patch("torch.backends.mps.is_available", return_value=False):
            self.assertEqual(training_device("auto"), "cpu")
            with self.assertRaisesRegex(ValueError, "CUDA is unavailable"):
                training_device("cuda")
            with self.assertRaisesRegex(ValueError, "Metal is unavailable"):
                training_device("mps")
        with patch("torch.cuda.is_available", return_value=False), \
                patch("torch.backends.mps.is_available", return_value=True):
            self.assertEqual(training_device("auto"), "mps")
            self.assertEqual(training_device("mps"), "mps")
        with patch("torch.cuda.is_available", return_value=True), \
                patch("torch.backends.mps.is_available", return_value=False):
            self.assertEqual(training_device("auto"), "cuda")
            self.assertEqual(training_device("cuda"), "cuda")
            self.assertEqual(training_device("cpu"), "cpu")

    def test_held_out_tracks(self):
        courses = [track for split in COURSES.values() for track in split]
        self.assertEqual(len(courses), len(set(courses)))
        cases = evaluation_cases(config(), "test", 48, "policy")
        self.assertEqual({s["track"] for s in cases}, COURSES["test"].keys())

    def test_actor_transfer_and_checkpoint_restore(self):
        cfg = dict(config(), input_mode="gamepad")
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as work:
            run = Path(work)
            (run / "checkpoints").mkdir()
            env = RacingEnv(cfg, run)
            teacher = new_ppo(env, cfg, 11, "cpu", "m0_bc").policy
            model = new_ppo(env, cfg, 23, "cpu", "m2_bc_ppo")
            with torch.no_grad():
                teacher.get_parameter("value_net.bias").fill_(3)
                teacher.get_parameter("log_std").fill_(-1.5)
            critic = model.policy.get_parameter("value_net.bias").detach().clone()
            variance = model.policy.get_parameter("log_std").detach().clone()
            x = np.ones((3, 256), dtype=np.float32)
            expected = teacher.predict(x, deterministic=True)[0]
            copy_actor(teacher, model.policy)
            np.testing.assert_allclose(model.predict(x, deterministic=True)[0], expected)
            torch.testing.assert_close(model.policy.get_parameter("value_net.bias"), critic)
            torch.testing.assert_close(model.policy.get_parameter("log_std"), variance)
            checkpoint(model, run, "latest")
            expected_rng = torch.rand(4)
            loaded = PPO.load(run / "checkpoints/latest.zip", device="cpu")
            restore_rng(loaded)
            torch.testing.assert_close(torch.rand(4), expected_rng)
            np.testing.assert_allclose(loaded.predict(x, deterministic=True)[0], expected)

    def test_environment_and_optimizer_timers_fit_inside_an_update(self):
        import time
        import gymnasium as gym
        from stable_baselines3.common.vec_env import DummyVecEnv
        from peak_racing.train import RolloutStats, TimedVector

        class ShortRace(gym.Env):
            observation_space = gym.spaces.Box(-1., 1., (256,), dtype=np.float32)
            action_space = gym.spaces.Box(-1., 1., (2,), dtype=np.float32)

            def reset(self, *, seed=None, options=None):
                return np.zeros(256, np.float32), {}

            def step(self, action):
                time.sleep(.001)
                return (np.zeros(256, np.float32), 0., False, False,
                        dict(reward_parts=[0.] * 7, physics_steps=4, executed_action=action, end_reason=""))

        torch.set_num_threads(1)
        cfg = dict(config(), envs=1, rollout=16)
        cfg["ppo"] = dict(cfg["ppo"], n_epochs=1, batch_size=8)
        env = TimedVector(DummyVecEnv([ShortRace]))
        try:
            model = new_ppo(env, cfg, 17, "cpu", "m1_ppo")
            stats = RolloutStats(1, 1, 16)
            start = time.perf_counter()
            model.learn(16, callback=stats)
            seconds = time.perf_counter() - start
            self.assertGreater(env.step_seconds, 0.)
            self.assertGreater(model.optimizer_seconds, 0.)
            self.assertGreaterEqual(stats.rollout_seconds, env.step_seconds)
            self.assertGreaterEqual(seconds, stats.rollout_seconds + model.optimizer_seconds)
        finally:
            env.close()

    def test_state_onnx_agrees_with_ppo_for_both_input_methods(self):
        with tempfile.TemporaryDirectory() as work:
            for mode in ("keyboard", "gamepad"):
                cfg = dict(config(), input_mode=mode)
                for method, control in (("m1_ppo", "policy"), ("m3_residual_ppo", "residual")):
                    env = RacingEnv(cfg, work, control)
                    model = new_ppo(env, cfg, 11, "cpu", method)
                    shape = env.observation_space.shape
                    assert shape is not None
                    observations = np.random.default_rng(9).normal(size=(8, *shape)).astype(np.float32)
                    expected = model.predict(observations, deterministic=True)[0]
                    if control == "residual":
                        np.testing.assert_array_equal(expected, 1 if mode == "keyboard" else 0)
                    path = Path(work) / f"{method}_{mode}"
                    export_actor(model.policy, method, path, batch_id="batch_123")
                    self.assertEqual(json.loads((path / "model.json").read_text())["name"], f"batch_123_state_{mode}")
                    np.testing.assert_allclose(FrozenActor(path)(observations), expected, atol=1e-5)

    def test_visual_encoders_restore_and_export_both_input_methods(self):
        from peak_racing.scenarios import IMAGE_SHAPE
        torch.set_num_threads(1)
        images = np.random.default_rng(17).integers(0, 256, (4, *IMAGE_SHAPE), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for mode in ("keyboard", "gamepad"):
                cfg = dict(config(), observation="vision", input_mode=mode)
                env = RacingEnv(cfg, work)
                source = new_ppo(env, dict(cfg, vision_shared_encoder=True), 7, "cpu", "m0_bc")
                self.assertIsNot(source.policy.pi_features_extractor, source.policy.vf_features_extractor)
                expected = source.predict(images, deterministic=True)[0]
                for shared in (False, True):
                    learner = new_ppo(env, dict(cfg, vision_shared_encoder=shared), 11, "cpu", "m2_bc_ppo")
                    policy = learner.policy
                    copy_actor(source.policy, policy)
                    self.assertFalse(policy.optimizer.state)
                    np.testing.assert_allclose(learner.predict(images, deterministic=True)[0], expected, atol=1e-5)
                    batch = torch.as_tensor(images)
                    value, log_prob, _ = policy.evaluate_actions(batch, torch.as_tensor(expected))
                    loss = (value - 1.).square().mean() - log_prob.mean()
                    policy.optimizer.zero_grad()
                    loss.backward()
                    policy.optimizer.step()
                    optimized = learner.predict(images, deterministic=True)[0]
                    filename = root / f"{mode}_{shared}.zip"
                    learner.save(filename)
                    restored = PPO.load(filename, device="cpu")
                    self.assertEqual(restored.policy.pi_features_extractor is restored.policy.vf_features_extractor, shared)
                    self.assertTrue(restored.policy.optimizer.state)
                    np.testing.assert_allclose(restored.predict(images, deterministic=True)[0], optimized, atol=1e-5)
                    package = filename.with_suffix("")
                    export_actor(restored.policy, "m2_bc_ppo", package, batch_id="batch_123")
                    self.assertEqual(json.loads((package / "model.json").read_text())["name"],
                                     f"batch_123_vision_{mode}")
                    np.testing.assert_allclose(FrozenActor(package)(images), optimized, atol=1e-5)

    def test_demonstrations_split_by_episode(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            records = []
            for i, partition in enumerate(("train", "holdout")):
                name = f"{i}.npz"
                np.savez(path / name, obs=np.full((3, 256), i, dtype=np.float32),
                         player_input=np.zeros((3, 2), np.float32))
                records.append(dict(episode_id=i, file=name, scenario={"split": "train"}, steps=3, partition=partition))
            manifest = path / "manifest.json"
            manifest.write_text(json.dumps({"game_revision": REVISION, "input_mode": "gamepad", "episodes": records}))
            sets = load_dataset(path, "gamepad")
            np.testing.assert_array_equal(sets["train"][0], 0)
            np.testing.assert_array_equal(sets["holdout"][0], 1)
            records[-1]["episode_id"] = 0
            manifest.write_text(json.dumps({"game_revision": REVISION, "input_mode": "gamepad", "episodes": records}))
            with self.assertRaises(ValueError):
                load_dataset(path, "gamepad")

