import numpy as np

from .env import RacingEnv
from .scenarios import Sampler, draw_scenario


def check(cfg, project, device="cpu"):
    import torch
    from .models import new_ppo
    from stable_baselines3.common.vec_env import DummyVecEnv

    if cfg["mix"]["speed"].get("flying"):
        with RacingEnv(cfg, project, "expert") as env:
            for group in ("flying", "corner"):
                scene = draw_scenario(cfg, group, 17, "train", "expert", track="meadow")
                obs, info = env.reset(options={"scenario": scene})
                assert env.observation_space.contains(obs) and info["forward_speed"] > 5
                assert info["elapsed"] == info["legal_metres"] == info["physics_steps"] == 0 and not info["lap_started"]
                for _ in range(900 if group == "corner" else 60):
                    obs, _, done, truncated, info = env.step(env.neutral_action)
                    if done or truncated:
                        break
                assert env.observation_space.contains(obs) and info["lap_started"]
                if group == "corner":
                    assert info["success"] and not info["contacts"] and info["legal_metres"] >= 100
            print("Verified rolling handover, start-line timing and clean 100 m corner.")
    if cfg.get("observation") == "vision":
        with RacingEnv(cfg, project, "expert") as env:
            scene = draw_scenario(cfg, "solo", 17, "train", "expert", track="meadow")
            first, _ = env.reset(options={"scenario": scene})
            assert env.observation_space.contains(first) and first.std() > 1
            for i in range(0, 12, 3):
                np.testing.assert_array_equal(first[i:i+3], first[:3])
            previous = first
            for _ in range(30):
                current, *_ = env.step(env.neutral_action)
                np.testing.assert_array_equal(current[:-3], previous[3:])
                previous = current
            assert not np.array_equal(first, previous)
            # Keep the player's pose and course fixed; add a car in the visible lane.
            other = scene["grid"][0].copy()
            other["control"] = "parked"
            other["along"] += 12
            scene["grid"].append(other)
            occupied, _ = env.reset(options={"scenario": scene})
            assert np.mean(occupied[-3:] != first[-3:]) > 0.001
            scene["seconds"] = 0.015
            env.reset(options={"scenario": scene})
            terminal, _, done, truncated, info = env.step(env.neutral_action)
            assert done and not truncated and info["physics_steps"] == 2 and env.observation_space.contains(terminal)
            print("Verified player camera frames, motion, visible traffic and terminal capture.")
        return
    for control, group, track in [("policy", "solo", "street_1"), ("expert", "duel", "switchback"),
                                  ("residual", "eight", "meadow")]:
        with RacingEnv(cfg, project, control) as env:
            scenario = draw_scenario(cfg, group, 17, "train", control, track=track)
            reset = lambda: env.reset(options={"scenario": scenario})
            first, _ = reset()
            np.testing.assert_array_equal(first[:72].reshape(3, 24), np.tile(first[:24], (3, 1)))
            assert env.observation_space.contains(first)
            if control == "residual":
                policy = new_ppo(env, cfg, 17, device, "m3_residual_ppo").policy
                with torch.no_grad():
                    sample = torch.as_tensor(first, device=device).unsqueeze(0)
                    action, value, log_prob = policy(sample)
                    assert action.device.type == device and all(
                        torch.isfinite(t).all().item() for t in (action, value, log_prob))
                label = {"cuda": torch.cuda.get_device_name(), "mps": "Apple GPU"}.get(device, "CPU")
                print(f"PyTorch policy forward pass: {device} ({label})")
            assert np.count_nonzero(first[168:252:12]) == len(scenario["grid"]) - 1
            action = np.array([2, 2]) if env.keyboard else np.array([0.25, 1.], dtype=np.float32)
            current = obs = first
            for _ in range(12):
                obs, reward, terminated, truncated, info = env.step(action)
                assert not (terminated or truncated) and info["physics_steps"] == 4
                np.testing.assert_allclose(obs[24:48], current[:24], atol=1e-6)
                if control != "expert":
                    raw = action - 1 if env.keyboard else action
                    scale = np.ones(2) if env.keyboard else np.asarray([0.35, 0.5])
                    expected = raw if control == "policy" else np.clip(current[256:258] + scale * raw, -1, 1)
                    np.testing.assert_allclose(info["player_input"], expected, atol=1e-6)
                np.testing.assert_allclose(reward, sum(info["reward_parts"]), atol=1e-6)
                current = obs
            first_again, _ = reset()
            np.testing.assert_array_equal(first_again[:72].reshape(3, 24), np.tile(first_again[:24], (3, 1)))
            # Stationary tyres and suspension have small contact-solver variations between grids.
            for block in (slice(0, 3), slice(6, 17), slice(20, 24)):
                np.testing.assert_allclose(first_again[block], first[block], atol=2e-3)
            np.testing.assert_allclose(first_again[3:6], first[3:6], atol=0.025 / 3)  # rad/s, scaled by 3
            np.testing.assert_allclose(first_again[17:19], first[17:19], atol=0.01 / 0.5)  # radians
            np.testing.assert_allclose(first_again[19], first[19], atol=0.01)  # longitudinal slip / 2
            scenario["seconds"] = 0.015
            reset()
            _, _, terminated, truncated, info = env.step(action)
            assert terminated and not truncated and info["end_reason"] == "deadline" and info["physics_steps"] == 2
            print(f"{control}: {track}, {len(scenario['grid'])} car(s), {len(obs)} observations")
    with RacingEnv(cfg, project) as env:
        scenario = draw_scenario(cfg, "solo", 17, "train", "policy", track="meadow")
        for ticks in range(1, 5):
            # The deadline returns the actual last substep, so this probes all four held-input ticks.
            scenario["seconds"] = (ticks - 0.5) / 120
            env.reset(options={"scenario": scenario})
            action = np.array([2, 2]) if env.keyboard else np.array([0.3, 0.5], np.float32)
            _, _, terminated, _, info = env.step(action)
            assert terminated and info["physics_steps"] == ticks
            expected = [ticks * 2.5 / 120, 1] if env.keyboard else [0.3, 0.25]
            np.testing.assert_allclose(info["executed_action"], expected, atol=1e-6)
        scenario["seconds"] = 5
        env.reset(options={"scenario": scenario})
        if env.keyboard:
            env.step(np.array([2, 2]))
            _, _, _, _, info = env.step(np.array([1, 1]))
            np.testing.assert_allclose(info["executed_action"], [0, 0], atol=1e-6)
        env.reset(options={"scenario": scenario})
        brake = np.array([1, 0]) if env.keyboard else np.array([0., -1.], np.float32)
        _, _, _, _, info = env.step(brake)
        assert info["drive_direction"] == -1 or info["executed_action"][1] > 0  # reverse requested or engaged
    sampler = Sampler(cfg, 23, ["basic", "basic"], [1, 100])
    vec = DummyVecEnv([lambda: RacingEnv(cfg, project, sampler=sampler)])
    try:
        vec.reset()
        new, _, done, info = vec.step(np.array([[1, 2]]) if cfg["input_mode"] == "keyboard" else np.array([[0, 1]], dtype=np.float32))
        assert done[0] and info[0]["TimeLimit.truncated"]
        terminal = np.asarray(info[0]["terminal_observation"])
        observations = np.asarray(new)
        assert float(terminal[21]) == 1 and float(observations[0, 21]) == 0
    finally:
        vec.close()
    print("Godot stepping, terminal observations and reset passed.")

