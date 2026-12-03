import numpy as np

from .env import RacingEnv
from .scenarios import Sampler, draw_scenario


def check(cfg, project):
    from stable_baselines3.common.vec_env import DummyVecEnv

    for control, group, track in [("policy", "solo", "street_1"), ("expert", "duel", "switchback"),
                                  ("residual", "eight", "meadow")]:
        with RacingEnv(cfg, project, control) as env:
            scenario = draw_scenario(cfg, group, 17, "train", control, track=track)
            reset = lambda: env.reset(options={"scenario": scenario})
            first, _ = reset()
            np.testing.assert_array_equal(first[:24], first[48:72])
            assert env.observation_space.contains(first)
            assert np.count_nonzero(first[168:252:12]) == len(scenario["grid"]) - 1
            action = np.array([0.25, 1.], dtype=np.float32)
            current = first
            for _ in range(12):
                obs, reward, terminated, truncated, info = env.step(action)
                assert not (terminated or truncated) and info["physics_steps"] == 4
                np.testing.assert_allclose(obs[24:48], current[:24], atol=1e-6)
                if control != "expert":
                    expected = action if control == "policy" else np.clip(current[256:258] + [0.35, 0.5] * action, -1, 1)
                    np.testing.assert_allclose(info["executed_action"], expected, atol=1e-6)
                np.testing.assert_allclose(reward, sum(info["reward_parts"]), atol=1e-6)
                current = obs
            first_again, _ = reset()
            np.testing.assert_allclose(first_again[:72], first[:72], atol=2e-3)
            scenario["seconds"] = 0.015
            reset()
            _, _, terminated, truncated, info = env.step(action)
            assert terminated and not truncated and info["end_reason"] == "deadline" and info["physics_steps"] == 2
            print(f"{control}: {track}, {len(scenario['grid'])} car(s), {len(obs)} observations")
    sampler = Sampler(cfg, 23, ["basic", "speed"], [1, 100])
    vec = DummyVecEnv([lambda: RacingEnv(cfg, project, sampler=sampler)])
    try:
        vec.reset()
        new, _, done, info = vec.step(np.array([[0, 1]], dtype=np.float32))
        assert done[0] and info[0]["TimeLimit.truncated"]
        terminal = info[0]["terminal_observation"]
        assert terminal[21] == 1 and new[0, 21] == 0
    finally:
        vec.close()
    print("Godot stepping, terminal observations and reset passed.")

