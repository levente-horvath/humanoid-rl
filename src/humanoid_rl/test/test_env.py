from __future__ import annotations

import numpy as np

from humanoid_rl.env import DEFAULT_COMMAND, HumanoidStandEnv


def test_reset_returns_observation_matching_space() -> None:
    env = HumanoidStandEnv(reset_noise_scale=0.0, max_episode_steps=10)
    observation, info = env.reset(seed=0)

    assert observation.shape == env.observation_space.shape
    assert env.observation_space.contains(observation)
    assert info["step_count"] == 0
    assert info["command"] == DEFAULT_COMMAND.tolist()

    env.close()


def test_reset_with_same_seed_is_deterministic() -> None:
    env = HumanoidStandEnv(reset_noise_scale=0.02, max_episode_steps=10)

    observation_a, _ = env.reset(seed=123)
    observation_b, _ = env.reset(seed=123)

    np.testing.assert_allclose(observation_a, observation_b)
    env.close()


def test_episode_truncates_at_max_steps() -> None:
    env = HumanoidStandEnv(reset_noise_scale=0.0, max_episode_steps=3)
    env.reset(seed=0)

    terminated = False
    truncated = False
    info = {}
    for _ in range(3):
        _, _, terminated, truncated, info = env.step(np.zeros(env.action_space.shape))

    assert terminated is False
    assert truncated is True
    assert info["step_count"] == 3
    env.close()


def test_reset_accepts_command_override() -> None:
    env = HumanoidStandEnv(reset_noise_scale=0.0, max_episode_steps=10)
    command = np.array([0.4, -0.2], dtype=np.float64)

    observation, info = env.reset(seed=0, options={"command": command})

    np.testing.assert_allclose(observation[-2:], command)
    assert info["command"] == command.tolist()
    env.close()
