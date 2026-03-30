from __future__ import annotations

import numpy as np

from humanoid_rl.env import DEFAULT_COMMAND, DEFAULT_COMMAND_BOUNDS, HumanoidStandEnv
from humanoid_rl.policy_interface import (
    JOINT_LIMITS_HIGH,
    JOINT_LIMITS_LOW,
    STAND_POSITIONS,
    build_policy_observation,
    normalized_action_to_joint_positions,
)


def test_reset_returns_observation_matching_space() -> None:
    env = HumanoidStandEnv(
        reset_noise_scale=0.0,
        base_xy_noise_scale=0.0,
        base_tilt_noise_scale=0.0,
        push_velocity_scale=0.0,
        max_episode_steps=10,
    )
    observation, info = env.reset(seed=0)

    assert observation.shape == env.observation_space.shape
    assert env.observation_space.contains(observation)
    assert info["step_count"] == 0
    assert info["command"] == DEFAULT_COMMAND.tolist()
    assert info["foot_contacts"] == [0.0, 0.0]
    assert info["reset_difficulty"]["base_xy_noise_scale"] == 0.0
    assert info["reset_difficulty"]["base_tilt_noise_scale"] == 0.0
    assert info["reset_difficulty"]["push_velocity_scale"] == 0.0

    env.close()


def test_reset_with_same_seed_is_deterministic() -> None:
    env = HumanoidStandEnv(reset_noise_scale=0.02, max_episode_steps=10)

    observation_a, _ = env.reset(seed=123)
    observation_b, _ = env.reset(seed=123)

    np.testing.assert_allclose(observation_a, observation_b)
    env.close()


def test_episode_truncates_at_max_steps() -> None:
    env = HumanoidStandEnv(
        reset_noise_scale=0.0,
        base_xy_noise_scale=0.0,
        base_tilt_noise_scale=0.0,
        push_velocity_scale=0.0,
        max_episode_steps=3,
    )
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
    env = HumanoidStandEnv(
        reset_noise_scale=0.0,
        base_xy_noise_scale=0.0,
        base_tilt_noise_scale=0.0,
        push_velocity_scale=0.0,
        max_episode_steps=10,
    )
    command = np.array([0.4, -0.2], dtype=np.float64)

    observation, info = env.reset(seed=0, options={"command": command})

    np.testing.assert_allclose(observation[-4:-2], command)
    assert info["command"] == command.tolist()
    env.close()


def test_reset_can_sample_command_from_bounds() -> None:
    env = HumanoidStandEnv(
        reset_noise_scale=0.0,
        base_xy_noise_scale=0.0,
        base_tilt_noise_scale=0.0,
        push_velocity_scale=0.0,
        max_episode_steps=10,
    )

    observation, info = env.reset(seed=7, options={"sample_command": True})

    command = np.asarray(info["command"])
    assert DEFAULT_COMMAND_BOUNDS["linear_x"][0] <= command[0] <= DEFAULT_COMMAND_BOUNDS["linear_x"][1]
    assert DEFAULT_COMMAND_BOUNDS["yaw_rate"][0] <= command[1] <= DEFAULT_COMMAND_BOUNDS["yaw_rate"][1]
    np.testing.assert_allclose(observation[-4:-2], command)
    env.close()


def test_reward_terms_include_command_tracking() -> None:
    env = HumanoidStandEnv(
        reset_noise_scale=0.0,
        base_xy_noise_scale=0.0,
        base_tilt_noise_scale=0.0,
        push_velocity_scale=0.0,
        max_episode_steps=10,
    )
    _, info = env.reset(seed=0, options={"command": np.array([0.1, 0.0], dtype=np.float64)})
    assert "command_tracking" in info["reward_terms"]
    assert "stability" in info["reward_terms"]
    assert "pose_regularization" in info["reward_terms"]
    env.close()


def test_observation_includes_foot_contact_channels() -> None:
    env = HumanoidStandEnv(
        reset_noise_scale=0.0,
        base_xy_noise_scale=0.0,
        base_tilt_noise_scale=0.0,
        push_velocity_scale=0.0,
        max_episode_steps=10,
    )
    observation, info = env.reset(seed=0)

    np.testing.assert_allclose(observation[-4:-2], np.asarray(info["command"]))
    np.testing.assert_allclose(observation[-2:], np.asarray(info["foot_contacts"]))
    env.close()


def test_zero_action_maps_to_nominal_stand_pose() -> None:
    np.testing.assert_allclose(
        normalized_action_to_joint_positions(np.zeros_like(STAND_POSITIONS)),
        STAND_POSITIONS,
    )


def test_action_mapping_respects_joint_limits() -> None:
    np.testing.assert_allclose(
        normalized_action_to_joint_positions(np.ones_like(STAND_POSITIONS)),
        JOINT_LIMITS_HIGH,
    )
    np.testing.assert_allclose(
        normalized_action_to_joint_positions(-np.ones_like(STAND_POSITIONS)),
        JOINT_LIMITS_LOW,
    )


def test_policy_observation_builder_matches_env_observation_shape() -> None:
    observation = build_policy_observation(
        joint_positions=np.zeros_like(STAND_POSITIONS),
        joint_velocities=np.zeros_like(STAND_POSITIONS),
        base_quaternion=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        base_angular_velocity=np.zeros(3, dtype=np.float64),
        command=np.array([0.1, -0.2], dtype=np.float64),
        foot_contacts=np.array([1.0, 0.0], dtype=np.float64),
    )
    assert observation.shape == (39,)


def test_reset_options_can_disable_new_base_and_push_noise() -> None:
    env = HumanoidStandEnv(
        reset_noise_scale=0.0,
        base_xy_noise_scale=0.05,
        base_tilt_noise_scale=0.1,
        push_velocity_scale=0.1,
        max_episode_steps=10,
    )

    observation, _ = env.reset(
        seed=0,
        options={
            "base_xy_noise_scale": 0.0,
            "base_tilt_noise_scale": 0.0,
            "push_velocity_scale": 0.0,
        },
    )

    np.testing.assert_allclose(observation[28:32], np.array([1.0, 0.0, 0.0, 0.0]))
    env.close()


def test_reset_with_base_noise_is_seed_deterministic() -> None:
    env = HumanoidStandEnv(max_episode_steps=10)
    observation_a, _ = env.reset(seed=77)
    observation_b, _ = env.reset(seed=77)

    np.testing.assert_allclose(observation_a, observation_b)
    env.close()


def test_configure_reset_distribution_updates_info() -> None:
    env = HumanoidStandEnv(max_episode_steps=10)
    env.configure_reset_distribution(
        base_xy_noise_scale=0.02,
        base_tilt_noise_scale=0.03,
        push_velocity_scale=0.04,
    )

    _, info = env.reset(seed=5)

    assert info["reset_difficulty"]["base_xy_noise_scale"] == 0.02
    assert info["reset_difficulty"]["base_tilt_noise_scale"] == 0.03
    assert info["reset_difficulty"]["push_velocity_scale"] == 0.04
    env.close()
