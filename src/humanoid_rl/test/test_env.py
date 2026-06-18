from __future__ import annotations

import numpy as np
import pytest

from humanoid_rl.env import (
    DEFAULT_COMMAND,
    DEFAULT_COMMAND_BOUNDS,
    MAX_LATERAL_DISPLACEMENT,
    MIN_TORSO_HEIGHT,
    MIN_UPRIGHT_COSINE,
    NOMINAL_TORSO_HEIGHT,
    HumanoidStandEnv,
)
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
    assert info["foot_contacts"] == [1.0, 1.0]

    env.close()


def test_render_rate_matches_simulation_step() -> None:
    env = HumanoidStandEnv(frame_skip=5, max_episode_steps=2)

    assert env.metadata["render_fps"] == 100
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

    np.testing.assert_allclose(observation[-5:-3], command)
    assert info["command"] == command.tolist()
    env.close()


def test_command_override_persists_across_plain_resets() -> None:
    env = HumanoidStandEnv(
        reset_noise_scale=0.0,
        base_xy_noise_scale=0.0,
        base_tilt_noise_scale=0.0,
        push_velocity_scale=0.0,
        max_episode_steps=10,
    )
    command = np.array([0.15, -0.1], dtype=np.float64)

    env.reset(seed=0, options={"command": command})
    observation, info = env.reset(seed=1)

    np.testing.assert_allclose(observation[-5:-3], command)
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
    np.testing.assert_allclose(observation[-5:-3], command)
    env.close()


def test_sample_command_mode_persists_across_plain_resets() -> None:
    env = HumanoidStandEnv(
        reset_noise_scale=0.0,
        base_xy_noise_scale=0.0,
        base_tilt_noise_scale=0.0,
        push_velocity_scale=0.0,
        max_episode_steps=10,
    )

    env.reset(seed=7, options={"sample_command": True})
    observation, info = env.reset(seed=8)

    command = np.asarray(info["command"])
    assert DEFAULT_COMMAND_BOUNDS["linear_x"][0] <= command[0] <= DEFAULT_COMMAND_BOUNDS["linear_x"][1]
    assert DEFAULT_COMMAND_BOUNDS["yaw_rate"][0] <= command[1] <= DEFAULT_COMMAND_BOUNDS["yaw_rate"][1]
    np.testing.assert_allclose(observation[-5:-3], command)
    assert info["command"] != DEFAULT_COMMAND.tolist()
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
    assert "forward_progress" in info["reward_terms"]
    assert "gait_balance" in info["reward_terms"]
    assert "pose_regularization" in info["reward_terms"]
    assert "action_smoothness_cost" in info["reward_terms"]
    env.close()


def test_observation_contains_command_activation_and_gait_clock() -> None:
    env = HumanoidStandEnv(
        reset_noise_scale=0.0,
        base_xy_noise_scale=0.0,
        base_tilt_noise_scale=0.0,
        push_velocity_scale=0.0,
        max_episode_steps=10,
    )
    observation, info = env.reset(seed=0)

    np.testing.assert_allclose(observation[-5:-3], np.asarray(info["command"]))
    assert observation[-3] == 0.0
    np.testing.assert_allclose(observation[-2:], np.array([0.0, 1.0]))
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


def test_sagittal_action_ratio_preserves_reference_pitch_targets() -> None:
    env = HumanoidStandEnv(
        reset_noise_scale=0.0,
        base_xy_noise_scale=0.0,
        base_tilt_noise_scale=0.0,
        push_velocity_scale=0.0,
        action_blend=0.0,
        action_scale=0.1,
        sagittal_action_ratio=0.0,
        gait_startup_steps=0,
        gait_startup_max_steps=0,
        gait_startup_ramp_steps=0,
        max_episode_steps=2,
    )
    env.reset(seed=0, options={"command": np.array([0.03, 0.0])})
    action = np.ones(env.action_space.shape)
    env._update_gait_startup()
    reference = STAND_POSITIONS + env._gait_reference_offsets()

    env.step(action)

    np.testing.assert_allclose(env.data.ctrl[[1, 2, 3, 6, 7, 8]], reference[[1, 2, 3, 6, 7, 8]])
    assert env.data.ctrl[0] > reference[0]
    with pytest.raises(ValueError, match="sagittal_action_ratio"):
        HumanoidStandEnv(sagittal_action_ratio=1.1)
    env.close()
    np.testing.assert_allclose(
        normalized_action_to_joint_positions(-np.ones_like(STAND_POSITIONS)),
        JOINT_LIMITS_LOW,
    )


def test_structured_action_mode_uses_six_residual_coordinates() -> None:
    env = HumanoidStandEnv(action_mode="structured", max_episode_steps=2)

    assert env.action_space.shape == (6,)
    with pytest.raises(ValueError, match="action_mode"):
        HumanoidStandEnv(action_mode="unsupported")
    env.close()


def test_recovery_action_mode_adds_independent_lateral_foot_trims() -> None:
    env = HumanoidStandEnv(
        action_mode="recovery",
        action_scale=0.1,
        action_blend=0.0,
        gait_startup_steps=0,
        gait_startup_max_steps=0,
        gait_startup_ramp_steps=0,
        max_episode_steps=2,
    )
    env.reset(seed=0, options={"command": np.array([0.03, 0.0])})
    env._update_gait_startup()
    reference = STAND_POSITIONS + env._gait_reference_offsets()
    action = np.zeros(env.action_space.shape)
    action[4] = 1.0

    env.step(action)

    assert env.action_space.shape == (8,)
    np.testing.assert_allclose(
        env.data.ctrl[[0, 4]] - reference[[0, 4]],
        np.array([0.012, -0.012]),
    )
    np.testing.assert_allclose(env.data.ctrl[[5, 9]], reference[[5, 9]])
    env.close()


def test_zero_recovery_action_reproduces_gait_reference() -> None:
    env = HumanoidStandEnv(
        action_mode="recovery",
        action_blend=0.0,
        gait_startup_steps=0,
        gait_startup_max_steps=0,
        gait_startup_ramp_steps=0,
        max_episode_steps=2,
    )
    env.reset(seed=0, options={"command": np.array([0.03, 0.0])})
    env._update_gait_startup()
    reference = STAND_POSITIONS + env._gait_reference_offsets()

    env.step(np.zeros(env.action_space.shape))

    np.testing.assert_allclose(env.data.ctrl, reference)
    env.close()


def test_zero_structured_action_reproduces_gait_reference() -> None:
    env = HumanoidStandEnv(
        action_mode="structured",
        reset_noise_scale=0.0,
        base_xy_noise_scale=0.0,
        base_tilt_noise_scale=0.0,
        push_velocity_scale=0.0,
        action_blend=0.0,
        gait_startup_steps=0,
        gait_startup_max_steps=0,
        gait_startup_ramp_steps=0,
        max_episode_steps=2,
    )
    env.reset(seed=0, options={"command": np.array([0.03, 0.0])})
    env._update_gait_startup()
    reference = STAND_POSITIONS + env._gait_reference_offsets()

    env.step(np.zeros(env.action_space.shape))

    np.testing.assert_allclose(env.data.ctrl, reference)
    env.close()


def test_structured_balance_residual_coordinates_hip_and_ankle_roll() -> None:
    env = HumanoidStandEnv(
        action_mode="structured",
        action_scale=0.1,
        action_blend=0.0,
        gait_startup_steps=0,
        gait_startup_max_steps=0,
        gait_startup_ramp_steps=0,
        max_episode_steps=2,
    )
    env.reset(seed=0, options={"command": np.array([0.03, 0.0])})
    env._update_gait_startup()
    reference = STAND_POSITIONS + env._gait_reference_offsets()
    action = np.zeros(env.action_space.shape)
    action[4] = 1.0

    env.step(action)

    np.testing.assert_allclose(
        env.data.ctrl[[0, 5]] - reference[[0, 5]],
        np.array([0.005, 0.005]),
    )
    np.testing.assert_allclose(
        env.data.ctrl[[4, 9]] - reference[[4, 9]],
        np.array([-0.005, -0.005]),
    )
    env.close()


def test_policy_observation_builder_matches_env_observation_shape() -> None:
    observation = build_policy_observation(
        joint_positions=np.zeros_like(STAND_POSITIONS),
        joint_velocities=np.zeros_like(STAND_POSITIONS),
        base_quaternion=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        base_linear_velocity=np.array([0.1, -0.2, 0.3], dtype=np.float64),
        filtered_forward_velocity=0.08,
        base_angular_velocity=np.zeros(3, dtype=np.float64),
        base_position_offset=np.array([0.4, -0.5], dtype=np.float64),
        foot_positions=np.arange(6, dtype=np.float64),
        foot_contacts=np.array([1.0, 0.0], dtype=np.float64),
        command=np.array([0.1, -0.2], dtype=np.float64),
        gait_activation=0.5,
        gait_clock=np.array([0.0, 1.0], dtype=np.float64),
    )
    assert observation.shape == (54,)
    np.testing.assert_allclose(observation[32:35], np.array([0.1, -0.2, 0.3]))
    assert observation[35] == 0.08
    np.testing.assert_allclose(observation[39:41], np.array([0.4, -0.5]))
    np.testing.assert_allclose(observation[41:47], np.arange(6, dtype=np.float64))
    np.testing.assert_allclose(observation[47:49], np.array([1.0, 0.0]))
    assert observation[-3] == 0.5
    np.testing.assert_allclose(observation[-2:], np.array([0.0, 1.0]))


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


def test_clean_reset_starts_with_feet_on_floor() -> None:
    env = HumanoidStandEnv(
        reset_noise_scale=0.0,
        base_xy_noise_scale=0.0,
        base_tilt_noise_scale=0.0,
        push_velocity_scale=0.0,
        max_episode_steps=10,
    )

    _, info = env.reset(seed=0)

    assert info["foot_contacts"] == [1.0, 1.0]
    assert info["torso_height"] == NOMINAL_TORSO_HEIGHT
    env.close()


def test_reset_options_can_disable_joint_pose_noise() -> None:
    env = HumanoidStandEnv(reset_noise_scale=0.05, max_episode_steps=10)

    observation, _ = env.reset(seed=0, options={"reset_noise_scale": 0.0})

    np.testing.assert_allclose(observation[:14], STAND_POSITIONS)
    env.close()


def test_action_blend_smooths_initial_targets() -> None:
    env = HumanoidStandEnv(
        reset_noise_scale=0.0,
        base_xy_noise_scale=0.0,
        base_tilt_noise_scale=0.0,
        push_velocity_scale=0.0,
        action_blend=0.25,
        max_episode_steps=10,
    )
    env.reset(seed=0)

    desired_targets = normalized_action_to_joint_positions(0.25 * np.ones_like(STAND_POSITIONS))
    env.step(np.ones(env.action_space.shape))

    expected_targets = STAND_POSITIONS + 0.25 * (desired_targets - STAND_POSITIONS)
    np.testing.assert_allclose(env.data.ctrl, expected_targets, atol=1e-12)
    env.close()


def test_action_scale_limits_joint_target_authority() -> None:
    env = HumanoidStandEnv(
        reset_noise_scale=0.0,
        base_xy_noise_scale=0.0,
        base_tilt_noise_scale=0.0,
        push_velocity_scale=0.0,
        action_blend=1.0,
        action_scale=0.1,
        max_episode_steps=10,
    )
    env.reset(seed=0)

    env.step(np.ones(env.action_space.shape))

    expected_targets = normalized_action_to_joint_positions(0.1 * np.ones_like(STAND_POSITIONS))
    np.testing.assert_allclose(env.data.ctrl, expected_targets, atol=1e-12)
    env.close()


def test_reset_with_base_noise_is_seed_deterministic() -> None:
    env = HumanoidStandEnv(max_episode_steps=10)
    observation_a, _ = env.reset(seed=77)
    observation_b, _ = env.reset(seed=77)

    np.testing.assert_allclose(observation_a, observation_b)
    env.close()


def test_timed_disturbance_applies_horizontal_force_for_configured_duration() -> None:
    env = HumanoidStandEnv(
        reset_noise_scale=0.0,
        base_xy_noise_scale=0.0,
        base_tilt_noise_scale=0.0,
        push_velocity_scale=0.0,
        disturbance_force_scale=20.0,
        disturbance_interval_steps=3,
        disturbance_duration_steps=2,
        max_episode_steps=10,
    )
    env.reset(seed=4)

    _, _, _, _, info_1 = env.step(np.zeros(env.action_space.shape))
    _, _, _, _, info_2 = env.step(np.zeros(env.action_space.shape))
    _, _, _, _, info_3 = env.step(np.zeros(env.action_space.shape))
    _, _, _, _, info_4 = env.step(np.zeros(env.action_space.shape))
    _, _, _, _, info_5 = env.step(np.zeros(env.action_space.shape))

    assert info_1["disturbance_count"] == 0
    assert info_2["disturbance_count"] == 0
    assert info_3["disturbance_count"] == 1
    assert info_4["disturbance_count"] == 1
    assert info_5["disturbance_count"] == 1
    force_3 = np.asarray(info_3["applied_disturbance_force"])
    force_4 = np.asarray(info_4["applied_disturbance_force"])
    np.testing.assert_allclose(force_3, force_4)
    assert 10.0 <= np.linalg.norm(force_3) <= 20.0
    assert force_3[2] == 0.0
    np.testing.assert_allclose(info_5["applied_disturbance_force"], np.zeros(3))
    env.close()


def test_timed_disturbance_is_seed_deterministic() -> None:
    env = HumanoidStandEnv(
        disturbance_force_scale=15.0,
        disturbance_interval_steps=1,
        max_episode_steps=2,
    )

    env.reset(seed=9)
    _, _, _, _, info_a = env.step(np.zeros(env.action_space.shape))
    env.reset(seed=9)
    _, _, _, _, info_b = env.step(np.zeros(env.action_space.shape))

    np.testing.assert_allclose(
        info_a["applied_disturbance_force"],
        info_b["applied_disturbance_force"],
    )
    env.close()


def test_disturbance_start_step_can_schedule_one_recovery_pulse() -> None:
    env = HumanoidStandEnv(
        disturbance_force_scale=15.0,
        disturbance_start_step=2,
        disturbance_interval_steps=0,
        disturbance_duration_steps=1,
        max_episode_steps=4,
    )
    env.reset(seed=9)

    disturbance_counts = []
    applied_forces = []
    for _ in range(4):
        _, _, _, _, info = env.step(np.zeros(env.action_space.shape))
        disturbance_counts.append(info["disturbance_count"])
        applied_forces.append(np.linalg.norm(info["applied_disturbance_force"]))

    assert disturbance_counts == [0, 1, 1, 1]
    assert applied_forces[0] == 0.0
    assert applied_forces[1] > 0.0
    assert applied_forces[2:] == [0.0, 0.0]
    with pytest.raises(ValueError, match="disturbance_start_step"):
        HumanoidStandEnv(disturbance_start_step=0)
    env.close()


def test_disturbance_force_scale_can_be_updated_for_training_curriculum() -> None:
    env = HumanoidStandEnv(disturbance_force_scale=0.0, max_episode_steps=2)

    env.set_disturbance_force_scale(25.0)

    assert env.disturbance_force_scale == 25.0
    with np.testing.assert_raises_regex(ValueError, "non-negative"):
        env.set_disturbance_force_scale(-1.0)
    env.close()


def test_forward_command_reward_prefers_tracking_over_standing_or_wrong_way_motion() -> None:
    env = HumanoidStandEnv(
        reset_noise_scale=0.0,
        base_xy_noise_scale=0.0,
        base_tilt_noise_scale=0.0,
        push_velocity_scale=0.0,
        max_episode_steps=2,
    )
    action = np.zeros(env.action_space.shape)
    env.reset(seed=0, options={"command": np.array([0.1, 0.0])})

    env.data.qvel[0] = 0.0
    env._filtered_forward_velocity = 0.0
    standing = env._reward_terms(action)
    env.data.qvel[0] = 0.1
    env._filtered_forward_velocity = 0.1
    tracking = env._reward_terms(action)
    env.data.qvel[0] = -0.1
    env._filtered_forward_velocity = -0.1
    wrong_way = env._reward_terms(action)
    env.data.qvel[0] = 0.5
    env._filtered_forward_velocity = 0.5
    overspeed = env._reward_terms(action)

    assert tracking.command_tracking > standing.command_tracking
    assert tracking.forward_progress == 3.0
    assert standing.forward_progress == 0.0
    assert wrong_way.forward_progress == -3.0
    assert overspeed.forward_progress == tracking.forward_progress
    assert overspeed.command_tracking < tracking.command_tracking
    assert overspeed.total < tracking.total
    assert tracking.total > standing.total > wrong_way.total
    env.close()


def test_low_speed_tracking_reward_matches_evaluation_tolerance() -> None:
    env = HumanoidStandEnv(
        reset_noise_scale=0.0,
        base_xy_noise_scale=0.0,
        base_tilt_noise_scale=0.0,
        push_velocity_scale=0.0,
        max_episode_steps=2,
    )
    action = np.zeros(env.action_space.shape)
    env.reset(seed=0, options={"command": np.array([0.03, 0.0])})

    env.data.qvel[0] = 0.03
    env._filtered_forward_velocity = 0.03
    tracking = env._reward_terms(action)
    env.data.qvel[0] = 0.015
    env._filtered_forward_velocity = 0.015
    tolerance_edge = env._reward_terms(action)
    env.data.qvel[0] = 0.0
    env._filtered_forward_velocity = 0.0
    standing = env._reward_terms(action)

    assert tracking.command_tracking == pytest.approx(0.5)
    assert tolerance_edge.command_tracking == pytest.approx(0.5 * np.exp(-1.0))
    assert standing.command_tracking < 0.01
    env.close()


def test_command_velocity_filter_is_independent_of_gait_period() -> None:
    slow_gait = HumanoidStandEnv(
        gait_period=1.0,
        max_episode_steps=2,
    )
    fast_gait = HumanoidStandEnv(
        gait_period=0.5,
        max_episode_steps=2,
    )
    command = np.array([0.03, 0.0])
    slow_gait.reset(seed=0, options={"command": command})
    fast_gait.reset(seed=0, options={"command": command})
    slow_gait.data.qvel[0] = 0.1
    fast_gait.data.qvel[0] = 0.1

    slow_gait.step(np.zeros(slow_gait.action_space.shape))
    fast_gait.step(np.zeros(fast_gait.action_space.shape))

    assert slow_gait._filtered_forward_velocity == pytest.approx(
        fast_gait._filtered_forward_velocity
    )
    slow_gait.close()
    fast_gait.close()


def test_moving_gait_reward_rejects_double_support_and_wrong_support_side() -> None:
    env = HumanoidStandEnv(max_episode_steps=2)
    env.reset(seed=0, options={"command": np.array([0.1, 0.0])})
    action = np.zeros(env.action_space.shape)

    env._foot_contacts = lambda: np.array([1.0, 1.0])
    double_support = env._reward_terms(action)
    env._foot_contacts = lambda: np.array([0.0, 1.0])
    wrong_support = env._reward_terms(action)
    env._foot_contacts = lambda: np.array([1.0, 0.0])
    desired_support = env._reward_terms(action)

    assert double_support.gait_balance == 0.0
    assert wrong_support.gait_balance == 0.0
    assert desired_support.gait_balance >= 0.5
    env.close()


def test_fall_thresholds_reject_deep_crouch_and_large_tilt() -> None:
    assert MIN_TORSO_HEIGHT == 0.70
    assert MIN_UPRIGHT_COSINE == 0.60


def test_fallen_state_has_explicit_reward_cost() -> None:
    env = HumanoidStandEnv(max_episode_steps=2)
    env.reset(seed=0)
    env.data.qpos[2] = MIN_TORSO_HEIGHT - 0.01
    action = np.zeros(env.action_space.shape)

    terms = env._reward_terms(action)

    assert terms.fall_cost == 50.0
    env.close()


def test_reward_scale_changes_return_without_hiding_reward_terms() -> None:
    env = HumanoidStandEnv(reward_scale=0.1, max_episode_steps=2)
    env.reset(seed=0)

    _, reward, _, _, info = env.step(np.zeros(env.action_space.shape))

    terms = info["reward_terms"]
    expected_unscaled = (
        sum(
            value
            for name, value in terms.items()
            if name
            not in {
                "control_cost",
                "action_smoothness_cost",
                "lateral_drift_cost",
                "fall_cost",
            }
        )
        - terms["control_cost"]
        - terms["action_smoothness_cost"]
        - terms["lateral_drift_cost"]
        - terms["fall_cost"]
    )
    assert reward == pytest.approx(0.1 * expected_unscaled)
    env.close()


def test_recovery_progress_rewards_reducing_balance_error() -> None:
    env = HumanoidStandEnv(recovery_progress_weight=2.0, max_episode_steps=2)
    env.reset(seed=0)
    action = np.zeros(env.action_space.shape)

    env._previous_recovery_error = env._recovery_error() + 0.005
    improving = env._reward_terms(action).recovery_progress
    env._previous_recovery_error = env._recovery_error() - 0.005
    worsening = env._reward_terms(action).recovery_progress

    expected = 2.0 * np.tanh(0.005 / 0.05)
    assert improving == pytest.approx(expected)
    assert worsening == pytest.approx(-expected)
    with pytest.raises(ValueError, match="recovery_progress_weight"):
        HumanoidStandEnv(recovery_progress_weight=-0.1)
    env.close()


def test_large_lateral_drift_terminates_and_is_penalized() -> None:
    env = HumanoidStandEnv(max_episode_steps=2)
    env.reset(seed=0)
    env.data.qpos[1] = env._episode_start_xy[1] + MAX_LATERAL_DISPLACEMENT + 0.01

    _, _, terminated, _, info = env.step(np.zeros(env.action_space.shape))

    assert terminated is True
    assert info["reward_terms"]["lateral_drift_cost"] > 0.0
    assert info["reward_terms"]["fall_cost"] == 50.0
    env.close()


def test_reset_randomization_can_be_updated_for_curriculum() -> None:
    env = HumanoidStandEnv(max_episode_steps=2)

    env.set_reset_randomization(
        joint_position=0.01,
        base_position=0.02,
        base_tilt=0.03,
        push_velocity=0.04,
    )

    assert env.reset_noise_scale == 0.01
    assert env.base_xy_noise_scale == 0.02
    assert env.base_tilt_noise_scale == 0.03
    assert env.push_velocity_scale == 0.04
    with pytest.raises(ValueError, match="reset randomization"):
        env.set_reset_randomization(
            joint_position=-0.01,
            base_position=0.0,
            base_tilt=0.0,
            push_velocity=0.0,
        )
    env.close()


def test_fixed_command_update_persists_across_resets() -> None:
    env = HumanoidStandEnv(max_episode_steps=2)

    env.set_fixed_command(linear_x=0.02, yaw_rate=-0.1)
    _, info = env.reset(seed=0)

    np.testing.assert_allclose(info["command"], np.array([0.02, -0.1]))
    with pytest.raises(ValueError, match="fixed command"):
        env.set_fixed_command(linear_x=np.inf, yaw_rate=0.0)
    env.close()


def test_sagittal_action_ratio_can_be_updated_for_curriculum() -> None:
    env = HumanoidStandEnv(max_episode_steps=2)

    env.set_sagittal_action_ratio(0.25)

    assert env.sagittal_action_ratio == 0.25
    with pytest.raises(ValueError, match="sagittal action ratio"):
        env.set_sagittal_action_ratio(-0.1)
    env.close()


def test_action_scale_can_be_updated_for_curriculum() -> None:
    env = HumanoidStandEnv(max_episode_steps=2)

    env.set_action_scale(0.1)

    assert env.action_scale == 0.1
    with pytest.raises(ValueError, match="action scale"):
        env.set_action_scale(1.1)
    env.close()


def test_gait_clock_advances_at_configured_period() -> None:
    env = HumanoidStandEnv(
        reset_noise_scale=0.0,
        base_xy_noise_scale=0.0,
        base_tilt_noise_scale=0.0,
        push_velocity_scale=0.0,
        gait_period=1.0,
        max_episode_steps=2,
    )
    observation, info = env.reset(seed=0)
    np.testing.assert_allclose(observation[-2:], np.array([0.0, 1.0]))
    assert info["gait_phase"] == 0.0

    observation, _, _, _, info = env.step(np.zeros(env.action_space.shape))

    expected_phase = 2.0 * np.pi * env.model.opt.timestep * env.frame_skip
    assert info["gait_phase"] == pytest.approx(expected_phase)
    np.testing.assert_allclose(
        observation[-2:],
        np.array([np.sin(expected_phase), np.cos(expected_phase)]),
    )
    env.close()


def test_forward_command_adds_alternating_reference_targets() -> None:
    env = HumanoidStandEnv(
        reset_noise_scale=0.0,
        base_xy_noise_scale=0.0,
        base_tilt_noise_scale=0.0,
        push_velocity_scale=0.0,
        action_blend=1.0,
        max_episode_steps=2,
    )
    env.reset(seed=0, options={"command": np.array([0.06, 0.0])})
    env._gait_phase = 0.5 * np.pi
    env._gait_engagement_step = 0
    env._step_count = env.gait_startup_ramp_steps

    env.step(np.zeros(env.action_space.shape))

    assert env.data.ctrl[1] > STAND_POSITIONS[1]
    assert env.data.ctrl[6] < STAND_POSITIONS[6]
    assert env.data.ctrl[7] > STAND_POSITIONS[7]
    assert env.data.ctrl[8] < STAND_POSITIONS[8]
    assert env.data.ctrl[10] == STAND_POSITIONS[10]
    assert env.data.ctrl[12] == STAND_POSITIONS[12]
    env.close()


def test_low_speed_command_uses_full_stable_gait_reference() -> None:
    env = HumanoidStandEnv(gait_forward_velocity_kp=0.0, max_episode_steps=2)
    env.reset(seed=0, options={"command": np.array([0.01, 0.0])})
    env._gait_phase = np.pi / 2.0
    env._gait_engagement_step = 0
    env._step_count = env.gait_startup_ramp_steps

    low_speed_offsets = env._gait_reference_offsets()
    env.command[0] = 0.06
    full_speed_offsets = env._gait_reference_offsets()

    np.testing.assert_allclose(low_speed_offsets, full_speed_offsets)
    env.close()


def test_clean_reset_does_not_inject_command_motion() -> None:
    env = HumanoidStandEnv(
        reset_noise_scale=0.0,
        base_xy_noise_scale=0.0,
        base_tilt_noise_scale=0.0,
        push_velocity_scale=0.0,
    )

    env.reset(seed=0, options={"command": np.array([0.06, 0.0])})

    np.testing.assert_allclose(env.data.qpos[3:7], np.array([1.0, 0.0, 0.0, 0.0]))
    np.testing.assert_allclose(env.data.qvel[:6], np.zeros(6))
    env.close()


def test_zero_residual_gait_moves_forward_from_neutral_reset() -> None:
    env = HumanoidStandEnv(
        reset_noise_scale=0.0,
        base_xy_noise_scale=0.0,
        base_tilt_noise_scale=0.0,
        push_velocity_scale=0.0,
        max_episode_steps=1_000,
    )
    env.reset(seed=0, options={"command": np.array([0.03, 0.0])})

    terminated = False
    truncated = False
    while not terminated and not truncated:
        _, _, terminated, truncated, info = env.step(np.zeros(env.action_space.shape))

    assert terminated is False
    assert info["forward_distance"] > 0.12
    assert info["lateral_displacement"] < 0.05
    env.close()


def test_foot_space_gait_parameters_are_configurable() -> None:
    env = HumanoidStandEnv(
        gait_step_length=0.1,
        gait_step_height=0.05,
        gait_stance_roll=0.0,
        gait_lateral_amplitude=0.0,
        gait_lateral_kp=0.0,
        gait_lateral_kd=0.0,
        gait_forward_lean=0.0,
        gait_forward_velocity_kp=0.0,
        gait_arm_amplitude=0.0,
        max_episode_steps=2,
    )
    env.reset(seed=0, options={"command": np.array([0.06, 0.0])})
    env._gait_phase = 0.5 * np.pi
    env._gait_engagement_step = 0
    env._step_count = env.gait_startup_ramp_steps

    offsets = env._gait_reference_offsets()

    np.testing.assert_allclose(offsets[[0, 1, 2, 3, 5]], np.zeros(5), atol=1e-12)
    assert offsets[6] < 0.0
    assert offsets[7] > 0.0
    assert offsets[8] < 0.0
    assert offsets[10] == 0.0
    assert offsets[12] == 0.0
    env.close()


def test_gait_stance_roll_widens_hips_and_counter_rolls_ankles() -> None:
    env = HumanoidStandEnv(
        gait_step_length=0.0,
        gait_step_height=0.0,
        gait_stance_roll=0.04,
        gait_lateral_amplitude=0.0,
        gait_lateral_kp=0.0,
        gait_lateral_kd=0.0,
        gait_forward_lean=0.0,
        max_episode_steps=2,
    )
    env.reset(seed=0, options={"command": np.array([0.06, 0.0])})

    offsets = env._gait_reference_offsets()

    np.testing.assert_allclose(offsets[[0, 4, 5, 9]], [0.04, -0.04, -0.04, 0.04])
    env.close()


def test_foot_space_gait_rejects_negative_step_dimensions() -> None:
    with pytest.raises(ValueError, match="gait reference amplitudes"):
        HumanoidStandEnv(gait_step_length=-0.01)
    with pytest.raises(ValueError, match="gait reference amplitudes"):
        HumanoidStandEnv(gait_step_height=-0.01)
    with pytest.raises(ValueError, match="gait reference amplitudes"):
        HumanoidStandEnv(gait_stance_roll=-0.01)
    with pytest.raises(ValueError, match="gait reference amplitudes"):
        HumanoidStandEnv(gait_forward_lean=-0.01)
    with pytest.raises(ValueError, match="gait reference amplitudes"):
        HumanoidStandEnv(gait_forward_velocity_kp=-0.01)


def test_forward_lean_reverses_with_command_direction() -> None:
    env = HumanoidStandEnv(
        gait_step_length=0.0,
        gait_step_height=0.0,
        gait_stance_roll=0.0,
        gait_lateral_amplitude=0.0,
        gait_lateral_kp=0.0,
        gait_lateral_kd=0.0,
        gait_forward_lean=0.01,
        gait_forward_velocity_kp=0.0,
        max_episode_steps=2,
    )
    env.reset(seed=0, options={"command": np.array([0.06, 0.0])})
    env._gait_engagement_step = 0
    env._step_count = env.gait_startup_ramp_steps
    forward_offsets = env._gait_reference_offsets()
    env.command[0] = -0.06
    reverse_offsets = env._gait_reference_offsets()

    np.testing.assert_allclose(forward_offsets[[1, 6]], np.full(2, 0.01))
    np.testing.assert_allclose(forward_offsets[[3, 8]], np.full(2, -0.01))
    np.testing.assert_allclose(reverse_offsets, -forward_offsets, atol=1e-12)
    env.close()


def test_forward_lean_feedback_reduces_lean_at_target_velocity() -> None:
    env = HumanoidStandEnv(
        reset_noise_scale=0.0,
        base_xy_noise_scale=0.0,
        base_tilt_noise_scale=0.0,
        push_velocity_scale=0.0,
        gait_step_length=0.0,
        gait_step_height=0.0,
        gait_stance_roll=0.0,
        gait_lateral_amplitude=0.0,
        gait_lateral_kp=0.0,
        gait_lateral_kd=0.0,
        gait_forward_lean=0.005,
        gait_forward_velocity_kp=0.5,
        gait_forward_lean_limit=0.03,
        gait_startup_steps=0,
        gait_startup_max_steps=0,
        gait_startup_ramp_steps=0,
        max_episode_steps=2,
    )
    env.reset(seed=0, options={"command": np.array([0.03, 0.0])})
    env._update_gait_startup()
    stopped_offsets = env._gait_reference_offsets()
    env._filtered_forward_velocity = 0.03
    tracking_offsets = env._gait_reference_offsets()

    assert stopped_offsets[1] == pytest.approx(0.02)
    assert tracking_offsets[1] == pytest.approx(0.005)
    env.close()


def test_gait_reference_holds_then_ramps_in_smoothly() -> None:
    env = HumanoidStandEnv(
        gait_step_length=0.0,
        gait_step_height=0.0,
        gait_stance_roll=0.0,
        gait_lateral_amplitude=0.0,
        gait_lateral_kp=0.0,
        gait_lateral_kd=0.0,
        gait_forward_lean=0.01,
        gait_startup_steps=16,
        gait_startup_max_steps=20,
        gait_startup_ramp_steps=4,
        max_episode_steps=2,
    )
    env.reset(seed=0, options={"command": np.array([0.06, 0.0])})

    initial = env._gait_reference_offsets()
    env._gait_engagement_step = 16
    env._step_count = 18
    halfway = env._gait_reference_offsets()
    env._step_count = 20
    full = env._gait_reference_offsets()

    np.testing.assert_allclose(initial, np.zeros(env.joint_count), atol=1e-12)
    np.testing.assert_allclose(halfway, 0.5 * full)
    assert np.linalg.norm(full) > 0.0
    with pytest.raises(ValueError, match="gait_startup_steps"):
        HumanoidStandEnv(gait_startup_steps=-1)
    with pytest.raises(ValueError, match="gait_startup_max_steps"):
        HumanoidStandEnv(gait_startup_steps=20, gait_startup_max_steps=10)
    with pytest.raises(ValueError, match="gait_startup_ramp_steps"):
        HumanoidStandEnv(gait_startup_ramp_steps=-1)
    env.close()


def test_gait_startup_waits_for_settling_but_has_a_maximum_hold() -> None:
    env = HumanoidStandEnv(
        gait_startup_steps=2,
        gait_startup_max_steps=4,
        gait_startup_ramp_steps=0,
        max_episode_steps=2,
    )
    env.reset(seed=0, options={"command": np.array([0.06, 0.0])})
    env._step_count = 2
    env.data.qvel[0] = 1.0

    env._update_gait_startup()

    assert env._gait_engagement_step is None
    env._step_count = 4
    env._gait_phase = 1.0
    env._update_gait_startup()
    assert env._gait_engagement_step == 4
    assert env._gait_phase == pytest.approx(1.5 * np.pi)
    assert env._gait_activation_scale() == 1.0
    env.close()


def test_observation_reports_full_gait_activation_after_handoff() -> None:
    env = HumanoidStandEnv(
        reset_noise_scale=0.0,
        base_xy_noise_scale=0.0,
        base_tilt_noise_scale=0.0,
        push_velocity_scale=0.0,
        gait_startup_steps=0,
        gait_startup_max_steps=0,
        gait_startup_ramp_steps=1,
        max_episode_steps=2,
    )
    env.reset(seed=0, options={"command": np.array([0.03, 0.0])})

    observation, _, _, _, _ = env.step(np.zeros(env.action_space.shape))

    assert observation[-3] == 1.0
    env.close()


def test_gait_start_phase_is_normalized_and_finite() -> None:
    env = HumanoidStandEnv(gait_start_phase=2.5 * np.pi, max_episode_steps=2)
    assert env.gait_start_phase == pytest.approx(0.5 * np.pi)
    env.close()

    with pytest.raises(ValueError, match="gait_start_phase"):
        HumanoidStandEnv(gait_start_phase=np.inf)
