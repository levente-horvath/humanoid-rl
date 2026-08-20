from __future__ import annotations

import numpy as np
import pytest

from humanoid_rl.g1.env import (
    ACTION_SCALE,
    CONTROL_HZ,
    G1WalkEnv,
    CommandRanges,
)
from humanoid_rl.g1.model import LEG_JOINTS, STANCE_POSE, G1Model, resolve_model_path

pytestmark = pytest.mark.skipif(
    not resolve_model_path().exists(),
    reason="Unitree G1 assets are not installed",
)


def test_model_indices_are_distinct_and_complete() -> None:
    robot = G1Model()

    assert len(set(robot.leg_actuator_indices.tolist())) == len(LEG_JOINTS)
    assert len(set(robot.leg_qpos_indices.tolist())) == len(LEG_JOINTS)
    assert all(geoms for geoms in robot.foot_geom_ids)


def test_stance_pose_puts_the_feet_on_the_ground() -> None:
    robot = G1Model()

    # A stance height far from the model's 0.793 m straight-leg pelvis would
    # mean the crouch or the contact geometry was resolved wrongly.
    assert 0.70 < robot.stance_height < 0.80


def test_zero_action_holds_the_stance_for_a_full_episode() -> None:
    env = G1WalkEnv(max_episode_steps=500, reset_noise_scale=0.0)
    _, _ = env.reset(seed=0, options={"command": np.zeros(3)})

    for _ in range(500):
        _, _, terminated, _, info = env.step(np.zeros(env.action_space.shape))
        assert not terminated

    assert info["upright"] > 0.99
    assert abs(info["base_height"] - env.robot.stance_height) < 0.02
    env.close()


def test_observation_and_action_shapes_match_the_spaces() -> None:
    env = G1WalkEnv()
    observation, _ = env.reset(seed=0)

    assert observation.shape == env.observation_space.shape
    assert env.observation_space.contains(observation)
    assert env.action_space.shape == (len(LEG_JOINTS),)
    env.close()


def test_control_rate_is_independent_of_the_physics_timestep() -> None:
    coarse = G1WalkEnv(physics_timestep=0.004)
    fine = G1WalkEnv(physics_timestep=0.002)

    assert coarse.control_dt == pytest.approx(fine.control_dt)
    assert coarse.control_dt == pytest.approx(1.0 / CONTROL_HZ)
    assert fine.decimation == 2 * coarse.decimation
    coarse.close()
    fine.close()


def test_actions_move_joints_around_the_stance_pose() -> None:
    env = G1WalkEnv(reset_noise_scale=0.0)
    env.reset(seed=0)
    env.step(np.ones(env.action_space.shape))

    targets = env.data.ctrl[env.robot.leg_actuator_indices]
    # Full positive action commands one action scale above stance, subject to
    # each joint's own limit.
    expected = np.minimum(STANCE_POSE + ACTION_SCALE, env.robot.joint_limits_high)
    np.testing.assert_allclose(targets, expected)
    env.close()


def test_standing_still_earns_no_air_time_reward() -> None:
    # Without a command there is nothing to reward for stepping, otherwise the
    # policy can farm the term by hopping in place.
    env = G1WalkEnv(reset_noise_scale=0.0)
    env.reset(seed=0, options={"command": np.zeros(3)})
    env._air_time[:] = 1.0

    assert env._air_time_reward(np.ones(2)) == 0.0
    env.close()


def test_air_time_reward_credits_swing_before_touchdown() -> None:
    env = G1WalkEnv(reset_noise_scale=0.0)
    env.reset(seed=0, options={"command": np.array([0.5, 0.0, 0.0])})

    env._air_time[:] = np.array([0.6, 0.0])
    long_swing = env._air_time_reward(np.array([1.0, 0.0]))
    env._air_time[:] = np.array([0.1, 0.0])
    short_swing = env._air_time_reward(np.array([1.0, 0.0]))

    assert long_swing > short_swing
    env.close()


def test_falling_terminates_the_episode() -> None:
    env = G1WalkEnv()
    env.reset(seed=0)
    env.data.qpos[2] = 0.2

    assert env._is_fallen()
    env.close()


def test_command_ranges_are_respected() -> None:
    env = G1WalkEnv(command_ranges=CommandRanges(linear_x=(0.4, 0.4)))
    for seed in range(5):
        _, info = env.reset(seed=seed)
        assert info["command"][0] == pytest.approx(0.4)
    env.close()


def test_play_defaults_point_at_the_trainer_output() -> None:
    # The policy acts on normalized observations, so the play script has to find
    # the stats the trainer saved next to the checkpoint.
    import sys
    from unittest import mock

    from humanoid_rl.g1.play import parse_args, resolve_vecnormalize_path
    from humanoid_rl.g1.train import parse_args as train_parse_args

    with mock.patch.object(sys, "argv", ["play"]):
        play_args = parse_args()
    with mock.patch.object(sys, "argv", ["train"]):
        train_args = train_parse_args()

    saved_by_trainer = train_args.model_out.with_name(
        train_args.model_out.name + "_vecnormalize.pkl"
    )
    assert play_args.model_path == train_args.model_out.with_suffix(".zip")
    assert resolve_vecnormalize_path(play_args) == saved_by_trainer


def test_play_defaults_to_the_stock_physics_timestep() -> None:
    import sys
    from unittest import mock

    from humanoid_rl.g1.play import parse_args

    with mock.patch.object(sys, "argv", ["play"]):
        args = parse_args()

    assert args.physics_timestep == 0.002
