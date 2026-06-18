import numpy as np

from humanoid_rl.gait import NOMINAL_LEG_EXTENSION, foot_space_target, planar_leg_ik


def test_nominal_foot_target_recovers_standing_pitch_pose() -> None:
    pose = planar_leg_ik(foot_x=0.0, leg_extension=NOMINAL_LEG_EXTENSION)

    np.testing.assert_allclose(pose, np.array([-0.2, 0.4, -0.2]), atol=1e-12)


def test_swing_midpoint_lifts_and_advances_foot() -> None:
    foot_x, extension = foot_space_target(
        cycle_phase=0.75,
        step_length=0.1,
        step_height=0.04,
    )

    assert foot_x == 0.0
    assert extension == NOMINAL_LEG_EXTENSION - 0.04


def test_stance_target_moves_backward_relative_to_torso() -> None:
    start_x, _ = foot_space_target(cycle_phase=0.0, step_length=0.1, step_height=0.04)
    end_x, _ = foot_space_target(cycle_phase=0.49, step_length=0.1, step_height=0.04)

    assert start_x > end_x
