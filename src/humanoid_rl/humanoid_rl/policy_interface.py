from __future__ import annotations

import numpy as np


JOINT_NAMES = [
    "left_hip_roll_joint",
    "left_hip_pitch_joint",
    "left_knee_pitch_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_roll_joint",
    "right_hip_pitch_joint",
    "right_knee_pitch_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "left_shoulder_pitch_joint",
    "left_elbow_pitch_joint",
    "right_shoulder_pitch_joint",
    "right_elbow_pitch_joint",
]

STAND_POSITIONS = np.array(
    [
        0.0,
        -0.2,
        0.4,
        -0.2,
        0.0,
        0.0,
        -0.2,
        0.4,
        -0.2,
        0.0,
        0.15,
        0.35,
        0.15,
        0.35,
    ],
    dtype=np.float64,
)

JOINT_LIMITS_LOW = np.array(
    [
        -0.5,
        -1.4,
        -0.1,
        -0.8,
        -0.4,
        -0.5,
        -1.4,
        -0.1,
        -0.8,
        -0.4,
        -1.2,
        0.0,
        -1.2,
        0.0,
    ],
    dtype=np.float64,
)

JOINT_LIMITS_HIGH = np.array(
    [
        0.5,
        1.0,
        1.6,
        0.6,
        0.4,
        0.5,
        1.0,
        1.6,
        0.6,
        0.4,
        1.2,
        1.6,
        1.2,
        1.6,
    ],
    dtype=np.float64,
)

OBSERVATION_DIM = len(JOINT_NAMES) * 2 + 4 + 3 + 1 + 3 + 2 + 6 + 2 + 2 + 1 + 2


def build_policy_observation(
    *,
    joint_positions: np.ndarray,
    joint_velocities: np.ndarray,
    base_quaternion: np.ndarray,
    base_linear_velocity: np.ndarray,
    filtered_forward_velocity: float,
    base_angular_velocity: np.ndarray,
    base_position_offset: np.ndarray,
    foot_positions: np.ndarray,
    foot_contacts: np.ndarray,
    command: np.ndarray,
    gait_activation: float,
    gait_clock: np.ndarray,
) -> np.ndarray:
    return np.concatenate(
        [
            np.asarray(joint_positions, dtype=np.float64),
            np.asarray(joint_velocities, dtype=np.float64),
            np.asarray(base_quaternion, dtype=np.float64),
            np.asarray(base_linear_velocity, dtype=np.float64),
            np.asarray([filtered_forward_velocity], dtype=np.float64),
            np.asarray(base_angular_velocity, dtype=np.float64),
            np.asarray(base_position_offset, dtype=np.float64),
            np.asarray(foot_positions, dtype=np.float64),
            np.asarray(foot_contacts, dtype=np.float64),
            np.asarray(command, dtype=np.float64),
            np.asarray([gait_activation], dtype=np.float64),
            np.asarray(gait_clock, dtype=np.float64),
        ]
    )


def normalized_action_to_joint_positions(action: np.ndarray) -> np.ndarray:
    clipped_action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
    positive_scale = JOINT_LIMITS_HIGH - STAND_POSITIONS
    negative_scale = STAND_POSITIONS - JOINT_LIMITS_LOW
    scales = np.where(clipped_action >= 0.0, positive_scale, negative_scale)
    target_positions = STAND_POSITIONS + clipped_action * scales
    return np.clip(target_positions, JOINT_LIMITS_LOW, JOINT_LIMITS_HIGH)
