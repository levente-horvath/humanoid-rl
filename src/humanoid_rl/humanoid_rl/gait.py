from __future__ import annotations

import numpy as np


UPPER_LEG_LENGTH = 0.36
LOWER_LEG_LENGTH = 0.36
NOMINAL_LEG_EXTENSION = 2.0 * UPPER_LEG_LENGTH * np.cos(0.2)


def planar_leg_ik(
    *,
    foot_x: float,
    leg_extension: float,
) -> np.ndarray:
    """Return hip, knee, and ankle pitch for a level foot target."""
    x_standard = -float(foot_x)
    z_down = float(leg_extension)
    distance = np.hypot(x_standard, z_down)
    max_reach = UPPER_LEG_LENGTH + LOWER_LEG_LENGTH - 1e-6
    distance = float(np.clip(distance, 1e-6, max_reach))

    knee_cosine = (
        distance**2 - UPPER_LEG_LENGTH**2 - LOWER_LEG_LENGTH**2
    ) / (2.0 * UPPER_LEG_LENGTH * LOWER_LEG_LENGTH)
    knee = float(np.arccos(np.clip(knee_cosine, -1.0, 1.0)))
    hip = float(
        np.arctan2(x_standard, z_down)
        - np.arctan2(
            LOWER_LEG_LENGTH * np.sin(knee),
            UPPER_LEG_LENGTH + LOWER_LEG_LENGTH * np.cos(knee),
        )
    )
    ankle = -hip - knee
    return np.array([hip, knee, ankle], dtype=np.float64)


def foot_space_target(
    *,
    cycle_phase: float,
    step_length: float,
    step_height: float,
) -> tuple[float, float]:
    """Return sagittal foot position and leg extension for one gait cycle."""
    phase = float(cycle_phase % 1.0)
    half_step = 0.5 * float(step_length)
    if phase < 0.5:
        stance_progress = phase / 0.5
        foot_x = half_step - float(step_length) * stance_progress
        clearance = 0.0
    else:
        swing_progress = (phase - 0.5) / 0.5
        smooth_progress = swing_progress**2 * (3.0 - 2.0 * swing_progress)
        foot_x = -half_step + float(step_length) * smooth_progress
        clearance = float(step_height) * np.sin(np.pi * swing_progress)
    return foot_x, NOMINAL_LEG_EXTENSION - clearance
