from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import time
from typing import Any

def _add_repo_venv_site_packages() -> None:
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    for parent in Path(__file__).resolve().parents:
        candidate = parent / ".venv" / "lib" / version / "site-packages"
        if candidate.exists():
            sys.path.insert(0, str(candidate))
            return


_add_repo_venv_site_packages()

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces
from humanoid_rl.gait import foot_space_target, planar_leg_ik
from humanoid_rl.policy_interface import (
    OBSERVATION_DIM,
    STAND_POSITIONS,
    build_policy_observation,
    normalized_action_to_joint_positions,
)

DEFAULT_COMMAND = np.array([0.0, 0.0], dtype=np.float64)
DEFAULT_COMMAND_BOUNDS = {
    "linear_x": (-0.3, 0.3),
    "yaw_rate": (-0.6, 0.6),
}
NOMINAL_TORSO_HEIGHT = 0.91
MIN_TORSO_HEIGHT = 0.70
MIN_UPRIGHT_COSINE = 0.60
MAX_LATERAL_DISPLACEMENT = 0.50
LOCOMOTION_COMMAND_THRESHOLD = 0.005
COMMAND_TRACKING_WEIGHT = 0.5
COMMAND_VELOCITY_FILTER_TIME_CONSTANT = 2.0
MIN_LINEAR_TRACKING_SCALE = 0.01
MIN_YAW_TRACKING_SCALE = 0.1
FORWARD_PROGRESS_WEIGHT = 3.0
RECOVERY_PROGRESS_SCALE = 0.05
RESET_POSE = STAND_POSITIONS.copy()
STRUCTURED_ACTION_DIM = 6
RECOVERY_ACTION_DIM = 8
STRUCTURED_FOOT_X_SCALE = 0.05
STRUCTURED_LEG_EXTENSION_SCALE = 0.025
STRUCTURED_LATERAL_SCALE = 0.05
RECOVERY_LATERAL_FOOT_SCALE = 0.12
STRUCTURED_LEAN_SCALE = 0.03


@dataclass(frozen=True)
class RewardTerms:
    survive: float
    upright: float
    height: float
    command_tracking: float
    stability: float
    recovery_progress: float
    forward_progress: float
    gait_balance: float
    pose_regularization: float
    control_cost: float
    action_smoothness_cost: float
    lateral_drift_cost: float
    fall_cost: float

    def as_dict(self) -> dict[str, float]:
        return {
            "survive": self.survive,
            "upright": self.upright,
            "height": self.height,
            "command_tracking": self.command_tracking,
            "stability": self.stability,
            "recovery_progress": self.recovery_progress,
            "forward_progress": self.forward_progress,
            "gait_balance": self.gait_balance,
            "pose_regularization": self.pose_regularization,
            "control_cost": self.control_cost,
            "action_smoothness_cost": self.action_smoothness_cost,
            "lateral_drift_cost": self.lateral_drift_cost,
            "fall_cost": self.fall_cost,
        }

    @property
    def total(self) -> float:
        return (
            self.survive
            + self.upright
            + self.height
            + self.command_tracking
            + self.stability
            + self.recovery_progress
            + self.forward_progress
            + self.gait_balance
            + self.pose_regularization
            - self.control_cost
            - self.action_smoothness_cost
            - self.lateral_drift_cost
            - self.fall_cost
        )


class HumanoidStandEnv(gym.Env[np.ndarray, np.ndarray]):
    metadata = {"render_modes": ["human"], "render_fps": 100}

    def __init__(
        self,
        frame_skip: int = 5,
        reset_noise_scale: float = 0.02,
        base_xy_noise_scale: float = 0.01,
        base_tilt_noise_scale: float = 0.08,
        push_velocity_scale: float = 0.08,
        disturbance_force_scale: float = 0.0,
        disturbance_start_step: int | None = None,
        disturbance_interval_steps: int = 0,
        disturbance_duration_steps: int = 1,
        gait_period: float = 0.75,
        gait_step_length: float = 0.08,
        gait_step_height: float = 0.025,
        gait_stance_roll: float = 0.01,
        gait_lateral_amplitude: float = 0.0294,
        gait_lateral_kp: float = 0.688,
        gait_lateral_kd: float = 0.0196,
        gait_lateral_correction_limit: float = 0.0684,
        gait_forward_lean: float = 0.01,
        gait_forward_velocity_kp: float = 0.05,
        gait_forward_lean_limit: float = 0.03,
        gait_startup_steps: int = 25,
        gait_startup_max_steps: int = 200,
        gait_startup_ramp_steps: int = 5,
        gait_start_phase: float = 1.5 * np.pi,
        gait_arm_amplitude: float = 0.0,
        action_blend: float = 0.2526,
        action_mode: str = "joint",
        action_scale: float = 0.25,
        sagittal_action_ratio: float = 1.0,
        reward_scale: float = 1.0,
        recovery_progress_weight: float = 0.0,
        max_episode_steps: int = 1_000,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.frame_skip = frame_skip
        self.reset_noise_scale = reset_noise_scale
        self.base_xy_noise_scale = base_xy_noise_scale
        self.base_tilt_noise_scale = base_tilt_noise_scale
        self.push_velocity_scale = push_velocity_scale
        if disturbance_force_scale < 0.0:
            raise ValueError("disturbance_force_scale must be non-negative")
        if disturbance_interval_steps < 0:
            raise ValueError("disturbance_interval_steps must be non-negative")
        if disturbance_start_step is not None and disturbance_start_step < 1:
            raise ValueError("disturbance_start_step must be at least 1")
        if disturbance_duration_steps < 1:
            raise ValueError("disturbance_duration_steps must be at least 1")
        self.disturbance_force_scale = disturbance_force_scale
        self.disturbance_start_step = disturbance_start_step
        self.disturbance_interval_steps = disturbance_interval_steps
        self.disturbance_duration_steps = disturbance_duration_steps
        if gait_period <= 0.0:
            raise ValueError("gait_period must be positive")
        self.gait_period = gait_period
        gait_amplitudes = {
            "gait_step_length": gait_step_length,
            "gait_step_height": gait_step_height,
            "gait_stance_roll": gait_stance_roll,
            "gait_forward_lean": gait_forward_lean,
            "gait_forward_velocity_kp": gait_forward_velocity_kp,
            "gait_forward_lean_limit": gait_forward_lean_limit,
            "gait_arm_amplitude": gait_arm_amplitude,
        }
        if any(value < 0.0 for value in gait_amplitudes.values()):
            raise ValueError("gait reference amplitudes must be non-negative")
        self.gait_step_length = gait_step_length
        self.gait_step_height = gait_step_height
        self.gait_stance_roll = gait_stance_roll
        self.gait_forward_lean = gait_forward_lean
        self.gait_forward_velocity_kp = gait_forward_velocity_kp
        self.gait_forward_lean_limit = gait_forward_lean_limit
        if gait_startup_steps < 0:
            raise ValueError("gait_startup_steps must be non-negative")
        if gait_startup_max_steps < gait_startup_steps:
            raise ValueError("gait_startup_max_steps must not precede the minimum hold")
        if gait_startup_ramp_steps < 0:
            raise ValueError("gait_startup_ramp_steps must be non-negative")
        if not np.isfinite(gait_start_phase):
            raise ValueError("gait_start_phase must be finite")
        self.gait_startup_steps = gait_startup_steps
        self.gait_startup_max_steps = gait_startup_max_steps
        self.gait_startup_ramp_steps = gait_startup_ramp_steps
        self.gait_start_phase = float(gait_start_phase) % (2.0 * np.pi)
        self.gait_arm_amplitude = gait_arm_amplitude
        self.gait_lateral_amplitude = gait_lateral_amplitude
        self.gait_lateral_kp = gait_lateral_kp
        self.gait_lateral_kd = gait_lateral_kd
        if gait_lateral_correction_limit < 0.0:
            raise ValueError("gait_lateral_correction_limit must be non-negative")
        self.gait_lateral_correction_limit = gait_lateral_correction_limit
        self.action_blend = action_blend
        if action_mode not in {"joint", "structured", "recovery"}:
            raise ValueError("action_mode must be 'joint', 'structured', or 'recovery'")
        self.action_mode = action_mode
        self.action_scale = action_scale
        if not 0.0 <= sagittal_action_ratio <= 1.0:
            raise ValueError("sagittal_action_ratio must be in [0, 1]")
        self.sagittal_action_ratio = sagittal_action_ratio
        if reward_scale <= 0.0:
            raise ValueError("reward_scale must be positive")
        self.reward_scale = reward_scale
        if recovery_progress_weight < 0.0:
            raise ValueError("recovery_progress_weight must be non-negative")
        self.recovery_progress_weight = recovery_progress_weight
        self.max_episode_steps = max_episode_steps
        self.render_mode = render_mode

        model_path = _resolve_model_path()
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.metadata = {
            **type(self).metadata,
            "render_fps": round(1.0 / (self.model.opt.timestep * self.frame_skip)),
        }
        self.data = mujoco.MjData(self.model)
        self.base_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        self.floor_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.left_foot_geom_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "left_foot_geom"
        )
        self.right_foot_geom_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "right_foot_geom"
        )

        self.joint_count = self.model.nu
        action_dim = {
            "joint": self.joint_count,
            "structured": STRUCTURED_ACTION_DIM,
            "recovery": RECOVERY_ACTION_DIM,
        }[self.action_mode]
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(action_dim,),
            dtype=np.float32,
        )

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(OBSERVATION_DIM,),
            dtype=np.float64,
        )

        self.command = DEFAULT_COMMAND.copy()
        self.command_bounds = DEFAULT_COMMAND_BOUNDS.copy()
        self._reset_command_options: dict[str, Any] = {"sample_command": False}
        self._viewer: Any | None = None
        self._step_count = 0
        self._previous_action = np.zeros(action_dim, dtype=np.float64)
        self._current_targets = RESET_POSE.copy()
        self._episode_start_xy = np.zeros(2, dtype=np.float64)
        self._episode_abs_velocity_error_sum = 0.0
        self._episode_abs_yaw_rate_error_sum = 0.0
        self._episode_forward_velocity_sum = 0.0
        self._filtered_forward_velocity = 0.0
        self._previous_recovery_error = 0.0
        self._disturbance_steps_remaining = 0
        self._disturbance_count = 0
        self._active_disturbance_force = np.zeros(3, dtype=np.float64)
        self._applied_disturbance_force = np.zeros(3, dtype=np.float64)
        self._gait_phase = 0.0
        self._gait_engagement_step: int | None = None

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        options = options or {}
        self._remember_reset_command_options(options)

        mujoco.mj_resetData(self.model, self.data)

        self.command[:] = self._resolve_command()
        self.data.qpos[:7] = self._sample_base_pose(options)
        reset_noise_scale = float(options.get("reset_noise_scale", self.reset_noise_scale))
        pose_noise = self.np_random.uniform(
            low=-reset_noise_scale,
            high=reset_noise_scale,
            size=self.joint_count,
        )
        velocity_noise = self._sample_velocity_noise(options)

        self.data.qpos[7:] = RESET_POSE + pose_noise
        self.data.qvel[:] = velocity_noise
        self.data.ctrl[:] = RESET_POSE.copy()
        self.data.xfrc_applied.fill(0.0)
        self._previous_action.fill(0.0)
        self._current_targets = self.data.qpos[7:].copy()

        mujoco.mj_forward(self.model, self.data)
        self._step_count = 0
        self._episode_start_xy = self.data.qpos[:2].copy()
        self._episode_abs_velocity_error_sum = 0.0
        self._episode_abs_yaw_rate_error_sum = 0.0
        self._episode_forward_velocity_sum = 0.0
        self._filtered_forward_velocity = 0.0
        self._previous_recovery_error = self._recovery_error()
        self._disturbance_steps_remaining = 0
        self._disturbance_count = 0
        self._active_disturbance_force.fill(0.0)
        self._applied_disturbance_force.fill(0.0)
        self._gait_phase = 0.0
        self._gait_engagement_step = None

        observation = self._get_observation()
        info = self._build_info(terminated=False, truncated=False)
        return observation, info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        clipped_action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self._update_gait_startup()
        desired_targets = self._action_targets(clipped_action)
        desired_targets = np.clip(desired_targets, self.model.actuator_ctrlrange[:, 0], self.model.actuator_ctrlrange[:, 1])
        applied_targets = self._blend_action_targets(desired_targets)
        self.data.ctrl[:] = applied_targets

        self._update_disturbance()

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        self._step_count += 1
        env_dt = self.model.opt.timestep * self.frame_skip
        velocity_filter_alpha = 1.0 - np.exp(
            -env_dt / COMMAND_VELOCITY_FILTER_TIME_CONSTANT
        )
        self._filtered_forward_velocity += velocity_filter_alpha * (
            float(self.data.qvel[0]) - self._filtered_forward_velocity
        )
        self._gait_phase = (self._gait_phase + 2.0 * np.pi * env_dt / self.gait_period) % (
            2.0 * np.pi
        )

        observation = self._get_observation()
        reward_terms = self._reward_terms(clipped_action)
        linear_x_velocity = float(self.data.qvel[0])
        yaw_rate = float(self.data.qvel[5])
        self._episode_abs_velocity_error_sum += abs(linear_x_velocity - float(self.command[0]))
        self._episode_abs_yaw_rate_error_sum += abs(yaw_rate - float(self.command[1]))
        self._episode_forward_velocity_sum += linear_x_velocity
        self._previous_action = clipped_action.copy()
        self._previous_recovery_error = self._recovery_error()

        torso_height = float(self.data.qpos[2])
        upright_cosine = float(self._torso_up()[2])
        lateral_displacement = abs(float(self.data.qpos[1] - self._episode_start_xy[1]))
        terminated = (
            torso_height < MIN_TORSO_HEIGHT
            or upright_cosine < MIN_UPRIGHT_COSINE
            or lateral_displacement > MAX_LATERAL_DISPLACEMENT
        )
        truncated = self._step_count >= self.max_episode_steps

        if self.render_mode == "human":
            self.render()

        info = self._build_info(
            terminated=terminated,
            truncated=truncated,
            reward_terms=reward_terms,
        )
        return observation, self.reward_scale * reward_terms.total, terminated, truncated, info

    def _action_targets(self, action: np.ndarray) -> np.ndarray:
        effective_action = action * float(np.clip(self.action_scale, 0.0, 1.0))
        reference_offsets = self._gait_reference_offsets()
        if self.action_mode in {"structured", "recovery"}:
            return (
                RESET_POSE
                + reference_offsets
                + self._structured_residual_offsets(effective_action)
            )

        effective_action[[1, 2, 3, 6, 7, 8]] *= self.sagittal_action_ratio
        return normalized_action_to_joint_positions(effective_action) + reference_offsets

    def render(self) -> None:
        if self.render_mode != "human":
            return

        if self._viewer is None:
            import mujoco.viewer

            self._viewer = mujoco.viewer.launch_passive(self.model, self.data)

        self._viewer.sync()

    def hold_viewer_open(self) -> None:
        if self.render_mode != "human":
            return

        self.render()
        if self._viewer is None:
            return

        while self._viewer.is_running():
            self._viewer.sync()
            time.sleep(1.0 / float(self.metadata["render_fps"]))

    def close(self) -> None:
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None

    def _build_info(
        self,
        *,
        terminated: bool,
        truncated: bool,
        reward_terms: RewardTerms | None = None,
    ) -> dict[str, Any]:
        reward_terms = reward_terms or self._reward_terms(
            np.zeros(self.action_space.shape, dtype=np.float64)
        )
        mean_abs_velocity_error = 0.0
        mean_abs_yaw_rate_error = 0.0
        mean_forward_velocity = 0.0
        if self._step_count > 0:
            mean_abs_velocity_error = self._episode_abs_velocity_error_sum / self._step_count
            mean_abs_yaw_rate_error = self._episode_abs_yaw_rate_error_sum / self._step_count
            mean_forward_velocity = self._episode_forward_velocity_sum / self._step_count

        xy_position = self.data.qpos[:2].copy()
        xy_offset = xy_position - self._episode_start_xy
        foot_contacts = self._foot_contacts()
        foot_heights = np.array(
            [
                self.data.geom_xpos[self.left_foot_geom_id, 2],
                self.data.geom_xpos[self.right_foot_geom_id, 2],
            ],
            dtype=np.float64,
        )
        return {
            "reward_terms": reward_terms.as_dict(),
            "step_count": self._step_count,
            "terminated": terminated,
            "truncated": truncated,
            "torso_height": float(self.data.qpos[2]),
            "upright_cosine": float(self._torso_up()[2]),
            "base_linear_velocity": self.data.qvel[:3].copy().tolist(),
            "yaw_rate": float(self.data.qvel[5]),
            "command": self.command.copy().tolist(),
            "command_bounds": {
                "linear_x": list(self.command_bounds["linear_x"]),
                "yaw_rate": list(self.command_bounds["yaw_rate"]),
            },
            "foot_contacts": foot_contacts.tolist(),
            "foot_heights": foot_heights.tolist(),
            "desired_foot_contacts": self._desired_foot_contacts().tolist(),
            "x_position": float(xy_position[0]),
            "y_position": float(xy_position[1]),
            "forward_distance": float(xy_offset[0]),
            "lateral_displacement": float(abs(xy_offset[1])),
            "mean_forward_velocity": float(mean_forward_velocity),
            "filtered_forward_velocity": float(self._filtered_forward_velocity),
            "recovery_error": self._recovery_error(),
            "mean_abs_velocity_error": float(mean_abs_velocity_error),
            "mean_abs_yaw_rate_error": float(mean_abs_yaw_rate_error),
            "disturbance_count": self._disturbance_count,
            "applied_disturbance_force": self._applied_disturbance_force.copy().tolist(),
            "gait_phase": self._gait_phase,
        }

    def _update_disturbance(self) -> None:
        self.data.xfrc_applied.fill(0.0)
        self._applied_disturbance_force.fill(0.0)

        next_step = self._step_count + 1
        if self.disturbance_start_step is None:
            disturbance_due = (
                self.disturbance_interval_steps > 0
                and next_step % self.disturbance_interval_steps == 0
            )
        else:
            elapsed = next_step - self.disturbance_start_step
            disturbance_due = elapsed == 0 or (
                elapsed > 0
                and self.disturbance_interval_steps > 0
                and elapsed % self.disturbance_interval_steps == 0
            )
        if (
            self._disturbance_steps_remaining == 0
            and self.disturbance_force_scale > 0.0
            and disturbance_due
        ):
            angle = self.np_random.uniform(-np.pi, np.pi)
            magnitude = self.np_random.uniform(
                0.5 * self.disturbance_force_scale,
                self.disturbance_force_scale,
            )
            self._active_disturbance_force[:] = [
                magnitude * np.cos(angle),
                magnitude * np.sin(angle),
                0.0,
            ]
            self._disturbance_steps_remaining = self.disturbance_duration_steps
            self._disturbance_count += 1

        if self._disturbance_steps_remaining > 0:
            self._applied_disturbance_force[:] = self._active_disturbance_force
            self.data.xfrc_applied[self.base_body_id, :3] = self._applied_disturbance_force
            self._disturbance_steps_remaining -= 1

    def _get_observation(self) -> np.ndarray:
        base_rotation = self.data.xmat[self.base_body_id].reshape(3, 3)
        base_position = self.data.xpos[self.base_body_id]
        foot_positions = np.concatenate(
            [
                base_rotation.T
                @ (self.data.geom_xpos[self.left_foot_geom_id] - base_position),
                base_rotation.T
                @ (self.data.geom_xpos[self.right_foot_geom_id] - base_position),
            ]
        )
        return build_policy_observation(
            joint_positions=self.data.qpos[7:].copy(),
            joint_velocities=self.data.qvel[6:].copy(),
            base_quaternion=self.data.qpos[3:7].copy(),
            base_linear_velocity=self.data.qvel[:3].copy(),
            filtered_forward_velocity=self._filtered_forward_velocity,
            base_angular_velocity=self.data.qvel[3:6].copy(),
            base_position_offset=self.data.qpos[:2] - self._episode_start_xy,
            foot_positions=foot_positions,
            foot_contacts=self._foot_contacts(),
            command=self.command,
            gait_activation=self._gait_activation_scale(),
            gait_clock=np.array(
                [np.sin(self._gait_phase), np.cos(self._gait_phase)],
                dtype=np.float64,
            ),
        )

    def _reward_terms(self, action: np.ndarray) -> RewardTerms:
        torso_height = float(self.data.qpos[2])
        upright_cosine = float(self._torso_up()[2])
        linear_x_velocity = float(self.data.qvel[0])
        linear_y_velocity = float(self.data.qvel[1])
        lateral_displacement = float(self.data.qpos[1] - self._episode_start_xy[1])
        yaw_rate = float(self.data.qvel[5])
        base_angular_velocity = self.data.qvel[3:6].copy()
        velocity_error = self._filtered_forward_velocity - float(self.command[0])
        yaw_rate_error = yaw_rate - float(self.command[1])
        velocity_tracking_scale = max(
            MIN_LINEAR_TRACKING_SCALE,
            0.5 * abs(float(self.command[0])),
        )
        yaw_tracking_scale = max(
            MIN_YAW_TRACKING_SCALE,
            0.5 * abs(float(self.command[1])),
        )
        command_tracking = COMMAND_TRACKING_WEIGHT * np.exp(
            -(
                (velocity_error / velocity_tracking_scale) ** 2
                + (yaw_rate_error / yaw_tracking_scale) ** 2
            )
        )
        control_cost = 0.08 * float(np.mean(np.square(action)))
        height_score = max(0.0, 1.0 - abs(torso_height - NOMINAL_TORSO_HEIGHT))
        foot_contacts = self._foot_contacts()
        support_count = float(np.sum(foot_contacts))
        command_speed = abs(float(self.command[0])) + 0.5 * abs(float(self.command[1]))
        stability = float(
            np.exp(
                -(
                    5.0 * linear_y_velocity**2
                    + 10.0 * lateral_displacement**2
                    + 0.5 * velocity_error**2
                    + 0.8 * float(np.dot(base_angular_velocity, base_angular_velocity))
                )
            )
        )
        recovery_progress = self.recovery_progress_weight * float(
            np.tanh(
                (self._previous_recovery_error - self._recovery_error())
                / RECOVERY_PROGRESS_SCALE
            )
        )
        forward_progress = 0.0
        if command_speed > LOCOMOTION_COMMAND_THRESHOLD:
            command_direction = np.sign(float(self.command[0]))
            if command_direction != 0.0:
                normalized_progress = (
                    command_direction
                    * linear_x_velocity
                    / max(abs(float(self.command[0])), LOCOMOTION_COMMAND_THRESHOLD)
                )
                bounded_progress = np.clip(normalized_progress, -1.0, 1.0)
                forward_progress = FORWARD_PROGRESS_WEIGHT * float(bounded_progress)
            desired_contacts = self._desired_foot_contacts()
            foot_heights = np.array(
                [
                    self.data.geom_xpos[self.left_foot_geom_id, 2],
                    self.data.geom_xpos[self.right_foot_geom_id, 2],
                ],
                dtype=np.float64,
            )
            stance_index = int(np.argmax(desired_contacts))
            swing_index = int(np.argmin(desired_contacts))
            clearance = float(np.clip((foot_heights[swing_index] - 0.02) / 0.05, 0.0, 1.0))
            stance_support = float(foot_contacts[stance_index])
            swing_release = 1.0 - float(foot_contacts[swing_index])
            gait_balance = stance_support * swing_release * (0.5 + 0.5 * clearance)
        else:
            gait_balance = 1.0 if support_count >= 1.0 else 0.0

        reference_pose = RESET_POSE + self._gait_reference_offsets()
        pose_error = self.data.qpos[7:] - reference_pose
        pose_weight = float(np.exp(-7.5 * command_speed))
        pose_regularization = pose_weight * float(
            np.exp(-2.5 * float(np.mean(np.square(pose_error))))
        )
        action_smoothness_cost = 0.08 * float(np.mean(np.square(action - self._previous_action)))
        lateral_drift_cost = 2.0 * lateral_displacement**2
        fall_cost = 50.0 if (
            torso_height < MIN_TORSO_HEIGHT
            or upright_cosine < MIN_UPRIGHT_COSINE
            or abs(lateral_displacement) > MAX_LATERAL_DISPLACEMENT
        ) else 0.0

        return RewardTerms(
            survive=1.0,
            upright=max(0.0, upright_cosine),
            height=height_score,
            command_tracking=float(command_tracking),
            stability=stability,
            recovery_progress=recovery_progress,
            forward_progress=forward_progress,
            gait_balance=gait_balance,
            pose_regularization=pose_regularization,
            control_cost=control_cost,
            action_smoothness_cost=action_smoothness_cost,
            lateral_drift_cost=lateral_drift_cost,
            fall_cost=fall_cost,
        )

    def _recovery_error(self) -> float:
        """Potential combining the lateral and tilt errors a recovery action can reduce."""
        upright_error = max(0.0, 1.0 - float(self._torso_up()[2]))
        lateral_displacement = abs(float(self.data.qpos[1] - self._episode_start_xy[1]))
        lateral_velocity = abs(float(self.data.qvel[1]))
        roll_pitch_rate = float(np.linalg.norm(self.data.qvel[3:5]))
        return float(
            4.0 * upright_error
            + lateral_displacement
            + 1.5 * lateral_velocity
            + 0.25 * roll_pitch_rate
        )

    def _gait_reference_offsets(self) -> np.ndarray:
        offsets = np.zeros(self.joint_count, dtype=np.float64)
        command_speed = abs(float(self.command[0]))
        if command_speed <= LOCOMOTION_COMMAND_THRESHOLD:
            return offsets

        offsets[0] = self.gait_stance_roll
        offsets[4] = -self.gait_stance_roll
        offsets[5] = -self.gait_stance_roll
        offsets[9] = self.gait_stance_roll

        gait_offsets = np.zeros(self.joint_count, dtype=np.float64)
        phase_sine = np.sin(self._gait_phase)
        direction = -np.sign(float(self.command[0]))

        lateral_correction = np.clip(
            self.gait_lateral_kp * float(self.data.qpos[1])
            + self.gait_lateral_kd * float(self.data.qvel[1]),
            -self.gait_lateral_correction_limit,
            self.gait_lateral_correction_limit,
        )
        lateral_offset = -self.gait_lateral_amplitude * phase_sine + lateral_correction
        gait_offsets[0] = lateral_offset
        gait_offsets[5] = lateral_offset
        cycle_phase = self._gait_phase / (2.0 * np.pi)
        left_x, left_extension = foot_space_target(
            cycle_phase=cycle_phase,
            step_length=direction * self.gait_step_length,
            step_height=self.gait_step_height,
        )
        right_x, right_extension = foot_space_target(
            cycle_phase=cycle_phase + 0.5,
            step_length=direction * self.gait_step_length,
            step_height=self.gait_step_height,
        )
        left_pitch = planar_leg_ik(foot_x=left_x, leg_extension=left_extension)
        right_pitch = planar_leg_ik(foot_x=right_x, leg_extension=right_extension)
        gait_offsets[[1, 2, 3]] = left_pitch - RESET_POSE[[1, 2, 3]]
        gait_offsets[[6, 7, 8]] = right_pitch - RESET_POSE[[6, 7, 8]]
        command_direction = np.sign(float(self.command[0]))
        directed_velocity = command_direction * self._filtered_forward_velocity
        velocity_error = command_speed - directed_velocity
        lean_magnitude = np.clip(
            self.gait_forward_lean + self.gait_forward_velocity_kp * velocity_error,
            0.0,
            self.gait_forward_lean_limit,
        )
        forward_lean = command_direction * lean_magnitude
        gait_offsets[[1, 6]] += forward_lean
        gait_offsets[[3, 8]] -= forward_lean
        gait_offsets[10] = -self.gait_arm_amplitude * direction * phase_sine
        gait_offsets[12] = self.gait_arm_amplitude * direction * phase_sine
        return offsets + gait_offsets * self._gait_activation_scale()

    def _structured_residual_offsets(self, action: np.ndarray) -> np.ndarray:
        offsets = np.zeros(self.joint_count, dtype=np.float64)
        if abs(float(self.command[0])) <= LOCOMOTION_COMMAND_THRESHOLD:
            return offsets

        activation = self._gait_activation_scale()
        if activation <= 0.0:
            return offsets

        direction = -np.sign(float(self.command[0]))
        cycle_phase = self._gait_phase / (2.0 * np.pi)
        left_x, left_extension = foot_space_target(
            cycle_phase=cycle_phase,
            step_length=direction * self.gait_step_length,
            step_height=self.gait_step_height,
        )
        right_x, right_extension = foot_space_target(
            cycle_phase=cycle_phase + 0.5,
            step_length=direction * self.gait_step_length,
            step_height=self.gait_step_height,
        )
        sagittal_ratio = self.sagittal_action_ratio
        offsets[[1, 2, 3]] = planar_leg_ik(
            foot_x=left_x
            + sagittal_ratio * STRUCTURED_FOOT_X_SCALE * float(action[0]),
            leg_extension=left_extension
            + sagittal_ratio * STRUCTURED_LEG_EXTENSION_SCALE * float(action[1]),
        ) - planar_leg_ik(foot_x=left_x, leg_extension=left_extension)
        offsets[[6, 7, 8]] = planar_leg_ik(
            foot_x=right_x
            + sagittal_ratio * STRUCTURED_FOOT_X_SCALE * float(action[2]),
            leg_extension=right_extension
            + sagittal_ratio * STRUCTURED_LEG_EXTENSION_SCALE * float(action[3]),
        ) - planar_leg_ik(foot_x=right_x, leg_extension=right_extension)

        if self.action_mode == "recovery":
            left_lateral = RECOVERY_LATERAL_FOOT_SCALE * float(action[4])
            right_lateral = RECOVERY_LATERAL_FOOT_SCALE * float(action[5])
            offsets[[0, 4]] += np.array([left_lateral, -left_lateral])
            offsets[[5, 9]] += np.array([right_lateral, -right_lateral])
            lateral_action_index = 6
            lean_action_index = 7
        else:
            lateral_action_index = 4
            lean_action_index = 5

        lateral = STRUCTURED_LATERAL_SCALE * float(action[lateral_action_index])
        offsets[[0, 5]] += lateral
        offsets[[4, 9]] -= lateral
        forward_lean = (
            sagittal_ratio
            * STRUCTURED_LEAN_SCALE
            * float(action[lean_action_index])
        )
        offsets[[1, 6]] += forward_lean
        offsets[[3, 8]] -= forward_lean
        return activation * offsets

    def _update_gait_startup(self) -> None:
        if self._gait_engagement_step is not None:
            return
        if abs(float(self.command[0])) <= LOCOMOTION_COMMAND_THRESHOLD:
            return
        minimum_hold_complete = self._step_count >= self.gait_startup_steps
        forced_start = self._step_count >= self.gait_startup_max_steps
        settled = (
            float(self._torso_up()[2]) >= 0.99
            and float(np.linalg.norm(self.data.qvel[:2])) <= 0.08
            and float(np.linalg.norm(self.data.qvel[3:6])) <= 0.08
        )
        if forced_start or (minimum_hold_complete and settled):
            self._gait_engagement_step = self._step_count
            self._gait_phase = self.gait_start_phase

    def _gait_activation_scale(self) -> float:
        if self._gait_engagement_step is None:
            return 0.0
        if self.gait_startup_ramp_steps == 0:
            return 1.0
        phase = np.clip(
            (self._step_count - self._gait_engagement_step)
            / self.gait_startup_ramp_steps,
            0.0,
            1.0,
        )
        return float(phase * phase * (3.0 - 2.0 * phase))

    def _desired_foot_contacts(self) -> np.ndarray:
        if abs(float(self.command[0])) <= LOCOMOTION_COMMAND_THRESHOLD:
            return np.ones(2, dtype=np.float64)
        left_stance = np.sin(self._gait_phase) >= 0.0
        return np.array(
            [float(left_stance), float(not left_stance)],
            dtype=np.float64,
        )

    def _blend_action_targets(self, desired_targets: np.ndarray) -> np.ndarray:
        blend = float(np.clip(self.action_blend, 0.0, 1.0))
        if blend <= 0.0:
            self._current_targets = desired_targets.copy()
        else:
            self._current_targets = (
                (1.0 - blend) * self._current_targets + blend * desired_targets
            )
        return self._current_targets.copy()

    def _torso_up(self) -> np.ndarray:
        torso_rotation = self.data.xmat[self.base_body_id].reshape(3, 3)
        return torso_rotation[:, 2]

    def _foot_contacts(self) -> np.ndarray:
        left_contact = 0.0
        right_contact = 0.0

        for contact_index in range(self.data.ncon):
            contact = self.data.contact[contact_index]
            geom_pair = {contact.geom1, contact.geom2}
            if self.floor_geom_id not in geom_pair:
                continue
            if self.left_foot_geom_id in geom_pair:
                left_contact = 1.0
            if self.right_foot_geom_id in geom_pair:
                right_contact = 1.0

        return np.array([left_contact, right_contact], dtype=np.float64)

    def set_command_bounds(
        self,
        *,
        linear_x: tuple[float, float],
        yaw_rate: tuple[float, float],
    ) -> None:
        linear_x_bounds = tuple(float(value) for value in linear_x)
        yaw_rate_bounds = tuple(float(value) for value in yaw_rate)
        if linear_x_bounds[0] > linear_x_bounds[1]:
            raise ValueError("linear_x lower bound must not exceed upper bound")
        if yaw_rate_bounds[0] > yaw_rate_bounds[1]:
            raise ValueError("yaw_rate lower bound must not exceed upper bound")
        self.command_bounds = {
            "linear_x": linear_x_bounds,
            "yaw_rate": yaw_rate_bounds,
        }

    def set_fixed_command(self, *, linear_x: float, yaw_rate: float) -> None:
        command = np.array([linear_x, yaw_rate], dtype=np.float64)
        if not np.all(np.isfinite(command)):
            raise ValueError("fixed command must be finite")
        self.command[:] = command
        self._reset_command_options = {
            "sample_command": False,
            "command": command.copy(),
        }

    def set_sagittal_action_ratio(self, ratio: float) -> None:
        if not 0.0 <= ratio <= 1.0:
            raise ValueError("sagittal action ratio must be in [0, 1]")
        self.sagittal_action_ratio = ratio

    def set_action_scale(self, scale: float) -> None:
        if not 0.0 <= scale <= 1.0:
            raise ValueError("action scale must be in [0, 1]")
        self.action_scale = float(scale)

    def set_disturbance_force_scale(self, force_scale: float) -> None:
        force_scale = float(force_scale)
        if force_scale < 0.0:
            raise ValueError("disturbance force scale must be non-negative")
        self.disturbance_force_scale = force_scale

    def set_reset_randomization(
        self,
        *,
        joint_position: float,
        base_position: float,
        base_tilt: float,
        push_velocity: float,
    ) -> None:
        scales = (joint_position, base_position, base_tilt, push_velocity)
        if any(scale < 0.0 for scale in scales):
            raise ValueError("reset randomization scales must be non-negative")
        self.reset_noise_scale = joint_position
        self.base_xy_noise_scale = base_position
        self.base_tilt_noise_scale = base_tilt
        self.push_velocity_scale = push_velocity

    def _remember_reset_command_options(self, options: dict[str, Any]) -> None:
        if "sample_command" in options:
            self._reset_command_options["sample_command"] = bool(options["sample_command"])
            if self._reset_command_options["sample_command"]:
                self._reset_command_options.pop("command", None)

        if "command" in options:
            self._reset_command_options["command"] = np.asarray(
                options["command"],
                dtype=np.float64,
            ).copy()
            self._reset_command_options["sample_command"] = False

    def _resolve_command(self) -> np.ndarray:
        if self._reset_command_options.get("sample_command", False):
            return np.array(
                [
                    self.np_random.uniform(*self.command_bounds["linear_x"]),
                    self.np_random.uniform(*self.command_bounds["yaw_rate"]),
                ],
                dtype=np.float64,
            )

        if "command" in self._reset_command_options:
            return np.asarray(self._reset_command_options["command"], dtype=np.float64)

        return DEFAULT_COMMAND.copy()

    def _sample_base_pose(self, options: dict[str, Any]) -> np.ndarray:
        base_xy_noise_scale = float(options.get("base_xy_noise_scale", self.base_xy_noise_scale))
        base_tilt_noise_scale = float(options.get("base_tilt_noise_scale", self.base_tilt_noise_scale))
        x_position = self.np_random.uniform(-base_xy_noise_scale, base_xy_noise_scale)
        y_position = self.np_random.uniform(-base_xy_noise_scale, base_xy_noise_scale)
        roll = self.np_random.uniform(-base_tilt_noise_scale, base_tilt_noise_scale)
        pitch = self.np_random.uniform(-base_tilt_noise_scale, base_tilt_noise_scale)
        quaternion = _roll_pitch_to_quaternion(roll, pitch)
        return np.array([x_position, y_position, NOMINAL_TORSO_HEIGHT, *quaternion], dtype=np.float64)

    def _sample_velocity_noise(self, options: dict[str, Any]) -> np.ndarray:
        reset_noise_scale = float(options.get("reset_noise_scale", self.reset_noise_scale))
        joint_velocity_noise = self.np_random.uniform(
            low=-reset_noise_scale,
            high=reset_noise_scale,
            size=self.data.qvel.shape[0],
        )
        push_velocity_scale = float(options.get("push_velocity_scale", self.push_velocity_scale))
        joint_velocity_noise[0] += self.np_random.uniform(-push_velocity_scale, push_velocity_scale)
        joint_velocity_noise[1] += self.np_random.uniform(-push_velocity_scale, push_velocity_scale)
        joint_velocity_noise[5] += self.np_random.uniform(
            -0.5 * push_velocity_scale,
            0.5 * push_velocity_scale,
        )
        return joint_velocity_noise


def _resolve_model_path() -> Path:
    return Path(__file__).resolve().parent / "models" / "humanoid.xml"


def _roll_pitch_to_quaternion(roll: float, pitch: float) -> np.ndarray:
    half_roll = 0.5 * roll
    half_pitch = 0.5 * pitch
    cr = np.cos(half_roll)
    sr = np.sin(half_roll)
    cp = np.cos(half_pitch)
    sp = np.sin(half_pitch)
    return np.array(
        [
            cr * cp,
            sr * cp,
            cr * sp,
            -sr * sp,
        ],
        dtype=np.float64,
    )
