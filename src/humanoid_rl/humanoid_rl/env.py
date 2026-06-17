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
RESET_POSE = STAND_POSITIONS.copy()


@dataclass(frozen=True)
class RewardTerms:
    survive: float
    upright: float
    height: float
    command_tracking: float
    stability: float
    forward_progress: float
    gait_balance: float
    pose_regularization: float
    control_cost: float
    action_smoothness_cost: float

    def as_dict(self) -> dict[str, float]:
        return {
            "survive": self.survive,
            "upright": self.upright,
            "height": self.height,
            "command_tracking": self.command_tracking,
            "stability": self.stability,
            "forward_progress": self.forward_progress,
            "gait_balance": self.gait_balance,
            "pose_regularization": self.pose_regularization,
            "control_cost": self.control_cost,
            "action_smoothness_cost": self.action_smoothness_cost,
        }

    @property
    def total(self) -> float:
        return (
            self.survive
            + self.upright
            + self.height
            + self.command_tracking
            + self.stability
            + self.forward_progress
            + self.gait_balance
            + self.pose_regularization
            - self.control_cost
            - self.action_smoothness_cost
        )


class HumanoidStandEnv(gym.Env[np.ndarray, np.ndarray]):
    metadata = {"render_modes": ["human"], "render_fps": 50}

    def __init__(
        self,
        frame_skip: int = 5,
        reset_noise_scale: float = 0.02,
        base_xy_noise_scale: float = 0.01,
        base_tilt_noise_scale: float = 0.08,
        push_velocity_scale: float = 0.08,
        disturbance_force_scale: float = 0.0,
        disturbance_interval_steps: int = 0,
        disturbance_duration_steps: int = 1,
        action_blend: float = 0.25,
        action_scale: float = 0.25,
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
        if disturbance_duration_steps < 1:
            raise ValueError("disturbance_duration_steps must be at least 1")
        self.disturbance_force_scale = disturbance_force_scale
        self.disturbance_interval_steps = disturbance_interval_steps
        self.disturbance_duration_steps = disturbance_duration_steps
        self.action_blend = action_blend
        self.action_scale = action_scale
        self.max_episode_steps = max_episode_steps
        self.render_mode = render_mode

        model_path = _resolve_model_path()
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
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
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.joint_count,),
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
        self._previous_action = np.zeros(self.joint_count, dtype=np.float64)
        self._current_targets = RESET_POSE.copy()
        self._episode_start_xy = np.zeros(2, dtype=np.float64)
        self._episode_abs_velocity_error_sum = 0.0
        self._episode_abs_yaw_rate_error_sum = 0.0
        self._episode_forward_velocity_sum = 0.0
        self._disturbance_steps_remaining = 0
        self._disturbance_count = 0
        self._active_disturbance_force = np.zeros(3, dtype=np.float64)
        self._applied_disturbance_force = np.zeros(3, dtype=np.float64)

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
        self.data.qpos[:7] = self._sample_base_pose(options, command=self.command)
        reset_noise_scale = float(options.get("reset_noise_scale", self.reset_noise_scale))
        pose_noise = self.np_random.uniform(
            low=-reset_noise_scale,
            high=reset_noise_scale,
            size=self.joint_count,
        )
        velocity_noise = self._sample_velocity_noise(options, command=self.command)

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
        self._disturbance_steps_remaining = 0
        self._disturbance_count = 0
        self._active_disturbance_force.fill(0.0)
        self._applied_disturbance_force.fill(0.0)

        observation = self._get_observation()
        info = self._build_info(terminated=False, truncated=False)
        return observation, info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        clipped_action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        effective_action = clipped_action * float(np.clip(self.action_scale, 0.0, 1.0))
        desired_targets = normalized_action_to_joint_positions(effective_action)
        applied_targets = self._blend_action_targets(desired_targets)
        self.data.ctrl[:] = applied_targets

        self._update_disturbance()

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        self._step_count += 1

        observation = self._get_observation()
        reward_terms = self._reward_terms(clipped_action)
        linear_x_velocity = float(self.data.qvel[0])
        yaw_rate = float(self.data.qvel[5])
        self._episode_abs_velocity_error_sum += abs(linear_x_velocity - float(self.command[0]))
        self._episode_abs_yaw_rate_error_sum += abs(yaw_rate - float(self.command[1]))
        self._episode_forward_velocity_sum += linear_x_velocity
        self._previous_action = clipped_action.copy()

        torso_height = float(self.data.qpos[2])
        upright_cosine = float(self._torso_up()[2])
        terminated = torso_height < 0.55 or upright_cosine < 0.2
        truncated = self._step_count >= self.max_episode_steps

        if self.render_mode == "human":
            self.render()

        info = self._build_info(
            terminated=terminated,
            truncated=truncated,
            reward_terms=reward_terms,
        )
        return observation, reward_terms.total, terminated, truncated, info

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
        reward_terms = reward_terms or self._reward_terms(np.zeros(self.joint_count, dtype=np.float64))
        mean_abs_velocity_error = 0.0
        mean_abs_yaw_rate_error = 0.0
        mean_forward_velocity = 0.0
        if self._step_count > 0:
            mean_abs_velocity_error = self._episode_abs_velocity_error_sum / self._step_count
            mean_abs_yaw_rate_error = self._episode_abs_yaw_rate_error_sum / self._step_count
            mean_forward_velocity = self._episode_forward_velocity_sum / self._step_count

        xy_position = self.data.qpos[:2].copy()
        xy_offset = xy_position - self._episode_start_xy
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
            "foot_contacts": self._foot_contacts().tolist(),
            "x_position": float(xy_position[0]),
            "y_position": float(xy_position[1]),
            "forward_distance": float(xy_offset[0]),
            "lateral_displacement": float(abs(xy_offset[1])),
            "mean_forward_velocity": float(mean_forward_velocity),
            "mean_abs_velocity_error": float(mean_abs_velocity_error),
            "mean_abs_yaw_rate_error": float(mean_abs_yaw_rate_error),
            "disturbance_count": self._disturbance_count,
            "applied_disturbance_force": self._applied_disturbance_force.copy().tolist(),
        }

    def _update_disturbance(self) -> None:
        self.data.xfrc_applied.fill(0.0)
        self._applied_disturbance_force.fill(0.0)

        next_step = self._step_count + 1
        if (
            self._disturbance_steps_remaining == 0
            and self.disturbance_force_scale > 0.0
            and self.disturbance_interval_steps > 0
            and next_step % self.disturbance_interval_steps == 0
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
        return build_policy_observation(
            joint_positions=self.data.qpos[7:].copy(),
            joint_velocities=self.data.qvel[6:].copy(),
            base_quaternion=self.data.qpos[3:7].copy(),
            base_angular_velocity=self.data.qvel[3:6].copy(),
            command=self.command,
        )

    def _reward_terms(self, action: np.ndarray) -> RewardTerms:
        torso_height = float(self.data.qpos[2])
        upright_cosine = float(self._torso_up()[2])
        linear_x_velocity = float(self.data.qvel[0])
        linear_y_velocity = float(self.data.qvel[1])
        yaw_rate = float(self.data.qvel[5])
        base_angular_velocity = self.data.qvel[3:6].copy()
        velocity_error = linear_x_velocity - float(self.command[0])
        yaw_rate_error = yaw_rate - float(self.command[1])
        command_tracking = np.exp(-(3.0 * velocity_error**2 + 0.8 * yaw_rate_error**2))
        control_cost = 0.08 * float(np.mean(np.square(action)))
        height_score = max(0.0, 1.0 - abs(torso_height - NOMINAL_TORSO_HEIGHT))
        foot_contacts = self._foot_contacts()
        support_count = float(np.sum(foot_contacts))
        command_speed = abs(float(self.command[0])) + 0.5 * abs(float(self.command[1]))
        moving_command = command_speed > 0.05
        stability = float(
            np.exp(
                -(
                    5.0 * linear_y_velocity**2
                    + 0.5 * velocity_error**2
                    + 0.8 * float(np.dot(base_angular_velocity, base_angular_velocity))
                )
            )
        )
        direction = np.sign(float(self.command[0]))
        forward_progress = 0.0
        if direction != 0.0:
            forward_progress = float(
                np.clip(direction * linear_x_velocity, 0.0, abs(float(self.command[0])) + 0.1)
            )
            forward_progress *= 0.5

        if moving_command:
            gait_balance = float(
                np.exp(-((support_count - 1.0) ** 2)) * np.exp(-2.0 * max(0.0, 1.0 - support_count))
            )
        else:
            gait_balance = 1.0 if support_count >= 1.0 else 0.0

        pose_error = self.data.qpos[7:] - RESET_POSE
        pose_weight = float(np.exp(-7.5 * command_speed))
        pose_regularization = pose_weight * float(
            np.exp(-2.5 * float(np.mean(np.square(pose_error))))
        )
        action_smoothness_cost = 0.08 * float(np.mean(np.square(action - self._previous_action)))

        return RewardTerms(
            survive=1.0,
            upright=max(0.0, upright_cosine),
            height=height_score,
            command_tracking=float(command_tracking),
            stability=stability,
            forward_progress=forward_progress,
            gait_balance=gait_balance,
            pose_regularization=pose_regularization,
            control_cost=control_cost,
            action_smoothness_cost=action_smoothness_cost,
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

    def set_disturbance_force_scale(self, force_scale: float) -> None:
        force_scale = float(force_scale)
        if force_scale < 0.0:
            raise ValueError("disturbance force scale must be non-negative")
        self.disturbance_force_scale = force_scale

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

    def _sample_base_pose(self, options: dict[str, Any], *, command: np.ndarray) -> np.ndarray:
        base_xy_noise_scale = float(options.get("base_xy_noise_scale", self.base_xy_noise_scale))
        base_tilt_noise_scale = float(options.get("base_tilt_noise_scale", self.base_tilt_noise_scale))
        x_position = self.np_random.uniform(-base_xy_noise_scale, base_xy_noise_scale)
        y_position = self.np_random.uniform(-base_xy_noise_scale, base_xy_noise_scale)
        roll = self.np_random.uniform(-base_tilt_noise_scale, base_tilt_noise_scale)
        pitch = self.np_random.uniform(-base_tilt_noise_scale, base_tilt_noise_scale)
        pitch -= 0.04 * float(np.clip(command[0], -0.25, 0.25) / 0.25)
        quaternion = _roll_pitch_to_quaternion(roll, pitch)
        return np.array([x_position, y_position, NOMINAL_TORSO_HEIGHT, *quaternion], dtype=np.float64)

    def _sample_velocity_noise(self, options: dict[str, Any], *, command: np.ndarray) -> np.ndarray:
        reset_noise_scale = float(options.get("reset_noise_scale", self.reset_noise_scale))
        joint_velocity_noise = self.np_random.uniform(
            low=-reset_noise_scale,
            high=reset_noise_scale,
            size=self.data.qvel.shape[0],
        )
        command_velocity_scale = float(options.get("command_velocity_scale", 0.35))
        joint_velocity_noise[0] += command_velocity_scale * float(command[0])
        joint_velocity_noise[5] += command_velocity_scale * float(command[1])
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
