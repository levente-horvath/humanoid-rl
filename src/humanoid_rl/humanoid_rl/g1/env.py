"""A walking environment for the Unitree G1.

No hand-designed gait reference. The policy commands joint targets directly and
the stepping pattern has to emerge from the reward, because a positional
reference tuned on another robot moves G1 by toppling rather than by walking.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from humanoid_rl.g1.model import STANCE_POSE, G1Model

# The stock Menagerie timestep is 0.002 s. Training uses 0.004 s for twice the
# throughput; policies are verified at the stock timestep afterwards so that a
# gait exploiting the coarser integration does not go unnoticed.
DEFAULT_PHYSICS_TIMESTEP = 0.004
CONTROL_HZ = 50.0
ACTION_SCALE = 0.25
GRAVITY_UNIT = np.array([0.0, 0.0, -1.0], dtype=np.float64)

# Below this upright cosine or base height the robot is falling, not walking.
MIN_UPRIGHT = 0.70
MIN_BASE_HEIGHT_RATIO = 0.65

COMMAND_DEADBAND = 0.05
TARGET_AIR_TIME = 0.35


@dataclass
class RewardWeights:
    tracking_lin_vel: float = 1.5
    tracking_ang_vel: float = 0.5
    alive: float = 0.25
    lin_vel_z: float = -2.0
    ang_vel_xy: float = -0.05
    orientation: float = -1.0
    base_height: float = -10.0
    action_rate: float = -0.01
    joint_velocity: float = -1e-3
    joint_limits: float = -1.0
    feet_air_time: float = 1.5
    feet_slip: float = -0.1
    termination: float = -10.0


@dataclass
class CommandRanges:
    linear_x: tuple[float, float] = (0.3, 0.7)
    linear_y: tuple[float, float] = (0.0, 0.0)
    yaw_rate: tuple[float, float] = (0.0, 0.0)


class G1WalkEnv(gym.Env[np.ndarray, np.ndarray]):
    metadata = {"render_modes": ["human"], "render_fps": 50}

    def __init__(
        self,
        *,
        max_episode_steps: int = 1_000,
        physics_timestep: float = DEFAULT_PHYSICS_TIMESTEP,
        reset_noise_scale: float = 0.02,
        push_velocity_scale: float = 0.0,
        command_ranges: CommandRanges | None = None,
        reward_weights: RewardWeights | None = None,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.robot = G1Model()
        self.model = self.robot.mj_model
        self.model.opt.timestep = float(physics_timestep)
        self.decimation = int(round(1.0 / (CONTROL_HZ * float(physics_timestep))))
        if self.decimation < 1:
            raise ValueError("physics_timestep is too coarse for the control rate")
        self.data = mujoco.MjData(self.model)
        self.max_episode_steps = max_episode_steps
        self.reset_noise_scale = reset_noise_scale
        self.push_velocity_scale = push_velocity_scale
        self.commands = command_ranges or CommandRanges()
        self.weights = reward_weights or RewardWeights()
        self.render_mode = render_mode

        self.control_dt = self.model.opt.timestep * self.decimation
        self.metadata = {**type(self).metadata, "render_fps": round(1.0 / self.control_dt)}

        self.joint_count = len(STANCE_POSE)
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.joint_count,), dtype=np.float32
        )
        observation_dim = 3 + 3 + 3 + self.joint_count * 3
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(observation_dim,), dtype=np.float64
        )

        self.command = np.zeros(3, dtype=np.float64)
        self._previous_action = np.zeros(self.joint_count, dtype=np.float64)
        self._air_time = np.zeros(2, dtype=np.float64)
        self._step_count = 0
        self._viewer: Any | None = None

    # -- gym API ---------------------------------------------------------

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        options = options or {}
        mujoco.mj_resetData(self.model, self.data)

        self.data.qpos[:] = self.robot.default_qpos
        self.data.qpos[2] = self.robot.stance_height
        noise = float(options.get("reset_noise_scale", self.reset_noise_scale))
        if noise > 0.0:
            self.data.qpos[self.robot.leg_qpos_indices] += self.np_random.uniform(
                -noise, noise, size=self.joint_count
            )
            self.data.qvel[:6] = self.np_random.uniform(-noise, noise, size=6)
        if self.push_velocity_scale > 0.0:
            self.data.qvel[:2] += self.np_random.uniform(
                -self.push_velocity_scale, self.push_velocity_scale, size=2
            )
        self.data.ctrl[:] = self.robot.default_ctrl

        command = options.get("command")
        self.command[:] = (
            np.asarray(command, dtype=np.float64)
            if command is not None
            else self._sample_command()
        )

        mujoco.mj_forward(self.model, self.data)
        self._previous_action.fill(0.0)
        self._air_time.fill(0.0)
        self._step_count = 0
        return self._observation(), self._info(terminated=False, truncated=False)

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        targets = np.clip(
            STANCE_POSE + ACTION_SCALE * action,
            self.robot.joint_limits_low,
            self.robot.joint_limits_high,
        )
        self.data.ctrl[:] = self.robot.default_ctrl
        self.data.ctrl[self.robot.leg_actuator_indices] = targets

        for _ in range(self.decimation):
            mujoco.mj_step(self.model, self.data)
        self._step_count += 1

        contacts = self.robot.foot_contacts(self.data)
        reward_terms = self._reward_terms(action, contacts)
        self._update_air_time(contacts)
        self._previous_action = action.copy()

        terminated = self._is_fallen()
        truncated = self._step_count >= self.max_episode_steps
        reward = sum(reward_terms.values())
        if terminated:
            reward += self.weights.termination

        if self.render_mode == "human":
            self.render()
        info = self._info(terminated=terminated, truncated=truncated)
        info["reward_terms"] = reward_terms
        return self._observation(), float(reward), terminated, truncated, info

    # -- state -----------------------------------------------------------

    def _base_rotation(self) -> np.ndarray:
        return self.data.xmat[self.robot.base_body_id].reshape(3, 3)

    def _projected_gravity(self) -> np.ndarray:
        return self._base_rotation().T @ GRAVITY_UNIT

    def _base_linear_velocity(self) -> np.ndarray:
        return self._base_rotation().T @ self.data.qvel[:3]

    def _base_angular_velocity(self) -> np.ndarray:
        return self._base_rotation().T @ self.data.qvel[3:6]

    def _joint_positions(self) -> np.ndarray:
        return self.data.qpos[self.robot.leg_qpos_indices]

    def _joint_velocities(self) -> np.ndarray:
        return self.data.qvel[self.robot.leg_qvel_indices]

    def _observation(self) -> np.ndarray:
        return np.concatenate(
            [
                self._base_angular_velocity(),
                self._projected_gravity(),
                self.command,
                self._joint_positions() - STANCE_POSE,
                0.05 * self._joint_velocities(),
                self._previous_action,
            ]
        )

    def _is_fallen(self) -> bool:
        upright = -float(self._projected_gravity()[2])
        height = float(self.data.qpos[2])
        return (
            upright < MIN_UPRIGHT
            or height < MIN_BASE_HEIGHT_RATIO * self.robot.stance_height
        )

    # -- reward ----------------------------------------------------------

    def _reward_terms(
        self, action: np.ndarray, contacts: np.ndarray
    ) -> dict[str, float]:
        weights = self.weights
        linear_velocity = self._base_linear_velocity()
        angular_velocity = self._base_angular_velocity()
        gravity = self._projected_gravity()

        linear_error = np.sum(np.square(self.command[:2] - linear_velocity[:2]))
        yaw_error = float(self.command[2] - angular_velocity[2]) ** 2
        height_error = float(self.data.qpos[2]) - self.robot.stance_height

        joint_positions = self._joint_positions()
        over = np.clip(joint_positions - self.robot.joint_limits_high, 0.0, None)
        under = np.clip(self.robot.joint_limits_low - joint_positions, 0.0, None)

        terms = {
            "tracking_lin_vel": weights.tracking_lin_vel * float(np.exp(-linear_error / 0.25)),
            "tracking_ang_vel": weights.tracking_ang_vel * float(np.exp(-yaw_error / 0.25)),
            "alive": weights.alive,
            "lin_vel_z": weights.lin_vel_z * float(linear_velocity[2]) ** 2,
            "ang_vel_xy": weights.ang_vel_xy * float(np.sum(np.square(angular_velocity[:2]))),
            "orientation": weights.orientation * float(np.sum(np.square(gravity[:2]))),
            "base_height": weights.base_height * height_error**2,
            "action_rate": weights.action_rate
            * float(np.sum(np.square(action - self._previous_action))),
            "joint_velocity": weights.joint_velocity
            * float(np.sum(np.square(self._joint_velocities()))),
            "joint_limits": weights.joint_limits * float(np.sum(over + under)),
            "feet_air_time": weights.feet_air_time * self._air_time_reward(contacts),
            "feet_slip": weights.feet_slip * self._foot_slip(contacts),
        }
        return terms

    def _air_time_reward(self, contacts: np.ndarray) -> float:
        """Credit each touchdown for the swing time that preceded it.

        This is what makes a gait appear: standing still earns nothing, and
        shuffling with tiny swings earns less than deliberate steps.
        """
        if np.linalg.norm(self.command[:2]) < COMMAND_DEADBAND:
            return 0.0
        touchdown = (contacts > 0.0) & (self._air_time > 0.0)
        return float(np.sum((self._air_time[touchdown] - TARGET_AIR_TIME)))

    def _foot_slip(self, contacts: np.ndarray) -> float:
        slip = 0.0
        for side, body_id in enumerate(self.robot.foot_body_ids):
            if contacts[side] > 0.0:
                velocity = self.data.cvel[body_id][3:5]
                slip += float(np.sum(np.square(velocity)))
        return slip

    def _update_air_time(self, contacts: np.ndarray) -> None:
        self._air_time = np.where(contacts > 0.0, 0.0, self._air_time + self.control_dt)

    # -- misc ------------------------------------------------------------

    def _sample_command(self) -> np.ndarray:
        return np.array(
            [
                self.np_random.uniform(*self.commands.linear_x),
                self.np_random.uniform(*self.commands.linear_y),
                self.np_random.uniform(*self.commands.yaw_rate),
            ],
            dtype=np.float64,
        )

    def _info(self, *, terminated: bool, truncated: bool) -> dict[str, Any]:
        linear_velocity = self._base_linear_velocity()
        return {
            "step_count": self._step_count,
            "terminated": terminated,
            "truncated": truncated,
            "command": self.command.copy().tolist(),
            "base_height": float(self.data.qpos[2]),
            "upright": -float(self._projected_gravity()[2]),
            "forward_velocity": float(linear_velocity[0]),
            "velocity_error": float(abs(self.command[0] - linear_velocity[0])),
            "x_position": float(self.data.qpos[0]),
            "foot_contacts": self.robot.foot_contacts(self.data).tolist(),
        }

    def render(self) -> None:
        if self.render_mode != "human":
            return
        if self._viewer is None:
            import mujoco.viewer

            self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
        self._viewer.sync()

    def close(self) -> None:
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
