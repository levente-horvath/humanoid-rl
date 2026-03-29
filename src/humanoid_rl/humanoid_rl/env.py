from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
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

try:
    from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
except ImportError:
    class PackageNotFoundError(Exception):
        pass

    def get_package_share_directory(_package_name: str) -> str:
        raise PackageNotFoundError


DEFAULT_COMMAND = np.array([0.0, 0.0], dtype=np.float64)
DEFAULT_COMMAND_BOUNDS = {
    "linear_x": (-0.3, 0.3),
    "yaw_rate": (-0.6, 0.6),
}
RESET_POSE = np.array(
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


@dataclass(frozen=True)
class RewardTerms:
    survive: float
    upright: float
    height: float
    command_tracking: float
    control_cost: float

    def as_dict(self) -> dict[str, float]:
        return {
            "survive": self.survive,
            "upright": self.upright,
            "height": self.height,
            "command_tracking": self.command_tracking,
            "control_cost": self.control_cost,
        }

    @property
    def total(self) -> float:
        return (
            self.survive
            + self.upright
            + self.height
            + self.command_tracking
            - self.control_cost
        )


class HumanoidStandEnv(gym.Env[np.ndarray, np.ndarray]):
    metadata = {"render_modes": ["human"], "render_fps": 50}

    def __init__(
        self,
        frame_skip: int = 5,
        reset_noise_scale: float = 0.02,
        max_episode_steps: int = 1_000,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.frame_skip = frame_skip
        self.reset_noise_scale = reset_noise_scale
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

        obs_dim = self.joint_count * 2 + 4 + 3 + DEFAULT_COMMAND.size + 2
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_dim,),
            dtype=np.float64,
        )

        self.command = DEFAULT_COMMAND.copy()
        self.command_bounds = DEFAULT_COMMAND_BOUNDS.copy()
        self._viewer: Any | None = None
        self._step_count = 0

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        options = options or {}

        mujoco.mj_resetData(self.model, self.data)

        self.data.qpos[:7] = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        pose_noise = self.np_random.uniform(
            low=-self.reset_noise_scale,
            high=self.reset_noise_scale,
            size=self.joint_count,
        )
        velocity_noise = self.np_random.uniform(
            low=-self.reset_noise_scale,
            high=self.reset_noise_scale,
            size=self.data.qvel.shape[0],
        )

        self.data.qpos[7:] = RESET_POSE + pose_noise
        self.data.qvel[:] = velocity_noise
        self.data.ctrl[:] = np.zeros(self.joint_count, dtype=np.float64)
        self.command[:] = self._resolve_command(options)

        mujoco.mj_forward(self.model, self.data)
        self._step_count = 0

        observation = self._get_observation()
        info = self._build_info(terminated=False, truncated=False)
        return observation, info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        clipped_action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self.data.ctrl[:] = clipped_action

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        self._step_count += 1

        observation = self._get_observation()
        reward_terms = self._reward_terms(clipped_action)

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
            "foot_contacts": self._foot_contacts().tolist(),
        }

    def _get_observation(self) -> np.ndarray:
        joint_positions = self.data.qpos[7:].copy()
        joint_velocities = self.data.qvel[6:].copy()
        base_quaternion = self.data.qpos[3:7].copy()
        base_angular_velocity = self.data.qvel[3:6].copy()
        foot_contacts = self._foot_contacts()
        return np.concatenate(
            [
                joint_positions,
                joint_velocities,
                base_quaternion,
                base_angular_velocity,
                self.command,
                foot_contacts,
            ]
        )

    def _reward_terms(self, action: np.ndarray) -> RewardTerms:
        torso_height = float(self.data.qpos[2])
        upright_cosine = float(self._torso_up()[2])
        linear_x_velocity = float(self.data.qvel[0])
        yaw_rate = float(self.data.qvel[5])
        velocity_error = linear_x_velocity - float(self.command[0])
        yaw_rate_error = yaw_rate - float(self.command[1])
        command_tracking = np.exp(-(2.0 * velocity_error**2 + 0.5 * yaw_rate_error**2))
        control_cost = 0.01 * float(np.mean(np.square(action)))
        height_score = max(0.0, 1.0 - abs(torso_height - 1.0))

        return RewardTerms(
            survive=1.0,
            upright=max(0.0, upright_cosine),
            height=height_score,
            command_tracking=float(command_tracking),
            control_cost=control_cost,
        )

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

    def _resolve_command(self, options: dict[str, Any]) -> np.ndarray:
        if "command" in options:
            return np.asarray(options["command"], dtype=np.float64)

        if options.get("sample_command", False):
            return np.array(
                [
                    self.np_random.uniform(*self.command_bounds["linear_x"]),
                    self.np_random.uniform(*self.command_bounds["yaw_rate"]),
                ],
                dtype=np.float64,
            )

        return DEFAULT_COMMAND.copy()


def _resolve_model_path() -> Path:
    try:
        share_dir = Path(get_package_share_directory("humanoid_rl"))
        candidate = share_dir / "models" / "humanoid.xml"
        if candidate.exists():
            return candidate
    except PackageNotFoundError:
        pass

    return Path(__file__).resolve().parents[1] / "models" / "humanoid.xml"
