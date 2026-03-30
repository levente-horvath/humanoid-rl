from __future__ import annotations

from pathlib import Path
import sys
from typing import Sequence
import warnings

import numpy as np
from geometry_msgs.msg import Twist
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Float64MultiArray, String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint


def _add_repo_venv_site_packages() -> None:
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    for parent in Path(__file__).resolve().parents:
        candidate = parent / ".venv" / "lib" / version / "site-packages"
        if candidate.exists():
            sys.path.insert(0, str(candidate))
            return


_add_repo_venv_site_packages()

from humanoid_rl.policy_interface import (  # noqa: E402
    JOINT_NAMES,
    OBSERVATION_DIM,
    STAND_POSITIONS,
    build_policy_observation,
    normalized_action_to_joint_positions,
)
from humanoid_policy.checkpoint_utils import resolve_policy_checkpoint_path  # noqa: E402


DEFAULT_COMMAND = np.array([0.0, 0.0], dtype=np.float64)


class PolicyNode(Node):
    def __init__(self) -> None:
        super().__init__("humanoid_policy")
        self.declare_parameter(
            "command_topic",
            "/joint_trajectory_controller/joint_trajectory",
        )
        # Walking policies need a much faster command stream than the original
        # standing-oriented defaults to avoid large hold/interpolation gaps.
        self.declare_parameter("trajectory_duration", 0.04)
        self.declare_parameter("publish_period", 0.02)
        self.declare_parameter("require_imu", True)
        self.declare_parameter("cmd_vel_topic", "/humanoid_policy/cmd_vel")
        self.declare_parameter("stand_positions", STAND_POSITIONS.tolist())
        self.declare_parameter("policy_mode", "scripted")
        self.declare_parameter("policy_model_path", "")
        self.declare_parameter("policy_manifest_path", "")

        self._trajectory_duration = float(self.get_parameter("trajectory_duration").value)
        self._require_imu = bool(self.get_parameter("require_imu").value)
        publish_period = float(self.get_parameter("publish_period").value)
        self._policy_mode = str(self.get_parameter("policy_mode").value).strip().lower()
        self._policy_model_path = str(self.get_parameter("policy_model_path").value).strip()
        self._policy_manifest_path = str(
            self.get_parameter("policy_manifest_path").value
        ).strip()
        stand_positions = list(self.get_parameter("stand_positions").value)
        self._stand_positions = [float(value) for value in stand_positions]
        if len(self._stand_positions) != len(JOINT_NAMES):
            raise ValueError("stand_positions length must match JOINT_NAMES length")
        if self._policy_mode not in {"scripted", "learned"}:
            raise ValueError("policy_mode must be either 'scripted' or 'learned'")

        latched_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        command_topic = str(self.get_parameter("command_topic").value)
        self._publisher = self.create_publisher(JointTrajectory, command_topic, 10)
        self._status_publisher = self.create_publisher(
            String,
            "/humanoid_policy/status",
            latched_qos,
        )
        self._observation_publisher = self.create_publisher(
            Float64MultiArray,
            "/humanoid_policy/observation",
            latched_qos,
        )
        self._joint_state_sub = self.create_subscription(
            JointState,
            "/joint_states",
            self._handle_joint_state,
            10,
        )
        self._imu_sub = self.create_subscription(
            Imu,
            "/imu",
            self._handle_imu,
            10,
        )
        self._cmd_vel_sub = self.create_subscription(
            Twist,
            str(self.get_parameter("cmd_vel_topic").value),
            self._handle_cmd_vel,
            10,
        )
        self._timer = self.create_timer(publish_period, self._publish_command)

        self._latest_joint_state: JointState | None = None
        self._latest_imu: Imu | None = None
        self._command = DEFAULT_COMMAND.copy()
        self._published_once = False
        self._last_wait_reason = ""
        self._last_status = ""
        self._policy = self._load_policy()

    def _handle_joint_state(self, msg: JointState) -> None:
        self._latest_joint_state = msg

    def _handle_imu(self, msg: Imu) -> None:
        self._latest_imu = msg

    def _handle_cmd_vel(self, msg: Twist) -> None:
        self._command[:] = [float(msg.linear.x), float(msg.angular.z)]

    def _publish_command(self) -> None:
        wait_reason = self._readiness_reason()
        if wait_reason is not None:
            self._publish_status(wait_reason)
            if wait_reason != self._last_wait_reason:
                self.get_logger().info(wait_reason)
                self._last_wait_reason = wait_reason
            return

        self._last_wait_reason = ""
        observation = self._current_observation()
        self._publish_status("active")
        self._publish_observation(observation)
        command = JointTrajectory()
        command.joint_names = JOINT_NAMES

        point = JointTrajectoryPoint()
        point.positions = self._target_positions(observation)
        point.time_from_start = Duration(seconds=self._trajectory_duration).to_msg()
        command.points = [point]
        self._publisher.publish(command)

        if not self._published_once:
            self._published_once = True
            self.get_logger().info(f"Published {self._policy_mode} policy command stream.")

    def _readiness_reason(self) -> str | None:
        if self._policy_mode == "learned" and self._policy is None:
            return "Waiting for a learned policy checkpoint before publishing commands..."
        if self._latest_joint_state is None:
            return "Waiting for /joint_states before publishing policy commands..."
        if self._require_imu and self._latest_imu is None:
            return "Waiting for /imu before publishing policy commands..."
        if self._publisher.get_subscription_count() == 0:
            return "Waiting for joint trajectory controller subscriber..."
        missing = _missing_joints(self._latest_joint_state.name, JOINT_NAMES)
        if missing:
            return f"Waiting for expected joints in /joint_states: {', '.join(missing)}"
        return None

    def _publish_status(self, status: str) -> None:
        if status == self._last_status:
            return
        self._last_status = status
        msg = String()
        msg.data = status
        self._status_publisher.publish(msg)

    def _publish_observation(self, observation: np.ndarray) -> None:
        msg = Float64MultiArray()
        msg.data = observation.tolist()
        self._observation_publisher.publish(msg)

    def _current_observation(self) -> np.ndarray:
        assert self._latest_joint_state is not None

        joint_index = {name: index for index, name in enumerate(self._latest_joint_state.name)}
        positions = []
        velocities = []
        for joint_name in JOINT_NAMES:
            index = joint_index[joint_name]
            positions.append(float(self._latest_joint_state.position[index]))
            velocities.append(float(self._latest_joint_state.velocity[index]))

        if self._latest_imu is None:
            base_quaternion = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            base_angular_velocity = np.zeros(3, dtype=np.float64)
        else:
            imu = self._latest_imu
            base_quaternion = np.array(
                [
                    float(imu.orientation.w),
                    float(imu.orientation.x),
                    float(imu.orientation.y),
                    float(imu.orientation.z),
                ],
                dtype=np.float64,
            )
            base_angular_velocity = np.array(
                [
                    float(imu.angular_velocity.x),
                    float(imu.angular_velocity.y),
                    float(imu.angular_velocity.z),
                ],
                dtype=np.float64,
            )

        return build_policy_observation(
            joint_positions=np.asarray(positions, dtype=np.float64),
            joint_velocities=np.asarray(velocities, dtype=np.float64),
            base_quaternion=base_quaternion,
            base_angular_velocity=base_angular_velocity,
            command=self._command,
        )

    def _target_positions(self, observation: np.ndarray) -> list[float]:
        if self._policy_mode == "scripted":
            return list(self._stand_positions)

        assert self._policy is not None
        action, _ = self._policy.predict(observation, deterministic=True)
        return normalized_action_to_joint_positions(action).tolist()

    def _load_policy(self):
        if self._policy_mode != "learned":
            return None
        policy_path = resolve_policy_checkpoint_path(
            policy_model_path=self._policy_model_path,
            policy_manifest_path=self._policy_manifest_path,
        )
        if not policy_path.exists():
            raise FileNotFoundError(f"Learned policy checkpoint not found: {policy_path}")

        try:
            warnings.filterwarnings(
                "ignore",
                message="Unable to import Axes3D.*",
                category=UserWarning,
            )
            from stable_baselines3 import PPO
        except ImportError as exc:
            raise RuntimeError(
                "stable-baselines3 and torch must be available to run policy_mode=learned"
            ) from exc

        policy = PPO.load(str(policy_path))
        observation_shape = getattr(policy.observation_space, "shape", ())
        if observation_shape != (OBSERVATION_DIM,):
            raise ValueError(
                "Learned policy observation shape does not match the runtime contract. "
                "Retrain or export a checkpoint built without foot-contact placeholders."
            )

        self.get_logger().info(f"Loaded learned PPO policy from {policy_path}")
        return policy


def _missing_joints(observed: Sequence[str], expected: Sequence[str]) -> list[str]:
    observed_set = set(observed)
    return [joint for joint in expected if joint not in observed_set]


def main() -> None:
    rclpy.init()
    node = PolicyNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
