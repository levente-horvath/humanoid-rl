from __future__ import annotations

from typing import Sequence

import rclpy
import numpy as np
from geometry_msgs.msg import Twist
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Float64MultiArray, String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint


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

STAND_POSITIONS = [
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
]
DEFAULT_COMMAND = np.array([0.0, 0.0], dtype=np.float64)


class PolicyNode(Node):
    def __init__(self) -> None:
        super().__init__("humanoid_policy")
        self.declare_parameter(
            "command_topic",
            "/joint_trajectory_controller/joint_trajectory",
        )
        self.declare_parameter("trajectory_duration", 0.75)
        self.declare_parameter("publish_period", 0.5)
        self.declare_parameter("require_imu", True)
        self.declare_parameter("cmd_vel_topic", "/humanoid_policy/cmd_vel")
        self.declare_parameter("stand_positions", STAND_POSITIONS)

        self._trajectory_duration = float(self.get_parameter("trajectory_duration").value)
        self._require_imu = bool(self.get_parameter("require_imu").value)
        publish_period = float(self.get_parameter("publish_period").value)
        stand_positions = list(self.get_parameter("stand_positions").value)
        self._stand_positions = [float(value) for value in stand_positions]
        if len(self._stand_positions) != len(JOINT_NAMES):
            raise ValueError("stand_positions length must match JOINT_NAMES length")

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
        self._publish_status("active")
        self._publish_observation()
        command = JointTrajectory()
        command.joint_names = JOINT_NAMES

        point = JointTrajectoryPoint()
        point.positions = self._stand_positions
        point.time_from_start = Duration(seconds=self._trajectory_duration).to_msg()
        command.points = [point]
        self._publisher.publish(command)

        if not self._published_once:
            self._published_once = True
            self.get_logger().info(
                "Published standing policy command after receiving joint state and IMU data."
            )

    def _readiness_reason(self) -> str | None:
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

    def _publish_observation(self) -> None:
        assert self._latest_joint_state is not None
        if self._latest_imu is None:
            return

        joint_index = {name: index for index, name in enumerate(self._latest_joint_state.name)}
        positions = []
        velocities = []
        for joint_name in JOINT_NAMES:
            index = joint_index[joint_name]
            positions.append(float(self._latest_joint_state.position[index]))
            velocities.append(float(self._latest_joint_state.velocity[index]))

        imu = self._latest_imu
        msg = Float64MultiArray()
        msg.data = [
            *positions,
            *velocities,
            float(self._command[0]),
            float(self._command[1]),
            float(imu.orientation.x),
            float(imu.orientation.y),
            float(imu.orientation.z),
            float(imu.orientation.w),
            float(imu.angular_velocity.x),
            float(imu.angular_velocity.y),
            float(imu.angular_velocity.z),
            float(imu.linear_acceleration.x),
            float(imu.linear_acceleration.y),
            float(imu.linear_acceleration.z),
        ]
        self._observation_publisher.publish(msg)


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
