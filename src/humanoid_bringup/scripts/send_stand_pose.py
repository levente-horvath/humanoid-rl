#!/usr/bin/env python3

import argparse

import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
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


class StandPosePublisher(Node):
    def __init__(self, duration_sec: float) -> None:
        super().__init__("send_stand_pose")
        self._duration_sec = duration_sec
        self._publisher = self.create_publisher(
            JointTrajectory,
            "/joint_trajectory_controller/joint_trajectory",
            10,
        )
        self._timer = self.create_timer(0.25, self._publish_when_ready)
        self._attempts = 0

    def _publish_when_ready(self) -> None:
        self._attempts += 1
        subscribers = self._publisher.get_subscription_count()
        if subscribers == 0 and self._attempts < 20:
            self.get_logger().info("Waiting for joint_trajectory_controller subscriber...")
            return

        msg = JointTrajectory()
        msg.joint_names = JOINT_NAMES

        point = JointTrajectoryPoint()
        point.positions = STAND_POSITIONS
        point.time_from_start = Duration(seconds=self._duration_sec).to_msg()
        msg.points = [point]

        self._publisher.publish(msg)
        self.get_logger().info(
            f"Published stand pose trajectory over {self._duration_sec:.2f}s."
        )
        self._timer.cancel()
        self.create_timer(0.25, self._shutdown_once)

    def _shutdown_once(self) -> None:
        raise SystemExit(0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Send a nominal stand pose trajectory.")
    parser.add_argument(
        "--duration",
        type=float,
        default=2.0,
        help="Time in seconds for the controller to reach the commanded pose.",
    )
    args = parser.parse_args()

    rclpy.init()
    node = StandPosePublisher(duration_sec=args.duration)
    try:
        rclpy.spin(node)
    except SystemExit:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
