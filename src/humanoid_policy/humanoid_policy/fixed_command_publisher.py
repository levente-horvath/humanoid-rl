from __future__ import annotations

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node


class FixedCommandPublisher(Node):
    def __init__(self) -> None:
        super().__init__("fixed_command_publisher")
        self.declare_parameter("cmd_vel_topic", "/humanoid_policy/cmd_vel")
        self.declare_parameter("command_x", 0.0)
        self.declare_parameter("command_yaw", 0.0)
        self.declare_parameter("publish_period", 0.1)

        topic = str(self.get_parameter("cmd_vel_topic").value)
        self._command_x = float(self.get_parameter("command_x").value)
        self._command_yaw = float(self.get_parameter("command_yaw").value)
        publish_period = float(self.get_parameter("publish_period").value)

        self._publisher = self.create_publisher(Twist, topic, 10)
        self._timer = self.create_timer(publish_period, self._publish_command)
        self.get_logger().info(
            "Publishing fixed cmd_vel commands on "
            f"{topic}: linear.x={self._command_x:.3f}, angular.z={self._command_yaw:.3f}"
        )

    def _publish_command(self) -> None:
        msg = Twist()
        msg.linear.x = self._command_x
        msg.angular.z = self._command_yaw
        self._publisher.publish(msg)


def main() -> None:
    rclpy.init()
    node = FixedCommandPublisher()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
