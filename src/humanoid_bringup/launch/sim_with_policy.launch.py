from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:
    bringup_share = FindPackageShare("humanoid_bringup")
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "policy_mode",
                default_value="scripted",
                description="Policy runtime mode: scripted or learned.",
            ),
            DeclareLaunchArgument(
                "policy_model_path",
                default_value="",
                description="Checkpoint path used when policy_mode=learned.",
            ),
            DeclareLaunchArgument(
                "policy_manifest_path",
                default_value="",
                description="best_checkpoint.json manifest used when policy_mode=learned.",
            ),
            DeclareLaunchArgument(
                "publish_command",
                default_value="false",
                description="Whether to publish a fixed /humanoid_policy/cmd_vel command.",
            ),
            DeclareLaunchArgument(
                "command_x",
                default_value="0.0",
                description="Fixed forward velocity command for policy playback.",
            ),
            DeclareLaunchArgument(
                "command_yaw",
                default_value="0.0",
                description="Fixed yaw-rate command for policy playback.",
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    PathJoinSubstitution([bringup_share, "launch", "sim.launch.py"])
                )
            ),
            Node(
                package="humanoid_policy",
                executable="policy_node",
                output="screen",
                parameters=[
                    {
                        "policy_mode": LaunchConfiguration("policy_mode"),
                        "policy_model_path": LaunchConfiguration("policy_model_path"),
                        "policy_manifest_path": LaunchConfiguration("policy_manifest_path"),
                    }
                ],
            ),
            Node(
                package="humanoid_policy",
                executable="fixed_command_publisher",
                output="screen",
                condition=IfCondition(LaunchConfiguration("publish_command")),
                parameters=[
                    {
                        "command_x": LaunchConfiguration("command_x"),
                        "command_yaw": LaunchConfiguration("command_yaw"),
                    }
                ],
            ),
        ]
    )
