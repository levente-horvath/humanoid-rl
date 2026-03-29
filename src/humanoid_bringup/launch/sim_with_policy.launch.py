from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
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
                    }
                ],
            ),
        ]
    )
