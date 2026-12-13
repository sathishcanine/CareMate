"""Launch map server, medication simulation, scan evaluation and RViz (ROS 2 Jazzy)."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    pkg = get_package_share_directory("caremate_ros2")
    rviz_cfg = os.path.join(pkg, "rviz", "caremate.rviz")
    urdf = os.path.join(pkg, "urdf", "caremate.urdf")

    scenario = LaunchConfiguration("scenario")
    seed = LaunchConfiguration("seed")

    with open(urdf, "r", encoding="utf-8") as f:
        robot_desc = f.read()

    return LaunchDescription([
        DeclareLaunchArgument("scenario", default_value="obstructed",
                              description="'clear' or 'obstructed' world"),
        DeclareLaunchArgument("seed", default_value="528"),
        Node(package="caremate_ros2", executable="caremate_map_server", output="screen",
             parameters=[{"scenario": scenario}]),
        Node(package="caremate_ros2", executable="caremate_scan_eval", output="screen",
             parameters=[{"seed": seed}]),
        Node(package="caremate_ros2", executable="caremate_medication_sim", output="screen",
             parameters=[{"scenario": scenario, "seed": seed, "rate_hz": 20.0,
                          "realtime_factor": 2.0, "scan_every": 4}]),
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             output="screen",
             parameters=[{"robot_description": ParameterValue(robot_desc, value_type=str)}]),
        Node(package="joint_state_publisher", executable="joint_state_publisher",
             output="screen", parameters=[{"rate": 20}]),
        Node(package="rviz2", executable="rviz2", output="screen",
             arguments=["-d", rviz_cfg]),
    ])