"""v2: Gazebo Harmonic + ROS 2 Jazzy. Does not replace the RViz launch."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction, SetEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _gz_and_spawn(context, *args, **kwargs):
    pkg = get_package_share_directory("caremate_ros2")
    scenario = context.launch_configurations.get("scenario", "obstructed")
    if scenario not in ("clear", "obstructed"):
        scenario = "obstructed"
    world = os.path.join(pkg, "worlds", f"caremate_{scenario}.sdf")
    gz_launch = os.path.join(
        get_package_share_directory("ros_gz_sim"), "launch", "gz_sim.launch.py")
    robot_sdf = os.path.join(pkg, "models", "caremate_robot", "model.sdf")
    return [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(gz_launch),
            launch_arguments={"gz_args": f"-r -v 1 {world}"}.items(),
        ),
        Node(
            package="ros_gz_sim",
            executable="create",
            output="screen",
            arguments=[
                "-name", "caremate_robot",
                "-file", robot_sdf,
                "-x", "1.45", "-y", "3.75", "-z", "0.12",
                "-Y", "-0.15",
            ],
        ),
    ]


def generate_launch_description():
    pkg = get_package_share_directory("caremate_ros2")
    scenario = LaunchConfiguration("scenario")
    models = os.path.join(pkg, "models")
    rviz_cfg = os.path.join(pkg, "rviz", "caremate.rviz")

    return LaunchDescription([
        DeclareLaunchArgument("scenario", default_value="obstructed"),
        SetEnvironmentVariable("GZ_SIM_RESOURCE_PATH", models),
        OpaqueFunction(function=_gz_and_spawn),
        Node(
            package="ros_gz_sim",
            executable="create",
            output="screen",
            arguments=[
                "-name", "caremate_robot",
                "-file", robot_sdf,
                "-x", "1.45", "-y", "3.75", "-z", "0.12",
                "-Y", "-0.15",
            ],
        ),
        Node(
            package="ros_gz_bridge",
            executable="parameter_bridge",
            output="screen",
            arguments=[
                "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock",
                "/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist",
                "/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry",
                "/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan",
                "/tf@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V",
            ],
        ),
        Node(package="caremate_ros2", executable="caremate_gazebo_driver", output="screen"),
        Node(package="caremate_ros2", executable="caremate_gazebo_scan_logger", output="screen",
             parameters=[{"scenario": scenario}]),
        Node(package="rviz2", executable="rviz2", output="screen",
             arguments=["-d", rviz_cfg]),
    ])