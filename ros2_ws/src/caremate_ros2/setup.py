from setuptools import find_packages, setup
import os
from glob import glob

package_name = "caremate_ros2"

setup(
    name=package_name,
    version="1.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.py")),
        (os.path.join("share", package_name, "urdf"), glob("urdf/*")),
        (os.path.join("share", package_name, "rviz"), glob("rviz/*")),
        (os.path.join("share", package_name, "worlds"), glob("worlds/*.sdf")),
        (os.path.join("share", package_name, "models", "caremate_robot"),
         glob("models/caremate_robot/*")),
    ],
    install_requires=["setuptools", "numpy"],
    zip_safe=True,
    maintainer="CareMate Group",
    maintainer_email="2025aa05083@wilp.bits-pilani.ac.in",
    description="CareMate assisted-living robot — Assignment 1 ROS 2 package",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "caremate_map_server = caremate_ros2.nodes.map_server_node:main",
            "caremate_medication_sim = caremate_ros2.nodes.medication_sim_node:main",
            "caremate_scan_eval = caremate_ros2.nodes.scan_eval_node:main",
            "caremate_gazebo_driver = caremate_ros2.nodes.gazebo_route_driver:main",
            "caremate_gazebo_scan_logger = caremate_ros2.nodes.gazebo_scan_logger:main",
        ],
    },
)