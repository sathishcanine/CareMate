"""Drive CareMate along the medication waypoints using Gazebo /odom and /cmd_vel."""
import math

import numpy as np
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node

from caremate_ros2.core.home_map import PAUSE_AT, WAYPOINTS
from caremate_ros2.core.motion_model import wrap
from caremate_ros2.ros_utils import quat_to_yaw, run


class GazeboRouteDriver(Node):
    def __init__(self):
        super().__init__("caremate_gazebo_driver")
        self.v_cruise = float(self.declare_parameter("v_cruise", 0.28).value)
        self.w_max = float(self.declare_parameter("w_max", 0.9).value)
        self.goal_tol = float(self.declare_parameter("goal_tol", 0.18).value)
        self.heading_tol = float(self.declare_parameter("heading_tol", 0.25).value)

        self.goals = [(n, x, y) for n, x, y in WAYPOINTS[1:]]
        self.gi = 0
        self.pause_left = 0.0
        self.pose = None
        self.pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.create_subscription(Odometry, "/odom", self._on_odom, 20)
        self.create_timer(0.05, self._tick)
        self.get_logger().info(f"Gazebo route: {len(self.goals)} goals after dock")

    def _on_odom(self, msg: Odometry):
        p = msg.pose.pose
        self.pose = np.array([p.position.x, p.position.y, quat_to_yaw(p.orientation)])

    def _tick(self):
        cmd = Twist()
        if self.pose is None:
            self.pub.publish(cmd)
            return
        if self.gi >= len(self.goals):
            self.pub.publish(cmd)
            return
        if self.pause_left > 0:
            self.pause_left -= 0.05
            self.pub.publish(cmd)
            return

        name, gx, gy = self.goals[self.gi]
        dx, dy = gx - self.pose[0], gy - self.pose[1]
        dist = math.hypot(dx, dy)
        if dist < self.goal_tol:
            self.get_logger().info(f"reached {name}")
            self.pause_left = float(PAUSE_AT.get(name, 0.4))
            self.gi += 1
            self.pub.publish(cmd)
            return

        heading = math.atan2(dy, dx)
        err = float(wrap(heading - self.pose[2]))
        if abs(err) > self.heading_tol:
            cmd.angular.z = float(np.clip(1.6 * err, -self.w_max, self.w_max))
        else:
            v = self.v_cruise if name != "recliner" or dist > 1.2 else 0.15
            cmd.linear.x = v
            cmd.angular.z = float(np.clip(1.2 * err, -self.w_max, self.w_max))
        self.pub.publish(cmd)


def main():
    run(GazeboRouteDriver)


if __name__ == "__main__":
    main()