"""Slide CareMate along the yellow medication polyline in Gazebo world frame."""
import math

import numpy as np
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node

from caremate_ros2.core.home_map import GAZEBO_WAYPOINTS, PAUSE_AT, WAYPOINTS
from caremate_ros2.core.motion_model import wrap
from caremate_ros2.ros_utils import quat_to_yaw, run


def _dense_goals(step_m: float = 0.22):
    goals = []
    for i in range(len(GAZEBO_WAYPOINTS) - 1):
        _n0, x0, y0 = GAZEBO_WAYPOINTS[i]
        n1, x1, y1 = GAZEBO_WAYPOINTS[i + 1]
        dx, dy = x1 - x0, y1 - y0
        dist = math.hypot(dx, dy)
        nseg = max(1, int(round(dist / step_m)))
        for k in range(1, nseg + 1):
            t = k / nseg
            name = n1 if k == nseg else f"seg_{i}_{k}"
            goals.append((name, x0 + t * dx, y0 + t * dy))
    return goals


class GazeboRouteDriver(Node):
    def __init__(self):
        super().__init__("caremate_gazebo_driver")
        self.v_cruise = float(self.declare_parameter("v_cruise", 0.32).value)
        self.w_max = float(self.declare_parameter("w_max", 1.2).value)
        self.goal_tol = float(self.declare_parameter("goal_tol", 0.12).value)

        self.goals = _dense_goals()
        self.gi = 0
        self.pause_left = 0.0
        self.pose = None
        self._off = np.zeros(2)
        self._aligned = False
        self.pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.create_subscription(Odometry, "/odom", self._on_odom, 20)
        self.create_timer(0.05, self._tick)
        self.get_logger().info(
            f"Gazebo world-frame route: {len(self.goals)} points on the yellow line")

    def _on_odom(self, msg: Odometry):
        p = msg.pose.pose
        x, y = p.position.x, p.position.y
        yaw = quat_to_yaw(p.orientation)
        if not self._aligned:
            self._aligned = True
            dock_x, dock_y = WAYPOINTS[0][1], WAYPOINTS[0][2]
            if math.hypot(x - dock_x, y - dock_y) > 1.0 and math.hypot(x, y) < 0.8:
                self._off = np.array([dock_x, dock_y])
                self.get_logger().warn("odom near (0,0); shifting by dock")
            else:
                self.get_logger().info(f"odom at ({x:.2f}, {y:.2f}) yaw={yaw:.2f}")
        self.pose = np.array([x + self._off[0], y + self._off[1], yaw])

    def _tick(self):
        cmd = Twist()
        if self.pose is None or self.gi >= len(self.goals):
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
            if name in PAUSE_AT or not name.startswith("seg_"):
                self.get_logger().info(f"reached {name}")
            self.pause_left = float(PAUSE_AT.get(name, 0.0))
            self.gi += 1
            self.pub.publish(cmd)
            return

        heading = math.atan2(dy, dx)
        v = min(self.v_cruise, 1.4 * dist)
        # VelocityControl is world-frame: slide toward the next yellow point.
        cmd.linear.x = v * math.cos(heading)
        cmd.linear.y = v * math.sin(heading)
        cmd.linear.z = 0.0
        err = float(wrap(heading - self.pose[2]))
        cmd.angular.z = float(np.clip(2.2 * err, -self.w_max, self.w_max))
        self.pub.publish(cmd)


def main():
    run(GazeboRouteDriver)


if __name__ == "__main__":
    main()
