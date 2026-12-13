"""Drive CareMate waypoint-to-waypoint along the yellow loop (world-frame slide)."""
import math

import numpy as np
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node

from caremate_ros2.core.home_map import GAZEBO_WAYPOINTS
from caremate_ros2.core.motion_model import wrap
from caremate_ros2.ros_utils import quat_to_yaw, run

GAZEBO_PAUSE = {"kitchen counter": 0.8, "recliner": 1.0, "living room": 0.6}


class GazeboRouteDriver(Node):
    def __init__(self):
        super().__init__("caremate_gazebo_driver")
        self.v_cruise = float(self.declare_parameter("v_cruise", 0.30).value)
        self.w_max = float(self.declare_parameter("w_max", 0.40).value)
        self.goal_tol = float(self.declare_parameter("goal_tol", 0.16).value)

        # Skip the start dock; it is the spawn pose.
        self.goals = list(GAZEBO_WAYPOINTS[1:])
        self.gi = 0
        self.pause_left = 0.0
        self.pose = None
        self._off = np.zeros(2)
        self._aligned = False
        self._w_filt = 0.0
        self._best_dist = 1e9
        self._stall_s = 0.0
        self.pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.create_subscription(Odometry, "/odom", self._on_odom, 20)
        self.create_timer(0.05, self._tick)
        names = ", ".join(n for n, _x, _y in self.goals)
        self.get_logger().info(f"Gazebo loop: {names}")

    def _on_odom(self, msg: Odometry):
        p = msg.pose.pose
        x, y = p.position.x, p.position.y
        yaw = quat_to_yaw(p.orientation)
        if not self._aligned:
            self._aligned = True
            dock_x, dock_y = GAZEBO_WAYPOINTS[0][1], GAZEBO_WAYPOINTS[0][2]
            if math.hypot(x - dock_x, y - dock_y) > 1.0 and math.hypot(x, y) < 0.8:
                self._off = np.array([dock_x, dock_y])
                self.get_logger().warn("odom near (0,0); shifting by dock")
            else:
                self.get_logger().info(f"odom at ({x:.2f}, {y:.2f})")
        self.pose = np.array([x + self._off[0], y + self._off[1], yaw])

    def _segment_yaw(self, gx, gy):
        if self.gi == 0:
            px, py = GAZEBO_WAYPOINTS[0][1], GAZEBO_WAYPOINTS[0][2]
        else:
            px, py = self.goals[self.gi - 1][1], self.goals[self.gi - 1][2]
        return math.atan2(gy - py, gx - px)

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

        if dist + 0.02 < self._best_dist:
            self._best_dist = dist
            self._stall_s = 0.0
        else:
            self._stall_s += 0.05

        if dist < self.goal_tol or self._stall_s > 3.0:
            if self._stall_s > 3.0:
                self.get_logger().warn(f"timeout at {name}, continuing")
            else:
                self.get_logger().info(f"reached {name}")
            self.pause_left = float(GAZEBO_PAUSE.get(name, 0.0))
            self.gi += 1
            self._best_dist = 1e9
            self._stall_s = 0.0
            self.pub.publish(cmd)
            return

        # Slide straight at the current vertex only (no lookahead, no corner cutting).
        path_yaw = self._segment_yaw(gx, gy)
        travel = math.atan2(dy, dx)
        cmd.linear.x = self.v_cruise * math.cos(travel)
        cmd.linear.y = self.v_cruise * math.sin(travel)
        cmd.linear.z = 0.0
        err = float(wrap(path_yaw - self.pose[2]))
        w = 0.0 if abs(err) < 0.15 else float(np.clip(0.8 * err, -self.w_max, self.w_max))
        self._w_filt = 0.8 * self._w_filt + 0.2 * w
        cmd.angular.z = self._w_filt
        self.pub.publish(cmd)


def main():
    run(GazeboRouteDriver)


if __name__ == "__main__":
    main()
