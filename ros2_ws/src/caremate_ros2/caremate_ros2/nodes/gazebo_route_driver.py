"""Slide CareMate along the yellow loop: travel in world frame, face the path tangent."""
import math

import numpy as np
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node

from caremate_ros2.core.home_map import GAZEBO_WAYPOINTS, PAUSE_AT
from caremate_ros2.core.motion_model import wrap
from caremate_ros2.ros_utils import quat_to_yaw, run


def _dense_goals(step_m: float = 0.35):
    goals = []
    for i in range(len(GAZEBO_WAYPOINTS) - 1):
        _n0, x0, y0 = GAZEBO_WAYPOINTS[i]
        n1, x1, y1 = GAZEBO_WAYPOINTS[i + 1]
        dx, dy = x1 - x0, y1 - y0
        dist = math.hypot(dx, dy)
        nseg = max(1, int(round(dist / step_m)))
        yaw = math.atan2(dy, dx)
        for k in range(1, nseg + 1):
            t = k / nseg
            name = n1 if k == nseg else f"seg_{i}_{k}"
            goals.append((name, x0 + t * dx, y0 + t * dy, yaw))
    return goals


class GazeboRouteDriver(Node):
    def __init__(self):
        super().__init__("caremate_gazebo_driver")
        self.v_cruise = float(self.declare_parameter("v_cruise", 0.28).value)
        self.w_max = float(self.declare_parameter("w_max", 0.35).value)
        self.goal_tol = float(self.declare_parameter("goal_tol", 0.20).value)
        self.lookahead = float(self.declare_parameter("lookahead", 0.75).value)

        self.goals = _dense_goals()
        self.gi = 0
        self.pause_left = 0.0
        self.pose = None
        self._off = np.zeros(2)
        self._aligned = False
        self._w_filt = 0.0
        self.pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.create_subscription(Odometry, "/odom", self._on_odom, 20)
        self.create_timer(0.05, self._tick)
        self.get_logger().info(
            f"Gazebo route: {len(self.goals)} points, lookahead {self.lookahead:.2f} m")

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
                self.get_logger().info(f"odom at ({x:.2f}, {y:.2f}) yaw={yaw:.2f}")
        self.pose = np.array([x + self._off[0], y + self._off[1], yaw])

    def _advance(self):
        """Consume waypoints we have already reached; pause only at named stops."""
        while self.gi < len(self.goals):
            name, gx, gy, _yaw = self.goals[self.gi]
            if math.hypot(gx - self.pose[0], gy - self.pose[1]) > self.goal_tol:
                return False
            if name in PAUSE_AT:
                self.get_logger().info(f"reached {name}")
                self.pause_left = float(PAUSE_AT[name])
                self.gi += 1
                return True
            if not name.startswith("seg_"):
                self.get_logger().info(f"reached {name}")
            self.gi += 1
        return False

    def _look_target(self):
        """Point 0.75 m ahead on the yellow line (not the nearest 20 cm vertex)."""
        x, y = self.pose[0], self.pose[1]
        j = self.gi
        name, gx, gy, yaw = self.goals[j]
        while j + 1 < len(self.goals) and math.hypot(gx - x, gy - y) < self.lookahead:
            j += 1
            name, gx, gy, yaw = self.goals[j]
        return name, gx, gy, yaw

    def _tick(self):
        cmd = Twist()
        if self.pose is None:
            self.pub.publish(cmd)
            return
        if self.pause_left > 0:
            self.pause_left -= 0.05
            self.pub.publish(cmd)
            return
        if self._advance() or self.gi >= len(self.goals):
            self.pub.publish(cmd)
            return

        _name, gx, gy, path_yaw = self._look_target()
        dx, dy = gx - self.pose[0], gy - self.pose[1]
        dist = math.hypot(dx, dy)
        v = self.v_cruise if dist > 0.4 else max(0.10, self.v_cruise * dist / 0.4)
        # Slide along the line (world frame). Face the *segment* direction, not the nearby vertex.
        travel = math.atan2(dy, dx) if dist > 1e-3 else path_yaw
        cmd.linear.x = v * math.cos(travel)
        cmd.linear.y = v * math.sin(travel)
        cmd.linear.z = 0.0
        err = float(wrap(path_yaw - self.pose[2]))
        if abs(err) < 0.12:
            w = 0.0
        else:
            w = float(np.clip(0.7 * err, -self.w_max, self.w_max))
        self._w_filt = 0.75 * self._w_filt + 0.25 * w
        cmd.angular.z = self._w_filt
        self.pub.publish(cmd)


def main():
    run(GazeboRouteDriver)


if __name__ == "__main__":
    main()
