"""Follow the yellow polyline. Aim at the next point on the line. Nothing else."""
import math

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node

from caremate_ros2.core.home_map import GAZEBO_WAYPOINTS
from caremate_ros2.core.motion_model import wrap
from caremate_ros2.ros_utils import quat_to_yaw, run

SPEED = 0.32
STEP = 0.05          # metres between samples on the line


def _samples():
    """(x, y) every STEP metres along the yellow line."""
    pts = []
    for i in range(len(GAZEBO_WAYPOINTS) - 1):
        _n0, x0, y0 = GAZEBO_WAYPOINTS[i]
        _n1, x1, y1 = GAZEBO_WAYPOINTS[i + 1]
        n = max(1, int(round(math.hypot(x1 - x0, y1 - y0) / STEP)))
        for k in range(n):
            t = k / n
            pts.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))
    pts.append((GAZEBO_WAYPOINTS[-1][1], GAZEBO_WAYPOINTS[-1][2]))
    return pts


class GazeboRouteDriver(Node):
    def __init__(self):
        super().__init__("caremate_gazebo_driver")
        self.pts = _samples()
        self.i = 0
        self.pose = None
        self.done = False
        self.pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.create_subscription(Odometry, "/odom", self._on_odom, 20)
        self.create_timer(0.05, self._tick)

    def _on_odom(self, msg: Odometry):
        p = msg.pose.pose
        self.pose = (p.position.x, p.position.y, quat_to_yaw(p.orientation))

    def _tick(self):
        cmd = Twist()
        if self.pose is None or self.done:
            self.pub.publish(cmd)
            return
        x, y = self.pose[0], self.pose[1]
        last = len(self.pts) - 1
        # Closest sample from here forward, then the next one. Corners are not skipped.
        best_i, best_d = self.i, 1e9
        for i in range(self.i, min(last, self.i + 12) + 1):
            px, py = self.pts[i]
            d = math.hypot(px - x, py - y)
            if d < best_d:
                best_i, best_d = i, d
        self.i = best_i
        ahead = min(self.i + 1, last)
        tx, ty = self.pts[ahead]
        dx, dy = tx - self.pose[0], ty - self.pose[1]
        dist = math.hypot(dx, dy)
        if dist < 1e-4:
            self.pub.publish(cmd)
            return
        if ahead >= last and dist < 0.12:
            self.done = True
            self.get_logger().info("loop done")
            self.pub.publish(cmd)
            return
        cmd.linear.x = SPEED * dx / dist
        cmd.linear.y = SPEED * dy / dist
        err = wrap(math.atan2(dy, dx) - self.pose[2])
        cmd.angular.z = 0.0 if abs(err) < 0.2 else max(-0.4, min(0.4, 0.6 * err))
        self.pub.publish(cmd)


def main():
    run(GazeboRouteDriver)


if __name__ == "__main__":
    main()
