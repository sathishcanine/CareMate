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
AHEAD = 0.10         # stay on the line; turning at corners is fine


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
        # Only move forward along the line. Never jump across the loop.
        while self.i < len(self.pts) - 1:
            px, py = self.pts[self.i]
            if math.hypot(px - x, py - y) > 0.08:
                break
            self.i += 1
        ahead = min(self.i + max(1, int(AHEAD / STEP)), len(self.pts) - 1)
        tx, ty = self.pts[ahead]
        dx, dy = tx - self.pose[0], ty - self.pose[1]
        dist = math.hypot(dx, dy)
        if ahead >= len(self.pts) - 1 and dist < 0.12:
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
