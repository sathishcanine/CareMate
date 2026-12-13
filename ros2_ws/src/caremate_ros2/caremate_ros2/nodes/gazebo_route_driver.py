"""Place CareMate on the yellow polyline. Position is arc length, not a velocity guess."""
import math

from rclpy.node import Node
from std_msgs.msg import Float64

from caremate_ros2.core.home_map import GAZEBO_SHIFT_X, GAZEBO_SHIFT_Y, GAZEBO_WAYPOINTS
from caremate_ros2.core.motion_model import wrap
from caremate_ros2.ros_utils import run

SPEED = 0.28


def _segments():
    segs = []
    cursor = 0.0
    for i in range(len(GAZEBO_WAYPOINTS) - 1):
        name, x0, y0 = GAZEBO_WAYPOINTS[i]
        _n1, x1, y1 = GAZEBO_WAYPOINTS[i + 1]
        length = math.hypot(x1 - x0, y1 - y0)
        yaw = math.atan2(y1 - y0, x1 - x0)
        segs.append((cursor, cursor + length, x0, y0, x1, y1, yaw, name))
        cursor += length
    return segs, cursor


class GazeboRouteDriver(Node):
    def __init__(self):
        super().__init__("caremate_gazebo_driver")
        self.segs, self.length = _segments()
        self.s = 0.0
        self.yaw = self.segs[0][6]
        self.done = False
        self.px = self.create_publisher(Float64, "/caremate/x", 10)
        self.py = self.create_publisher(Float64, "/caremate/y", 10)
        self.pyaw = self.create_publisher(Float64, "/caremate/yaw", 10)
        self._send()
        self.create_timer(0.05, self._tick)
        self.get_logger().info(
            f"locked to yellow line, length {self.length:.1f} m, speed {SPEED:.2f} m/s")

    def _at(self, s):
        s = min(max(s, 0.0), self.length)
        for s0, s1, x0, y0, x1, y1, yaw, name in self.segs:
            if s <= s1 or s1 == self.length:
                span = max(s1 - s0, 1e-6)
                t = min(max((s - s0) / span, 0.0), 1.0)
                return x0 + t * (x1 - x0), y0 + t * (y1 - y0), yaw, name
        last = self.segs[-1]
        return last[4], last[5], last[6], last[7]

    def _send(self):
        x, y, path_yaw, _name = self._at(self.s)
        self.yaw += wrap(path_yaw - self.yaw)
        # Same shift as the world file, so the robot stays on the centered floor.
        self.px.publish(Float64(data=x - GAZEBO_SHIFT_X))
        self.py.publish(Float64(data=y - GAZEBO_SHIFT_Y))
        self.pyaw.publish(Float64(data=self.yaw))

    def _tick(self):
        if not self.done:
            self.s += SPEED * 0.05
            if self.s >= self.length:
                self.s = self.length
                self.done = True
                self.get_logger().info("loop done, holding at dock")
        self._send()


def main():
    run(GazeboRouteDriver)


if __name__ == "__main__":
    main()
