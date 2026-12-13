"""Score incoming Gazebo LiDAR with the same S2 likelihood field (Part 2 pairing)."""
import numpy as np
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String

from caremate_ros2.core.home_map import HomeMap
from caremate_ros2.core.sensor_model import LikelihoodField
from caremate_ros2.ros_utils import quat_to_yaw, run


class GazeboScanLogger(Node):
    def __init__(self):
        super().__init__("caremate_gazebo_scan_logger")
        scenario = self.declare_parameter("scenario", "obstructed").value
        home = HomeMap("clear")  # stored map only
        self.field = LikelihoodField(home.stored, home.res)
        self.pose = None
        self.n = 0
        self.pub = self.create_publisher(String, "/caremate/gz_metrics", 10)
        self.create_subscription(Odometry, "/odom", self._on_odom, 20)
        self.create_subscription(LaserScan, "/scan", self._on_scan, 10)
        self.get_logger().info(f"S2 scoring Gazebo scans against stored map (world={scenario})")

    def _on_odom(self, msg: Odometry):
        p = msg.pose.pose
        self.pose = np.array([p.position.x, p.position.y, quat_to_yaw(p.orientation)])

    def _on_scan(self, msg: LaserScan):
        if self.pose is None:
            return
        z = np.asarray(msg.ranges, dtype=float)
        z = np.where(np.isfinite(z), z, msg.range_max)
        angles = msg.angle_min + np.arange(len(z)) * msg.angle_increment
        valid = (z > msg.range_min) & (z < msg.range_max - 0.05)
        if valid.sum() < 8:
            return
        p = self.field.beam_probs(self.pose[None], z[valid], angles[valid])[0]
        agr = float(np.mean(p / self.field.p_max))
        mlp = float(np.mean(np.log(np.clip(p, 1e-12, None))))
        self.n += 1
        if self.n % 10 == 0:
            line = f"agreement={agr:.3f},mean_logp={mlp:.3f},n_beams={int(valid.sum())}"
            self.pub.publish(String(data=line))
            self.get_logger().info(line)


def main():
    run(GazeboScanLogger)


if __name__ == "__main__":
    main()