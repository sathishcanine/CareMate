"""Replays the medication round: true pose, noisy odometry, LiDAR and MCL particles in RViz."""
import numpy as np
import rclpy
from geometry_msgs.msg import PoseArray
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from std_msgs.msg import ColorRGBA, String
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

from caremate_ros2.core.home_map import HomeMap
from caremate_ros2.core.motion_model import compose, corrupt_odometry, decompose, floor_at
from caremate_ros2.core.particle_filter import FilterConfig, ParticleFilter
from caremate_ros2.core.route import build_route
from caremate_ros2.core.sensor_model import LidarSpec, LikelihoodField, simulate_scan, valid_beams
from caremate_ros2.ros_utils import LATCHED, pose_msg, run, transform, yaw_to_quat


class MedicationSim(Node):
    def __init__(self):
        super().__init__("caremate_medication_sim")
        self.scenario = self.declare_parameter("scenario", "clear").value
        self.seed = int(self.declare_parameter("seed", 528).value)
        self.rate_hz = float(self.declare_parameter("rate_hz", 20.0).value)
        self.realtime_factor = float(self.declare_parameter("realtime_factor", 1.0).value)
        self.scan_every = int(self.declare_parameter("scan_every", 4).value)

        self.home = HomeMap(self.scenario)
        self.spec = LidarSpec()
        self.field = LikelihoodField(self.home.stored, self.home.res)
        self.steps = build_route(dt=1.0 / self.rate_hz)
        self.idx = 0
        self.rng_odom = np.random.default_rng(self.seed)
        self.rng_scan = np.random.default_rng(self.seed + 1)
        self.rng_pf = np.random.default_rng(self.seed + 2)

        p0 = np.array([self.steps[0].x, self.steps[0].y, self.steps[0].th])
        self.odom = p0.copy()
        self.last_odom_at_update = p0.copy()
        self.pf = ParticleFilter(self.field, self.odom.copy(), FilterConfig(), self.rng_pf)

        self.tf = TransformBroadcaster(self)
        self.pub_scan = self.create_publisher(LaserScan, "/scan", 10)
        self.pub_odom = self.create_publisher(Odometry, "/odom", 10)
        self.pub_particles = self.create_publisher(PoseArray, "/particles", 10)
        self.pub_particle_vis = self.create_publisher(Marker, "/caremate/particle_markers", 10)
        self.pub_robot_vis = self.create_publisher(MarkerArray, "/caremate/robot_vis", 10)
        self.pub_metrics = self.create_publisher(String, "/caremate/metrics", 10)
        self.pub_markers = self.create_publisher(MarkerArray, "/caremate/sim_markers", LATCHED)

        period = (1.0 / self.rate_hz) / max(self.realtime_factor, 0.05)
        self.timer = self.create_timer(period, self.tick)
        self.get_logger().info(
            f"scenario={self.scenario}, {len(self.steps)} steps, seed={self.seed}")

    def tick(self):
        if self.idx >= len(self.steps) - 1:
            self.get_logger().info("medication round complete")
            self.timer.cancel()
            return

        k = self.idx
        self.idx += 1
        truth = np.array([self.steps[k].x, self.steps[k].y, self.steps[k].th])
        if k > 0:
            p_prev = np.array([self.steps[k - 1].x, self.steps[k - 1].y, self.steps[k - 1].th])
            u_true = decompose(p_prev, truth)
            noise = floor_at(p_prev[0], p_prev[1])
            u_odom = corrupt_odometry(u_true, noise, self.rng_odom) if any(u_true) else (0.0, 0.0, 0.0)
            self.odom = compose(self.odom[None], *u_odom)[0]

        stamp = self.get_clock().now().to_msg()
        z = simulate_scan(self.home, truth, self.spec, self.rng_scan)
        self.pub_scan.publish(self._scan_msg(z, stamp))

        if k % self.scan_every == 0:
            u = decompose(self.last_odom_at_update, self.odom)
            if abs(u[1]) > 0.01 or abs(u[0] + u[2]) > 0.02:
                self.pf.predict(u)
                self.last_odom_at_update = self.odom.copy()
                m = self.pf.correct(z, self.spec.angles, valid_beams(z, self.spec))
                est = self.pf.estimate()
                err = float(np.hypot(*(est[:2] - truth[:2])))
                self.pub_metrics.publish(String(
                    data=(f"err_m={err:.3f},agreement={m['agreement']:.3f},"
                          f"n_eff={m['n_eff']:.1f},label={self.steps[k].label}")))

        self._publish_tf(stamp, truth, self.odom, self.pf.estimate())
        self.pub_odom.publish(self._odom_msg(self.odom, stamp))
        self.pub_particles.publish(self._particles_msg(stamp))
        self.pub_particle_vis.publish(self._particle_marker(stamp))
        self.pub_robot_vis.publish(self._robot_vis(stamp, truth))
        if k <= 1:
            self.pub_markers.publish(self._legend_markers(stamp))

    def _scan_msg(self, ranges, stamp) -> LaserScan:
        msg = LaserScan()
        msg.header.frame_id, msg.header.stamp = "base_link", stamp
        msg.angle_min = float(self.spec.angles[0])
        msg.angle_max = float(self.spec.angles[-1])
        msg.angle_increment = float(self.spec.angles[1] - self.spec.angles[0])
        msg.range_min, msg.range_max = self.spec.range_min, self.spec.range_max
        msg.ranges = ranges.astype(float).tolist()
        return msg

    def _odom_msg(self, odom_pose, stamp) -> Odometry:
        """Encoder-only estimate in map frame (drifts; shown as base_link_odom in TF)."""
        msg = Odometry()
        msg.header.frame_id, msg.header.stamp = "map", stamp
        msg.child_frame_id = "base_link_odom"
        msg.pose.pose = pose_msg(odom_pose[0], odom_pose[1], odom_pose[2])
        return msg

    def _particles_msg(self, stamp) -> PoseArray:
        pa = PoseArray()
        pa.header.frame_id, pa.header.stamp = "map", stamp
        top = self.pf.w > self.pf.w.max() * 0.01
        for x, y, th in self.pf.X[top]:
            pa.poses.append(pose_msg(float(x), float(y), float(th)))
        return pa

    def _particle_marker(self, stamp) -> Marker:
        """Small cyan spheres — easier to read than default red PoseArray arrows."""
        m = Marker()
        m.header.frame_id, m.header.stamp = "map", stamp
        m.ns, m.id, m.type, m.action = "mcl", 0, Marker.SPHERE_LIST, Marker.ADD
        m.pose.orientation.w = 1.0
        m.scale.x = m.scale.y = m.scale.z = 0.045
        m.color.r, m.color.g, m.color.b, m.color.a = 0.15, 0.75, 0.95, 0.55
        top = self.pf.w > self.pf.w.max() * 0.008
        from geometry_msgs.msg import Point

        wmax = float(self.pf.w.max())
        for (x, y, _), w in zip(self.pf.X[top], self.pf.w[top]):
            m.points.append(Point(x=float(x), y=float(y), z=0.12))
            t = float(w / wmax)
            c = ColorRGBA(r=0.1, g=0.55 + 0.4 * t, b=0.95, a=0.35 + 0.5 * t)
            m.colors.append(c)
        return m

    def _robot_vis(self, stamp, truth) -> MarkerArray:
        """Always-visible CareMate (markers in map) so RViz does not depend on URDF/TF."""
        ma = MarkerArray()
        q = yaw_to_quat(float(truth[2]))
        parts = [
            ("base", Marker.CYLINDER, 0.0, 0.11, 0.48, 0.48, 0.22, 0.72, 0.78, 0.68),
            ("body", Marker.CUBE, 0.42, 0.55, 0.38, 0.28, 0.70, 0.97, 0.98, 0.99),
            ("screen", Marker.CUBE, 0.78, 0.88, 0.04, 0.22, 0.16, 0.30, 0.72, 0.95),
        ]
        for i, (ns, mtype, z, zc, sx, sy, sz, r, g, b) in enumerate(parts):
            m = Marker()
            m.header.frame_id, m.header.stamp = "map", stamp
            m.ns, m.id, m.type, m.action = "robot", i, mtype, Marker.ADD
            m.pose.position.x, m.pose.position.y, m.pose.position.z = float(truth[0]), float(truth[1]), zc
            m.pose.orientation = q
            m.scale.x, m.scale.y, m.scale.z = sx, sy, sz
            m.color.r, m.color.g, m.color.b, m.color.a = r, g, b, 1.0
            ma.markers.append(m)
        return ma

    def _publish_tf(self, stamp, truth, odom, est):
        # base_link = ground-truth pose (scan + RobotModel stay on the floor plan)
        self.tf.sendTransform(transform("map", "base_link", stamp, truth[0], truth[1], truth[2]))
        self.tf.sendTransform(transform("map", "base_link_odom", stamp, odom[0], odom[1], odom[2]))
        self.tf.sendTransform(transform("map", "mcl_estimate", stamp, est[0], est[1], est[2]))

    def _legend_markers(self, stamp) -> MarkerArray:
        ma = MarkerArray()
        m = Marker()
        m.header.frame_id, m.header.stamp = "map", stamp
        m.ns, m.id, m.type, m.action = "legend", 0, Marker.TEXT_VIEW_FACING, Marker.ADD
        m.pose.position.x, m.pose.position.y, m.pose.position.z = 0.4, 6.6, 0.4
        m.scale.z = 0.22
        m.color.r = m.color.g = m.color.b = 0.1
        m.color.a = 1.0
        m.text = (
            "CareMate sim (RViz)\n"
            "base_link = truth + LiDAR | base_link_odom = M2 drift | particles = MCL\n"
            f"scenario: {self.scenario}"
        )
        ma.markers.append(m)
        return ma


def main():
    run(MedicationSim)


if __name__ == "__main__":
    main()