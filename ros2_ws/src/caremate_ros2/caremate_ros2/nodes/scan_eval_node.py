"""At the living-room evaluation pose: score one scan under clear vs obstructed worlds."""
import json

import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from caremate_ros2.core.home_map import EVAL_WAYPOINT, HomeMap
from caremate_ros2.core.route import build_route
from caremate_ros2.core.sensor_model import BeamModel, LidarSpec, LikelihoodField, simulate_scan, valid_beams
from caremate_ros2.ros_utils import run


class ScanEval(Node):
    def __init__(self):
        super().__init__("caremate_scan_eval")
        self.seed = int(self.declare_parameter("seed", 528).value)
        self.pub = self.create_publisher(String, "/caremate/scan_eval", 10)
        self.run_once()
        self.create_timer(3.0, self.run_once)

    def eval_pose(self):
        steps = build_route(0.05)
        for s in steps:
            if s.label == f"pause:{EVAL_WAYPOINT}":
                return np.array([s.x, s.y, s.th])
        for s in steps:
            if s.label == EVAL_WAYPOINT:
                return np.array([s.x, s.y, s.th])
        raise RuntimeError("evaluation waypoint not found on route")

    def run_once(self):
        pose = self.eval_pose()
        spec = LidarSpec()
        rng = np.random.default_rng(self.seed + 1)
        clear, obst = HomeMap("clear"), HomeMap("obstructed")
        field = LikelihoodField(clear.stored, clear.res)
        beam = BeamModel(clear.stored, clear.res)
        za = simulate_scan(clear, pose, spec, rng)
        zb = simulate_scan(obst, pose, spec, rng)
        mask = valid_beams(za, spec) & valid_beams(zb, spec)
        r, a = za[mask], spec.angles[mask]
        pa = field.beam_probs(pose[None], r, a)[0]
        pb = field.beam_probs(pose[None], zb[mask], a)[0]
        la, lb = float(np.log(pa).sum()), float(np.log(pb).sum())
        ba = beam.beam_probs(pose, za[mask], a)
        bb = beam.beam_probs(pose, zb[mask], a)
        hurt = pb < 0.5 * pa
        payload = {
            "pose": pose.tolist(),
            "beams_scored": int(mask.sum()),
            "likelihood_field": {
                "A_agreement": round(float(np.mean(pa / field.p_max)), 3),
                "B_agreement": round(float(np.mean(pb / field.p_max)), 3),
                "A_mean_logp": round(float(np.mean(np.log(pa))), 3),
                "B_mean_logp": round(float(np.mean(np.log(pb))), 3),
                "corrupted_beams": int(hurt.sum()),
            },
            "beam_model": {
                "A_mean_logp": round(float(np.mean(np.log(ba))), 3),
                "B_mean_logp": round(float(np.mean(np.log(bb))), 3),
            },
        }
        self.pub.publish(String(data=json.dumps(payload)))
        self.get_logger().info(
            f"scan eval @ ({pose[0]:.2f},{pose[1]:.2f}): "
            f"agreement {payload['likelihood_field']['A_agreement']:.3f} -> "
            f"{payload['likelihood_field']['B_agreement']:.3f}, "
            f"{payload['likelihood_field']['corrupted_beams']} corrupted beams")


def main():
    run(ScanEval)


if __name__ == "__main__":
    main()