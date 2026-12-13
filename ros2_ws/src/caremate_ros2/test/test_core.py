"""ROS-free checks of the CareMate models: run with `python3 -m pytest test/`."""
import numpy as np
import pytest

from caremate_ros2.core.home_map import CLUTTER, ROBOT_RADIUS, HomeMap
from caremate_ros2.core.motion_model import OdometryNoise, decompose, sample_motion_model_odometry
from caremate_ros2.core.route import build_route
from caremate_ros2.core.sensor_model import (LidarSpec, LikelihoodField, distance_transform,
                                             simulate_scan, valid_beams)


def test_distance_transform_matches_brute_force():
    rng = np.random.default_rng(0)
    free = rng.random((25, 31)) > 0.1
    occ = np.argwhere(~free)
    cells = np.argwhere(np.ones_like(free))
    brute = np.sqrt(((cells[:, None, :] - occ[None, :, :]) ** 2).sum(-1)).min(1).reshape(free.shape)
    assert np.allclose(distance_transform(free), brute)


@pytest.mark.parametrize("scenario", ["clear", "obstructed"])
def test_route_keeps_robot_clearance(scenario):
    home = HomeMap(scenario)
    d = home.free_distance("world")
    for s in build_route(0.1):
        i, j = home.ij(s.x, s.y)
        assert d[i, j] >= ROBOT_RADIUS, f"route too close to an obstacle at ({s.x:.2f}, {s.y:.2f})"


def test_decompose_roundtrip():
    p0, p1 = np.array([1.0, 2.0, 0.3]), np.array([1.4, 2.3, -0.2])
    u = decompose(p0, p1)
    noiseless = OdometryNoise(0.0, 0.0, 0.0, 0.0)
    out = sample_motion_model_odometry(u, p0[None, :], noiseless, np.random.default_rng(0))
    assert np.allclose(out[0], p1, atol=1e-9)


def test_clean_scan_scores_higher_than_cluttered():
    spec = LidarSpec()
    clear, obst = HomeMap("clear"), HomeMap("obstructed")
    field = LikelihoodField(clear.stored, clear.res)
    pose = np.array([4.6, 3.3, -0.5])
    rng = np.random.default_rng(1)
    za, zb = simulate_scan(clear, pose, spec, rng), simulate_scan(obst, pose, spec, rng)
    m = valid_beams(za, spec) & valid_beams(zb, spec)
    la = field.log_likelihood(pose[None], za[m], spec.angles[m])[0]
    lb = field.log_likelihood(pose[None], zb[m], spec.angles[m])[0]
    assert la > lb
    assert len(CLUTTER) == 4
