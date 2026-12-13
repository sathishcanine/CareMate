"""M2 - odometry motion model (Thrun, Burgard & Fox, Probabilistic Robotics, Table 5.6)."""
from dataclasses import dataclass

import numpy as np

from .home_map import RUG


def wrap(a):
    """Wrap angle(s) to [-pi, pi)."""
    return (np.asarray(a) + np.pi) % (2.0 * np.pi) - np.pi


@dataclass(frozen=True)
class OdometryNoise:
    a1: float          # rotation noise from rotation
    a2: float          # rotation noise from translation
    a3: float          # translation noise from translation
    a4: float          # translation noise from rotation
    slip: float = 1.0  # true travel / encoder-reported travel (systematic, not zero-mean)


HARD_FLOOR = OdometryNoise(0.002, 0.0005, 0.010, 0.001, 1.00)
RUG_FLOOR = OdometryNoise(0.008, 0.0020, 0.060, 0.004, 0.97)


def on_rug(x, y):
    x, y = np.asarray(x), np.asarray(y)
    return (x >= RUG[0]) & (x <= RUG[2]) & (y >= RUG[1]) & (y <= RUG[3])


def floor_at(x, y) -> OdometryNoise:
    return RUG_FLOOR if bool(on_rug(x, y)) else HARD_FLOOR


def decompose(p0, p1):
    """Relative motion between two poses -> (d_rot1, d_trans, d_rot2)."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    d_trans = float(np.hypot(dx, dy))
    if d_trans < 1e-6:
        return 0.0, 0.0, float(wrap(p1[2] - p0[2]))
    d_rot1 = float(wrap(np.arctan2(dy, dx) - p0[2]))
    return d_rot1, d_trans, float(wrap(p1[2] - p0[2] - d_rot1))


def compose(X, d_rot1, d_trans, d_rot2):
    """Apply (possibly per-particle) motion components to poses X (N,3)."""
    out = np.empty_like(X, dtype=float)
    out[:, 0] = X[:, 0] + d_trans * np.cos(X[:, 2] + d_rot1)
    out[:, 1] = X[:, 1] + d_trans * np.sin(X[:, 2] + d_rot1)
    out[:, 2] = wrap(X[:, 2] + d_rot1 + d_rot2)
    return out


def _sigmas(u, n: OdometryNoise):
    r1, t, r2 = u
    return (np.sqrt(n.a1 * r1 ** 2 + n.a2 * t ** 2),
            np.sqrt(n.a3 * t ** 2 + n.a4 * (r1 ** 2 + r2 ** 2)),
            np.sqrt(n.a1 * r2 ** 2 + n.a2 * t ** 2))


def sample_motion_model_odometry(u, X, noise: OdometryNoise, rng):
    """Draw one successor pose per particle given the odometry reading u.

    The filter's model only knows the zero-mean alpha terms; ``noise.slip`` is ignored
    here because a real estimator cannot observe it.
    """
    s1, s2, s3 = _sigmas(u, noise)
    N = X.shape[0]
    r1 = u[0] - rng.normal(0.0, s1, N)
    tr = u[1] - rng.normal(0.0, s2, N)
    r2 = u[2] - rng.normal(0.0, s3, N)
    return compose(X, r1, tr, r2)


def corrupt_odometry(u_true, noise: OdometryNoise, rng):
    """What the wheel encoders report for a true motion u_true (used by the simulator).

    On the rug the wheels slip, so the encoders over-report travel by 1/slip; on top of
    that each component carries the zero-mean alpha noise.
    """
    s1, s2, s3 = _sigmas(u_true, noise)
    r1 = u_true[0] + rng.normal(0.0, s1)
    tr = u_true[1] / noise.slip + rng.normal(0.0, s2)
    r2 = u_true[2] + rng.normal(0.0, s3)
    return float(r1), float(max(tr, 0.0)), float(r2)
