"""LiDAR simulation, S2 likelihood-field model and the discarded S1 beam model."""
from dataclasses import dataclass, field

import numpy as np

from .home_map import HomeMap

_INF = 1e20


def _edt_1d(f):
    """Squared 1-D distance transform (Felzenszwalb & Huttenlocher, 2012)."""
    n = len(f)
    d = np.empty(n)
    v = np.zeros(n, dtype=int)
    z = np.empty(n + 1)
    k = 0
    z[0], z[1] = -_INF, _INF
    for q in range(1, n):
        s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k])
        while s <= z[k]:
            k -= 1
            s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k])
        k += 1
        v[k], z[k], z[k + 1] = q, s, _INF
    k = 0
    for q in range(n):
        while z[k + 1] < q:
            k += 1
        d[q] = (q - v[k]) ** 2 + f[v[k]]
    return d


def distance_transform(free: np.ndarray) -> np.ndarray:
    """Exact Euclidean distance (in cells) from each cell to the nearest non-free cell.

    Pure NumPy so the package needs nothing beyond what ROS 2 Humble ships with.
    """
    f = np.where(free, _INF, 0.0)
    tmp = np.array([_edt_1d(col) for col in f.T]).T
    out = np.array([_edt_1d(row) for row in tmp])
    return np.sqrt(out)


@dataclass(frozen=True)
class LidarSpec:
    n_beams: int = 181
    fov: float = np.deg2rad(270.0)
    range_min: float = 0.05
    range_max: float = 8.0
    sigma: float = 0.015           # ranging noise (m)
    step: float = 0.02             # ray-marching step (m)

    @property
    def angles(self) -> np.ndarray:
        return np.linspace(-self.fov / 2, self.fov / 2, self.n_beams)


def simulate_scan(home: HomeMap, pose, spec: LidarSpec, rng) -> np.ndarray:
    """Ray-march every beam through the *world* grid. Glass and mirror give no echo
    (returned as range_max, the convention for a dropout)."""
    x, y, th = pose
    a = th + spec.angles
    r = np.arange(spec.step, spec.range_max, spec.step)
    px = x + r[None, :] * np.cos(a)[:, None]
    py = y + r[None, :] * np.sin(a)[:, None]
    inside = home.inside(px, py)
    i, j = home.ij(px, py)
    hit = (home.world[i, j] > 0) | ~inside
    first = np.where(hit.any(1), hit.argmax(1), len(r) - 1)
    ranges = r[first] + rng.normal(0.0, spec.sigma, spec.n_beams)
    fi, fj = i[np.arange(spec.n_beams), first], j[np.arange(spec.n_beams), first]
    dropout = (home.specular[fi, fj] > 0) | ~hit.any(1)
    ranges[dropout] = spec.range_max
    return np.clip(ranges, spec.range_min, spec.range_max)


def valid_beams(ranges, spec: LidarSpec):
    return (ranges > spec.range_min) & (ranges < spec.range_max - 1e-3)


@dataclass
class LikelihoodField:
    """S2: p(z_k | x, m) = z_hit * N(dist(endpoint_k); 0, sigma_hit) + z_rand / z_max."""
    grid: np.ndarray               # stored occupancy grid (1 = occupied)
    res: float
    z_hit: float = 0.90
    z_rand: float = 0.10
    sigma_hit: float = 0.15
    z_max: float = 8.0
    dist: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        self.dist = distance_transform(self.grid == 0) * self.res
        self.ny, self.nx = self.grid.shape

    @property
    def p_max(self) -> float:
        return self.z_hit / (self.sigma_hit * np.sqrt(2 * np.pi)) + self.z_rand / self.z_max

    def dist_at(self, x, y):
        """Bilinear interpolation; a nearest-cell lookup turns p into a 5 cm staircase."""
        u = np.clip(np.asarray(x, float) / self.res - 0.5, 0, self.nx - 1.001)
        v = np.clip(np.asarray(y, float) / self.res - 0.5, 0, self.ny - 1.001)
        j0, i0 = u.astype(int), v.astype(int)
        fu, fv = u - j0, v - i0
        d = self.dist
        return ((1 - fv) * ((1 - fu) * d[i0, j0] + fu * d[i0, j0 + 1])
                + fv * ((1 - fu) * d[i0 + 1, j0] + fu * d[i0 + 1, j0 + 1]))

    def beam_probs(self, X, ranges, angles):
        """Per-beam likelihood for every particle. X (N,3), ranges/angles (K,) -> (N,K)."""
        X = np.atleast_2d(X)
        ex = X[:, [0]] + ranges[None, :] * np.cos(X[:, [2]] + angles[None, :])
        ey = X[:, [1]] + ranges[None, :] * np.sin(X[:, [2]] + angles[None, :])
        d = self.dist_at(ex, ey)
        return (self.z_hit * np.exp(-0.5 * (d / self.sigma_hit) ** 2)
                / (self.sigma_hit * np.sqrt(2 * np.pi)) + self.z_rand / self.z_max)

    def log_likelihood(self, X, ranges, angles):
        return np.log(self.beam_probs(X, ranges, angles)).sum(axis=1)


@dataclass
class BeamModel:
    """S1 (discarded alternative): four-part mixture around the ray-cast expected range."""
    grid: np.ndarray
    res: float
    z_hit: float = 0.75
    z_short: float = 0.15
    z_maxw: float = 0.05
    z_rand: float = 0.05
    sigma_hit: float = 0.15
    lam_short: float = 0.8
    z_max: float = 8.0
    step: float = 0.02

    def expected_ranges(self, pose, angles):
        x, y, th = pose
        r = np.arange(self.step, self.z_max, self.step)
        px = x + r[None, :] * np.cos(th + angles)[:, None]
        py = y + r[None, :] * np.sin(th + angles)[:, None]
        ny, nx = self.grid.shape
        inside = (px > 0) & (py > 0) & (px < nx * self.res) & (py < ny * self.res)
        i = np.clip((py / self.res).astype(int), 0, ny - 1)
        j = np.clip((px / self.res).astype(int), 0, nx - 1)
        hit = (self.grid[i, j] > 0) | ~inside
        return r[np.where(hit.any(1), hit.argmax(1), len(r) - 1)]

    def beam_probs(self, pose, ranges, angles):
        zs = self.expected_ranges(pose, angles)
        z = ranges
        p_hit = np.exp(-0.5 * ((z - zs) / self.sigma_hit) ** 2) / (self.sigma_hit * np.sqrt(2 * np.pi))
        eta = 1.0 / np.maximum(1.0 - np.exp(-self.lam_short * zs), 1e-9)
        p_short = np.where(z <= zs, eta * self.lam_short * np.exp(-self.lam_short * z), 0.0)
        p_max = (z >= self.z_max - 1e-3).astype(float)
        p_rand = np.full_like(z, 1.0 / self.z_max)
        return (self.z_hit * p_hit + self.z_short * p_short
                + self.z_maxw * p_max + self.z_rand * p_rand)
