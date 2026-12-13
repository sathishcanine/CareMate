"""Monte Carlo localisation combining M2 (prediction) and S2 (correction)."""
from dataclasses import dataclass

import numpy as np

from .motion_model import floor_at, sample_motion_model_odometry, wrap
from .sensor_model import LikelihoodField


@dataclass
class FilterConfig:
    n_particles: int = 600
    beam_stride: int = 4            # use every 4th beam: keeps weights from over-peaking
    resample_ratio: float = 0.5     # resample when N_eff < ratio * N
    init_sigma: tuple = (0.05, 0.05, 0.03)


class ParticleFilter:
    def __init__(self, field: LikelihoodField, init_pose, cfg: FilterConfig, rng):
        self.field, self.cfg, self.rng = field, cfg, rng
        n = cfg.n_particles
        self.X = np.tile(np.asarray(init_pose, float), (n, 1))
        self.X += rng.normal(0.0, cfg.init_sigma, size=(n, 3))
        self.X[:, 2] = wrap(self.X[:, 2])
        self.w = np.full(n, 1.0 / n)
        self.n_eff = float(n)
        self.resampled = False

    def predict(self, u):
        mean = self.estimate()
        self.X = sample_motion_model_odometry(u, self.X, floor_at(mean[0], mean[1]), self.rng)

    def correct(self, ranges, angles, valid):
        """Weight by S2. Returns per-beam metrics of the scan at the posterior mean."""
        idx = np.where(valid)[0][::self.cfg.beam_stride]
        r, a = ranges[idx], angles[idx]
        logw = np.log(self.w) + self.field.log_likelihood(self.X, r, a)
        logw -= logw.max()
        w = np.exp(logw)
        self.w = w / w.sum()
        self.n_eff = float(1.0 / np.sum(self.w ** 2))
        mean = self.estimate()
        p = self.field.beam_probs(mean[None, :], r, a)[0]
        metrics = {"n_beams": int(len(idx)),
                   "agreement": float(np.mean(p / self.field.p_max)),
                   "mean_logp": float(np.mean(np.log(p))),
                   "n_eff": self.n_eff}
        self.resampled = self.n_eff < self.cfg.resample_ratio * self.cfg.n_particles
        if self.resampled:
            self._low_variance_resample()
        return metrics

    def _low_variance_resample(self):
        n = self.cfg.n_particles
        positions = (self.rng.random() + np.arange(n)) / n
        idx = np.searchsorted(np.cumsum(self.w), positions)
        self.X = self.X[np.minimum(idx, n - 1)]
        self.w = np.full(n, 1.0 / n)

    def estimate(self):
        x = self.w @ self.X[:, 0]
        y = self.w @ self.X[:, 1]
        th = np.arctan2(self.w @ np.sin(self.X[:, 2]), self.w @ np.cos(self.X[:, 2]))
        return np.array([x, y, th])

    def covariance(self):
        mu = self.estimate()
        d = self.X - mu
        d[:, 2] = wrap(d[:, 2])
        return (self.w[:, None] * d).T @ d
