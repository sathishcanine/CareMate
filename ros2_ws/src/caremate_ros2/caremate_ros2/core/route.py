"""Ground-truth motion of CareMate along the medication round.

The robot drives straight segments at a cruise speed, turns in place at each waypoint
and pauses where a task is performed. Speed drops near the resident's recliner.
"""
from dataclasses import dataclass
from typing import List

import numpy as np

from .home_map import PAUSE_AT, WAYPOINTS
from .motion_model import wrap

CRUISE = 0.35      # m/s
NEAR_USER = 0.20   # m/s within the last 1.2 m before the recliner
TURN_RATE = 0.8    # rad/s


@dataclass
class Step:
    t: float
    x: float
    y: float
    th: float
    label: str      # waypoint being approached, or "pause:<name>"


def build_route(dt: float = 0.05, waypoints=None) -> List[Step]:
    waypoints = WAYPOINTS if waypoints is None else waypoints
    steps: List[Step] = []
    t = 0.0
    x, y = waypoints[0][1], waypoints[0][2]
    th = float(np.arctan2(waypoints[1][2] - y, waypoints[1][1] - x))
    steps.append(Step(t, x, y, th, "start"))
    for name, gx, gy in waypoints[1:]:
        target = float(np.arctan2(gy - y, gx - x))
        while abs(wrap(target - th)) > 1e-3:                     # turn in place
            dth = float(np.clip(wrap(target - th), -TURN_RATE * dt, TURN_RATE * dt))
            th = float(wrap(th + dth)); t += dt
            steps.append(Step(t, x, y, th, name))
        while True:                                              # drive straight
            rem = float(np.hypot(gx - x, gy - y))
            if rem < 1e-6:
                break
            v = NEAR_USER if (name == "recliner" and rem < 1.2) else CRUISE
            ds = min(v * dt, rem)
            x += ds * np.cos(th); y += ds * np.sin(th); t += dt
            steps.append(Step(t, x, y, th, name))
        for _ in range(int(round(PAUSE_AT.get(name, 0.0) / dt))):  # task pause
            t += dt
            steps.append(Step(t, x, y, th, f"pause:{name}"))
    return steps


def route_length(steps: List[Step]) -> float:
    xy = np.array([[s.x, s.y] for s in steps])
    return float(np.sum(np.hypot(*np.diff(xy, axis=0).T)))
