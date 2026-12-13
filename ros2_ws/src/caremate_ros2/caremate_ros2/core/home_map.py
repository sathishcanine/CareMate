"""Retirement-community apartment used by every CareMate node.

Two grids are kept on purpose:
  * ``stored``  - the map the robot was given at installation (walls + fixed furniture).
  * ``world``   - what the LiDAR actually sees today (stored map + the scenario's clutter).
The difference between the two is the "map discrepancy" studied in Part 2(b).
"""
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

Rect = Tuple[float, float, float, float]          # x0, y0, x1, y1 in metres

WIDTH_M, HEIGHT_M, RES = 9.0, 7.0, 0.05
WALL = 0.10
ROBOT_RADIUS = 0.22

# Extruded RViz geometry (metres)
WALL_HEIGHT = 2.45
FURNITURE_HEIGHT = 0.78
CLUTTER_HEIGHT = 0.92

# Shell walls (match ``_build_static``). Partition is split around the two doorways.
STRUCTURAL_WALLS: Dict[str, Rect] = {
    "outer_south": (0.0, 0.0, WIDTH_M, WALL),
    "outer_north": (0.0, HEIGHT_M - WALL, WIDTH_M, HEIGHT_M),
    "outer_west":  (0.0, 0.0, WALL, HEIGHT_M),
    "outer_east":  (WIDTH_M - WALL, 0.0, WIDTH_M, HEIGHT_M),
    "partition_west":     (0.0, 4.20, 1.00, 4.20 + WALL),   # left of bedroom door
    "partition_mid":      (1.90, 4.20, 6.20, 4.20 + WALL),  # between doors
    "partition_east":     (7.00, 4.20, WIDTH_M, 4.20 + WALL),
    "bed_bath": (5.00, 4.30, 5.00 + WALL, HEIGHT_M),
}

# Openings in the living/bedroom partition (x0, y0, x1, y1)
DOORWAYS: Dict[str, Rect] = {
    "bedroom door":  (1.00, 4.20, 1.90, 4.20 + WALL),
    "bathroom door": (6.20, 4.20, 7.00, 4.20 + WALL),
}
DOOR_LINTEL_Z0 = 2.05          # opening height ~2.05 m, lintel above that

FURNITURE: Dict[str, Rect] = {
    "sofa":            (0.30, 0.30, 2.40, 1.05),
    "coffee table":    (0.95, 1.70, 1.95, 2.25),
    "recliner":        (3.15, 0.30, 3.95, 1.05),
    "side table":      (4.15, 0.30, 4.60, 0.70),
    "kitchen half-wall": (6.00, 0.00, 6.10, 1.90),
    "kitchen counter": (8.25, 0.40, 8.90, 3.20),
    "fridge":          (7.10, 0.10, 7.80, 0.70),
    "bed":             (0.30, 5.00, 2.30, 6.90),
    "bedside cabinet": (2.45, 6.40, 2.90, 6.90),
    "wardrobe":        (3.60, 6.45, 4.90, 6.90),
    "washbasin":       (7.70, 6.40, 8.40, 6.90),
    "toilet":          (5.40, 6.30, 5.90, 6.90),
    "shoe rack":       (8.40, 3.60, 8.90, 4.10),
}

# Unmapped objects that appear in the obstructed scenario. None of them are faults.
CLUTTER: Dict[str, Rect] = {
    "rollator (parked)":      (4.75, 1.20, 5.15, 1.60),
    "laundry basket":         (5.30, 3.55, 5.70, 3.95),
    "dining chair (moved)":   (6.30, 2.95, 6.70, 3.35),
    "resident standing":      (6.40, 3.80, 6.80, 4.15),
}
# Gazebo demo loop: omit clutter so the robot cannot snag. RViz still uses CLUTTER.
GAZEBO_SKIP_CLUTTER = set(CLUTTER.keys())

# Surfaces that are occupied but return no LiDAR echo (glass and mirror).
SPECULAR: Dict[str, Rect] = {
    "balcony glass door": (2.50, 0.00, 4.50, WALL),
    "wardrobe mirror":    (3.60, 6.40, 4.90, 6.45),
}

RUG: Rect = (0.80, 1.30, 4.40, 3.00)               # living-room pile rug: wheel-slip regime

# Morning medication round: dock -> kitchen (pills + water) -> recliner -> dock.
WAYPOINTS: List[Tuple[str, float, float]] = [
    ("dock",            1.45, 3.75),
    ("living room",     4.60, 3.30),               # scan-evaluation stop
    ("kitchen counter", 7.60, 1.60),
    ("hallway turn",    5.20, 2.60),
    ("recliner",        3.55, 1.60),
    ("return",          2.60, 3.30),
    ("dock",            1.45, 3.75),
]
# Gazebo loop: north out, rounded kitchen, south back. Does not change RViz WAYPOINTS.
GAZEBO_WAYPOINTS: List[Tuple[str, float, float]] = [
    ("dock",              1.55, 3.40),
    ("living room",       3.90, 3.38),
    ("hall north",        5.50, 3.12),
    ("kitchen in",        6.40, 2.95),
    ("kitchen ne",        6.95, 2.72),
    ("kitchen counter",   7.10, 2.48),
    ("kitchen se",        6.95, 2.32),
    ("kitchen south",     6.40, 2.30),
    ("hall south",        5.05, 2.30),
    ("recliner",          3.55, 2.05),
    ("west return",       2.50, 2.80),
    ("dock approach",     1.75, 3.15),
    ("dock",              1.55, 3.40),
]
EVAL_WAYPOINT = "living room"
PAUSE_AT = {"kitchen counter": 3.0, "recliner": 4.0, "living room": 2.0}   # seconds


@dataclass
class HomeMap:
    scenario: str = "clear"                        # "clear" | "obstructed"
    res: float = RES
    width_m: float = WIDTH_M
    height_m: float = HEIGHT_M
    stored: np.ndarray = field(init=False)
    world: np.ndarray = field(init=False)
    specular: np.ndarray = field(init=False)

    def __post_init__(self):
        if self.scenario not in ("clear", "obstructed"):
            raise ValueError(f"unknown scenario {self.scenario!r}")
        self.nx = int(round(self.width_m / self.res))
        self.ny = int(round(self.height_m / self.res))
        self.stored = np.zeros((self.ny, self.nx), dtype=np.uint8)
        self.specular = np.zeros_like(self.stored)
        self._build_static()
        self.world = self.stored.copy()
        if self.scenario == "obstructed":
            for r in CLUTTER.values():
                self.fill(self.world, r)

    def fill(self, grid: np.ndarray, r: Rect, val: int = 1):
        x0, y0, x1, y1 = r
        i0, i1 = int(round(y0 / self.res)), int(round(y1 / self.res))
        j0, j1 = int(round(x0 / self.res)), int(round(x1 / self.res))
        grid[max(i0, 0):min(i1, self.ny), max(j0, 0):min(j1, self.nx)] = val

    def _build_static(self):
        G, W, H, t = self.stored, self.width_m, self.height_m, WALL
        for r in [(0, 0, W, t), (0, H - t, W, H), (0, 0, t, H), (W - t, 0, W, H)]:
            self.fill(G, r)
        self.fill(G, (0, 4.20, W, 4.20 + t))                  # living / private-rooms partition
        self.fill(G, (1.00, 4.20, 1.90, 4.20 + t), 0)         # bedroom door
        self.fill(G, (6.20, 4.20, 7.00, 4.20 + t), 0)         # bathroom door
        self.fill(G, (5.00, 4.30, 5.00 + t, H))               # bedroom / bathroom wall
        for r in FURNITURE.values():
            self.fill(G, r)
        for r in SPECULAR.values():
            self.fill(G, r)
            self.fill(self.specular, r)

    # -- queries ---------------------------------------------------------------
    def ij(self, x, y):
        i = np.clip((np.asarray(y) / self.res).astype(int), 0, self.ny - 1)
        j = np.clip((np.asarray(x) / self.res).astype(int), 0, self.nx - 1)
        return i, j

    def inside(self, x, y):
        x, y = np.asarray(x), np.asarray(y)
        return (x > 0) & (y > 0) & (x < self.width_m) & (y < self.height_m)

    def free_distance(self, which: str = "stored") -> np.ndarray:
        """Euclidean distance (m) from every cell to the nearest occupied cell."""
        from .sensor_model import distance_transform
        g = self.stored if which == "stored" else self.world
        return distance_transform(g == 0) * self.res

    def extent(self):
        return [0, self.width_m, 0, self.height_m]
