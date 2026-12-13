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

WIDTH_M, HEIGHT_M, RES = 13.0, 10.0, 0.05
WALL = 0.12
ROBOT_RADIUS = 0.22

# Extruded RViz geometry (metres)
WALL_HEIGHT = 2.45
FURNITURE_HEIGHT = 0.78
CLUTTER_HEIGHT = 0.92

# Living room is south of y = 6. Private rooms are north of it.
# Bedroom door and bathroom door are each 2.0 m wide.
_SPLIT_Y = 6.00
STRUCTURAL_WALLS: Dict[str, Rect] = {
    "outer_south": (0.0, 0.0, WIDTH_M, WALL),
    "outer_north": (0.0, HEIGHT_M - WALL, WIDTH_M, HEIGHT_M),
    "outer_west":  (0.0, 0.0, WALL, HEIGHT_M),
    "outer_east":  (WIDTH_M - WALL, 0.0, WIDTH_M, HEIGHT_M),
    "partition_west": (0.0, _SPLIT_Y, 2.00, _SPLIT_Y + WALL),
    "partition_mid":  (4.00, _SPLIT_Y, 8.80, _SPLIT_Y + WALL),
    "partition_east": (10.80, _SPLIT_Y, WIDTH_M, _SPLIT_Y + WALL),
    "bed_bath": (6.90, _SPLIT_Y + WALL, 6.90 + WALL, HEIGHT_M),
}

# Openings in the living/private partition (x0, y0, x1, y1). Width 2.0 m.
DOORWAYS: Dict[str, Rect] = {
    "bedroom door":  (2.00, _SPLIT_Y, 4.00, _SPLIT_Y + WALL),
    "bathroom door": (8.80, _SPLIT_Y, 10.80, _SPLIT_Y + WALL),
}
DOOR_LINTEL_Z0 = 2.05          # opening height ~2.05 m, lintel above that

FURNITURE: Dict[str, Rect] = {
    "sofa":            (0.30, 0.35, 2.30, 1.25),
    "coffee table":    (0.70, 2.70, 1.70, 3.40),
    "recliner":        (4.10, 0.30, 5.20, 1.20),
    "side table":      (5.40, 0.30, 6.00, 0.85),
    "kitchen half-wall": (8.50, 0.00, 8.65, 1.40),
    "kitchen counter": (12.15, 0.50, 12.85, 4.40),
    "fridge":          (11.20, 0.30, 12.05, 1.10),
    "bed":             (0.35, 7.75, 2.05, 9.70),
    "bedside cabinet": (2.20, 9.15, 2.80, 9.70),
    "wardrobe":        (4.20, 9.15, 6.50, 9.75),
    "washbasin":       (11.20, 9.10, 12.50, 9.75),
    "toilet":          (7.30, 9.00, 8.10, 9.75),
    "shoe rack":       (12.15, 5.15, 12.85, 5.80),
}

# Unmapped objects that appear in the obstructed scenario. None of them are faults.
CLUTTER: Dict[str, Rect] = {
    "rollator (parked)":      (5.70, 2.45, 6.20, 2.95),
    "laundry basket":         (8.90, 2.40, 9.40, 2.90),
    "dining chair (moved)":   (6.20, 3.90, 6.70, 4.35),
    "resident standing":      (4.30, 3.85, 4.70, 4.25),
}
# Gazebo demo loop: omit clutter so the robot cannot snag. RViz still uses CLUTTER.
GAZEBO_SKIP_CLUTTER = set(CLUTTER.keys())

# Surfaces that are occupied but return no LiDAR echo (glass and mirror).
SPECULAR: Dict[str, Rect] = {
    "balcony glass door": (3.20, 0.00, 6.40, WALL),
    "wardrobe mirror":    (4.30, 9.05, 6.40, 9.20),
}

RUG: Rect = (1.40, 2.50, 5.80, 4.30)               # living-room pile rug: wheel-slip regime

# One loop: living room, kitchen, bedroom, bathroom, dock.
# The two lanes through each door stay 0.9 m apart so the line does not overlap.
_LOOP: List[Tuple[str, float, float]] = [
    ("dock",             2.00, 4.80),
    ("living room",      4.80, 4.80),
    ("hall north",       7.80, 4.60),
    ("kitchen counter", 10.60, 3.50),
    ("kitchen south",   10.60, 2.00),
    ("hall south",       6.00, 2.00),
    ("bedroom approach", 2.60, 2.00),
    ("bedroom door",     2.60, 5.55),
    ("bedroom",          2.60, 7.10),
    ("bedroom east",     5.50, 7.10),
    ("bedroom north",    5.50, 8.40),
    ("bedroom west",     3.50, 8.40),
    ("bedroom exit",     3.50, 5.55),
    ("bathroom door",    9.40, 5.55),
    ("bathroom",         9.40, 7.20),
    ("bathroom east",   11.20, 7.20),
    ("bathroom north",  11.20, 8.30),
    ("bathroom west",   10.30, 8.30),
    ("bathroom exit",   10.30, 5.55),
    ("mid return",       7.20, 3.40),
    ("west return",      3.60, 3.40),
    ("dock",             2.00, 4.80),
]
WAYPOINTS = _LOOP
GAZEBO_WAYPOINTS = _LOOP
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
        for r in STRUCTURAL_WALLS.values():
            self.fill(self.stored, r)
        for r in FURNITURE.values():
            self.fill(self.stored, r)
        for r in SPECULAR.values():
            self.fill(self.stored, r)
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
