"""Extruded boxes for RViz — walls and furniture with height (still 2-D map logic underneath)."""
from typing import Tuple

from visualization_msgs.msg import Marker, MarkerArray

from caremate_ros2.core.home_map import (
    CLUTTER,
    FURNITURE,
    HEIGHT_M,
    STRUCTURAL_WALLS,
    WIDTH_M,
    CLUTTER_HEIGHT,
    FURNITURE_HEIGHT,
    WALL_HEIGHT,
    HomeMap,
)

RGBA = Tuple[float, float, float, float]


def _box(mid: int, ns: str, stamp, rect, height: float, rgba: RGBA) -> Marker:
    x0, y0, x1, y1 = rect
    m = Marker()
    m.header.frame_id, m.header.stamp = "map", stamp
    m.ns, m.id, m.type, m.action = ns, mid, Marker.CUBE, Marker.ADD
    m.pose.position.x = (x0 + x1) / 2.0
    m.pose.position.y = (y0 + y1) / 2.0
    m.pose.position.z = height / 2.0
    m.pose.orientation.w = 1.0
    m.scale.x = max(x1 - x0, 0.02)
    m.scale.y = max(y1 - y0, 0.02)
    m.scale.z = height
    m.color.r, m.color.g, m.color.b, m.color.a = rgba
    return m


def build_scene_3d(home: HomeMap, stamp) -> MarkerArray:
    out = MarkerArray()
    mid = 0

    floor = Marker()
    floor.header.frame_id, floor.header.stamp = "map", stamp
    floor.ns, floor.id, floor.type, floor.action = "scene", mid, Marker.CUBE, Marker.ADD
    floor.pose.position.x, floor.pose.position.y = WIDTH_M / 2, HEIGHT_M / 2
    floor.pose.position.z = -0.02
    floor.pose.orientation.w = 1.0
    floor.scale.x, floor.scale.y, floor.scale.z = WIDTH_M, HEIGHT_M, 0.04
    floor.color.r, floor.color.g, floor.color.b, floor.color.a = 0.93, 0.91, 0.88, 1.0
    out.markers.append(floor)
    mid += 1

    wall_color: RGBA = (0.88, 0.89, 0.90, 0.95)
    for _, rect in STRUCTURAL_WALLS.items():
        out.markers.append(_box(mid, "walls", stamp, rect, WALL_HEIGHT, wall_color))
        mid += 1

    furn_color: RGBA = (0.68, 0.62, 0.55, 0.92)
    for _, rect in FURNITURE.items():
        out.markers.append(_box(mid, "furniture", stamp, rect, FURNITURE_HEIGHT, furn_color))
        mid += 1

    if home.scenario == "obstructed":
        clutter_color: RGBA = (0.92, 0.45, 0.18, 0.9)
        for _, rect in CLUTTER.items():
            out.markers.append(_box(mid, "clutter", stamp, rect, CLUTTER_HEIGHT, clutter_color))
            mid += 1

    ceil = _box(mid, "ceiling_hint", stamp, (0.05, 0.05, WIDTH_M - 0.05, HEIGHT_M - 0.05),
                0.02, (0.85, 0.88, 0.92, 0.08))
    ceil.pose.position.z = WALL_HEIGHT + 0.01
    out.markers.append(ceil)
    return out