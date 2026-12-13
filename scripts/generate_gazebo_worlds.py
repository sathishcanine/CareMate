#!/usr/bin/env python3
"""Write Gazebo Harmonic world SDFs from the same layout as home_map.py."""
import math
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "ros2_ws", "src", "caremate_ros2"))

from caremate_ros2.core.home_map import (  # noqa: E402
    CLUTTER,
    DOOR_LINTEL_Z0,
    DOORWAYS,
    FURNITURE,
    GAZEBO_SKIP_CLUTTER,
    GAZEBO_WAYPOINTS,
    HEIGHT_M,
    STRUCTURAL_WALLS,
    WALL_HEIGHT,
    FURNITURE_HEIGHT,
    CLUTTER_HEIGHT,
    WIDTH_M,
)

OUT = os.path.join(ROOT, "ros2_ws", "src", "caremate_ros2", "worlds")


def _visual_marker(name, x, y, yaw, sx, sy, sz, z, rgba):
    """Floor marker with no collision so the robot can drive over it."""
    return f"""    <model name="{name}">
      <static>true</static>
      <pose>{x:.4f} {y:.4f} {z:.4f} 0 0 {yaw:.4f}</pose>
      <link name="link">
        <visual name="v">
          <geometry><box><size>{sx:.4f} {sy:.4f} {sz:.4f}</size></box></geometry>
          <material><ambient>{rgba}</ambient><diffuse>{rgba}</diffuse></material>
        </visual>
      </link>
    </model>
"""


def _robot_inline() -> str:
    path = os.path.join(ROOT, "ros2_ws", "src", "caremate_ros2",
                        "models", "caremate_robot", "model.sdf")
    with open(path, encoding="utf-8") as f:
        txt = f.read()
    m = re.search(r"<model name=\"caremate_robot\">.*</model>", txt, re.S)
    if not m:
        raise RuntimeError("caremate_robot model.sdf has no <model>")
    return "    " + m.group(0).replace("\n", "\n    ") + "\n"


def _box(name, x0, y0, x1, y1, h, rgba, z0=0.0):
    sx, sy = max(x1 - x0, 0.02), max(y1 - y0, 0.02)
    cx, cy, cz = (x0 + x1) / 2.0, (y0 + y1) / 2.0, z0 + h / 2.0
    return f"""    <model name="{name}">
      <static>true</static>
      <pose>{cx:.4f} {cy:.4f} {cz:.4f} 0 0 0</pose>
      <link name="link">
        <collision name="c"><geometry><box><size>{sx:.4f} {sy:.4f} {h:.4f}</size></box></geometry></collision>
        <visual name="v">
          <geometry><box><size>{sx:.4f} {sy:.4f} {h:.4f}</size></box></geometry>
          <material><ambient>{rgba}</ambient><diffuse>{rgba}</diffuse></material>
        </visual>
      </link>
    </model>
"""


def world_sdf(scenario: str) -> str:
    parts = [
        '<?xml version="1.0"?>',
        '<sdf version="1.9">',
        f'<world name="caremate_{scenario}">',
        "  <plugin filename='gz-sim-physics-system' name='gz::sim::systems::Physics'/>",
        "  <plugin filename='gz-sim-user-commands-system' name='gz::sim::systems::UserCommands'/>",
        "  <plugin filename='gz-sim-scene-broadcaster-system' name='gz::sim::systems::SceneBroadcaster'/>",
        "  <plugin filename='gz-sim-sensors-system' name='gz::sim::systems::Sensors'>",
        "    <render_engine>ogre2</render_engine>",
        "  </plugin>",
        "  <gui><camera_pose>2.8 -8.5 8.2 0 0.52 1.48</camera_pose></gui>",
        "  <light type='directional' name='sun'><pose>4 3 10 0.1 0.2 0</pose>",
        "    <diffuse>1 1 1 1</diffuse><specular>0.4 0.4 0.4 1</specular></light>",
        f"""  <model name="floor">
    <static>true</static>
    <pose>{WIDTH_M/2:.3f} {HEIGHT_M/2:.3f} 0 0 0 0</pose>
    <link name="link">
      <collision name="c"><geometry><box><size>{WIDTH_M} {HEIGHT_M} 0.04</size></box></geometry></collision>
      <visual name="v"><pose>0 0 -0.02 0 0 0</pose>
        <geometry><box><size>{WIDTH_M} {HEIGHT_M} 0.04</size></box></geometry>
        <material><ambient>0.93 0.91 0.88 1</ambient><diffuse>0.93 0.91 0.88 1</diffuse></material>
      </visual>
    </link>
  </model>""",
    ]
    wall = "0.82 0.84 0.86 1"
    for name, (x0, y0, x1, y1) in STRUCTURAL_WALLS.items():
        safe = name.replace(" ", "_")
        parts.append(_box(f"wall_{safe}", x0, y0, x1, y1, WALL_HEIGHT, wall))
    lintel_h = WALL_HEIGHT - DOOR_LINTEL_Z0
    for name, (x0, y0, x1, y1) in DOORWAYS.items():
        safe = name.replace(" ", "_")
        parts.append(_box(f"lintel_{safe}", x0, y0, x1, y1, lintel_h, "0.75 0.76 0.78 1", z0=DOOR_LINTEL_Z0))
    furn = "0.62 0.54 0.45 1"
    for name, (x0, y0, x1, y1) in FURNITURE.items():
        safe = name.replace(" ", "_").replace("/", "_")
        parts.append(_box(f"furn_{safe}", x0, y0, x1, y1, FURNITURE_HEIGHT, furn))
    if scenario == "obstructed":
        clut = "0.90 0.42 0.15 1"
        for name, (x0, y0, x1, y1) in CLUTTER.items():
            if name in GAZEBO_SKIP_CLUTTER:
                continue
            safe = "".join(c if c.isalnum() or c == "_" else "_" for c in name)
            parts.append(_box(f"clutter_{safe}", x0, y0, x1, y1, CLUTTER_HEIGHT, clut))
    yellow = "0.95 0.82 0.12 1"
    for i, (name, x, y) in enumerate(GAZEBO_WAYPOINTS):
        parts.append(_visual_marker(
            f"wp_{i}_{name.replace(' ', '_')}", x, y, 0.0,
            0.16, 0.16, 0.03, 0.03, yellow))
    for i in range(len(GAZEBO_WAYPOINTS) - 1):
        _, x0, y0 = GAZEBO_WAYPOINTS[i]
        _, x1, y1 = GAZEBO_WAYPOINTS[i + 1]
        dx, dy = x1 - x0, y1 - y0
        length = math.hypot(dx, dy)
        if length < 0.05:
            continue
        parts.append(_visual_marker(
            f"route_seg_{i}", (x0 + x1) / 2.0, (y0 + y1) / 2.0,
            math.atan2(dy, dx), length, 0.07, 0.02, 0.025, yellow))
    parts.append(_robot_inline())
    parts.append("</world></sdf>\n")
    return "\n".join(parts)


def _assert_clearance(min_d: float = 0.40) -> None:
    """Body radius is 0.22 m. The centreline must stay clear of walls and furniture,
    and on the living-room side of the bedroom partition (y = 4.20)."""
    from caremate_ros2.core.home_map import STRUCTURAL_WALLS  # noqa: WPS433

    obs = dict(STRUCTURAL_WALLS)
    obs.update(FURNITURE)
    worst = 1e9
    hit = None
    for i in range(len(GAZEBO_WAYPOINTS) - 1):
        n0, x0, y0 = GAZEBO_WAYPOINTS[i]
        n1, x1, y1 = GAZEBO_WAYPOINTS[i + 1]
        for k in range(61):
            t = k / 60.0
            px, py = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
            if py > 3.70 or py < 1.70 or px < 1.05 or px > 6.85:
                raise SystemExit(f"path leaves the living-room lane at {px:.2f},{py:.2f} ({n0}->{n1})")
            for name, (rx0, ry0, rx1, ry1) in obs.items():
                qx = min(max(px, rx0), rx1)
                qy = min(max(py, ry0), ry1)
                d = math.hypot(px - qx, py - qy)
                if d < worst:
                    worst, hit = d, (n1, name, d, px, py)
    if hit and hit[2] < min_d:
        raise SystemExit(
            f"path too close to {hit[1]} near {hit[0]} ({hit[3]:.2f},{hit[4]:.2f}): {hit[2]:.3f} m")
    print(f"path clearance ok (min {worst:.3f} m, bedroom wall at y=4.20)")


def main():
    os.makedirs(OUT, exist_ok=True)
    _assert_clearance()
    for s in ("clear", "obstructed"):
        path = os.path.join(OUT, f"caremate_{s}.sdf")
        with open(path, "w", encoding="utf-8") as f:
            f.write(world_sdf(s))
        print("wrote", path)


if __name__ == "__main__":
    main()