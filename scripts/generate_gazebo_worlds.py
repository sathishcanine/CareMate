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
    GAZEBO_SHIFT_X,
    GAZEBO_SHIFT_Y,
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


def _gz(x: float, y: float):
    """Map coordinate to a Gazebo pose, with the building centered on the grid."""
    return x - GAZEBO_SHIFT_X, y - GAZEBO_SHIFT_Y


def _robot_inline() -> str:
    path = os.path.join(ROOT, "ros2_ws", "src", "caremate_ros2",
                        "models", "caremate_robot", "model.sdf")
    with open(path, encoding="utf-8") as f:
        txt = f.read()
    m = re.search(r"<model name=\"caremate_robot\">.*</model>", txt, re.S)
    if not m:
        raise RuntimeError("caremate_robot model.sdf has no <model>")
    txt = m.group(0)
    sx, sy = GAZEBO_WAYPOINTS[0][1], GAZEBO_WAYPOINTS[0][2]
    gx, gy = _gz(sx, sy)
    # Joint axes first, so the plugin initials are the only numbers left.
    txt = txt.replace(
        f"<initial_position>{sx:.2f}</initial_position>\n"
        "        <limit><lower>1.3</lower><upper>12.2</upper>",
        f"<initial_position>{gx:.2f}</initial_position>\n"
        f"        <limit><lower>{1.3 - GAZEBO_SHIFT_X:.2f}</lower>"
        f"<upper>{12.2 - GAZEBO_SHIFT_X:.2f}</upper>",
    )
    txt = txt.replace(
        f"<initial_position>{sy:.2f}</initial_position>\n"
        "        <limit><lower>1.3</lower><upper>9.2</upper>",
        f"<initial_position>{gy:.2f}</initial_position>\n"
        f"        <limit><lower>{1.3 - GAZEBO_SHIFT_Y:.2f}</lower>"
        f"<upper>{9.2 - GAZEBO_SHIFT_Y:.2f}</upper>",
    )
    txt = txt.replace(
        f"<initial_position>{sx:.2f}</initial_position>",
        f"<initial_position>{gx:.2f}</initial_position>",
    )
    txt = txt.replace(
        f"<initial_position>{sy:.2f}</initial_position>",
        f"<initial_position>{gy:.2f}</initial_position>",
    )
    if f"<initial_position>{sx:.2f}</initial_position>" in txt:
        raise RuntimeError("robot start was not moved to the grid centre")
    return "    " + txt.replace("\n", "\n    ") + "\n"


def _box(name, x0, y0, x1, y1, h, rgba, z0=0.0):
    sx, sy = max(x1 - x0, 0.02), max(y1 - y0, 0.02)
    cx, cy = _gz((x0 + x1) / 2.0, (y0 + y1) / 2.0)
    cz = z0 + h / 2.0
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
        "  <gui><camera_pose>0.0 -14.0 14.0 0 0.55 1.57</camera_pose></gui>",
        "  <light type='directional' name='sun'><pose>-2.5 -2.0 10 0.1 0.2 0</pose>",
        "    <diffuse>1 1 1 1</diffuse><specular>0.4 0.4 0.4 1</specular></light>",
        f"""  <model name="floor">
    <static>true</static>
    <pose>0.000 0.000 0 0 0 0</pose>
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
        gx, gy = _gz(x, y)
        parts.append(_visual_marker(
            f"wp_{i}_{name.replace(' ', '_')}", gx, gy, 0.0,
            0.16, 0.16, 0.03, 0.03, yellow))
    for i in range(len(GAZEBO_WAYPOINTS) - 1):
        _, x0, y0 = GAZEBO_WAYPOINTS[i]
        _, x1, y1 = GAZEBO_WAYPOINTS[i + 1]
        dx, dy = x1 - x0, y1 - y0
        length = math.hypot(dx, dy)
        if length < 0.05:
            continue
        mx, my = _gz((x0 + x1) / 2.0, (y0 + y1) / 2.0)
        parts.append(_visual_marker(
            f"route_seg_{i}", mx, my,
            math.atan2(dy, dx), length, 0.07, 0.02, 0.025, yellow))
    parts.append(_robot_inline())
    parts.append("</world></sdf>\n")
    return "\n".join(parts)


def _assert_clearance(min_d: float = 0.40) -> None:
    """Body radius is 0.22 m. The centreline must stay inside the joint limits
    and clear of walls and furniture, including inside the bedroom and bathroom."""
    from caremate_ros2.core.home_map import STRUCTURAL_WALLS  # noqa: WPS433

    obs = dict(STRUCTURAL_WALLS)
    obs.update(FURNITURE)
    worst = 1e9
    hit = None
    for i in range(len(GAZEBO_WAYPOINTS) - 1):
        n0, x0, y0 = GAZEBO_WAYPOINTS[i]
        n1, x1, y1 = GAZEBO_WAYPOINTS[i + 1]
        for k in range(81):
            t = k / 80.0
            px, py = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
            if not (1.30 <= px <= 12.20 and 1.30 <= py <= 9.20):
                raise SystemExit(f"path leaves the joint limits at {px:.2f},{py:.2f} ({n0}->{n1})")
            for name, (rx0, ry0, rx1, ry1) in obs.items():
                qx = min(max(px, rx0), rx1)
                qy = min(max(py, ry0), ry1)
                d = math.hypot(px - qx, py - qy)
                if d < worst:
                    worst, hit = d, (n1, name, d, px, py)
    if hit and hit[2] < min_d:
        raise SystemExit(
            f"path too close to {hit[1]} near {hit[0]} ({hit[3]:.2f},{hit[4]:.2f}): {hit[2]:.3f} m")
    print(f"path clearance ok (min {worst:.3f} m)")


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