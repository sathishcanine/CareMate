#!/usr/bin/env python3
"""Write Gazebo Harmonic world SDFs from the same layout as home_map.py."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "ros2_ws", "src", "caremate_ros2"))

from caremate_ros2.core.home_map import (  # noqa: E402
    CLUTTER,
    DOOR_LINTEL_Z0,
    DOORWAYS,
    FURNITURE,
    HEIGHT_M,
    STRUCTURAL_WALLS,
    WALL_HEIGHT,
    FURNITURE_HEIGHT,
    CLUTTER_HEIGHT,
    WIDTH_M,
)

OUT = os.path.join(ROOT, "ros2_ws", "src", "caremate_ros2", "worlds")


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
            safe = "".join(c if c.isalnum() or c == "_" else "_" for c in name)
            parts.append(_box(f"clutter_{safe}", x0, y0, x1, y1, CLUTTER_HEIGHT, clut))
    parts.append("</world></sdf>\n")
    return "\n".join(parts)


def main():
    os.makedirs(OUT, exist_ok=True)
    for s in ("clear", "obstructed"):
        path = os.path.join(OUT, f"caremate_{s}.sdf")
        with open(path, "w", encoding="utf-8") as f:
            f.write(world_sdf(s))
        print("wrote", path)


if __name__ == "__main__":
    main()