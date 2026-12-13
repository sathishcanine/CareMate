#!/usr/bin/env python3
"""Build notebook/CareMate_Assignment1_PartA.ipynb from markdown + code cells."""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "notebook", "CareMate_Assignment1_PartA.ipynb")

cells = [
    ("markdown", """# CareMate — AIML ZG528 Assignment 1, Part A (ROS 2)

**Domain:** Homes, assisted-living facilities and retirement communities  
**Users:** Elderly people living independently  
**Pairing:** M2 (odometry motion model) + S2 (likelihood-field sensor model)  
**Stack:** ROS 2 Jazzy + RViz (Python nodes; no Gazebo)

| BITS ID | Name |
|---|---|
| 2025aa05083 | Sathish Kumar R |
| 2025aa05040 | Sridhar S |
| 2025aa05322 | Finley Saxon Lobo H. |
| 2025aa05411 | Pulivarthi Hima Pavan |
| 2025aa05589 | Rayasam Aditya |

**Package:** `ros2_ws/src/caremate_ros2` — core models + three nodes (`map_server`, `medication_sim`, `scan_eval`).
"""),
    ("code", """import os, sys, json, subprocess
ROOT = os.path.abspath('..') if os.path.basename(os.getcwd()) == 'notebook' else os.getcwd()
sys.path.insert(0, os.path.join(ROOT, 'ros2_ws', 'src', 'caremate_ros2'))
print('workspace root:', ROOT)
"""),
    ("markdown", """## 1. Offline models (same code the ROS nodes import)

Run the generator to refresh figures and `report/results.json` (seed 528).
"""),
    ("code", """subprocess.run([sys.executable, os.path.join(ROOT, 'scripts', 'generate_assignment_outputs.py')],
               check=True, cwd=ROOT)
with open(os.path.join(ROOT, 'report', 'results.json')) as f:
    results = json.load(f)
results
"""),
    ("markdown", """## 2. Figures (also embedded in the PDF report)
"""),
    ("code", """from IPython.display import Image, display
figdir = os.path.join(ROOT, 'report', 'figures')
for n in range(1, 8):
    p = os.path.join(figdir, f'fig{n}_' + ['map_route','motion_dispersion','error_growth',
        'scan_scenarios','per_beam','surface_comparison','particle_weighting'][n-1] + '.png')
    display(Image(filename=p))
"""),
    ("markdown", """## 3. ROS 2 + RViz on the BITS lab VM

On the VM desktop (ROS 2 Jazzy workspace):

```bash
cd ~/workspace   # or copy CareMate-ROS2/ros2_ws into ~/workspace/src
colcon build --symlink-install
source install/setup.bash
ros2 launch caremate_ros2 caremate_assignment.launch.py scenario:=obstructed
```

**Screenshot for the report:** RViz with `/map`, `/world_map`, `/scan`, `/particles`, and TF frames `base_link_truth` / `mcl_estimate`.

Topics to echo:
```bash
ros2 topic echo /caremate/scan_eval --once
ros2 topic echo /caremate/metrics
```
"""),
    ("markdown", """## 4. Quick core test (no ROS)
"""),
    ("code", """import numpy as np
from caremate_ros2.core.home_map import HomeMap
from caremate_ros2.core.sensor_model import LidarSpec, LikelihoodField, simulate_scan, valid_beams
pose = np.array([4.6, 3.3, -0.5])
spec = LidarSpec(); clear, obst = HomeMap('clear'), HomeMap('obstructed')
field = LikelihoodField(clear.stored, clear.res)
rng = np.random.default_rng(528)
za, zb = simulate_scan(clear, pose, spec, rng), simulate_scan(obst, pose, spec, rng)
m = valid_beams(za, spec) & valid_beams(zb, spec)
la = field.log_likelihood(pose[None], za[m], spec.angles[m])[0]
lb = field.log_likelihood(pose[None], zb[m], spec.angles[m])[0]
print('clear log-likelihood', la, '| obstructed', lb)
"""),
]

nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.10.0"},
}, "cells": []}

for kind, src in cells:
    cell = {"cell_type": kind, "metadata": {}, "source": [line + "\n" for line in src.split("\n")]}
    if kind == "code":
        cell["outputs"] = []
        cell["execution_count"] = None
    nb["cells"].append(cell)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print("wrote", OUT)