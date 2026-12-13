# CareMate-ROS2 — AIML ZG528 Assignment 1, Part A

Autonomous personal assistant for **assisted living**. Probabilistic pairing:
**M2 (odometry) + S2 (likelihood field)**. Implementation uses **ROS 2 Jazzy** on the BITS lab VM with **RViz only** (Python nodes; no Gazebo).

| BITS ID | Name |
|---|---|
| 2025aa05040 | Sridhar S |
| 2025aa05322 | Finley Saxon Lobo H. |
| 2025aa05083 | Satish Kumar R |
| 2025aa05411 | Pulivarthi Hima Pavan |
| 2025aa05589 | Rayasam Aditya |

## What to submit

| File | Path |
|---|---|
| PDF report (≤4 pages) | `report/CareMate_Assignment1_PartA_Report.pdf` |
| Notebook + outputs | `notebook/CareMate_Assignment1_PartA.ipynb` |
| Code | `ros2_ws/src/caremate_ros2/` |

Add an **RViz screenshot** to the PDF after running on the lab VM (placeholder in `report/report.html`).

## Layout

```
CareMate-ROS2/
├── ros2_ws/src/caremate_ros2/   # ROS 2 ament_python package
│   ├── caremate_ros2/core/      # Map, M2, S2, particle filter (numpy only)
│   ├── caremate_ros2/nodes/     # map_server, medication_sim, scan_eval
│   ├── launch/                  # caremate_assignment.launch.py
│   ├── urdf/                    # caremate.urdf
│   └── rviz/                    # caremate.rviz (or configure displays manually)
├── scripts/
│   ├── generate_assignment_outputs.py  # figures + results.json
│   └── offline_check.py
├── report/figures/               # fig1–fig7
├── report/results.json
└── notebook/
```

## BITS lab VM (ROS 2 Jazzy)

Copy `ros2_ws/src/caremate_ros2` into your VM workspace `src/` (or clone this folder), then:

```bash
cd ~/workspace   # your colcon workspace (build/, install/, log/ on desktop)
colcon build --symlink-install
source install/setup.bash
ros2 launch caremate_ros2 caremate_assignment.launch.py scenario:=obstructed seed:=528
```

**RViz displays:** Fixed frame `map` — `/caremate/scene_3d` (3D walls/furniture), `/scan` (cyan squares), `/caremate/particle_markers` (blue spheres), `RobotModel`, route markers. Turn off red `ParticlesArrows` if still visible.

**Useful topics:**

```bash
ros2 topic echo /caremate/scan_eval --once    # dual-scenario JSON metrics
ros2 topic echo /caremate/metrics             # live MCL error + agreement
```

Change scenario: `scenario:=clear` vs `scenario:=obstructed`.

## v2 — Gazebo (branch `gazebo-v2` only)

Does **not** replace the RViz launch. Same flat, same medication route, physics + LiDAR in Gazebo Harmonic (Jazzy).

```bash
sudo apt install ros-jazzy-ros-gz-sim ros-jazzy-ros-gz-bridge   # if missing

cd ~/workspace
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --packages-select caremate_ros2
source install/setup.bash

# Use this instead of caremate_assignment.launch.py
ros2 launch caremate_ros2 caremate_gazebo.launch.py scenario:=obstructed
```

| Topic | Role |
|-------|------|
| `/cmd_vel` | Route driver → Gazebo diff-drive |
| `/odom` | Wheel odometry from Gazebo (M2-style) |
| `/scan` | Gazebo LiDAR |
| `/caremate/gz_metrics` | S2 likelihood on live scans vs stored map |

If `/scan` is empty, edit `models/caremate_robot/model.sdf` and change `type="gpu_lidar"` to `type="lidar"`, then rebuild.

Checkout: `git checkout gazebo-v2` then `git pull`. Stay on `main` for the submitted RViz demo.

## Mac / laptop without ROS 2

```bash
cd CareMate-ROS2
python3 scripts/generate_assignment_outputs.py   # report figures
python3 -m pytest ros2_ws/src/caremate_ros2/test -q
python3 scripts/offline_check.py
python3 scripts/build_notebook.py
```

Regenerate PDF:

```bash
google-chrome --headless --no-pdf-header-footer \
  --print-to-pdf=report/CareMate_Assignment1_PartA_Report.pdf \
  file://$PWD/report/report.html
```

## Nodes

| Executable | Role |
|---|---|
| `caremate_map_server` | Publishes stored map, world map, route markers |
| `caremate_medication_sim` | Replays medication round: `/scan`, `/odom`, particles, TF |
| `caremate_scan_eval` | Publishes clear vs obstructed likelihood metrics (JSON on `/caremate/scan_eval`) |

## Part B

Individual reflection via the Google Form on eLearn — not included in this repo.