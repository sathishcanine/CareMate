"""Run the same models the ROS 2 nodes use, in one process and without ROS.

Used only to sanity-check parameters on a machine without ROS 2. The submitted data
comes from the ROS 2 launch (see README).
Usage:  python3 scripts/offline_check.py [--plot]
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ros2_ws", "src", "caremate_ros2"))

from caremate_ros2.core.home_map import EVAL_WAYPOINT, HomeMap  # noqa: E402
from caremate_ros2.core.motion_model import compose, corrupt_odometry, decompose, floor_at  # noqa: E402
from caremate_ros2.core.particle_filter import FilterConfig, ParticleFilter  # noqa: E402
from caremate_ros2.core.route import build_route, route_length  # noqa: E402
from caremate_ros2.core.sensor_model import (LidarSpec, LikelihoodField, simulate_scan,  # noqa: E402
                                             valid_beams)


def run(scenario, seed=528, dt=0.05, scan_every=4):
    home = HomeMap(scenario)
    spec = LidarSpec()
    field = LikelihoodField(home.stored, home.res)
    steps = build_route(dt)
    rng_odom, rng_scan, rng_pf = (np.random.default_rng(seed + k) for k in range(3))
    odom = np.array([steps[0].x, steps[0].y, steps[0].th])
    pf = ParticleFilter(field, odom.copy(), FilterConfig(), rng_pf)
    last_odom_at_update = odom.copy()
    errs, dr_err, eval_metrics = [], [], None
    for k in range(1, len(steps)):
        p0 = np.array([steps[k - 1].x, steps[k - 1].y, steps[k - 1].th])
        p1 = np.array([steps[k].x, steps[k].y, steps[k].th])
        u_true = decompose(p0, p1)
        u_odom = corrupt_odometry(u_true, floor_at(p0[0], p0[1]), rng_odom) if any(u_true) else (0, 0, 0)
        odom = compose(odom[None], *u_odom)[0]
        if k % scan_every == 0:
            u = decompose(last_odom_at_update, odom)
            moved = abs(u[1]) > 0.01 or abs(u[0] + u[2]) > 0.02
            z = simulate_scan(home, p1, spec, rng_scan)
            if moved:
                pf.predict(u)
                last_odom_at_update = odom.copy()
                m = pf.correct(z, spec.angles, valid_beams(z, spec))
                est = pf.estimate()
                errs.append((steps[k].t, np.hypot(*(est[:2] - p1[:2])), m["agreement"], m["n_eff"]))
            if steps[k].label == f"pause:{EVAL_WAYPOINT}" and eval_metrics is None:
                v = valid_beams(z, spec)
                p = field.beam_probs(p1[None], z[v], spec.angles[v])[0]
                eval_metrics = {"agreement": float(np.mean(p / field.p_max)),
                                "mean_logp": float(np.mean(np.log(p))), "n": int(v.sum())}
        dr_err.append(np.hypot(*(odom[:2] - p1[:2])))
    e = np.array(errs)
    print(f"[{scenario}] route {route_length(steps):.2f} m, {steps[-1].t:.0f} s | "
          f"odom-only final err {dr_err[-1]:.3f} m | MCL err mean {e[:,1].mean():.3f} "
          f"max {e[:,1].max():.3f} | agreement mean {e[:,2].mean():.3f} | N_eff min {e[:,3].min():.0f}")
    print(f"   eval scan: {eval_metrics}")
    return home, steps, e


if __name__ == "__main__":
    out = {s: run(s) for s in ("clear", "obstructed")}
    if "--plot" in sys.argv:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        for ax, (s, (home, steps, _)) in zip(axes, out.items()):
            ax.imshow(home.world + home.stored, origin="lower", extent=home.extent(), cmap="Greys")
            ax.plot([p.x for p in steps], [p.y for p in steps], "b-")
            ax.set_title(s)
        fig.savefig("/tmp/caremate_offline.png", dpi=90, bbox_inches="tight")
        print("wrote /tmp/caremate_offline.png")
