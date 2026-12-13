#!/usr/bin/env python3
"""Generate Part A figures and results.json (same models as the ROS 2 nodes).

Run from CareMate-ROS2/:  python3 scripts/generate_assignment_outputs.py
Outputs: report/figures/*.png, report/results.json
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "ros2_ws", "src", "caremate_ros2")
sys.path.insert(0, PKG)
FIGDIR = os.path.join(ROOT, "report", "figures")
os.makedirs(FIGDIR, exist_ok=True)

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402

from caremate_ros2.core.home_map import CLUTTER, EVAL_WAYPOINT, RUG, WAYPOINTS, HomeMap  # noqa: E402
from caremate_ros2.core.motion_model import (  # noqa: E402
    corrupt_odometry,
    decompose,
    floor_at,
    sample_motion_model_odometry,
    wrap,
)
from caremate_ros2.core.route import build_route, route_length  # noqa: E402
from caremate_ros2.core.sensor_model import (  # noqa: E402
    BeamModel,
    LidarSpec,
    LikelihoodField,
    simulate_scan,
    valid_beams,
)

SEED = 528
C_TRUTH, C_A, C_B, C_GREY = "#191919", "#257de0", "#f47230", "#9c9c9c"
plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 130, "font.size": 9})


def save(fig, name: str):
    path = os.path.join(FIGDIR, name)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def eval_pose():
    for s in build_route(0.05):
        if s.label == f"pause:{EVAL_WAYPOINT}":
            return np.array([s.x, s.y, s.th])
    raise RuntimeError("eval pose not found")


def propagate_dead_reckoning(n_particles: int, rng):
    steps = build_route(0.06)
    xy = np.array([[s.x, s.y] for s in steps])
    dist = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
    T, hist, odom_hist = len(steps), np.empty((len(steps), n_particles, 3)), []
    X = np.tile([steps[0].x, steps[0].y, steps[0].th], (n_particles, 1)).astype(float)
    X += rng.normal(0, [0.02, 0.02, 0.01], size=(n_particles, 3))
    hist[0] = X
    odom = np.array([steps[0].x, steps[0].y, steps[0].th], float)
    odom_hist.append(odom.copy())
    for k in range(1, T):
        p0 = np.array([steps[k - 1].x, steps[k - 1].y, steps[k - 1].th])
        p1 = np.array([steps[k].x, steps[k].y, steps[k].th])
        u_true = decompose(p0, p1)
        u_odom = corrupt_odometry(u_true, floor_at(p0[0], p0[1]), rng)
        odom = np.array([
            odom[0] + u_odom[1] * np.cos(odom[2] + u_odom[0]),
            odom[1] + u_odom[1] * np.sin(odom[2] + u_odom[0]),
            wrap(odom[2] + u_odom[0] + u_odom[2]),
        ])
        odom_hist.append(odom.copy())
        noise = floor_at(p0[0], p0[1])
        X = sample_motion_model_odometry(u_odom, X, noise, rng)
        hist[k] = X
    err = np.linalg.norm(hist[:, :, :2] - xy[:, None, :], axis=2)
    on_rug = (xy[:, 0] >= RUG[0]) & (xy[:, 0] <= RUG[2]) & (xy[:, 1] >= RUG[1]) & (xy[:, 1] <= RUG[3])
    return steps, hist, err, dist, on_rug, route_length(steps)


def main():
    rng = np.random.default_rng(SEED)
    home_clear = HomeMap("clear")
    spec = LidarSpec()
    field = LikelihoodField(home_clear.stored, home_clear.res)
    steps, hist, err, dist, on_rug, rlen = propagate_dead_reckoning(400, rng)

    # Fig 1
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    ax.imshow(home_clear.stored, origin="lower", cmap="Greys", vmin=0, vmax=1,
              extent=home_clear.extent())
    route_x = [w[1] for w in WAYPOINTS]
    route_y = [w[2] for w in WAYPOINTS]
    ax.plot(route_x, route_y, "-", color=C_TRUTH, lw=2, label="Medication round")
    ax.scatter(route_x, route_y, s=20, c=C_A, zorder=3)
    ax.set_title("Fig 1  Assisted-living flat and medication route")
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    ax.legend(loc="upper left", fontsize=8)
    save(fig, "fig1_map_route.png")

    # Fig 2
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    ax.imshow(home_clear.stored, origin="lower", cmap="Greys", vmin=0, vmax=1,
              extent=home_clear.extent(), alpha=0.85)
    ax.add_patch(plt.Rectangle((RUG[0], RUG[1]), RUG[2] - RUG[0], RUG[3] - RUG[1],
                               facecolor=C_B, alpha=0.12, edgecolor=C_B, ls=":"))
    for k in range(0, hist.shape[1], 4):
        ax.plot(hist[:, k, 0], hist[:, k, 1], color=C_A, lw=0.35, alpha=0.2)
    ax.plot([s.x for s in steps], [s.y for s in steps], color=C_TRUTH, lw=2)
    ax.set_title("Fig 2  M2 sampled belief (400 particles)")
    save(fig, "fig2_motion_dispersion.png")

    # Fig 3
    fig, ax = plt.subplots(figsize=(5.6, 2.6))
    lo, md, hi = np.percentile(err, 5, 1), err.mean(1), np.percentile(err, 95, 1)
    ax.fill_between(dist, lo, hi, color=C_A, alpha=0.16)
    ax.plot(dist, md, color=C_A, lw=2)
    if on_rug.any():
        ax.axvspan(dist[on_rug][0], dist[on_rug][-1], color=C_B, alpha=0.1)
    ax.set_xlabel("distance travelled [m]")
    ax.set_ylabel("position error [m]")
    ax.set_title("Fig 3  Dead-reckoning error (rug shaded)")
    save(fig, "fig3_error_growth.png")
    mean_err, p95 = float(md[-1]), float(hi[-1])

    pose = eval_pose()
    scan_rng = np.random.default_rng(SEED + 1)
    clear, obst = HomeMap("clear"), HomeMap("obstructed")
    za = simulate_scan(clear, pose, spec, scan_rng)
    zb = simulate_scan(obst, pose, spec, scan_rng)
    mask = valid_beams(za, spec) & valid_beams(zb, spec)
    pa = field.beam_probs(pose[None], za[mask], spec.angles[mask])[0]
    pb = field.beam_probs(pose[None], zb[mask], spec.angles[mask])[0]
    hurt = pb < 0.5 * pa
    metrics = {
        "pairing": "M2 odometry + S2 likelihood field (ROS 2 + RViz)",
        "round_length_m": round(rlen, 2),
        "odometry": {"mean_err_m": round(mean_err, 3), "p95_err_m": round(p95, 3),
                     "pct_of_distance": round(mean_err / rlen * 100, 2)},
        "likelihood_field": {
            "A_agreement": round(float(np.mean(pa / field.p_max)), 3),
            "B_agreement": round(float(np.mean(pb / field.p_max)), 3),
            "A_mean_logp": round(float(np.mean(np.log(pa))), 3),
            "B_mean_logp": round(float(np.mean(np.log(pb))), 3),
            "corrupted_beams": int(hurt.sum()),
            "beams_scored": int(mask.sum()),
        },
    }

    # Fig 4
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.2), sharey=True)
    for ax, (hm, scan, title, col) in zip(
            axes,
            [(clear, za, "A clear", C_A), (obst, zb, "B obstructed", C_B)]):
        ax.imshow(hm.world, origin="lower", cmap="Greys", vmin=0, vmax=1, extent=hm.extent())
        extra = (hm.world.astype(int) - hm.stored.astype(int)) > 0
        if extra.any():
            overlay = np.zeros((*extra.shape, 4))
            overlay[extra] = (0.96, 0.45, 0.15, 0.85)
            ax.imshow(overlay, origin="lower", extent=hm.extent())
        a = pose[2] + spec.angles[mask]
        ex = pose[0] + scan[mask] * np.cos(a)
        ey = pose[1] + scan[mask] * np.sin(a)
        for i in range(len(ex)):
            ax.plot([pose[0], ex[i]], [pose[1], ey[i]], color=col, lw=0.35, alpha=0.35)
        ax.scatter([pose[0]], [pose[1]], s=40, facecolors="white", edgecolors=C_TRUTH)
        ax.set_title(title)
    save(fig, "fig4_scan_scenarios.png")

    # Fig 5
    deg = np.degrees(spec.angles[mask])
    fig, ax = plt.subplots(figsize=(5.8, 2.6))
    ax.plot(deg, pa / field.p_max, color=C_A, label=f"A ({metrics['likelihood_field']['A_agreement']:.2f})")
    ax.plot(deg, pb / field.p_max, color=C_B, label=f"B ({metrics['likelihood_field']['B_agreement']:.2f})")
    ax.set_yscale("log")
    ax.set_xlabel("bearing [deg]")
    ax.set_ylabel("normalised agreement")
    ax.set_title("Fig 5  Per-beam agreement")
    ax.legend(fontsize=8)
    save(fig, "fig5_per_beam.png")

    # Fig 6 surface comparison
    beam = BeamModel(clear.stored, clear.res)
    GX = np.linspace(pose[0] - 0.45, pose[0] + 0.45, 31)
    GY = np.linspace(pose[1] - 0.45, pose[1] + 0.45, 31)
    sub = np.where(mask)[0][::5]
    r_sub, a_sub = za[sub], spec.angles[sub]

    def surf_lf():
        S = np.empty((len(GY), len(GX)))
        for i, yy in enumerate(GY):
            P = np.column_stack([GX, np.full_like(GX, yy), np.full_like(GX, pose[2])])
            ex = P[:, [0]] + r_sub[None, :] * np.cos(P[:, [2]] + a_sub[None, :])
            ey = P[:, [1]] + r_sub[None, :] * np.sin(P[:, [2]] + a_sub[None, :])
            d = field.dist_at(ex, ey)
            p = field.z_hit * np.exp(-0.5 * (d / field.sigma_hit) ** 2) / (
                field.sigma_hit * np.sqrt(2 * np.pi)) + field.z_rand / spec.range_max
            S[i] = np.log(p).sum(1)
        return S

    def surf_bm():
        S = np.empty((len(GY), len(GX)))
        for i, yy in enumerate(GY):
            for j, xx in enumerate(GX):
                p = beam.beam_probs((xx, yy, pose[2]), r_sub, a_sub)
                S[i, j] = np.log(p).sum()
        return S

    def best_time(fn, n=3):
        best = np.inf
        out = None
        for _ in range(n):
            t0 = time.perf_counter()
            out = fn()
            best = min(best, time.perf_counter() - t0)
        return out, best

    slf, t_lf = best_time(surf_lf)
    sbm, t_bm = best_time(surf_bm)
    metrics["beam_model"] = {
        "A_mean_logp": round(float(np.mean(np.log(beam.beam_probs(pose, za[mask], spec.angles[mask])))), 3),
        "B_mean_logp": round(float(np.mean(np.log(beam.beam_probs(pose, zb[mask], spec.angles[mask])))), 3),
        "lf_ms": round(t_lf * 1e3, 1),
        "beam_ms": round(t_bm * 1e3, 1),
        "slowdown_x": round(t_bm / t_lf, 1),
    }
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for ax, S, name, ms in [(axes[0], slf, "S2 likelihood field", t_lf * 1e3),
                            (axes[1], sbm, "S1 beam model", t_bm * 1e3)]:
        Z = (S - S.min()) / (S.max() - S.min())
        ax.imshow(Z, origin="lower", extent=[GX[0], GX[-1], GY[0], GY[-1]], cmap="Blues", aspect="equal")
        ax.scatter([pose[0]], [pose[1]], marker="+", c=C_B)
        ax.set_title(f"{name}\n{ms:.0f} ms")
    save(fig, "fig6_surface_comparison.png")

    # Fig 7 simple particle weighting at eval pose
    pf_rng = np.random.default_rng(SEED + 2)
    N = 600
    prior = np.column_stack([
        pose[0] + pf_rng.normal(0, 0.18, N),
        pose[1] + pf_rng.normal(0, 0.18, N),
        pose[2] + pf_rng.normal(0, np.deg2rad(3), N),
    ])

    def weight_scan(scan):
        r, a = scan[mask], spec.angles[mask]
        logw = field.log_likelihood(prior, r[::4], a[::4])
        w = np.exp(logw - logw.max()); w /= w.sum()
        mu = w @ prior[:, :2]
        err = float(np.hypot(*(mu - pose[:2])))
        neff = float(1 / np.sum(w ** 2))
        return w, mu, err, neff

    wa, mua, ea, neffa = weight_scan(za)
    wb, mub, eb, neffb = weight_scan(zb)
    metrics["particle_filter"] = {
        "A": {"ess": round(neffa, 1), "err_cm": round(ea * 100, 1)},
        "B": {"ess": round(neffb, 1), "err_cm": round(eb * 100, 1)},
    }
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharex=True, sharey=True)
    for ax, w, mu, err, neff, col, tag in [
            (axes[0], wa, mua, ea, neffa, C_A, "A clear"),
            (axes[1], wb, mub, eb, neffb, C_B, "B obstructed")]:
        ax.scatter(prior[:, 0], prior[:, 1], s=4, c=C_GREY, alpha=0.3)
        keep = w > w.max() * 0.02
        ax.scatter(prior[keep, 0], prior[keep, 1], s=200 * w[keep], c=col, alpha=0.6)
        ax.scatter(*mu, marker="X", c=col, s=80, edgecolors="white")
        ax.scatter([pose[0]], [pose[1]], marker="+", c=C_TRUTH, s=90)
        ax.set_title(f"{tag}\nN_eff {neff:.0f}/{N}, err {err*100:.1f} cm")
        ax.set_aspect("equal")
    save(fig, "fig7_particle_weighting.png")

    out_path = os.path.join(ROOT, "report", "results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))
    print(f"wrote {FIGDIR} and {out_path}")


if __name__ == "__main__":
    main()