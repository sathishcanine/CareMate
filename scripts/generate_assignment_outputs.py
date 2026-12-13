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

from caremate_ros2.core.home_map import EVAL_WAYPOINT, GAZEBO_WAYPOINTS, RUG, HomeMap  # noqa: E402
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
    for s in build_route(0.05, GAZEBO_WAYPOINTS):
        if s.label == f"pause:{EVAL_WAYPOINT}":
            return np.array([s.x, s.y, s.th])
    raise RuntimeError("eval pose not found")


def geometric_hit(home, pose, spec: LidarSpec):
    """Range to the first occupied cell. No ranging noise, so a drawn ray cannot cross a wall."""
    x, y, th = pose
    ang = th + spec.angles
    r = np.arange(0.005, spec.range_max, 0.005)
    px = x + r[None, :] * np.cos(ang)[:, None]
    py = y + r[None, :] * np.sin(ang)[:, None]
    inside = home.inside(px, py)
    i, j = home.ij(px, py)
    hit = (home.world[i, j] > 0) | ~inside
    has = hit.any(1)
    first = np.where(has, hit.argmax(1), len(r) - 1)
    dist = np.maximum(r[first] - 0.01, 0.01)
    return dist, has


def propagate_dead_reckoning(n_particles: int, rng):
    steps = build_route(0.06, GAZEBO_WAYPOINTS)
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

    # Fig 3 — error against distance. The route itself is the Gazebo loop, not a second map.
    fig, ax = plt.subplots(figsize=(5.6, 2.6))
    lo, md, hi = np.percentile(err, 5, 1), err.mean(1), np.percentile(err, 95, 1)
    ax.fill_between(dist, lo, hi, color=C_A, alpha=0.16)
    ax.plot(dist, md, color=C_A, lw=2)
    idx = np.flatnonzero(on_rug)
    if len(idx):
        cuts = np.where(np.diff(idx) > 1)[0]
        starts = np.r_[idx[0], idx[cuts + 1]]
        ends = np.r_[idx[cuts], idx[-1]]
        for a, b in zip(starts, ends):
            ax.axvspan(dist[a], dist[b], color=C_B, alpha=0.12, lw=0)
    ax.set_xlabel("distance along the yellow loop [m]")
    ax.set_ylabel("position error [m]")
    ax.set_title("Dead reckoning, 400 particles")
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
        "pairing": "M2 odometry + S2 likelihood field",
        "loop": "gazebo yellow loop",
        "eval_pose_m": [round(float(pose[0]), 2), round(float(pose[1]), 2)],
        "mean_cell_dist_m": round(float(home_clear.free_distance("stored").mean()), 2),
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

    # Fig 4 — geometric hits only. Walls are painted after the rays so a beam cannot be seen inside a wall.
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.35), sharey=True)
    for ax, (hm, title, col) in zip(
            axes,
            [(clear, "A  installed map", C_A), (obst, "B  four objects absent from the map", C_B)]):
        ax.set_xlim(0, hm.width_m)
        ax.set_ylim(0, hm.height_m)
        ax.set_aspect("equal")
        dist_hit, has = geometric_hit(hm, pose, spec)
        ang = pose[2] + spec.angles
        crossed = 0
        for k in np.where(has)[0]:
            ex = pose[0] + dist_hit[k] * np.cos(ang[k])
            ey = pose[1] + dist_hit[k] * np.sin(ang[k])
            sample = np.arange(0.02, max(dist_hit[k] - 0.02, 0.021), 0.01)
            sx = pose[0] + sample * np.cos(ang[k])
            sy = pose[1] + sample * np.sin(ang[k])
            ii, jj = hm.ij(sx, sy)
            if (hm.world[ii, jj] > 0).any():
                crossed += 1
            ax.plot([pose[0], ex], [pose[1], ey], color=col, lw=0.35, alpha=0.55,
                    zorder=2, solid_capstyle="butt")
        if crossed:
            raise RuntimeError(f"{title}: {crossed} rays cross an occupied cell")
        occupied = np.ma.masked_where(hm.world == 0, hm.world.astype(float))
        ax.imshow(occupied, origin="lower", cmap="Greys", vmin=0, vmax=1,
                  extent=hm.extent(), zorder=3, interpolation="nearest")
        extra = (hm.world.astype(int) - hm.stored.astype(int)) > 0
        if extra.any():
            overlay = np.zeros((*extra.shape, 4))
            overlay[extra] = (0.96, 0.45, 0.15, 1.0)
            ax.imshow(overlay, origin="lower", extent=hm.extent(), zorder=4, interpolation="nearest")
        ax.scatter([pose[0]], [pose[1]], s=36, facecolors="white", edgecolors=C_TRUTH,
                   linewidths=0.8, zorder=5)
        ax.set_title(title)
        ax.set_xlabel("x [m]")
    axes[0].set_ylabel("y [m]")
    save(fig, "fig4_scan_scenarios.png")

    # Fig 5
    deg = np.degrees(spec.angles[mask])
    fig, ax = plt.subplots(figsize=(5.8, 2.6))
    ax.plot(deg, pa / field.p_max, color=C_A, label=f"A ({metrics['likelihood_field']['A_agreement']:.2f})")
    ax.plot(deg, pb / field.p_max, color=C_B, label=f"B ({metrics['likelihood_field']['B_agreement']:.2f})")
    ax.set_yscale("log")
    ax.set_xlabel("bearing [deg]")
    ax.set_ylabel("normalised agreement")
    ax.set_title("Per-beam agreement with the installed map")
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
    lf_ms = round(t_lf * 1e3, 1)
    bm_ms = round(t_bm * 1e3, 1)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for ax, S, name, ms in [(axes[0], slf, "S2 likelihood field", lf_ms),
                            (axes[1], sbm, "S1 beam model", bm_ms)]:
        Z = (S - S.min()) / (S.max() - S.min())
        ax.imshow(Z, origin="lower", extent=[GX[0], GX[-1], GY[0], GY[-1]], cmap="Blues", aspect="equal")
        ax.scatter([pose[0]], [pose[1]], marker="+", c=C_B)
        ax.set_xlabel("x [m]")
        ax.set_title(f"{name}\n{ms:.1f} ms")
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
        ax.set_title(f"{tag}\nN_eff {neff:.1f} / {N}, error {err*100:.1f} cm")
        ax.set_aspect("equal")
    save(fig, "fig7_particle_weighting.png")

    out_path = os.path.join(ROOT, "report", "results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))
    print(f"wrote {FIGDIR} and {out_path}")


if __name__ == "__main__":
    main()