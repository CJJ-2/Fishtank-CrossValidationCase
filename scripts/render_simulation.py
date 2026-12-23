#!/usr/bin/env python3
"""
Automated 3D PyVista Renderer & Quantitative Metrics Plotter for the DualSPHysics fishtank pour.

Port of openfoam-liquid-baseline/scripts/render_simulation.py: same camera, colours, HUD, frame
interval (case_metadata write_interval = 0.04 s), MP4 + GIF + 2x3 storyboard and the same 3-panel
metrics chart (water remaining, tilt angle, maxCo). Reads the ParaView files written by
postprocess.py (already in OpenFOAM coordinates) and results/metrics.csv.

For a like-for-like picture the free surface is clipped to the OpenFOAM mesh box (which rotates
with the tank); water that has left that box no longer exists in the OpenFOAM run either.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Dict, List

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv


def load_metrics(path: Path) -> Dict[str, np.ndarray]:
    with path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0].keys()}


def load_tilt(path: Path):
    tab = np.loadtxt(path, delimiter=";", comments="#")
    return tab[:, 0], tab[:, 1]


def load_pvd(path: Path) -> List[tuple]:
    text = path.read_text(encoding="utf-8")
    return [(float(t), path.parent / f) for t, f in re.findall(r'timestep="([0-9.eE+-]+)"[^>]*file="([^"]+)"', text)]


def domain_box(meta: dict, angle: float) -> pv.PolyData:
    db = meta["domain_bounds"]
    box = pv.Box(bounds=(db["x"][0], db["x"][1], db["y"][0], db["y"][1], db["z"][0], db["z"][1]))
    return box.rotate_z(angle, point=tuple(meta["pivot"]), inplace=False)


def render_frames(case_dir: Path, results_dir: Path, width: int, height: int) -> int:
    meta = json.loads((case_dir / "case_metadata.json").read_text(encoding="utf-8"))
    pivot = tuple(meta["pivot"])
    pv_dir = case_dir / "out" / "paraview"
    tank_stl = pv.read(str(case_dir / "geometry" / "fishtank.stl"))
    tilt_t, tilt_a = load_tilt(case_dir / "tilt_motion.csv")
    metrics = load_metrics(results_dir / "metrics.csv")

    surfaces = load_pvd(pv_dir / "water_surface.pvd")
    # Frames every write_interval (0.04 s), the same instants OpenFOAM wrote.
    want = np.arange(0.0, meta["end_time"] + 1e-9, meta["write_interval"])
    times = np.array([t for t, _ in surfaces])
    picks = []
    for w in want:
        i = int(np.argmin(np.abs(times - w)))
        if abs(times[i] - w) < 0.5 * meta["part_interval"] + 1e-6:
            picks.append(surfaces[i])

    frames_dir = results_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for old in frames_dir.glob("frame_*.png"):
        old.unlink()

    pv.OFF_SCREEN = True
    plotter = pv.Plotter(off_screen=True, window_size=(width, height))
    plotter.set_background("#0b1324", top="#1b2b48")
    plotter.enable_anti_aliasing("msaa")
    cam_pos, cam_focal, cam_up = (0.36, 0.28, 1.52), (0.20, 0.14, 0.08), (0.0, 1.0, 0.0)

    rendered: List[Path] = []
    for idx, (tval, fpath) in enumerate(picks):
        angle = float(np.interp(tval, tilt_t, tilt_a))
        water = pv.read(str(fpath))
        if water.n_points > 0:
            water = water.clip_box(domain_box(meta, angle), invert=False).extract_surface(algorithm="dataset_surface")
        plotter.clear()

        floor = pv.Plane(center=(0.24, -0.26, 0.08), direction=(0, 1, 0), i_size=1.10, j_size=0.55,
                         i_resolution=22, j_resolution=11)
        plotter.add_mesh(floor, color="#475569", style="wireframe", opacity=0.35, line_width=1)

        if water.n_points > 0:
            water = water.compute_normals(auto_orient_normals=False, consistent_normals=True, split_vertices=False)
            if "Speed" in water.point_data:
                plotter.add_mesh(
                    water, scalars="Speed", cmap="winter", clim=[0.0, 2.0], smooth_shading=True,
                    specular=0.65, specular_power=30, ambient=0.28, diffuse=0.72, opacity=0.92,
                    scalar_bar_args={
                        "title": "Water Speed (m/s)\n", "color": "white", "title_font_size": 14,
                        "label_font_size": 12, "n_labels": 5, "fmt": "%.1f", "position_x": 0.70,
                        "position_y": 0.04, "width": 0.26, "height": 0.055,
                    },
                )
            else:
                plotter.add_mesh(water, color="#38bdf8", smooth_shading=True, specular=0.65, opacity=0.92)

        tank_rot = tank_stl.copy(deep=True)
        tank_rot.rotate_z(angle, point=pivot, inplace=True)
        plotter.add_mesh(tank_rot, color="#e2e8f0", opacity=0.16, specular=0.95, specular_power=80, smooth_shading=False)
        edges = tank_rot.extract_feature_edges(boundary_edges=True, feature_edges=True, manifold_edges=False)
        plotter.add_mesh(edges, color="#cbd5e1", line_width=2.0, opacity=0.90)

        pct = float(np.interp(tval, metrics["time"], metrics["pct_domain"]))
        hud = (
            f"3D Tilting Fishtank  (DualSPHysics v5.4 SPH + RTX 5050 GPU)\n"
            f"t = {tval:0.2f} s   •   Tilt = {abs(angle):0.1f} deg   •   Water Remaining = {pct:0.1f}%"
        )
        plotter.add_text(hud, position="upper_left", font_size=12, color="white", shadow=False)
        plotter.camera_position = [cam_pos, cam_focal, cam_up]
        frame_path = frames_dir / f"frame_{idx:04d}.png"
        plotter.screenshot(str(frame_path))
        rendered.append(frame_path)
    plotter.close()

    images = [imageio.imread(str(p)) for p in rendered]
    if images:
        with imageio.get_writer(str(results_dir / "fishtank_pour.mp4"), fps=15, codec="libx264", quality=8) as w:
            for img in images:
                w.append_data(img)
            for _ in range(10):
                w.append_data(images[-1])
        imageio.mimsave(str(results_dir / "fishtank_pour.gif"), images[::2] + [images[-1]] * 4, duration=0.14, loop=0)

        pick = np.linspace(0, len(images) - 1, min(6, len(images)), dtype=int)
        fig, axes = plt.subplots(2, 3, figsize=(16, 9), facecolor="#0b1324")
        for ax, i in zip(axes.flat, pick):
            ax.imshow(images[i])
            ax.axis("off")
        for ax in axes.flat[len(pick):]:
            ax.axis("off")
        plt.tight_layout(pad=0.35)
        fig.savefig(results_dir / "fishtank_pour_storyboard.png", dpi=150, facecolor="#0b1324")
        plt.close(fig)
    return len(rendered)


def plot_metrics(case_dir: Path, results_dir: Path) -> None:
    meta = json.loads((case_dir / "case_metadata.json").read_text(encoding="utf-8"))
    m = load_metrics(results_dir / "metrics.csv")
    tilt_t, tilt_a = load_tilt(case_dir / "tilt_motion.csv")
    fig, axes = plt.subplots(3, 1, figsize=(10, 8.5), sharex=True)

    ax = axes[0]
    ax.plot(m["time"], m["pct_domain"], color="#0284c7", lw=2.2, label="Water remaining in domain (%)")
    ax.fill_between(m["time"], m["pct_domain"], alpha=0.15, color="#0284c7")
    ax.plot(m["time"], m["pct_tank"], color="#0284c7", lw=1.2, ls=":", label="Water inside tank (%)")
    ax.set_ylabel("Water Remaining [%]")
    ax.set_ylim(-5, 110)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")
    ax.set_title("3D Tilting Fishtank Simulation (DualSPHysics) — Quantitative Verification Metrics")

    ax = axes[1]
    t_end = float(m["time"][-1])
    mask = tilt_t <= t_end + 0.05
    ax.plot(tilt_t[mask], np.abs(tilt_a[mask]), color="#ea580c", lw=2.2, label="Tank tilt angle [deg]")
    ax.set_ylabel("Tilt Angle [deg]")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")

    ax = axes[2]
    sel = m["time"] > 0
    ax.plot(m["time"][sel], m["co_max"][sel], color="#16a34a", lw=1.4,
            label=r"Max Courant number $|u|_{max}\,\Delta t/dp$")
    ax.set_ylabel("maxCo")
    ax.grid(True, alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(m["time"][sel], m["co_acoustic"][sel], color="#dc2626", ls="--", lw=1.0,
             label=r"Acoustic CFL $c_0\,\Delta t/h$ (sets $\Delta t$)")
    ax2.set_ylabel("Acoustic CFL", color="#dc2626")
    ax2.tick_params(axis="y", colors="#dc2626")
    ax2.set_ylim(0, max(0.3, float(np.nanmax(m["co_acoustic"][sel])) * 1.3))
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=9)
    ax.set_xlabel("Simulation Time [s]")

    plt.tight_layout()
    fig.savefig(results_dir / "pour_metrics.png", dpi=150)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Render 3D fishtank pouring frames, animation, and metrics.")
    p.add_argument("--case-dir", default="cases/fishtank_pour")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--metrics-only", action="store_true")
    args = p.parse_args()
    case_dir = Path(args.case_dir).resolve()
    results_dir = Path(args.results_dir).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)
    plot_metrics(case_dir, results_dir)
    n = 0 if args.metrics_only else render_frames(case_dir, results_dir, args.width, args.height)
    print(f"Rendered {n} frames + MP4/GIF/storyboard/metrics into {results_dir}")


if __name__ == "__main__":
    main()
