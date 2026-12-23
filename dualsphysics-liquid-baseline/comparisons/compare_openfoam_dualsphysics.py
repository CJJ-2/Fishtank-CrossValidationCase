#!/usr/bin/env python3
"""
OpenFOAM (interIsoFoam, VOF) vs DualSPHysics (SPH) comparison for the tilting-fishtank pour.

Produces, in --out:
  metrics_comparison.png          overlaid curves (OpenFOAM vs DualSPHysics)
  stills_comparison.png           same-instant stills, OpenFOAM row on top, DualSPHysics below
  comparison_sidebyside.mp4/gif   frame-synced video (both sampled at identical simulation times)
  metrics_comparison.csv          the numbers behind the plots (common 0.04 s time base + raw series)
  summary.json                    scalar comparison numbers used by the report

Both solvers are in the OpenFOAM coordinate frame (see DualSPHysics scripts/postprocess.py), use the
same camera, the same speed colour scale, and are sampled at the same simulation instants
(OpenFOAM writeInterval = 0.04 s, DualSPHysics frames at the same 0.04 s).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from PIL import Image, ImageDraw, ImageFont

C_OF, C_DS = "#e8590c", "#1971c2"          # OpenFOAM = orange, DualSPHysics = blue


# ----------------------------------------------------------------------------- loaders
def load_6dof(path: Path):
    text = path.read_text()
    pat = re.compile(r"\(\s*([0-9.eE+-]+)\s+\(\([^)]*\)\s+\(\s*[0-9.eE+-]+\s+[0-9.eE+-]+\s+([0-9.eE+-]+)\s*\)\)\s*\)")
    m = pat.findall(text)
    return np.array([float(a) for a, _ in m]), np.array([float(b) for _, b in m])


def load_of_volume(case: Path):
    t, v = [], []
    for f in sorted((case / "postProcessing" / "waterVolume").rglob("volFieldValue.dat")):
        for line in f.read_text().splitlines():
            if line.strip() and not line.startswith("#"):
                p = line.split()
                t.append(float(p[0])); v.append(float(p[1]))
    o = np.argsort(t)
    return np.array(t)[o], np.array(v)[o]


def parse_of_log(case: Path):
    """Per time step: time, deltaT, max Courant, max interface Courant."""
    t, dt, co, aco = [], [], [], []
    cur_dt = cur_co = cur_aco = None
    for line in (case / "log.interIsoFoam").read_text(errors="ignore").splitlines():
        m = re.match(r"^Courant Number mean: \S+ max: (\S+)", line)
        if m: cur_co = float(m.group(1))
        m = re.match(r"^Interface Courant Number mean: \S+ max: (\S+)", line)
        if m: cur_aco = float(m.group(1))
        m = re.match(r"^deltaT = (\S+)", line)
        if m: cur_dt = float(m.group(1))
        m = re.match(r"^Time = (\S+)", line)
        if m and cur_dt is not None:
            t.append(float(m.group(1))); dt.append(cur_dt)
            co.append(cur_co if cur_co is not None else np.nan)
            aco.append(cur_aco if cur_aco is not None else np.nan)
    return np.array(t), np.array(dt), np.array(co), np.array(aco)


def load_csv(path: Path):
    with path.open() as fh:
        rows = list(csv.DictReader(fh))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def load_pvd(path: Path):
    return [(float(t), path.parent / f) for t, f in
            re.findall(r'timestep="([0-9.eE+-]+)"[^>]*file="([^"]+)"', path.read_text())]


def domain_box(meta, angle):
    db = meta["domain_bounds"]
    box = pv.Box(bounds=(*db["x"], *db["y"], *db["z"]))
    return box.rotate_z(angle, point=tuple(meta["pivot"]), inplace=False)


# ----------------------------------------------------------------------------- rendering
CAM = [(0.36, 0.28, 1.52), (0.20, 0.14, 0.08), (0.0, 1.0, 0.0)]


def draw_scene(pl, water, tank, angle, pivot):
    pl.clear()
    floor = pv.Plane(center=(0.24, -0.26, 0.08), direction=(0, 1, 0), i_size=1.10, j_size=0.55,
                     i_resolution=22, j_resolution=11)
    pl.add_mesh(floor, color="#475569", style="wireframe", opacity=0.35, line_width=1)
    if water is not None and water.n_points > 0:
        pl.add_mesh(water, scalars="speed", cmap="winter", clim=[0.0, 2.0], smooth_shading=True,
                    specular=0.65, specular_power=30, ambient=0.28, diffuse=0.72, opacity=0.92,
                    scalar_bar_args={"title": "Water Speed (m/s)\n", "color": "white", "title_font_size": 14,
                                     "label_font_size": 12, "n_labels": 5, "fmt": "%.1f",
                                     "position_x": 0.62, "position_y": 0.04, "width": 0.34, "height": 0.055})
    tk = tank.copy(deep=True)
    tk.rotate_z(angle, point=pivot, inplace=True)
    pl.add_mesh(tk, color="#e2e8f0", opacity=0.16, specular=0.95, specular_power=80, smooth_shading=False)
    pl.add_mesh(tk.extract_feature_edges(boundary_edges=True, feature_edges=True, manifold_edges=False),
                color="#cbd5e1", line_width=2.0, opacity=0.9)
    pl.camera_position = CAM


def of_frame_data(reader, t):
    """Free surface (alpha=0.5, coloured by |U|) and max water speed for one OpenFOAM write time."""
    reader.set_active_time_value(t)
    mesh = reader.read()["internalMesh"]
    a = np.asarray(mesh.cell_data["alpha.water"]); u = np.linalg.norm(np.asarray(mesh.cell_data["U"]), axis=1)
    wet = a > 0.5
    vmax = float(u[wet].max()) if wet.any() else 0.0
    if "alpha.water" not in mesh.point_data:
        mesh = mesh.cell_data_to_point_data()
    clean = mesh.copy(deep=False); clean.clear_cell_data()
    clean.set_active_scalars("alpha.water", preference="point")
    surf = clean.clip_scalar(scalars="alpha.water", value=0.5, invert=False).extract_surface(
        algorithm="dataset_surface").triangulate()
    if surf.n_points and "U" in surf.point_data:
        surf["speed"] = np.linalg.norm(np.asarray(surf.point_data["U"]), axis=1)
    elif surf.n_points:
        surf["speed"] = np.zeros(surf.n_points)
    return surf, vmax


def ds_frame_data(path: Path, meta, angle):
    w = pv.read(str(path))
    if w.n_points > 0:
        w = w.clip_box(domain_box(meta, angle), invert=False).extract_surface(algorithm="dataset_surface")
    if w.n_points > 0:
        w = w.compute_normals(auto_orient_normals=False, consistent_normals=True, split_vertices=False)
        w["speed"] = np.asarray(w.point_data["Speed"]) if "Speed" in w.point_data else np.zeros(w.n_points)
    return w


def font(sz):
    for f in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf"):
        try: return ImageFont.truetype(f, sz)
        except OSError: pass
    return ImageFont.load_default()


def label(img, title, color, line2):
    im = Image.fromarray(img).convert("RGB"); d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, 64], fill=(11, 19, 36))
    d.rectangle([0, 0, 8, 64], fill=color)
    d.text((20, 6), title, fill="white", font=font(24))
    d.text((20, 36), line2, fill=(203, 213, 225), font=font(18))
    return np.asarray(im)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--of-case", required=True, help="solved OpenFOAM case dir (with *.foam, postProcessing, log)")
    ap.add_argument("--ds-case", required=True, help="DualSPHysics cases/fishtank_pour")
    ap.add_argument("--ds-results", required=True, help="DualSPHysics results dir (metrics.csv, telemetry)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stills", default="0.0,0.6,0.92,1.2,2.0", help="comma list of instants (multiples of 0.04 s)")
    ap.add_argument("--of-wall", type=float, default=float("nan"), help="OpenFOAM solver wall clock [s]")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--metrics-only", action="store_true", help="skip frame rendering/video/stills; redo curves + csv + summary only")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--width", type=int, default=900); ap.add_argument("--height", type=int, default=720)
    a = ap.parse_args()
    of_case, ds_case, ds_res, out = Path(a.of_case), Path(a.ds_case), Path(a.ds_results), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((ds_case / "case_metadata.json").read_text())
    pivot = tuple(meta["pivot"]); dt_w = meta["write_interval"]

    # ---------------- series
    dof_t, dof_a = load_6dof(of_case / "constant" / "6DoF.dat")
    vt, vv = load_of_volume(of_case)
    v0 = vv[0]
    of_pct = 100 * vv / v0
    lt, ldt, lco, laco = parse_of_log(of_case)
    ds = load_csv(ds_res / "metrics.csv")

    # ---------------- per-frame rendering (shared instants)
    reader = pv.POpenFOAMReader(str(next(of_case.glob("*.foam"))))
    reader.cell_to_point_creation = True
    of_times = np.array(sorted(reader.time_values))
    ds_surf = load_pvd(ds_case / "out" / "paraview" / "water_surface.pvd")
    ds_t = np.array([t for t, _ in ds_surf])
    times = np.array([t for t in of_times if t <= meta["end_time"] + 1e-9
                      and abs(t / dt_w - round(t / dt_w)) < 1e-3])
    tank = pv.read(str(ds_case / "geometry" / "fishtank.stl"))
    pv.OFF_SCREEN = True
    pl = pv.Plotter(off_screen=True, window_size=(a.width, a.height))
    pl.set_background("#0b1324", top="#1b2b48"); pl.enable_anti_aliasing("msaa")

    of_img, ds_img, of_vmax = {}, {}, []
    for t in times:
        ang = float(np.interp(t, dof_t, dof_a))
        surf, vm = of_frame_data(reader, t); of_vmax.append(vm)
        if a.metrics_only:
            continue
        draw_scene(pl, surf, tank, ang, pivot)
        pct_of = float(np.interp(t, vt, of_pct))
        of_img[t] = label(pl.screenshot(), "OpenFOAM  interIsoFoam (VOF, mesh)", C_OF,
                          f"t = {t:0.2f} s   tilt = {abs(ang):0.1f} deg   water left = {pct_of:0.1f} %")
        i = int(np.argmin(np.abs(ds_t - t)))
        w = ds_frame_data(ds_surf[i][1], meta, ang)
        draw_scene(pl, w, tank, ang, pivot)
        pct_ds = float(np.interp(t, ds["time"], ds["pct_domain"]))
        ds_img[t] = label(pl.screenshot(), "DualSPHysics v5.4  (SPH, GPU)", C_DS,
                          f"t = {t:0.2f} s   tilt = {abs(ang):0.1f} deg   water left = {pct_ds:0.1f} %")
        print(f"frame t={t:0.2f}  OF {pct_of:5.1f}%  DS {pct_ds:5.1f}%", flush=True)
    pl.close()
    of_vmax = np.array(of_vmax)

    # ---------------- video / gif
    if not a.no_video and not a.metrics_only:
        frames = [np.hstack([of_img[t], ds_img[t]]) for t in times]
        with imageio.get_writer(str(out / "comparison_sidebyside.mp4"), fps=a.fps, codec="libx264", quality=8,
                                macro_block_size=2) as wr:
            for f in frames: wr.append_data(f)
            for _ in range(a.fps): wr.append_data(frames[-1])
        small = [np.asarray(Image.fromarray(f).resize((f.shape[1] // 2, f.shape[0] // 2))) for f in frames]
        imageio.mimsave(str(out / "comparison_sidebyside.gif"), small[::2] + [small[-1]] * 4, duration=1.0 / a.fps * 2, loop=0)

    # ---------------- stills at the same instants
    sel = [float(s) for s in a.stills.split(",")]
    sel_t = [times[int(np.argmin(np.abs(times - s)))] for s in sel]
    if not a.metrics_only:
        fig, axes = plt.subplots(2, len(sel_t), figsize=(4.2 * len(sel_t), 7.6), facecolor="#0b1324")
        for j, t in enumerate(sel_t):
            for r, imgs in enumerate((of_img, ds_img)):
                axes[r, j].imshow(imgs[t]); axes[r, j].axis("off")
            axes[0, j].set_title(f"t = {t:0.2f} s", color="white", fontsize=14, pad=6)
        fig.text(0.005, 0.74, "OpenFOAM", color=C_OF, rotation=90, fontsize=15, weight="bold", va="center")
        fig.text(0.005, 0.28, "DualSPHysics", color=C_DS, rotation=90, fontsize=15, weight="bold", va="center")
        fig.tight_layout(rect=(0.02, 0, 1, 1)); fig.savefig(out / "stills_comparison.png", dpi=130, facecolor="#0b1324")
        plt.close(fig)
        for t in sel_t:  # individual side-by-side stills too
            Image.fromarray(np.hstack([of_img[t], ds_img[t]])).save(out / f"still_t{t:0.2f}s.png")

    # ---------------- metric curves
    ds_pct_at = np.interp(times, ds["time"], ds["pct_domain"])
    of_pct_at = np.interp(times, vt, of_pct)
    ds_v4 = np.array([ds["vmax_domain"][int(np.argmin(np.abs(ds["time"] - t)))] for t in times])

    fig, ax = plt.subplots(2, 2, figsize=(14, 9.5)); ax = ax.ravel()
    ax[0].plot(vt, of_pct, color=C_OF, lw=2, label="OpenFOAM (interIsoFoam)")
    ax[0].plot(ds["time"], ds["pct_domain"], color=C_DS, lw=2, label="DualSPHysics (SPH)")
    ax[0].set(title="Water remaining in rotating domain", xlabel="time [s]", ylabel="% of initial volume")
    ax[1].plot(dof_t, np.abs(dof_a), color=C_OF, lw=3, label="OpenFOAM 6DoF table")
    ax[1].plot(ds["time"], np.abs(ds["tilt_deg"]), color=C_DS, lw=1.5, ls="--", label="DualSPHysics mvrotfile")
    ax[1].set(title="Prescribed tilt (identical input)", xlabel="time [s]", ylabel="tilt [deg]", xlim=(0, meta["end_time"]))
    ax[2].plot(times, of_vmax, color=C_OF, lw=2, marker="o", ms=3, label="OpenFOAM (every 0.04 s)")
    ax[2].plot(ds["time"], ds["vmax_domain"], color=C_DS, lw=1.2, alpha=0.9, label="DualSPHysics (every 0.01 s)")
    ax[2].set(title="Max water speed", xlabel="time [s]", ylabel="|u| max [m/s]")
    ax[3].plot(lt, lco, color=C_OF, lw=1.0, label="OpenFOAM max Co")
    ax[3].plot(ds["time"][1:], ds["co_max"][1:], color=C_DS, lw=2, label="DualSPHysics max Co")
    ax[3].set(title="Max Courant number", xlabel="time [s]", ylabel="Co [-]", xlim=(0, meta["end_time"]))
    for x in ax:
        x.grid(alpha=0.3)
        x.legend(fontsize=9)
    fig.suptitle("OpenFOAM vs DualSPHysics - 3D tilting fishtank pour (0 to 62 deg)", fontsize=16, weight="bold", y=0.99); fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(out / "metrics_comparison.png", dpi=140, bbox_inches="tight"); plt.close(fig)

    # ---------------- csv + summary
    with (out / "metrics_comparison.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["time_s", "tilt_deg", "of_water_pct", "ds_water_pct", "of_vmax_m_s", "ds_vmax_m_s"])
        for i, t in enumerate(times):
            w.writerow([f"{t:.3f}", f"{abs(np.interp(t, dof_t, dof_a)):.3f}", f"{of_pct_at[i]:.3f}",
                        f"{ds_pct_at[i]:.3f}", f"{of_vmax[i]:.4f}", f"{ds_v4[i]:.4f}"])

    def first_below(t, y, thr):
        k = np.where(y < thr)[0]
        return float(t[k[0]]) if len(k) else float("nan")
    tt = np.linspace(0, meta["end_time"], 2001)
    po, pd = np.interp(tt, vt, of_pct), np.interp(tt, ds["time"], ds["pct_domain"])
    tel = ds_res / "full_sim_gpu_telemetry.csv"
    gpu = {}
    if tel.exists():
        rows = [l.split(",") for l in tel.read_text().splitlines()[1:] if l.strip()]
        num = lambda s: float(re.sub(r"[^0-9.]", "", s))
        gpu = {"util_avg_pct": float(np.mean([num(r[1]) for r in rows])), "util_peak_pct": max(num(r[1]) for r in rows),
               "vram_peak_mib": max(num(r[3]) for r in rows), "power_peak_w": max(num(r[4]) for r in rows),
               "samples": len(rows)}
    summary = {
        "of_initial_volume_L": float(v0 * 1e3), "ds_initial_volume_L": float(ds["vol_domain_L"][0]),
        "of_final_pct": float(of_pct[-1]), "ds_final_pct": float(ds["pct_domain"][-1]),
        "of_poured_pct": float(100 - of_pct[-1]), "ds_poured_pct": float(100 - ds["pct_domain"][-1]),
        "of_t_first_spill_s": first_below(tt, po, 99.0), "ds_t_first_spill_s": first_below(tt, pd, 99.0),
        "of_t_half_poured_s": first_below(tt, po, 50.0), "ds_t_half_poured_s": first_below(tt, pd, 50.0),
        "of_t_quarter_left_s": first_below(tt, po, 25.0), "ds_t_quarter_left_s": first_below(tt, pd, 25.0),
        "of_vmax_peak_m_s": float(of_vmax.max()), "of_vmax_peak_t_s": float(times[np.argmax(of_vmax)]),
        "ds_vmax_peak_m_s": float(ds["vmax_domain"].max()), "ds_vmax_peak_t_s": float(ds["time"][np.argmax(ds["vmax_domain"])]),
        "of_steps": int(len(lt)), "ds_steps": int(ds["steps"].sum()),
        "of_dt_mean_ms": float(np.mean(ldt) * 1e3), "ds_dt_mean_ms": float(np.mean(ds["dt_mean"][1:]) * 1e3),
        "ds_total_particles": int(ds["n_total"][0]), "frames": int(len(times)), "still_instants_s": [float(t) for t in sel_t],
        "of_wall_s": a.of_wall, "gpu": gpu,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
