#!/usr/bin/env python3
"""
DualSPHysics -> ParaView + metrics post-processor for the tilting fishtank case.

Reads the raw PartVTK / IsoSurface output in <case>/out/vtk_raw (solver frame, z-up), rotates
every file back to the OpenFOAM coordinates (x = X, y = Z, z = -Y) and writes:

  <case>/out/paraview/fluid.pvd           SPH water particles (Velocity, Speed, Pressure, Density)
  <case>/out/paraview/water_surface.pvd   Free surface (kernel-sum 0.5 isosurface ~ alpha.water = 0.5)
  <case>/out/paraview/tank.pvd            Glass tank surface, rotated with the 6DoF tilt table
  results/metrics.csv                     Per saved part: tilt, water remaining, max speed, dt, Courant

"Water remaining in domain" uses the OpenFOAM definition: liquid inside the OpenFOAM mesh box,
which rotates with the tank (solidBody motion), so water that has poured out of that box is gone.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pyvista as pv


def dsph_to_of(points: np.ndarray) -> np.ndarray:
    """Solver frame (X, Y, Z) -> OpenFOAM frame (x, y, z) = (X, Z, -Y)."""
    return np.c_[points[:, 0], points[:, 2], -points[:, 1]]


def rotate_about_pivot(points: np.ndarray, pivot: np.ndarray, deg: float) -> np.ndarray:
    """Rotation about +z through the pivot (OpenFOAM tabulated6DoFMotion convention)."""
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    d = points - pivot
    out = points.copy()
    out[:, 0] = pivot[0] + c * d[:, 0] - s * d[:, 1]
    out[:, 1] = pivot[1] + s * d[:, 0] + c * d[:, 1]
    return out


def load_tilt(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    tab = np.loadtxt(path, delimiter=";", comments="#")
    return tab[:, 0], tab[:, 1]


def load_run_parts(path: Path) -> Dict[int, dict]:
    """RunPARTs.csv -> {part: {time, steps, dtmin, dtmax}} (thousands separators removed)."""
    rows: Dict[int, dict] = {}
    with path.open(encoding="utf-8", errors="ignore") as fh:
        lines = [ln for ln in fh if ln.strip() and not ln.startswith("#")]
    reader = csv.DictReader(lines, delimiter=";")
    for r in reader:
        def num(key: str) -> float:
            return float(str(r[key]).replace(",", "") or 0)
        part = int(num("Part"))
        rows[part] = {
            "time": num("TimeStep [s]"),
            "steps": int(num("Steps")),
            "dtmin": num("DtMin [s]"),
            "dtmax": num("DtMax [s]"),
        }
    return rows


def read_speed_of_sound(out_dir: Path, case_name: str) -> float:
    for f in (out_dir / f"{case_name}.out", out_dir / "Run.out"):
        if f.exists():
            m = re.findall(r"Speed of sound:\s*([0-9.eE+-]+)", f.read_text(encoding="utf-8", errors="ignore"))
            if m:
                return float(m[-1])
    return float("nan")


def part_index(path: Path) -> int:
    return int(re.findall(r"_(\d+)\.vtk$", path.name)[0])


def write_pvd(path: Path, entries: List[Tuple[float, str]]) -> None:
    body = "\n".join(f'    <DataSet timestep="{t:.6f}" part="0" file="{f}"/>' for t, f in entries)
    path.write_text(
        '<?xml version="1.0"?>\n<VTKFile type="Collection" version="0.1">\n  <Collection>\n'
        f"{body}\n  </Collection>\n</VTKFile>\n",
        encoding="utf-8",
    )


def convert_fluid(raw: pv.DataSet) -> pv.PolyData:
    pts = dsph_to_of(np.asarray(raw.points, dtype=np.float64)).astype(np.float32)
    out = pv.PolyData(pts)
    if "Vel" in raw.point_data:
        vel = dsph_to_of(np.asarray(raw.point_data["Vel"], dtype=np.float64)).astype(np.float32)
        out.point_data["Velocity"] = vel
        out.point_data["Speed"] = np.linalg.norm(vel, axis=1).astype(np.float32)
    for src, dst in (("Press", "Pressure"), ("Rhop", "Density")):
        if src in raw.point_data:
            out.point_data[dst] = np.asarray(raw.point_data[src], dtype=np.float32)
    return out


def convert_surface(raw: pv.DataSet) -> pv.PolyData:
    surf = raw.extract_surface(algorithm="dataset_surface") if not isinstance(raw, pv.PolyData) else raw.copy()
    if surf.n_points == 0:
        return surf
    surf.points = dsph_to_of(np.asarray(surf.points, dtype=np.float64))
    for name in list(surf.point_data.keys()):
        arr = np.asarray(surf.point_data[name])
        if arr.ndim == 2 and arr.shape[1] == 3:
            surf.point_data[name] = dsph_to_of(arr.astype(np.float64)).astype(np.float32)
    vel_key = next((k for k in surf.point_data.keys() if k.lower().startswith("vel")), None)
    if vel_key:
        vel = np.asarray(surf.point_data[vel_key])
        surf.point_data["Velocity"] = vel
        surf.point_data["Speed"] = np.linalg.norm(vel, axis=1).astype(np.float32)
        if vel_key != "Velocity":
            del surf.point_data[vel_key]
    return surf


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert DualSPHysics output to ParaView (OpenFOAM frame) + metrics.")
    ap.add_argument("--case-dir", default="cases/fishtank_pour")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--keep-raw", action="store_true", help="Keep out/vtk_raw after conversion")
    args = ap.parse_args()

    case_dir = Path(args.case_dir).resolve()
    results_dir = Path(args.results_dir).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads((case_dir / "case_metadata.json").read_text(encoding="utf-8"))
    out_dir = case_dir / "out"
    raw_dir = out_dir / "vtk_raw"
    pv_dir = out_dir / "paraview"
    pv_dir.mkdir(parents=True, exist_ok=True)

    pivot = np.array(meta["pivot"], dtype=np.float64)
    dp, h = meta["dp"], meta["h"]
    db = meta["domain_bounds"]
    tk = meta["tank_dims"]
    tilt_t, tilt_a = load_tilt(case_dir / "tilt_motion.csv")
    run_parts = load_run_parts(out_dir / "RunPARTs.csv")
    c0 = read_speed_of_sound(out_dir, "fishtank_pour")
    tank_stl = pv.read(str(case_dir / "geometry" / "fishtank.stl"))
    vol_p = dp ** 3

    fluid_files = sorted(raw_dir.glob("Fluid_*.vtk"), key=part_index)
    if not fluid_files:
        raise SystemExit(f"No raw fluid VTK files in {raw_dir}")

    pvd_fluid, pvd_surf, pvd_tank = [], [], []
    rows = []
    n0 = None
    prev_time = 0.0
    for ff in fluid_files:
        part = part_index(ff)
        info = run_parts.get(part, {"time": part * meta["part_interval"], "steps": 0, "dtmin": 0, "dtmax": 0})
        t = info["time"]
        angle = float(np.interp(t, tilt_t, tilt_a))

        fluid = convert_fluid(pv.read(str(ff)))
        P = np.asarray(fluid.points, dtype=np.float64)
        Pt = rotate_about_pivot(P, pivot, -angle)  # tank frame
        in_dom = ((Pt[:, 0] >= db["x"][0]) & (Pt[:, 0] <= db["x"][1]) & (Pt[:, 1] >= db["y"][0]) &
                  (Pt[:, 1] <= db["y"][1]) & (Pt[:, 2] >= db["z"][0]) & (Pt[:, 2] <= db["z"][1]))
        in_tank = ((Pt[:, 0] >= 0) & (Pt[:, 0] <= tk["L"]) & (Pt[:, 1] >= 0) & (Pt[:, 1] <= tk["H"]) &
                   (Pt[:, 2] >= 0) & (Pt[:, 2] <= tk["W"]))
        if n0 is None:
            n0 = int(in_dom.sum())
        speed = np.asarray(fluid.point_data["Speed"]) if "Speed" in fluid.point_data else np.zeros(len(P))
        vmax = float(speed[in_dom].max()) if in_dom.any() else 0.0
        steps = info["steps"]
        dt_mean = (t - prev_time) / steps if steps > 0 else 0.0
        dt_max = info["dtmax"]
        prev_time = t
        rows.append({
            "part": part, "time": t, "tilt_deg": abs(angle),
            "n_domain": int(in_dom.sum()), "n_tank": int(in_tank.sum()), "n_total": len(P),
            "vol_domain_L": in_dom.sum() * vol_p * 1000, "vol_tank_L": in_tank.sum() * vol_p * 1000,
            "pct_domain": 100.0 * in_dom.sum() / n0, "pct_tank": 100.0 * in_tank.sum() / n0,
            "vmax_domain": vmax, "steps": steps, "dt_mean": dt_mean, "dt_max": dt_max,
            "co_max": vmax * dt_max / dp if dt_max > 0 else 0.0,
            "co_acoustic": c0 * dt_mean / h if dt_mean > 0 else 0.0,
        })

        name = f"Fluid_{part:04d}.vtp"
        fluid.save(str(pv_dir / name), binary=True)
        pvd_fluid.append((t, name))

        sf = raw_dir / f"Surface_{part:04d}.vtk"
        if sf.exists():
            surf = convert_surface(pv.read(str(sf)))
            sname = f"WaterSurface_{part:04d}.vtp"
            surf.save(str(pv_dir / sname), binary=True)
            pvd_surf.append((t, sname))

        tank = tank_stl.copy(deep=True)
        tank.points = rotate_about_pivot(np.asarray(tank.points, dtype=np.float64), pivot, angle)
        tname = f"Tank_{part:04d}.vtp"
        tank.save(str(pv_dir / tname), binary=True)
        pvd_tank.append((t, tname))
        print(f"part {part:4d}  t={t:6.3f}s  tilt={abs(angle):5.1f}deg  water in domain={rows[-1]['pct_domain']:6.2f}%  "
              f"in tank={rows[-1]['pct_tank']:6.2f}%  vmax={vmax:5.2f} m/s  Co={rows[-1]['co_max']:.4f}")

    write_pvd(pv_dir / "fluid.pvd", pvd_fluid)
    if pvd_surf:
        write_pvd(pv_dir / "water_surface.pvd", pvd_surf)
    write_pvd(pv_dir / "tank.pvd", pvd_tank)

    with (results_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.8g}" if isinstance(v, float) else v) for k, v in r.items()})

    if not args.keep_raw:
        shutil.rmtree(raw_dir, ignore_errors=True)
    print(f"Wrote {len(rows)} parts to {pv_dir} and metrics to {results_dir / 'metrics.csv'}")


if __name__ == "__main__":
    main()
