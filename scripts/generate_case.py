#!/usr/bin/env python3
"""
Parameterized 3D tilting-fishtank case generator for DualSPHysics v5.4 (GenCase XML).

DualSPHysics port of openfoam-liquid-baseline/scripts/generate_case.py. It writes the same
scenario: the same glass tank, fill level, liquid properties, gravity, pivot, cosine-eased tilt
table (sampled exactly like constant/6DoF.dat) and end time, in the same coordinate system
(x = length, y = up, z = width), so OpenFOAM and DualSPHysics results overlay 1:1 in ParaView.

Outputs in --case-dir:
  fishtank_pour_Def.xml   GenCase/DualSPHysics case definition (mDBC, no-slip, laminar)
  tilt_motion.csv         Tilt table (time;degrees) for <mvrotfile>, the same samples as 6DoF.dat
  geometry/fishtank.stl   The five glass walls (same boxes as the OpenFOAM STL), for rendering
  case_metadata.json      All parameters, read by run.ps1 / postprocess.py / render_simulation.py
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

LIQUID_PRESETS: Dict[str, Dict[str, float]] = {
    "water": {"rho": 998.0, "nu": 1.0e-6, "sigma": 0.072},
    "oil": {"rho": 880.0, "nu": 5.0e-5, "sigma": 0.032},
    "glycerin": {"rho": 1260.0, "nu": 1.18e-3, "sigma": 0.063},
}

# dp is chosen so that the 10 mm glass wall is a whole number of particle layers and
# 2h <= layers*dp (mDBC needs the full kernel support inside the wall).
RESOLUTION_PRESETS: Dict[str, Dict[str, float]] = {
    "coarse": {"dp": 0.01 / 3.0, "hdp": 1.5},   # 3 wall layers, ~0.25 M particles
    "baseline": {"dp": 0.0025, "hdp": 2.0},     # 4 wall layers, ~0.59 M particles
    "fine": {"dp": 0.002, "hdp": 2.0},          # 5 wall layers, ~1.15 M particles
}


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="\n")


def tank_frame_coords(L: float, H: float, W: float, t: float) -> Tuple[List[float], List[float], List[float]]:
    """Same block coordinates as the OpenFOAM generator (domain box = xs[0]..xs[5] etc.)."""
    xs = [-0.06, -t, 0.0, L, L + t, L + t + 0.26]
    ys = [-0.24, -t, 0.0, H, H + 0.10]
    zs = [-0.05, -t, 0.0, W, W + t, W + t + 0.05]
    return xs, ys, zs


def wall_boxes(xs: List[float], ys: List[float], zs: List[float]) -> List[Tuple[float, ...]]:
    """The 5 solid glass walls (x0, x1, y0, y1, z0, z1), identical to the OpenFOAM omitted blocks."""
    return [
        (xs[1], xs[4], ys[1], ys[2], zs[1], zs[4]),  # bottom plate
        (xs[1], xs[2], ys[2], ys[3], zs[1], zs[4]),  # -x wall
        (xs[3], xs[4], ys[2], ys[3], zs[1], zs[4]),  # +x wall (pouring rim)
        (xs[2], xs[3], ys[2], ys[3], zs[1], zs[2]),  # -z wall
        (xs[2], xs[3], ys[2], ys[3], zs[3], zs[4]),  # +z wall
    ]


def write_tank_stl(path: Path, boxes: List[Tuple[float, ...]]) -> None:
    lines = ["solid fishtank"]
    for x0, x1, y0, y1, z0, z1 in boxes:
        v = [
            (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
            (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
        ]
        tris = [
            ((0, 0, -1), v[0], v[2], v[1]), ((0, 0, -1), v[0], v[3], v[2]),
            ((0, 0, 1), v[4], v[5], v[6]), ((0, 0, 1), v[4], v[6], v[7]),
            ((0, -1, 0), v[0], v[1], v[5]), ((0, -1, 0), v[0], v[5], v[4]),
            ((0, 1, 0), v[3], v[7], v[6]), ((0, 1, 0), v[3], v[6], v[2]),
            ((-1, 0, 0), v[0], v[4], v[7]), ((-1, 0, 0), v[0], v[7], v[3]),
            ((1, 0, 0), v[1], v[2], v[6]), ((1, 0, 0), v[1], v[6], v[5]),
        ]
        for n, a, b, c in tris:
            lines.append(f"  facet normal {n[0]} {n[1]} {n[2]}")
            lines.append("    outer loop")
            for p in (a, b, c):
                lines.append(f"      vertex {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}")
            lines.append("    endloop")
            lines.append("  endfacet")
    lines.append("endsolid fishtank\n")
    write_text(path, "\n".join(lines))


def tilt_schedule(tilt_start: float, tilt_duration: float, tilt_angle_deg: float,
                  end_time: float, samples: int = 200) -> List[Tuple[float, float]]:
    """Exactly the OpenFOAM generate_6dof_dat() samples: cosine ease about +z (negative = +x rim down).
    Both OpenFOAM (tabulated6DoFMotion) and DualSPHysics (mvrotfile) interpolate linearly between
    samples, so the two tanks follow the identical piecewise-linear angle history."""
    t_max = max(end_time + 0.5, tilt_start + tilt_duration + 0.5)
    out = []
    for i in range(samples + 1):
        t = t_max * i / samples
        if t <= tilt_start:
            a = 0.0
        elif t >= tilt_start + tilt_duration:
            a = -abs(tilt_angle_deg)
        else:
            s = (t - tilt_start) / tilt_duration
            a = -abs(tilt_angle_deg) * 0.5 * (1.0 - math.cos(math.pi * s))
        out.append((round(t, 6), round(a, 6)))
    return out


def rotate_z(p: Tuple[float, float, float], pivot: Tuple[float, float, float], deg: float) -> Tuple[float, float, float]:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    dx, dy = p[0] - pivot[0], p[1] - pivot[1]
    return (pivot[0] + c * dx - s * dy, pivot[1] + s * dx + c * dy, p[2])


def swept_bounds(box: Tuple[float, ...], pivot, schedule) -> Tuple[List[float], List[float]]:
    x0, x1, y0, y1, z0, z1 = box
    corners = [(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]
    lo, hi = [1e9] * 3, [-1e9] * 3
    angles = sorted({a for _, a in schedule} | {0.0})
    for a in angles:
        for c in corners:
            r = rotate_z(c, pivot, a)
            for k in range(3):
                lo[k] = min(lo[k], r[k])
                hi[k] = max(hi[k], r[k])
    return lo, hi


def f(v: float) -> str:
    return f"{v:.6f}"


# DualSPHysics frame: the solver's Fourtakas density diffusion (DDT 2/3) only corrects for gravity
# along z, so the case runs z-up. It is a pure +90 deg rotation about x of the OpenFOAM frame:
#   X = x,  Y = -z,  Z = y      (inverse: x = X, y = Z, z = -Y)
# postprocess.py rotates every output back, so all results are in the OpenFOAM coordinates.
def of_to_dsph(p) -> Tuple[float, float, float]:
    return (p[0], -p[2], p[1])


def box_to_dsph(b) -> Tuple[float, float, float, float, float, float]:
    x0, x1, y0, y1, z0, z1 = b
    return (x0, x1, -z1, -z0, y0, y1)


def build_xml(p: dict) -> str:
    dp, hdp = p["dp"], p["hdp"]
    L, H, W = p["tank_dims"]["L"], p["tank_dims"]["H"], p["tank_dims"]["W"]
    walls = [box_to_dsph(b) for b in p["wall_boxes"]]
    px, py, pz = of_to_dsph(p["pivot"])
    dbox = box_to_dsph((p["dsph_domain"]["posmin"][0], p["dsph_domain"]["posmax"][0],
                        p["dsph_domain"]["posmin"][1], p["dsph_domain"]["posmax"][1],
                        p["dsph_domain"]["posmin"][2], p["dsph_domain"]["posmax"][2]))
    dmin, dmax = [dbox[0], dbox[2], dbox[4]], [dbox[1], dbox[3], dbox[5]]
    gmin = [v - 4 * dp for v in dmin]
    gmax = [v + 4 * dp for v in dmax]
    # GenCase takes in the grid node just past a box face that lies exactly on a cell edge, so every
    # particle box is shrunk by dp/4 per side: particles sit dp/2 inside each face, so none are lost.
    e = dp / 4.0
    wall_cmds = "\n".join(
        f"""          <drawbox>
            <boxfill>solid</boxfill>
            <point x="{f(b[0] + e)}" y="{f(b[2] + e)}" z="{f(b[4] + e)}" />
            <size x="{f(b[1] - b[0] - 2 * e)}" y="{f(b[3] - b[2] - 2 * e)}" z="{f(b[5] - b[4] - 2 * e)}" />
          </drawbox>"""
        for b in walls
    )
    hf = p["fill_height"]
    return f"""<?xml version="1.0" encoding="UTF-8" ?>
<!-- Generated by scripts/generate_case.py; edit that script, not this file.
     DualSPHysics port of openfoam-liquid-baseline/cases/fishtank_pour.
     Solver frame is z-up: X = x_of, Y = -z_of, Z = y_of (postprocess.py rotates results back). -->
<case>
  <casedef>
    <constantsdef>
      <gravity x="0" y="0" z="-9.81" comment="OpenFOAM constant/g (0 -9.81 0) in the z-up solver frame" units_comment="m/s^2" />
      <rhop0 value="{p['rho']}" comment="Liquid density ({p['liquid']})" units_comment="kg/m^3" />
      <rhopgradient value="2" comment="Hydrostatic initial density along gravity (pre-tilt quiescent water)" />
      <hswl value="0" auto="true" />
      <gamma value="7" />
      <speedsystem value="0" auto="true" />
      <coefsound value="{p['coefsound']}" comment="c0 = coefsound*sqrt(g*hswl)" />
      <speedsound value="0" auto="true" />
      <hdp value="{hdp}" comment="h = hdp*dp; 2h = {2 * hdp:g} dp fits inside the {p['wall_layers']}-layer wall" />
      <cflnumber value="0.2" />
    </constantsdef>
    <mkconfig boundcount="240" fluidcount="9" />
    <geometry>
      <definition dp="{dp:.9f}" units_comment="m">
        <pointref x="{dp / 2:.9f}" y="{dp / 2:.9f}" z="{dp / 2:.9f}" comment="Particles sit dp/2 from every wall face" />
        <pointmin x="{f(gmin[0])}" y="{f(gmin[1])}" z="{f(gmin[2])}" />
        <pointmax x="{f(gmax[0])}" y="{f(gmax[1])}" z="{f(gmax[2])}" />
      </definition>
      <commands>
        <list name="GeometryForNormals">
          <!-- Fluid-facing inner cavity of the glass tank (open top at Z = H). Normals point into the water. -->
          <setactive drawpoints="0" drawshapes="1" />
          <setshapemode>actual | bound</setshapemode>
          <setnormalinvert invert="true" />
          <setmkbound mk="0" />
          <drawbox>
            <boxfill>bottom | left | right | front | back</boxfill>
            <point x="0" y="{f(-W)}" z="0" />
            <size x="{f(L)}" y="{f(W)}" z="{f(H)}" />
          </drawbox>
          <setnormalinvert invert="false" />
          <shapeout file="hdp" />
          <resetdraw />
        </list>
        <mainlist>
          <runlist name="GeometryForNormals" />
          <setactive drawpoints="1" drawshapes="0" />
          <setdrawmode mode="full" />
          <!-- Glass tank: the five {p['tank_dims']['wall_thickness'] * 1000:g} mm walls ({p['wall_layers']} particle layers), one moving body -->
          <setmkbound mk="0" />
{wall_cmds}
          <!-- Water: OpenFOAM box 0..L x 0..{hf:g} x 0..W (setFieldsDict boxToCell) -->
          <setmkfluid mk="0" />
          <drawbox>
            <boxfill>solid</boxfill>
            <point x="{f(e)}" y="{f(-W + e)}" z="{f(e)}" />
            <size x="{f(L - 2 * e)}" y="{f(W - 2 * e)}" z="{f(hf - 2 * e)}" />
          </drawbox>
          <shapeout file="" />
        </mainlist>
      </commands>
    </geometry>
    <normals active="true">
      <norgeometry>
        <geometryfile file="[CaseName]_hdp_Actual.vtk" />
        <distanceh v="3.0" comment="Covers every wall particle, including the outer edge corners" />
        <svshapes v="true" />
      </norgeometry>
    </normals>
    <motion>
      <objreal ref="0">
        <begin mov="1" start="0" />
        <mvrotfile id="1" duration="{p['tilt_table_end']:.6f}" anglesunits="degrees">
          <file name="tilt_motion.csv" />
          <axisp1 x="{f(px)}" y="0" z="{f(pz)}" comment="Axis through the OpenFOAM CofG; with this axis sense a negative angle lowers the +x rim, as in OpenFOAM (checked)" />
          <axisp2 x="{f(px)}" y="1" z="{f(pz)}" />
        </mvrotfile>
      </objreal>
    </motion>
  </casedef>
  <execution>
    <parameters>
      <parameter key="SavePosDouble" value="0" />
      <parameter key="Boundary" value="2" comment="mDBC" />
      <parameter key="SlipMode" value="2" comment="No-slip (OpenFOAM movingWallVelocity)" />
      <parameter key="NoPenetration" value="1" />
      <parameter key="StepAlgorithm" value="2" comment="Symplectic" />
      <parameter key="VerletSteps" value="40" />
      <parameter key="Kernel" value="2" comment="Wendland" />
      <parameter key="ViscoTreatment" value="3" comment="Laminar (OpenFOAM simulationType laminar)" />
      <parameter key="Visco" value="{p['nu']:.6e}" comment="Kinematic viscosity" units_comment="m^2/s" />
      <parameter key="ViscoBoundFactor" value="1" />
      <parameter key="DensityDT" value="3" comment="Fourtakas full (recommended for mDBC)" />
      <parameter key="DensityDTvalue" value="0.1" />
      <parameter key="Shifting" value="1" comment="Ignore bound" />
      <parameter key="ShiftCoef" value="-2" />
      <parameter key="ShiftTFS" value="2.75" />
      <parameter key="RigidAlgorithm" value="1" />
      <parameter key="CoefDtMin" value="0.05" />
      <parameter key="DtIni" value="0" />
      <parameter key="DtMin" value="0" />
      <parameter key="DtFixed" value="0" />
      <parameter key="DtFixedFile" value="NONE" />
      <parameter key="DtAllParticles" value="0" />
      <parameter key="TimeMax" value="{p['end_time']}" units_comment="s" />
      <parameter key="TimeOut" value="{p['part_interval']}" comment="Saved PART interval (metrics + ParaView)" units_comment="s" />
      <parameter key="RhopOutMin" value="700" />
      <parameter key="RhopOutMax" value="1300" />
      <parameter key="MinFluidStop" value="0" />
      <simulationdomain comment="Bounding box of the OpenFOAM mesh swept through the tilt; water leaving it is removed">
        <posmin x="{f(dmin[0])}" y="{f(dmin[1])}" z="{f(dmin[2])}" />
        <posmax x="{f(dmax[0])}" y="{f(dmax[1])}" z="{f(dmax[2])}" />
      </simulationdomain>
    </parameters>
  </execution>
</case>
"""


def generate_case(args: argparse.Namespace) -> None:
    case_dir = Path(args.case_dir).resolve()
    case_dir.mkdir(parents=True, exist_ok=True)

    liquid = LIQUID_PRESETS[args.liquid]
    rho = args.rho if args.rho is not None else liquid["rho"]
    nu = args.nu if args.nu is not None else liquid["nu"]
    sigma = args.sigma if args.sigma is not None else liquid["sigma"]

    res = dict(RESOLUTION_PRESETS[args.resolution])
    if args.dp:
        res["dp"] = args.dp
    dp, hdp = res["dp"], res["hdp"]

    L, H, W, t_wall = args.tank_length, args.tank_height, args.tank_width, args.wall_thickness
    xs, ys, zs = tank_frame_coords(L, H, W, t_wall)
    walls = wall_boxes(xs, ys, zs)
    pivot = (L + 0.5 * t_wall, H, 0.5 * W)
    fill_height = max(0.02, min(H - 0.01, H * args.fill_fraction))

    layers = t_wall / dp
    if abs(layers - round(layers)) > 1e-6:
        print(f"WARNING: wall thickness {t_wall} m is not a whole number of dp={dp} layers ({layers:.3f}).")
    layers = int(round(layers))
    if 2 * hdp > layers + 1e-9:
        print(f"WARNING: 2h = {2 * hdp:g} dp exceeds the {layers} wall layers; mDBC may leak.")
    for name, v in (("tank length", L), ("tank width", W), ("fill height", fill_height)):
        if abs(v / dp - round(v / dp)) > 1e-6:
            print(f"WARNING: {name} {v} m is not a multiple of dp={dp}; volume will differ slightly.")

    schedule = tilt_schedule(args.tilt_start, args.tilt_duration, args.tilt_angle, args.end_time)
    of_domain = (xs[0], xs[5], ys[0], ys[4], zs[0], zs[5])
    lo, hi = swept_bounds(of_domain, pivot, schedule)
    pad = 2 * dp
    dsph_domain = {"posmin": [lo[0] - pad, lo[1] - pad, zs[0]], "posmax": [hi[0] + pad, hi[1] + pad, zs[5]]}

    n_fluid = round(L / dp) * round(fill_height / dp) * round(W / dp)
    n_bound = round(sum((b[1] - b[0]) * (b[3] - b[2]) * (b[5] - b[4]) for b in walls) / dp ** 3)

    meta = {
        "case_name": case_dir.name,
        "solver": "DualSPHysics v5.4 (mDBC no-slip, laminar, DDT Fourtakas)",
        "resolution": args.resolution,
        "dp": dp,
        "hdp": hdp,
        "h": hdp * dp,
        "wall_layers": layers,
        "coefsound": args.coefsound,
        "fluid_particles_est": n_fluid,
        "bound_particles_est": n_bound,
        "total_particles_est": n_fluid + n_bound,
        "liquid": args.liquid,
        "rho": rho,
        "nu": nu,
        "sigma": sigma,
        "sigma_note": "Surface tension and the air phase are not modelled (single-phase SPH).",
        "tank_dims": {"L": L, "H": H, "W": W, "wall_thickness": t_wall},
        "domain_bounds": {"x": [xs[0], xs[5]], "y": [ys[0], ys[4]], "z": [zs[0], zs[5]]},
        "domain_note": "OpenFOAM mesh box in the tank frame (rotates with the tank). 'Water remaining in domain' counts particles inside it.",
        "dsph_domain": dsph_domain,
        "dsph_frame": "Solver runs z-up: X = x, Y = -z, Z = y. Outputs are rotated back to OpenFOAM coordinates.",
        "wall_boxes": [list(b) for b in walls],
        "fill_fraction": args.fill_fraction,
        "fill_height": fill_height,
        "initial_water_volume_m3": L * fill_height * W,
        "pivot": list(pivot),
        "tilt_start": args.tilt_start,
        "tilt_duration": args.tilt_duration,
        "tilt_angle_deg": args.tilt_angle,
        "tilt_table_end": schedule[-1][0],
        "end_time": args.end_time,
        "part_interval": args.part_interval,
        "write_interval": args.write_interval,
    }

    write_text(case_dir / "fishtank_pour_Def.xml", build_xml(meta))
    write_text(case_dir / "tilt_motion.csv",
               "#Time;Degrees\n" + "".join(f"{t:.6f};{a:.6f}\n" for t, a in schedule))
    write_tank_stl(case_dir / "geometry" / "fishtank.stl", walls)
    write_text(case_dir / "case_metadata.json", json.dumps(meta, indent=2) + "\n")

    print(f"Generated DualSPHysics case in {case_dir}")
    print(f"  dp = {dp * 1000:.4g} mm, h = {hdp * dp * 1000:.4g} mm, wall layers = {layers}")
    print(f"  ~{n_fluid:,} fluid + ~{n_bound:,} boundary = ~{n_fluid + n_bound:,} particles")
    print(f"  water {L * fill_height * W * 1000:.3f} L, tilt 0 -> {-abs(args.tilt_angle):g} deg "
          f"over t = {args.tilt_start:g}..{args.tilt_start + args.tilt_duration:g} s, end {args.end_time:g} s")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate parameterized 3D tilting fishtank DualSPHysics case.")
    p.add_argument("--case-dir", default="cases/fishtank_pour", help="Output case directory")
    p.add_argument("--resolution", choices=list(RESOLUTION_PRESETS.keys()), default="baseline")
    p.add_argument("--dp", type=float, default=None, help="Override particle spacing [m]")
    p.add_argument("--coefsound", type=float, default=20.0, help="c0 = coefsound*sqrt(g*fill_height)")
    p.add_argument("--liquid", choices=list(LIQUID_PRESETS.keys()), default="water")
    p.add_argument("--rho", type=float, default=None, help="Override liquid density [kg/m^3]")
    p.add_argument("--nu", type=float, default=None, help="Override liquid kinematic viscosity [m^2/s]")
    p.add_argument("--sigma", type=float, default=None, help="Recorded only; SPH run has no surface tension")
    p.add_argument("--tank-length", type=float, default=0.30, help="Tank interior length X [m]")
    p.add_argument("--tank-height", type=float, default=0.20, help="Tank interior height Y [m]")
    p.add_argument("--tank-width", type=float, default=0.16, help="Tank interior width Z [m]")
    p.add_argument("--wall-thickness", type=float, default=0.01, help="Glass wall thickness [m]")
    p.add_argument("--fill-fraction", type=float, default=0.70, help="Initial fill fraction (0-1)")
    # Defaults = the verified OpenFOAM baseline run (openfoam-liquid-baseline/cases/fishtank_pour/case_metadata.json)
    p.add_argument("--tilt-start", type=float, default=0.05, help="Time to start tilting [s]")
    p.add_argument("--tilt-duration", type=float, default=1.15, help="Duration of tilt ramp [s]")
    p.add_argument("--tilt-angle", type=float, default=62.0, help="Target tilt angle [deg]")
    p.add_argument("--end-time", type=float, default=2.0, help="Simulation end time [s]")
    p.add_argument("--write-interval", type=float, default=0.04, help="Render/storyboard frame interval [s]")
    p.add_argument("--part-interval", type=float, default=0.01, help="DualSPHysics PART save interval [s]")
    return p.parse_args()


if __name__ == "__main__":
    generate_case(parse_args())
