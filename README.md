# DualSPHysics GPU Liquid Simulation Baseline

A 1:1 **DualSPHysics v5.4** (GPU SPH) port of [`openfoam-liquid-baseline`](../openfoam-liquid-baseline): the same **3D rectangular glass fishtank physically tilting `0° → 62°`** and pouring water over its top rim, solved with the meshless Smoothed Particle Hydrodynamics method natively on Windows (no WSL).

![3D Tilting Fishtank Pouring Storyboard](results/fishtank_pour_storyboard.png)

---

## Same scenario as the OpenFOAM baseline

| Item | OpenFOAM baseline | This DualSPHysics case |
|---|---|---|
| Tank | 0.30 × 0.20 × 0.16 m inside, 10 mm glass walls, open top | identical (4 particle layers = 10 mm) |
| Liquid | water, ρ = 998 kg/m³, ν = 1e-6 m²/s, laminar | identical (`ViscoTreatment` 3 = laminar) |
| Fill | 70 % → 0.14 m, 6.72 L (`setFields` box) | identical: 430,080 particles × dp³ = **6.720 L** |
| Gravity | (0, −9.81, 0) | identical (y is up in every output file) |
| Walls | no-slip `movingWallVelocity` | mDBC, `SlipMode` 2 = no-slip, `NoPenetration` |
| Motion | `tabulated6DoFMotion`, 201-sample cosine ramp, pivot (0.305, 0.20, 0.08) | `mvrotfile` with **the same 201 samples** and pivot (both interpolate linearly → identical angle history) |
| Tilt | 0 → −62° about +z, t = 0.05 → 1.20 s | identical |
| End time / frames | 2.0 s, written every 0.04 s | 2.0 s, PARTs every 0.01 s, frames every 0.04 s |
| "Water remaining in domain" | `volIntegrate(alpha.water)` over the mesh box that rotates with the tank | water particles inside that same rotating box |
| Free surface | `alpha.water = 0.5` isosurface | kernel-sum 0.5 isosurface (`IsoSurface`) |

**Inherent method differences:** SPH here is single-phase, so there is no air phase and no surface tension (σ = 0.072 N/m is recorded in `case_metadata.json` but not applied). The solver runs internally z-up (X = x, Y = −z, Z = y), because DualSPHysics' Fourtakas density-diffusion term only corrects for gravity along z. `postprocess.py` rotates every ParaView file and metric back to the OpenFOAM coordinates, so both cases overlay directly.

---

## Project Structure

```text
.
├── README.md
├── requirements.txt                   # Python post-processing / rendering dependencies
├── scripts/
│   ├── generate_case.py               # Parameterized fishtank -> GenCase XML, tilt table, STL, metadata
│   ├── run.ps1                        # GenCase -> DualSPHysics GPU/CPU -> ParaView export -> metrics -> renders
│   ├── postprocess.py                 # Rotates output to OpenFOAM frame, writes .pvd series + results/metrics.csv
│   ├── render_simulation.py           # PyVista renderer (MP4, GIF, storyboard, metrics chart)
│   └── benchmark_gpu_vs_cpu.ps1       # Fixed-dt GPU vs CPU benchmark + nvidia-smi telemetry
├── cases/
│   └── fishtank_pour/                 # Case definition (+ out/ after a run: raw data and ParaView files)
└── results/                           # Benchmark report, storyboard, metrics chart, animations, metrics.csv
```

---

## Setup (Windows 11 + NVIDIA GPU)

1. DualSPHysics v5.4 (Windows binaries). `run.ps1` defaults to `C:\RAiD\DualSPHysics_v5.4.3\DualSPHysics_v5.4`; point it elsewhere with `-DsphRoot` or `$env:DSPH_ROOT`.
2. Python environment for post-processing:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
3. ParaView 5.10+ to look at the results interactively.

---

## Quick Start

### 1. Generate a parameterized case
```powershell
# Baseline: dp = 2.5 mm, ~590k particles (the defaults reproduce the verified OpenFOAM baseline scenario)
.\.venv\Scripts\python.exe scripts\generate_case.py --case-dir cases\fishtank_pour --resolution baseline

# Example: oil pouring faster on a coarse draft
.\.venv\Scripts\python.exe scripts\generate_case.py --case-dir cases\oil_pour --liquid oil --fill-fraction 0.80 --tilt-angle 70 --tilt-duration 1.0 --resolution coarse
```
Key CLI options (same names as the OpenFOAM generator):
- `--resolution coarse|baseline|fine` (dp = 3.33 / 2.5 / 2.0 mm, ~0.25 M / ~0.59 M / ~1.15 M particles; dp is picked so the 10 mm wall is a whole number of layers, at least 2h thick, as mDBC needs)
- `--liquid water|oil|glycerin` (or `--rho`, `--nu`)
- `--tank-length`, `--tank-height`, `--tank-width`, `--wall-thickness`, `--fill-fraction`
- `--tilt-start`, `--tilt-duration`, `--tilt-angle`, `--end-time`, `--write-interval`, `--part-interval`, `--coefsound`

### 2. Run (GPU or CPU)
```powershell
# GPU + nvidia-smi telemetry (results\full_sim_gpu_telemetry.csv)
powershell -ExecutionPolicy Bypass -File .\scripts\run.ps1 -Telemetry

# CPU (OpenMP)
powershell -ExecutionPolicy Bypass -File .\scripts\run.ps1 -Cpu -Clean

# Re-export ParaView files / metrics / renders from an existing run
powershell -ExecutionPolicy Bypass -File .\scripts\run.ps1 -PostOnly
```
`run.ps1` will not overwrite an existing `cases\<case>\out` unless you pass `-Clean`.

### 3. Visualize & verify
- **ParaView:** open `cases\fishtank_pour\out\paraview\water_surface.pvd`, `fluid.pvd` and `tank.pvd` together and click **Apply**. Color the surface or particles by `Speed` (or `Velocity`, `Pressure`), give `tank` an opacity of about 0.2, then press Play. The time bar shows the real simulation time. The coordinates are the OpenFOAM ones, so you can also open `openfoam-liquid-baseline\cases\fishtank_pour\fishtank_pour.foam` in the same session to compare the two.
- **Automated renders and metrics:**
  ```powershell
  .\.venv\Scripts\python.exe scripts\render_simulation.py --case-dir cases\fishtank_pour --results-dir results
  ```
- `results\metrics.csv` has one row per saved PART (every 0.01 s): tilt, water left in the domain and in the tank, max speed, Δt and Courant numbers.

RESULTS_PLACEHOLDER
