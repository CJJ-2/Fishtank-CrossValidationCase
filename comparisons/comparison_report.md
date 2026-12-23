# OpenFOAM vs. DualSPHysics: 3D Tilting Fishtank Pour Comparison

Same scenario in both solvers: 0.30 x 0.20 x 0.16 m glass tank, 70 % water fill, tilted 0 -> 62 deg about +z (t = 0.05 -> 1.20 s) and held, 2.0 s total. OpenFOAM is orange in the plots, DualSPHysics is blue.

## 1. Setup

| Item | OpenFOAM | DualSPHysics |
|---|---|---|
| Method | Finite volume, VOF (`interIsoFoam`, isoAdvection), two phases (water + air) | Weakly compressible SPH, single phase (no air, no surface tension) |
| Version | OpenFOAM **v2412** (conda-forge build, serial) for this run. The original reference run used v2606 | DualSPHysics **v5.4.3** (Windows, CUDA) |
| Discretization | 187,200 hexahedral cells, solid-body mesh motion (`tabulated6DoFMotion`) | dp = 2.5 mm, **430,080 fluid** + 159,744 moving boundary = 589,824 particles, mDBC no-slip walls |
| Water | rho = 998 kg/m3, nu = 1e-6 m2/s, laminar | identical |
| Tilt input | 201-sample cosine ramp, pivot (0.305, 0.20, 0.08) | the same 201 samples through `mvrotfile` |
| Time stepping | adaptive, maxCo 0.5, dt <= 5 ms | adaptive CFL, dt about 0.03 ms |
| Initial water | 6.857 L (cell-snapped by `setFields`) | 6.720 L (particles x dp3) |
| Linear solver | CPU GAMG, 1 core | not applicable (explicit) |
| Hardware | Ryzen 7 5700X, 16 GB, WSL2 Ubuntu 24.04 (CPU only) | the same PC, RTX 4070 (driver 610.88) |

"Water remaining" is the liquid inside the OpenFOAM mesh box, which rotates with the tank. It is computed the same way in both solvers and reported as a percentage of each solver's own initial volume, so the 6.857 vs 6.720 L fill difference does not affect it.

## 2. Frame-synced stills (same simulation instants)

Top row OpenFOAM, bottom row DualSPHysics. Same camera, same 0 to 2 m/s speed scale. The instants are:

- **0.00 s:** initial fill.
- **0.60 s:** tank at 28.9 deg, no spill yet.
- **0.92 s:** tank at 53.4 deg, first water over the rim.
- **1.20 s:** tank reaches the final 62 deg, pour rate near its peak.
- **2.00 s:** end of run.

![stills](stills_comparison.png)

Full-size pairs: `still_t0.00s.png`, `still_t0.60s.png`, `still_t0.92s.png`, `still_t1.20s.png`, `still_t2.00s.png`.

**Video (time-synced):** `comparison_sidebyside.mp4` (and `.gif`). It has 50 frames, one every 0.04 s of simulation time. Both solvers are sampled at the identical instants and the HUD shows `t` on both sides. It plays at 10 fps, which is 0.4x slow motion.

## 3. Quantitative comparison

![metrics](metrics_comparison.png)

| Quantity | OpenFOAM | DualSPHysics |
|---|---:|---:|
| First spill (water remaining < 99 %) | 0.930 s | 0.945 s |
| 50 % poured out | 1.465 s | 1.474 s |
| Water poured out by t = 2.0 s | **67.0 %** | **65.4 %** |
| Water remaining at t = 2.0 s | 33.0 % | 34.6 % |
| Peak water speed | 2.88 m/s (t = 1.80 s) | 2.71 m/s (t = 1.89 s) |
| Time steps for 2.0 s | 1,918 | 64,391 |
| Mean time step | 1.04 ms | 0.033 ms |
| Flow Courant number (max) | about 0.4 to 0.7 (limit 0.5) | about 0.03 |
| Acoustic Courant number c0*dt/h | not applicable | 0.11 to 0.20 (limit 0.2) |

### Why dt and Courant number differ so much (about 30x)

The two methods are limited by different physics, so the Courant numbers are not comparable like for like.

- **OpenFOAM is incompressible.** Pressure is solved implicitly, so sound waves do not limit the step. Only the fluid and interface motion have to be resolved: `maxCo 0.5` and `maxAlphaCo 0.4`, capped at `maxDeltaT` 5 ms. The step therefore starts at the 5 ms cap while the water is nearly still. It shrinks to about 1 ms once the jet reaches 2.5 to 2.9 m/s. The plotted max Courant number sits near the 0.4 to 0.5 limit once the tank is moving, as the controller intends.
- **DualSPHysics is weakly compressible.** Pressure comes from an equation of state with an artificial speed of sound `c0 = coefsound * sqrt(g*H)` = 20 x sqrt(9.81 x 0.14) which is about 23 m/s. The step must satisfy the acoustic CFL, `dt <= 0.2 * h / (c0 + ...)`, with smoothing length h = 5 mm. That gives about 0.03 to 0.045 ms, set by `c0` and `h` and almost independent of the 2.6 m/s flow speed. This is why its acoustic Courant number c0*dt/h sits at 0.11 to 0.20 (CFL 0.2) while the plotted flow Courant number is only about 0.03. The step shrinks slightly after t = 0.9 s because `dt` also tracks the force and viscous terms and the faster particles.
- **Resolution adds to it.** The SPH smoothing length is h = 5 mm (particle spacing 2.5 mm). The OpenFOAM mesh averages about 8 mm per cell (domain volume / 187,200 cells), so the SPH step is also shorter because it resolves smaller lengths.
- **Net effect:** DualSPHysics takes 64,391 steps against 1,918 for OpenFOAM (about 34x more), but each step is explicit and cheap and runs on the GPU. OpenFOAM takes far fewer steps but each one solves a pressure equation. This is why the GPU SPH run still finishes in about half the time of the single-core OpenFOAM run.

### Observations

- The two solvers agree closely on pour timing, to within about 0.01 s at first spill and at the 50 % point. They agree on final retained volume to within 1.6 pts, and on the max-speed history (about 2.5 to 2.9 m/s plateau, with the same step-up near t = 0.7 to 0.9 s).
- The OpenFOAM jet breaks into separate droplets from about t = 1.2 s. The DualSPHysics jet stays one coherent stream and carries water further. I did not verify the cause. Plausible contributors are VOF interface breakup at the 187k-cell resolution and the absence of air in the SPH model.
- At 1.20 s DualSPHysics shows a thin water film on the tank's upper wall, which the OpenFOAM surface does not. This could come from the mDBC wall treatment, but it is untested.
- The initial surface level and the early tilt, with water sloshing up to the rim, look the same in both solvers.

## 4. Runtime and resources

| Run | Wall clock (2.0 s physical) | Notes |
|---|---:|---|
| **DualSPHysics v5.4 GPU, RTX 4070** | **869 s** (14.5 min) | 589,824 particles, 64,391 steps |
| OpenFOAM v2412 CPU, 1 core (this comparison) | 1,807 s (30.1 min) | 187,200 cells, 1,918 steps, native GAMG, 0 NaN or fatal |
| OpenFOAM v2606 GPU AmgX, RTX 1000 Ada (earlier reference run) | 2,073 s | from the earlier `benchmark_report.md`, a different machine |

On this PC the GPU SPH run was about 2.1x faster than a single-core OpenFOAM CPU run. The OpenFOAM run used no GPU and no parallelism because the conda build has no MPI, so this is not a like-for-like speed test. A well-tuned multi-core OpenFOAM run would be faster than 1,807 s. The README of the original project quotes about 10 min on 8 cores.

DualSPHysics GPU telemetry (`nvidia-smi`, 860 one-second samples):

- Average GPU utilization 83.5 %, peak 92 %.
- Peak VRAM 1,980 MiB.
- Peak power 181 W.

## 5. Caveats

- **OpenFOAM version and mode:** this run used v2412 on the CPU, whereas the original reference used v2606 with GPU AmgX. The case files are the original ones, with only `petscFoam` removed and `fvSolution.cpu` selected. The results are consistent with the earlier run (67.0 % poured here vs 67.1 % reported).
- **Different methods:** SPH has no air phase or surface tension, and each method has its own wall treatment and resolution. The two should be expected to differ in jet breakup and thin-film behavior.
- **Single resolution:** each solver was run at one resolution only, with no convergence study, so the differences above cannot be attributed to a specific cause.
- **Sampling:** OpenFOAM max speed is sampled every 0.04 s (write times) and the DualSPHysics max speed every 0.01 s. The max-speed comparison is therefore only indicative of the peak.

## 6. Files

| File | Content |
|---|---|
| `comparison_report.md` | this report |
| `stills_comparison.png`, `still_t*.png` | same-instant stills |
| `comparison_sidebyside.mp4` / `.gif` | time-synced side-by-side animation |
| `metrics_comparison.png` / `.csv` | overlaid curves and their data (0.04 s time base) |
| `summary.json` | scalar comparison numbers |
| `compare_openfoam_dualsphysics.py` | generator (run with `D:\openfoam-liquid-baseline\.venv`) |

Regenerate with:

```powershell
D:\openfoam-liquid-baseline\.venv\Scripts\python.exe comparisons\compare_openfoam_dualsphysics.py `
  --of-case <solved OpenFOAM case> --ds-case cases\fishtank_pour --ds-results results --out comparisons --of-wall 1807
```
