# axwing-anchor-2027-sim

**Team AXWING** — Analytical geometry & Monte Carlo verification suite for the **2027 SNU ANCHOR Autonomous Drone Mission Challenge** onboard autonomy stack.

## Scope

Deterministic Python models (fixed RNG seeds) validating the core perception and estimation bottlenecks under the standard **STRIKER V3** hardware constraints (no rangefinder, no optical flow sensor, `D435i` front RGB-D, `OV9281` downward monochrome global shutter):

- **`scripts/verify_geometry.py`** — Closed-form optical geometry: floor `ArUco DICT_4X4_1000` (`150 mm`, `650 mm` pitch) visibility & single-edge blackout rates, `D435i` floor-plane visibility (`VFOV 58°`), RGB vertical clip (`VFOV 42.5°`), planar-induced homography parallax, `0.70 m` narrow-gap `3σ` margin, and ballistic drop kinematics.
- **`scripts/sim01_localization_eskf.py`** (`seed=202701`) — 300 s indoor trajectory Monte Carlo ablation (`10 trials`, `90,000` vision frames) comparing single-marker PnP, multi-marker `PX4 EKF2` baseline (without low-altitude fallback), and our onboard `PX4 EKF2` External Vision front-end (`AM-ESKF + OV9281 SW KLT + 3-tier altitude + χ²` gating) across low-altitude marker blackout regimes.
- **`scripts/sim02_window_tri_modal.py`** (`seed=202702`) — `10,000`-scene (`50,000` window candidates) Monte Carlo ablation across five sensor-degradation regimes (clean, dark-gray `Z16=0` dropout `60–95%`, transient glare, persistent multipath, `±18 cm` depth bias) evaluating 3-state depth fusion + NBV lateral-shift (`Δy = 0.50 m`) planar homography parallax.

> **Proposal Alignment Note:** Out of six internal pre-simulator verification modules (`sim01`–`sim06`), this public repository hosts the **three core verification scripts** (`verify_geometry.py`, `sim01`, `sim02`) directly cited in Team AXWING's written technical proposal. In the flight stack, the onboard front-end estimator modeled as `AM-ESKF + KLT` in `sim01` outputs 30 Hz pose, velocity, and 3-tier altitude estimates into **PX4 v1.16.2 `EKF2` External Vision** (`VehicleOdometry`).

---

## Repository Structure

```text
axwing-anchor-2027-sim/
├── scripts/
│   ├── verify_geometry.py            # Stdlib-only analytical geometry verifier
│   ├── sim01_localization_eskf.py    # AM-ESKF + KLT low-altitude ablation (seed 202701)
│   ├── sim02_window_tri_modal.py     # 10k-scene window depth + parallax ablation (seed 202702)
│   ├── sim_common.py                 # Plotting & serialization utilities
│   └── run_all.py                    # End-to-end deterministic runner
├── results/                          # Pre-computed CSV / JSON outputs
└── figures/                          # Generated 300 DPI verification plots (PNG)
```

---

## Quick Start

### 1. Analytical Geometry Verification (Python 3.9+, zero dependencies)
```bash
python3 scripts/verify_geometry.py
```

### 2. Full Monte Carlo Suite (`sim01` + `sim02`)
```bash
pip install -r requirements.txt
python3 scripts/run_all.py
```

---

## Summary Results

### 1. Floor ArUco Visibility Geometry (`verify_geometry.py`)
| Assumed HFOV | Altitude `h` | Ground Footprint (`W × H`) | Zero Full-Marker Rate | Zero Full-Edge Rate |
| :---: | :---: | :---: | :---: | :---: |
| `75°` | `0.40 m` | `0.61 × 0.46 m` | `65.9%` | `19.5%` |
| `75°` | `0.60 m` | `0.92 × 0.69 m` | `16.8%` | `0.0%` |
| `60°` | `0.40 m` | `0.46 × 0.35 m` | `85.5%` | `49.4%` |
| `60°` | `0.60 m` | `0.69 × 0.52 m` | `52.5%` | `7.3%` |

- `D435i` depth (`VFOV 58°`) floor intersection start: `1.804 h`
- `D435i` RGB (`VFOV 42.5°`) vertical clip distance: outer `0.90 m` at `1.157 m`, inner `0.70 m` at `0.900 m`
- Planar homography parallax (`f = 610 px`, `Δy = 0.50 m`, `z = 2.0 m`): `d_bg = 0.50 m → 30.5 px`, `d_bg = 2.00 m → 76.3 px`

### 2. Five-Window Verification Ablation (`sim02`, `10,000` scenes, `seed=202702`)
| Decision Rule | True Positive | False Entry | Abstain | Mean Views | Persistent Multipath TP |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `M1` Single-frame depth | `47.02%` | `9.35%` | `43.63%` | `1.00` | `22.50%` |
| `M2` Multi-frame depth majority | `47.58%` | `4.43%` | `47.99%` | `2.62` | `23.30%` |
| `M3` 3-state Bayesian depth | `76.57%` | `0.00%` | `23.43%` | `2.36` | `50.80%` |
| **`M4` 3-state depth + NBV parallax** | **`96.88%`** | **`0.00%`** | **`3.12%`** | **`2.24`** | **`91.20%`** |

*Model parameters: fake-wall planar parallax residual bounded at `12.5 px` vs. `τ_par = 14 px`; thresholds will be recalibrated on official Project AirSim (`2026-12-21`) and STRIKER V3 (`2027-01-15`) logs.*

### 3. Rangefinder-Free Localization Ablation (`sim01`, `10 × 300 s`, `seed=202701`)
| Estimator | Horiz. RMSE | Horiz. P95 | Low-Alt (`<0.6 m`) RMSE | Blackout Survival (`<12 cm`) |
| :--- | :---: | :---: | :---: | :---: |
| `A` Single-marker PnP | `39.83 cm` | `64.57 cm` | `94.46 cm` | `25.33%` |
| `B` Multi-marker + PX4 EKF2 (no low-alt fallback) | `30.47 cm` | `50.42 cm` | `72.30 cm` | `29.23%` |
| **`C` Proposed front-end (`AM-ESKF + KLT + χ²`) → PX4 EKF2** | **`1.67 cm`** | **`2.43 cm`** | **`3.55 cm`** | **`99.98%`** |

---

## Development Milestones
- `2026-12-21`: Project AirSim (`UE 5.2` + `WSL2` + `PX4 v1.16` SITL) ROS 2 HAL bridge & `FrameGuard` unit tests
- `2027-01-15`: STRIKER V3 hardware bringup (`V4L2 2×2` binning verification, `EKF2_EV_DELAY` gyro cross-correlation, `τ_mag` high-speed calibration)

## License
MIT License — Team AXWING
