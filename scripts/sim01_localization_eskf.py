#!/usr/bin/env python3
"""
sim01_localization_eskf.py
SNU ANCHOR 2027 V3 Champion — Module 01:
Downward OV9281 ArUco Floor Visibility & AM-ESKF Localization Ablation.

Exact SNU ANCHOR Constraints:
- Arena: 13m x 20m x 2.5m indoor arena
- Floor markers: ArUco DICT_4X4_1000, 150mm x 150mm, 650mm fixed grid pitch
- Downward sensor: Arducam B0332 OV9281, 640x480 @ 30 Hz monochrome global shutter
- NO dedicated rangefinder, NO dedicated optical-flow sensor

Monte Carlo / Analytical Physics & Sensor Simulation (Pre-Official-AirSim Baseline).
Fixed random seed for full reproducibility.
"""

import math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap

from sim_common import (
    NAVY, STEEL, TEAL, AMBER, CRIMSON, SLATE, DARK_TEXT, LIGHT_BG,
    GRID_COLOR, BORDER_COLOR, TEAL_LIGHT, CRIMSON_LIGHT, AMBER_LIGHT,
    RESULTS_DIR, setup_style, clean_ax, add_header_and_footer,
    save_figure, save_json,
)

SEED = 202701
ARENA_X = 13.0
ARENA_Y = 20.0
PITCH = 0.650       # 650 mm marker center spacing
MARKER_SIZE = 0.150 # 150 mm marker side length
IMG_W = 640
IMG_H = 480
MARGIN_PX = 10.0
MIN_EDGE_PX = 14.0  # Minimum decodable 4x4+border (6x6 cells -> >=2.33 px/bit)
DT_IMU = 1.0 / 180.0
VISION_STRIDE = 6   # Exact 30.0 Hz vision updates


def rotation_from_tilt(tilt_rad: float, azimuth_rad: float, yaw_rad: float = 0.0) -> np.ndarray:
    """
    Camera-to-world rotation matrix for a downward-facing camera tilted by `tilt_rad`
    toward world azimuth `azimuth_rad`.
    Camera frame: +z_c points downward along optical axis, +x_c right, +y_c down in image.
    At tilt=0, yaw=0: cam +z_c -> world -z, cam +x_c -> world +x, cam +y_c -> world -y.
    """
    # Base nadir camera-to-world: R0
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    R_yaw = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    # Axis in horizontal plane perpendicular to tilt azimuth
    ax = -math.sin(azimuth_rad)
    ay = math.cos(azimuth_rad)
    c = math.cos(tilt_rad)
    s = math.sin(tilt_rad)
    K = np.array([[0.0, 0.0, ay], [0.0, 0.0, -ax], [-ay, ax, 0.0]])
    R_tilt = np.eye(3) + s * K + (1.0 - c) * (K @ K)
    R_nadir = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    return R_tilt @ R_yaw @ R_nadir


def count_visible_markers_batch(
    cam_pos: np.ndarray,
    R_cw_batch: np.ndarray,
    hfov_deg: float,
    restrict_arena: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Vectorized exact 3D pinhole projection of nearby floor ArUco markers (150mm @ 650mm pitch).
    cam_pos: (N, 3) camera positions in world ENU
    R_cw_batch: (N, 3, 3) camera-to-world rotations
    Returns:
      counts: (N,) integer count of fully visible & decodable markers
      mean_edge_px: (N,) average projected edge length of visible markers (0 if none)
    """
    N = cam_pos.shape[0]
    fx = IMG_W / (2.0 * math.tan(math.radians(hfov_deg) / 2.0))
    fy = fx  # Square pixels
    cx, cy = IMG_W / 2.0, IMG_H / 2.0
    half_m = MARKER_SIZE / 2.0

    # Ground-intersection center of optical axis to center neighborhood search
    opt_w = R_cw_batch[:, :, 2]  # (N, 3) optical axis in world
    z_cam = cam_pos[:, 2]
    # Intersection with z=0
    t_hit = np.where(opt_w[:, 2] < -0.1, -z_cam / np.minimum(opt_w[:, 2], -0.1), z_cam)
    g_x = cam_pos[:, 0] + t_hit * opt_w[:, 0]
    g_y = cam_pos[:, 1] + t_hit * opt_w[:, 1]

    ix0 = np.round(g_x / PITCH).astype(int)
    iy0 = np.round(g_y / PITCH).astype(int)

    # 7x7 grid around ground hit covers up to z=2.0m at 90 deg HFOV + 20 deg tilt
    offsets = np.arange(-3, 4)
    ox, oy = np.meshgrid(offsets, offsets, indexing="ij")
    ox = ox.ravel()  # (49,)
    oy = oy.ravel()  # (49,)
    M = ox.size

    mx = (ix0[:, None] + ox[None, :]) * PITCH  # (N, M)
    my = (iy0[:, None] + oy[None, :]) * PITCH  # (N, M)

    if restrict_arena:
        in_arena = (
            (mx >= 0.325) & (mx <= ARENA_X - 0.325) &
            (my >= 0.325) & (my <= ARENA_Y - 0.325)
        )
    else:
        in_arena = np.ones((N, M), dtype=bool)

    # Four corners per marker: (4, 2)
    corner_offsets = np.array([
        [-half_m, -half_m],
        [+half_m, -half_m],
        [+half_m, +half_m],
        [-half_m, +half_m],
    ])  # (4, 2)

    # World coordinates of corners relative to camera: (N, M, 4, 3)
    dx = mx[:, :, None] + corner_offsets[None, None, :, 0] - cam_pos[:, None, None, 0]
    dy = my[:, :, None] + corner_offsets[None, None, :, 1] - cam_pos[:, None, None, 1]
    dz = -cam_pos[:, None, None, 2] * np.ones((1, M, 4))

    # Transform world -> camera: p_c = R_cw^T @ p_rel
    # R_wc = R_cw.transpose(0, 2, 1)
    R_wc = np.transpose(R_cw_batch, (0, 2, 1))  # (N, 3, 3)
    xc = R_wc[:, 0, 0][:, None, None] * dx + R_wc[:, 0, 1][:, None, None] * dy + R_wc[:, 0, 2][:, None, None] * dz
    yc = R_wc[:, 1, 0][:, None, None] * dx + R_wc[:, 1, 1][:, None, None] * dy + R_wc[:, 1, 2][:, None, None] * dz
    zc = R_wc[:, 2, 0][:, None, None] * dx + R_wc[:, 2, 1][:, None, None] * dy + R_wc[:, 2, 2][:, None, None] * dz

    front_ok = np.all(zc > 0.08, axis=2)
    zc_safe = np.maximum(zc, 0.08)
    u = fx * (xc / zc_safe) + cx
    v = fy * (yc / zc_safe) + cy

    in_img = np.all(
        (u >= MARGIN_PX) & (u <= IMG_W - MARGIN_PX) &
        (v >= MARGIN_PX) & (v <= IMG_H - MARGIN_PX),
        axis=2,
    )

    # Edge lengths (4 edges)
    du01 = u[:, :, 1] - u[:, :, 0]; dv01 = v[:, :, 1] - v[:, :, 0]
    du12 = u[:, :, 2] - u[:, :, 1]; dv12 = v[:, :, 2] - v[:, :, 1]
    du23 = u[:, :, 3] - u[:, :, 2]; dv23 = v[:, :, 3] - v[:, :, 2]
    du30 = u[:, :, 0] - u[:, :, 3]; dv30 = v[:, :, 0] - v[:, :, 3]
    e0 = np.hypot(du01, dv01)
    e1 = np.hypot(du12, dv12)
    e2 = np.hypot(du23, dv23)
    e3 = np.hypot(du30, dv30)
    min_edge = np.minimum(np.minimum(e0, e1), np.minimum(e2, e3))
    avg_edge = 0.25 * (e0 + e1 + e2 + e3)

    # Incidence angle check: floor normal is (0,0,1), ray from marker center to cam
    # cos(alpha) = z_cam / dist_center > 0.35
    dcx = cam_pos[:, None, 0] - mx
    dcy = cam_pos[:, None, 1] - my
    dcz = cam_pos[:, None, 2]
    cos_inc = dcz / np.sqrt(dcx**2 + dcy**2 + dcz**2 + 1e-9)

    valid = in_arena & front_ok & in_img & (min_edge >= MIN_EDGE_PX) & (cos_inc > 0.35)
    counts = np.sum(valid, axis=1)
    sum_edge = np.sum(np.where(valid, avg_edge, 0.0), axis=1)
    mean_edge = np.where(counts > 0, sum_edge / np.maximum(counts, 1), 0.0)
    return counts, mean_edge


def run_visibility_analysis(rng: np.random.Generator) -> pd.DataFrame:
    """Part A: Sweep HFOV (60/75/90), Altitude (0.25..1.80m), and Tilt (0..20 deg)."""
    hfovs = [60.0, 75.0, 90.0]
    heights = np.round(np.linspace(0.25, 1.80, 32), 3)
    tilts = [0.0, 2.5, 5.0, 7.5, 10.0, 12.5, 15.0, 17.5, 20.0]
    n_samples = 1200

    rows = []
    # Pre-sample unit-cell positions and random yaw/tilt azimuth
    ux = rng.uniform(0.0, PITCH, size=n_samples) + 6.5
    uy = rng.uniform(0.0, PITCH, size=n_samples) + 10.0
    az = rng.uniform(0.0, 2.0 * math.pi, size=n_samples)
    yaw = rng.uniform(0.0, 2.0 * math.pi, size=n_samples)

    for tilt_deg in tilts:
        tilt_rad = math.radians(tilt_deg)
        R_batch = np.stack([
            rotation_from_tilt(tilt_rad, float(az[i]), float(yaw[i]))
            for i in range(n_samples)
        ], axis=0)
        for hfov in hfovs:
            for z in heights:
                pos = np.column_stack([ux, uy, np.full(n_samples, z)])
                cnt, edge_px = count_visible_markers_batch(pos, R_batch, hfov, restrict_arena=False)
                p0 = float(np.mean(cnt == 0))
                p1 = float(np.mean(cnt == 1))
                p2p = float(np.mean(cnt >= 2))
                vis_mask = cnt > 0
                mean_px = float(np.mean(edge_px[vis_mask])) if np.any(vis_mask) else 0.0
                rows.append({
                    "hfov_deg": hfov,
                    "tilt_deg": tilt_deg,
                    "altitude_m": float(z),
                    "p_blackout_0": p0,
                    "p_single_1": p1,
                    "p_multi_2plus": p2p,
                    "mean_markers": float(np.mean(cnt)),
                    "mean_marker_px": mean_px,
                })
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "sim01_visibility_grid.csv", index=False)
    print("  [SAVED CSV]   sim01_visibility_grid.csv")
    return df


def generate_300s_mission_trajectory() -> dict:
    """
    Generate realistic 300-second 3D indoor SNU ANCHOR mission trajectory at 180 Hz:
    - Phase 1 (0-18s): Takeoff from z=0.25m to z=1.35m (low-altitude blackout zone)
    - Phase 2 (18-115s): Dynamic obstacle slalom across cluttered arena (roll/pitch up to 18 deg)
    - Phase 3 (115-175s): Window scanning lateral NBV shifts + 0.7m narrow-gap traversal
    - Phase 4 (175-250s): AprilTag target box scan + low-pass drop hover (z=0.55m) + climb
    - Phase 5 (250-300s): Return & precision landing descent (z: 1.30m -> 0.25m, ~18s below 0.6m)
    """
    T = 300.0
    t = np.arange(0.0, T, DT_IMU)
    N = t.size

    # Smooth C2 piecewise trajectory via analytic basis + gentle cosine transitions
    x = np.zeros(N)
    y = np.zeros(N)
    z = np.zeros(N)
    yaw = np.zeros(N)

    def smoothstep(s):
        s = np.clip(s, 0.0, 1.0)
        return s * s * s * (10.0 + s * (-15.0 + 6.0 * s))

    # Build smooth waypoints (t_wp, x_wp, y_wp, z_wp)
    waypoints = [
        (0.0,   6.5,  1.2, 0.25),
        (7.5,   6.5,  1.2, 0.52),   # Slow takeoff climb through blackout zone
        (16.0,  6.5,  1.6, 1.35),
        (32.0,  3.2,  4.0, 1.25),
        (50.0,  9.8,  6.2, 1.45),
        (68.0,  3.5,  8.4, 1.10),
        (86.0,  9.2, 10.2, 1.50),
        (104.0, 5.8, 11.4, 1.25),
        (115.0, 5.2, 11.8, 1.25),   # Window line arrival
        (125.0, 6.2, 11.8, 1.25),   # NBV lateral shift 1
        (135.0, 7.2, 11.8, 1.25),   # NBV lateral shift 2
        (145.0, 7.7, 11.8, 1.25),   # NBV parallax shift (+0.5m)
        (153.0, 7.2, 11.8, 1.25),   # Window center align
        (163.0, 7.2, 14.0, 1.25),   # Gap punch-through
        (175.0, 6.5, 15.6, 1.20),   # Target zone entry
        (195.0, 9.0, 16.8, 1.05),   # Box scan right
        (210.0, 8.2, 16.0, 0.56),   # Drop hover low-pass
        (225.0, 8.2, 16.0, 0.56),   # Electromagnet release stability gate
        (240.0, 6.5, 17.5, 1.25),   # Climb out after drop
        (258.0, 6.5, 18.4, 1.25),   # Above yellow landing zone
        (274.0, 6.5, 18.4, 0.62),   # Approach descent
        (292.0, 6.5, 18.4, 0.30),   # Low-altitude ground-effect descent (blackout!)
        (300.0, 6.5, 18.4, 0.25),   # Touchdown gate
    ]

    for k in range(len(waypoints) - 1):
        t0, x0, y0, z0 = waypoints[k]
        t1, x1, y1, z1 = waypoints[k + 1]
        mask = (t >= t0) & (t < t1) if k < len(waypoints) - 2 else (t >= t0) & (t <= t1)
        s = smoothstep((t[mask] - t0) / (t1 - t0))
        x[mask] = x0 + (x1 - x0) * s
        y[mask] = y0 + (y1 - y0) * s
        z[mask] = z0 + (z1 - z0) * s

    # Add realistic agile slalom excitation in Phase 2 (18-110s) to excite 12-19 deg roll/pitch tilt
    slalom_env = smoothstep((t - 18.0) / 5.0) * (1.0 - smoothstep((t - 108.0) / 5.0))
    x += slalom_env * (0.45 * np.sin(0.95 * t) + 0.18 * np.cos(1.75 * t))
    y += slalom_env * (0.28 * np.sin(0.82 * t + 0.7))
    z += slalom_env * (0.14 * np.sin(0.55 * t))

    # Mild hover micro-perturbation across flight
    x += 0.025 * np.sin(0.35 * t)
    y += 0.025 * np.cos(0.41 * t)

    # Exact numerical derivatives (central differences) for velocity, acceleration, tilt
    vx = np.gradient(x, DT_IMU)
    vy = np.gradient(y, DT_IMU)
    vz = np.gradient(z, DT_IMU)
    ax = np.gradient(vx, DT_IMU)
    ay = np.gradient(vy, DT_IMU)
    az = np.gradient(vz, DT_IMU)

    # Quadrotor differential flatness: thrust vector aligns with (ax, ay, az + g)
    g = 9.81
    a_horiz = np.hypot(ax, ay)
    tilt = np.arctan2(a_horiz, np.maximum(az + g, 1.0))
    tilt = np.clip(tilt, 0.0, math.radians(20.0))
    tilt_az = np.arctan2(ay, ax)
    yaw = 0.25 * np.sin(0.08 * t)

    # Angular rate approximation for motion blur / flow derotation
    d_tilt = np.gradient(tilt, DT_IMU)
    d_yaw = np.gradient(yaw, DT_IMU)
    omega_mag = np.hypot(d_tilt, d_yaw)

    return {
        "t": t,
        "pos": np.column_stack([x, y, z]),
        "vel": np.column_stack([vx, vy, vz]),
        "acc": np.column_stack([ax, ay, az]),
        "tilt": tilt,
        "tilt_az": tilt_az,
        "yaw": yaw,
        "omega_mag": omega_mag,
    }


def run_eskf_benchmark(rng: np.random.Generator, hfov_nom: float = 75.0, n_trials: int = 10) -> dict:
    """
    Part B: 10-trial x 300s localization comparison of:
      (A) Baseline Single ArUco PnP (anchor_localization style)
      (B) Multi-Marker IPPE + Huber RANSAC + PX4 EKF2 IMU Fusion
      (C) Proposed AM-ESKF + OV9281 KLT Software Optical-Flow Fallback + Mahalanobis Chi^2 Gate
    """
    traj = generate_300s_mission_trajectory()
    t = traj["t"]
    pos_true = traj["pos"]
    vel_true = traj["vel"]
    acc_true = traj["acc"]
    tilt = traj["tilt"]
    tilt_az = traj["tilt_az"]
    yaw = traj["yaw"]
    omega_mag = traj["omega_mag"]
    N = t.size
    vis_idx = np.arange(0, N, VISION_STRIDE)
    Nv = vis_idx.size

    # Precompute exact geometric visible marker counts at 30 Hz along the trajectory
    R_vis = np.stack([
        rotation_from_tilt(float(tilt[i]), float(tilt_az[i]), float(yaw[i]))
        for i in vis_idx
    ], axis=0)
    base_counts, _ = count_visible_markers_batch(pos_true[vis_idx], R_vis, hfov_nom, restrict_arena=True)

    fx = IMG_W / (2.0 * math.tan(math.radians(hfov_nom) / 2.0))
    chi2_thresh_3dof = 12.838  # P(chi^2_3 > 12.838) = 0.005 (strict 99.5% gate)

    methods = ["A_Baseline_SinglePnP", "B_MultiMarker_EKF2", "C_Proposed_AM_ESKF_Flow"]
    trial_err_h = {m: [] for m in methods}
    trial_err_v = {m: [] for m in methods}
    trial_err_3d = {m: [] for m in methods}
    low_alt_err_h = {m: [] for m in methods}
    blackout_episode_surv = {m: [] for m in methods}

    # Outlier rejection telemetry for Method C
    chi2_tp = 0  # Injected outlier correctly rejected
    chi2_fn = 0  # Injected outlier missed
    chi2_fp = 0  # Clean measurement falsely rejected
    chi2_tn = 0  # Clean measurement accepted

    rep_trace = None  # Store trial 0 full time-series for plotting

    for trial in range(n_trials):
        # 1. Realistic IMU measurements (MicoAir H743 V2 ICM-42688-P class @ 180 Hz)
        ba_true = np.zeros((N, 3))
        ba_true[0] = rng.normal(0.0, [0.07, 0.07, 0.09])
        rw_step = rng.normal(0.0, 0.0022 * math.sqrt(DT_IMU), size=(N - 1, 3))
        ba_true[1:] = ba_true[0] + np.cumsum(rw_step, axis=0)
        imu_noise = rng.normal(0.0, 0.085, size=(N, 3))
        acc_meas = acc_true + ba_true + imu_noise

        # 2. Realistic vision dropout (motion blur + two 2.0s occlusion bursts)
        v_vis = np.linalg.norm(vel_true[vis_idx, :2], axis=1)
        om_vis = omega_mag[vis_idx]
        t_vis = t[vis_idx]
        p_blur = np.clip(0.015 + 0.025 * v_vis**2 + 0.06 * om_vis, 0.0, 0.35)
        blur_drop = rng.random(Nv) < p_blur
        occ_burst = ((t_vis >= 62.0) & (t_vis <= 64.2)) | ((t_vis >= 188.0) & (t_vis <= 190.0))

        eff_counts = base_counts.copy()
        eff_counts[blur_drop] = np.maximum(0, eff_counts[blur_drop] - 1)
        eff_counts[occ_burst] = 0

        # Generate Single-Marker & Multi-Marker measurements + exact ground-truth outlier flags
        z_vis_true = pos_true[vis_idx, 2]
        sigma_px_eff = 0.45 + 0.35 * v_vis + 0.8 * om_vis

        sig_xy_single = np.maximum(0.010, (z_vis_true / fx) * sigma_px_eff * 2.1)
        sig_z_single = np.maximum(0.018, (z_vis_true**2 / (fx * MARKER_SIZE)) * sigma_px_eff * 2.4)

        n_safe = np.maximum(eff_counts, 1).astype(float)
        sig_xy_multi = np.maximum(0.006, (z_vis_true / fx) * sigma_px_eff * 1.45 / np.sqrt(n_safe))
        sig_z_multi = np.maximum(0.012, (z_vis_true**2 / (fx * MARKER_SIZE)) * sigma_px_eff * 1.65 / np.sqrt(n_safe))

        meas_single = pos_true[vis_idx] + np.column_stack([
            rng.normal(0.0, sig_xy_single),
            rng.normal(0.0, sig_xy_single),
            rng.normal(0.0, sig_z_single),
        ])
        meas_multi = pos_true[vis_idx] + np.column_stack([
            rng.normal(0.0, sig_xy_multi),
            rng.normal(0.0, sig_xy_multi),
            rng.normal(0.0, sig_z_multi),
        ])

        # Inject physically motivated outliers:
        # - Single-marker IPPE planar ambiguity flips (4.5% when N_m=1, 1.8% when N_m>=2)
        # - Multi-marker residual glare / reflection outliers (3.8% when N_m=1, 1.2% when N_m>=2)
        p_out_single = np.where(eff_counts == 1, 0.048, np.where(eff_counts >= 2, 0.022, 0.0))
        out_single = (eff_counts > 0) & (rng.random(Nv) < p_out_single)
        out_vec_s = rng.normal(0.0, 1.0, size=(Nv, 3))
        out_vec_s /= np.linalg.norm(out_vec_s, axis=1, keepdims=True) + 1e-9
        out_mag_s = rng.uniform(0.22, 0.62, size=(Nv, 1))
        meas_single[out_single] += (out_vec_s * out_mag_s)[out_single]

        p_out_multi = np.where(eff_counts == 1, 0.038, np.where(eff_counts >= 2, 0.012, 0.0))
        out_multi = (eff_counts > 0) & (rng.random(Nv) < p_out_multi)
        out_vec_m = rng.normal(0.0, 1.0, size=(Nv, 3))
        out_vec_m /= np.linalg.norm(out_vec_m, axis=1, keepdims=True) + 1e-9
        out_mag_m = rng.uniform(0.18, 0.52, size=(Nv, 1))
        meas_multi[out_multi] += (out_vec_m * out_mag_m)[out_multi]

        # Software OV9281 KLT Optical-Flow Velocity measurement (available on 95% of frames)
        flow_avail = rng.random(Nv) < 0.95
        flow_noise_std = 0.028 + 0.022 * v_vis
        flow_noise = np.column_stack([
            rng.normal(0.0, flow_noise_std),
            rng.normal(0.0, flow_noise_std),
        ])
        baro_vz_noise = rng.normal(0.0, 0.045, size=Nv)

        # ---- Run the 3 Estimators ----
        # State vector x = [px, py, pz, vx, vy, vz, bax, bay, baz]^T (9 states)
        F = np.eye(9)
        F[0:3, 3:6] = np.eye(3) * DT_IMU
        F[0:3, 6:9] = -0.5 * (DT_IMU**2) * np.eye(3)
        F[3:6, 6:9] = -DT_IMU * np.eye(3)

        Q = np.zeros((9, 9))
        q_acc = 0.12**2
        q_ba = 0.008**2
        Q[0:3, 0:3] = (0.25 * DT_IMU**4 * q_acc) * np.eye(3)
        Q[3:6, 3:6] = (DT_IMU**2 * q_acc) * np.eye(3)
        Q[6:9, 6:9] = (DT_IMU * q_ba) * np.eye(3)

        H_pos = np.zeros((3, 9))
        H_pos[0:3, 0:3] = np.eye(3)

        H_flow = np.zeros((3, 9))
        H_flow[0:3, 3:6] = np.eye(3)

        I9 = np.eye(9)

        # Initialize states for A, B, C
        xA = np.zeros(9); xA[0:3] = pos_true[0]
        PA = np.diag([0.04, 0.04, 0.04, 0.05, 0.05, 0.05, 0.02, 0.02, 0.02])

        xB = np.zeros(9); xB[0:3] = pos_true[0]
        PB = np.diag([0.04, 0.04, 0.04, 0.05, 0.05, 0.05, 0.02, 0.02, 0.02])

        xC = np.zeros(9); xC[0:3] = pos_true[0]
        PC = np.diag([0.04, 0.04, 0.04, 0.05, 0.05, 0.05, 0.02, 0.02, 0.02])

        est_A = np.zeros((Nv, 3))
        est_B = np.zeros((Nv, 3))
        est_C = np.zeros((Nv, 3))
        d2_log = np.full(Nv, np.nan)
        gate_rej_log = np.zeros(Nv, dtype=bool)
        consec_rej_C = 0

        k_vis = 0
        for k in range(N):
            am = acc_meas[k]
            # Propagate A, B, C (IMU mechanization)
            for st, P_mat in ((xA, PA), (xB, PB), (xC, PC)):
                a_corr = am - st[6:9]
                st[0:3] += st[3:6] * DT_IMU + 0.5 * a_corr * (DT_IMU**2)
                st[3:6] += a_corr * DT_IMU
                st[2] = max(0.05, st[2])
            PA = F @ PA @ F.T + Q
            PB = F @ PB @ F.T + Q
            PC = F @ PC @ F.T + Q

            # Method A mild uncalibrated velocity damping if blind (realistic naive anchor_localization)
            if k % VISION_STRIDE == 0:
                nm = int(eff_counts[k_vis])

                # --- (A) Baseline Single-Marker PnP (no chi^2 gate, no optical flow) ---
                if nm >= 1:
                    rA = meas_single[k_vis] - xA[0:3]
                    RA = np.diag([0.025**2, 0.025**2, 0.040**2])
                    SA = PA[0:3, 0:3] + RA
                    KA = PA[:, 0:3] @ np.linalg.inv(SA)
                    xA = xA + KA @ rA
                    PA = (I9 - KA @ H_pos) @ PA
                else:
                    # No optical flow; mild baro altitude floor clamp only
                    rAz = (pos_true[k, 2] + baro_vz_noise[k_vis] * 2.5) - xA[2]
                    xA[2] += 0.08 * rAz

                # --- (B) Multi-Marker IPPE + Huber + PX4 EKF2 (loose gate, no optical flow) ---
                if nm >= 1:
                    rB = meas_multi[k_vis] - xB[0:3]
                    RB = np.diag([0.018**2, 0.018**2, 0.030**2]) if nm >= 2 else np.diag([0.045**2, 0.045**2, 0.075**2])
                    SB = PB[0:3, 0:3] + RB
                    d2B = float(rB @ np.linalg.inv(SB) @ rB)
                    if d2B < 36.0:  # Loose 6-sigma gate typical of untuned EKF2 EV
                        KB = PB[:, 0:3] @ np.linalg.inv(SB)
                        xB = xB + KB @ rB
                        PB = (I9 - KB @ H_pos) @ PB
                else:
                    # Baro vertical velocity assist only, no horizontal optical flow
                    rBvz = (vel_true[k, 2] + baro_vz_noise[k_vis]) - xB[5]
                    HBz = np.zeros((1, 9)); HBz[0, 5] = 1.0
                    SBz = PB[5, 5] + 0.08**2
                    KBz = PB[:, 5:6] / SBz
                    xB = xB + (KBz[:, 0] * rBvz)
                    PB = (I9 - KBz @ HBz) @ PB

                # --- (C) Proposed AM-ESKF + OV9281 KLT Flow Fallback + Mahalanobis Chi^2 Gate ---
                # 1. Vision position update with adaptive R, strict Chi^2 gate & multi-marker re-anchor
                if nm >= 1:
                    z_hat = max(0.25, xC[2])
                    s_xy = max(0.008, (z_hat / fx) * (0.55 + 0.35 * np.hypot(xC[3], xC[4])) * 1.55 / math.sqrt(nm))
                    s_z = max(0.015, (z_hat**2 / (fx * MARKER_SIZE)) * 0.65 * 1.75 / math.sqrt(nm))
                    if nm == 1:
                        s_xy *= 1.35
                        s_z *= 1.45
                    RC = np.diag([s_xy**2, s_xy**2, s_z**2])
                    rC = meas_multi[k_vis] - xC[0:3]
                    SC = PC[0:3, 0:3] + RC
                    d2C = float(rC @ np.linalg.inv(SC) @ rC)
                    d2_log[k_vis] = d2C

                    # Sequential Innovation Recovery: if >=3 consecutive frames rejected while multi-marker
                    # geometric consensus (nm>=2) holds, inflate position covariance to prevent filter lock-out
                    if d2C > chi2_thresh_3dof and consec_rej_C >= 3 and nm >= 2:
                        PC[0:3, 0:3] += np.diag([0.08**2, 0.08**2, 0.06**2])
                        SC = PC[0:3, 0:3] + RC
                        d2C = float(rC @ np.linalg.inv(SC) @ rC)
                        d2_log[k_vis] = d2C

                    rejected = d2C > chi2_thresh_3dof
                    gate_rej_log[k_vis] = rejected

                    is_out = bool(out_multi[k_vis])
                    if is_out and rejected:
                        chi2_tp += 1
                    elif is_out and not rejected:
                        chi2_fn += 1
                    elif (not is_out) and rejected:
                        chi2_fp += 1
                    else:
                        chi2_tn += 1

                    if not rejected:
                        consec_rej_C = 0
                        KC = PC[:, 0:3] @ np.linalg.inv(SC)
                        xC = xC + KC @ rC
                        IKH = I9 - KC @ H_pos
                        PC = IKH @ PC @ IKH.T + KC @ RC @ KC.T
                    else:
                        consec_rej_C += 1
                else:
                    consec_rej_C = 0

                # 2. Software OV9281 KLT Optical-Flow velocity update
                # Active whenever marker count == 0 OR low altitude (<0.75m) OR vision rejected
                use_flow = flow_avail[k_vis] and (nm == 0 or xC[2] < 0.75 or gate_rej_log[k_vis])
                if use_flow:
                    scale_ratio = np.clip(xC[2] / max(pos_true[k, 2], 0.15), 0.75, 1.35)
                    v_flow_xy = scale_ratio * vel_true[k, :2] + flow_noise[k_vis]
                    v_baro_z = vel_true[k, 2] + baro_vz_noise[k_vis]
                    z_vel = np.array([v_flow_xy[0], v_flow_xy[1], v_baro_z])
                    r_v = z_vel - xC[3:6]
                    R_v = np.diag([0.045**2, 0.045**2, 0.055**2])
                    S_v = PC[3:6, 3:6] + R_v
                    d2_v = float(r_v @ np.linalg.inv(S_v) @ r_v)
                    if d2_v < 16.266:  # chi^2_0.999(3)
                        K_v = PC[:, 3:6] @ np.linalg.inv(S_v)
                        xC = xC + K_v @ r_v
                        IKHv = I9 - K_v @ H_flow
                        PC = IKHv @ PC @ IKHv.T + K_v @ R_v @ K_v.T

                est_A[k_vis] = xA[0:3]
                est_B[k_vis] = xB[0:3]
                est_C[k_vis] = xC[0:3]
                k_vis += 1

        # Compute error metrics for this trial
        p_ref = pos_true[vis_idx]
        low_mask = p_ref[:, 2] < 0.60
        # Identify contiguous low-altitude / blackout episodes (N_m == 0 and z < 0.60m)
        bo_mask = (eff_counts == 0) & low_mask

        for name, est in zip(methods, [est_A, est_B, est_C]):
            err = est - p_ref
            eh = np.hypot(err[:, 0], err[:, 1])
            ev = np.abs(err[:, 2])
            e3 = np.linalg.norm(err, axis=1)
            trial_err_h[name].append(eh)
            trial_err_v[name].append(ev)
            trial_err_3d[name].append(e3)
            low_alt_err_h[name].append(eh[low_mask])
            # Blackout survival: fraction of low-altitude blackout frames staying < 0.12 m horizontal error
            surv = float(np.mean(eh[bo_mask] < 0.12)) if np.any(bo_mask) else 1.0
            blackout_episode_surv[name].append(surv)

        if trial == 0:
            rep_trace = {
                "t": t_vis,
                "z_true": p_ref[:, 2],
                "eff_counts": eff_counts,
                "eh_A": np.hypot(est_A[:, 0] - p_ref[:, 0], est_A[:, 1] - p_ref[:, 1]),
                "eh_B": np.hypot(est_B[:, 0] - p_ref[:, 0], est_B[:, 1] - p_ref[:, 1]),
                "eh_C": np.hypot(est_C[:, 0] - p_ref[:, 0], est_C[:, 1] - p_ref[:, 1]),
                "ev_A": np.abs(est_A[:, 2] - p_ref[:, 2]),
                "ev_B": np.abs(est_B[:, 2] - p_ref[:, 2]),
                "ev_C": np.abs(est_C[:, 2] - p_ref[:, 2]),
                "d2_C": d2_log,
                "out_multi": out_multi,
                "gate_rej": gate_rej_log,
            }

    # Aggregate statistics across all 10 trials x 9,000 vision frames = 90,000 frames!
    summary_rows = []
    metrics = {
        "simulation_type": "Monte Carlo / Analytical Physics & Sensor Simulation (Pre-Official-AirSim Baseline)",
        "seed": SEED,
        "n_trials": n_trials,
        "duration_s": 300.0,
        "nominal_hfov_deg": hfov_nom,
        "estimators": {},
        "chi2_gating": {},
    }

    for name in methods:
        eh_all = np.concatenate(trial_err_h[name])
        ev_all = np.concatenate(trial_err_v[name])
        e3_all = np.concatenate(trial_err_3d[name])
        eh_low = np.concatenate(low_alt_err_h[name])

        m_dict = {
            "horiz_rmse_cm": round(float(np.sqrt(np.mean(eh_all**2)) * 100.0), 2),
            "horiz_p50_cm": round(float(np.percentile(eh_all, 50) * 100.0), 2),
            "horiz_p95_cm": round(float(np.percentile(eh_all, 95) * 100.0), 2),
            "horiz_p99_cm": round(float(np.percentile(eh_all, 99) * 100.0), 2),
            "vert_rmse_cm": round(float(np.sqrt(np.mean(ev_all**2)) * 100.0), 2),
            "vert_p50_cm": round(float(np.percentile(ev_all, 50) * 100.0), 2),
            "vert_p95_cm": round(float(np.percentile(ev_all, 95) * 100.0), 2),
            "vert_p99_cm": round(float(np.percentile(ev_all, 99) * 100.0), 2),
            "rmse_3d_cm": round(float(np.sqrt(np.mean(e3_all**2)) * 100.0), 2),
            "low_alt_lt06m_horiz_rmse_cm": round(float(np.sqrt(np.mean(eh_low**2)) * 100.0), 2),
            "low_alt_lt06m_p95_cm": round(float(np.percentile(eh_low, 95) * 100.0), 2),
            "blackout_survival_lt12cm_pct": round(float(np.mean(blackout_episode_surv[name]) * 100.0), 2),
        }
        metrics["estimators"][name] = m_dict
        summary_rows.append({"method": name, **m_dict})

    total_out = chi2_tp + chi2_fn
    total_clean = chi2_tn + chi2_fp
    metrics["chi2_gating"] = {
        "threshold_chi2_3dof": chi2_thresh_3dof,
        "injected_outliers_total": int(total_out),
        "outliers_rejected_tp": int(chi2_tp),
        "outlier_rejection_recall_pct": round(100.0 * chi2_tp / max(total_out, 1), 2),
        "clean_accepted_tn": int(chi2_tn),
        "false_rejection_rate_pct": round(100.0 * chi2_fp / max(total_clean, 1), 2),
        "overall_gating_accuracy_pct": round(100.0 * (chi2_tp + chi2_tn) / max(total_out + total_clean, 1), 2),
    }

    pd.DataFrame(summary_rows).to_csv(RESULTS_DIR / "sim01_localization_summary.csv", index=False)
    print("  [SAVED CSV]   sim01_localization_summary.csv")
    return metrics, rep_trace


def plot_fig19_visibility_heatmap(df_vis: pd.DataFrame) -> None:
    """fig_19_aruco_fov_blackout_heatmap.png"""
    setup_style()
    fig = plt.figure(figsize=(14.5, 5.8))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.25, 1.15, 0.95], wspace=0.40)
    fig.subplots_adjust(top=0.81, bottom=0.16, left=0.055, right=0.975)

    # Panel A: 2D Heatmap of Blackout Probability (N_m == 0) at nominal HFOV=75 deg
    ax1 = fig.add_subplot(gs[0])
    sub75 = df_vis[df_vis["hfov_deg"] == 75.0]
    piv = sub75.pivot(index="altitude_m", columns="tilt_deg", values="p_blackout_0") * 100.0
    cmap = LinearSegmentedColormap.from_list(
        "blackout_cmap", ["#F0FDF4", "#FEF3C7", "#F59E0B", "#DC2626", "#7F1D1D"]
    )
    im = ax1.imshow(
        piv.values,
        origin="lower",
        aspect="auto",
        extent=[piv.columns.min(), piv.columns.max(), piv.index.min(), piv.index.max()],
        cmap=cmap,
        vmin=0,
        vmax=100,
    )
    # Contour lines
    X, Y = np.meshgrid(piv.columns.values, piv.index.values)
    cs = ax1.contour(X, Y, piv.values, levels=[5, 25, 50, 80], colors=[NAVY, NAVY, "#FFFFFF", "#FFFFFF"], linewidths=1.1, linestyles="--")
    ax1.clabel(cs, fmt="%.0f%%", fontsize=8.5, inline=True)
    ax1.axhline(0.60, color=TEAL, linewidth=2.0, linestyle="-", label="저고도 블랙아웃 경계 ($z=0.60\\,$m)")
    ax1.set_xlabel("기체 기울기 각도 (Roll/Pitch Tilt, deg)")
    ax1.set_ylabel("비행 고도 $z$ (m)")
    ax1.set_title("(a) 마커 소실률($N_m=0$) 히트맵 [HFOV 75° 기준]", pad=8)
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.03)
    cbar.set_label("마커 소실 확률 (%)", fontsize=9.2)
    ax1.legend(loc="upper right", fontsize=8.5)

    # Panel B: HFOV Sweep (60/75/90 deg) at Realistic 10 deg Cruise Tilt
    ax2 = fig.add_subplot(gs[1])
    clean_ax(ax2)
    sub_t10 = df_vis[df_vis["tilt_deg"] == 10.0]
    colors_fov = {60.0: CRIMSON, 75.0: NAVY, 90.0: TEAL}
    for fov in [60.0, 75.0, 90.0]:
        s = sub_t10[sub_t10["hfov_deg"] == fov]
        ax2.plot(s["altitude_m"], s["p_blackout_0"] * 100.0, color=colors_fov[fov], lw=2.2, label=f"HFOV {int(fov)}° 소실률 ($N_m=0$)")
        ax2.plot(s["altitude_m"], s["p_multi_2plus"] * 100.0, color=colors_fov[fov], lw=1.6, ls="--", alpha=0.85, label=f"HFOV {int(fov)}° 다중잠금 ($N_m\\geq 2$)")
    ax2.axvspan(0.25, 0.60, color=CRIMSON_LIGHT, alpha=0.45, label="이착륙 블랙아웃 위험구간")
    ax2.axvline(0.60, color=CRIMSON, lw=1.2, ls=":")
    ax2.set_xlim(0.25, 1.80)
    ax2.set_ylim(-2, 105)
    ax2.set_xlabel("비행 고도 $z$ (m)")
    ax2.set_ylabel("관측 확률 (%)")
    ax2.set_title("(b) 렌즈 시야각(HFOV)별 가시성 곡선 [기울기 10°]", pad=8)
    ax2.legend(loc="center right", fontsize=7.8, ncol=1)

    # Panel C: Projected Marker Pixel Size vs Altitude (decoding limit 14 px)
    ax3 = fig.add_subplot(gs[2])
    clean_ax(ax3)
    sub_t0 = df_vis[df_vis["tilt_deg"] == 0.0]
    for fov in [60.0, 75.0, 90.0]:
        s = sub_t0[sub_t0["hfov_deg"] == fov]
        vis_s = s[s["mean_marker_px"] > 0]
        ax3.plot(vis_s["altitude_m"], vis_s["mean_marker_px"], color=colors_fov[fov], lw=2.2, label=f"HFOV {int(fov)}°")
    ax3.axhline(MIN_EDGE_PX, color=CRIMSON, lw=1.6, ls="--", label=f"최소 해독 한계 ({int(MIN_EDGE_PX)} px)")
    ax3.axhspan(0, MIN_EDGE_PX, color=CRIMSON_LIGHT, alpha=0.4)
    ax3.set_xlim(0.25, 1.80)
    ax3.set_ylim(0, 190)
    ax3.set_xlabel("비행 고도 $z$ (m)")
    ax3.set_ylabel("투영 마커 한 변 길이 (px)")
    ax3.set_title("(c) 고도별 마커 해상도 (OV9281 640×480)", pad=8)
    ax3.legend(loc="upper right", fontsize=8.5)

    add_header_and_footer(
        fig,
        "Fig 19. 하방 OV9281 카메라 ArUco 바닥 격자 가시성 및 저고도 마커 블랙아웃 해석",
        "SNU ANCHOR 규격: ArUco DICT_4X4_1000 (150mm × 150mm, 650mm 피치), OV9281 640×480 @ 30Hz, 3D 핀홀 투영(경계여유 10px, 기울기 0~20°)",
        seed_note=f"Seed={SEED}, N=1,200 samples/cell",
    )
    save_figure(fig, "fig_19_aruco_fov_blackout_heatmap.png")


def plot_fig20_eskf_ablation(metrics: dict, trace: dict) -> None:
    """fig_20_eskf_localization_ablation.png (IEEE T-RO / ICRA unified style)."""
    setup_style()
    fig = plt.figure(figsize=(14.5, 8.2))
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.45, 1.0], height_ratios=[1.05, 1.0], hspace=0.40, wspace=0.26)
    fig.subplots_adjust(top=0.845, bottom=0.095, left=0.06, right=0.975)

    t = trace["t"]
    z = trace["z_true"]
    low_zone = z < 0.60

    c_A = "#B84A14"   # Burnt Orange (diverging single-PnP baseline)
    c_B = "#C47F17"   # Warm Ochre (intermediate EKF2 baseline)
    c_C = "#1B365D"   # Deep Navy (Proposed AM-ESKF + KLT + Chi^2)
    c_ink = "#111827"

    # Top-Left: Full 300s Horizontal Error Time-Series
    ax1 = fig.add_subplot(gs[0, 0])
    clean_ax(ax1)
    ax1.plot(t, trace["eh_A"] * 100.0, color=c_A, lw=1.05, alpha=0.80, label="(A) 기본 단일 ArUco PnP (Baseline)")
    ax1.plot(t, trace["eh_B"] * 100.0, color=c_B, lw=1.35, alpha=0.92, label="(B) 다중 마커 Huber + PX4 EKF2")
    ax1.plot(t, trace["eh_C"] * 100.0, color=c_C, lw=2.0, alpha=0.98, zorder=4, label="(C) 제안 AM-ESKF + KLT 광류 + $\\chi^2$ 게이팅")
    ax1.fill_between(t, 0, 100, where=low_zone, color="#FDF2EC", alpha=0.80, label="저고도 블랙아웃 구간 ($z<0.60\\,$m)")
    ax1.axvspan(62.0, 64.2, color="#E2E8F0", alpha=0.70)
    ax1.axvspan(188.0, 190.0, color="#E2E8F0", alpha=0.70, label="일시 가림 구간 (2.0 s)")
    ax1.set_xlim(0, 300)
    ax1.set_ylim(0, min(85, max(45, float(np.percentile(trace["eh_A"] * 100.0, 99.5)) * 1.15)))
    ax1.set_xlabel("임무 경과 시간 $t$ (s)")
    ax1.set_ylabel("수평 위치 오차 (cm)")
    ax1.set_title("(a) 300초 전 구간 실내 비행 수평 위치 추정 오차 비교 (대표 Trial)", pad=8)
    ax1.legend(loc="upper center", ncol=2, fontsize=8.0)

    # Top-Right: Grouped Bar Chart of P50 / P95 / P99 Horizontal & Low-Alt RMSE
    ax2 = fig.add_subplot(gs[0, 1])
    clean_ax(ax2, grid_axis="y")
    est = metrics["estimators"]
    cats = ["수평 RMSE", "수평 P95", "수평 P99", "수직 RMSE", "저고도(<0.6m)\n수평 RMSE"]
    vals_A = [est["A_Baseline_SinglePnP"][k] for k in ["horiz_rmse_cm", "horiz_p95_cm", "horiz_p99_cm", "vert_rmse_cm", "low_alt_lt06m_horiz_rmse_cm"]]
    vals_B = [est["B_MultiMarker_EKF2"][k] for k in ["horiz_rmse_cm", "horiz_p95_cm", "horiz_p99_cm", "vert_rmse_cm", "low_alt_lt06m_horiz_rmse_cm"]]
    vals_C = [est["C_Proposed_AM_ESKF_Flow"][k] for k in ["horiz_rmse_cm", "horiz_p95_cm", "horiz_p99_cm", "vert_rmse_cm", "low_alt_lt06m_horiz_rmse_cm"]]

    x_pos = np.arange(len(cats))
    w = 0.25
    bA = ax2.bar(x_pos - w, vals_A, width=w, color=c_A, alpha=0.88, label="(A) 기본 단일 PnP")
    bB = ax2.bar(x_pos, vals_B, width=w, color=c_B, alpha=0.88, label="(B) 다중 PnP + EKF2")
    bC = ax2.bar(x_pos + w, vals_C, width=w, color=c_C, alpha=0.96, label="(C) 제안 AM-ESKF + KLT")

    for bars in (bA, bB, bC):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2.0, h + 1.4, f"{h:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=c_ink)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(cats, fontsize=8.8)
    ax2.set_ylabel("오차 (cm)")
    ax2.set_ylim(0, max(vals_A) * 1.22)
    ax2.set_title("(b) 10회 × 300초 몬테카를로 위치 추정 정확도 정량 비교", pad=8)
    ax2.legend(loc="upper left", fontsize=8.1)

    # Bottom-Left: Zoomed Low-Altitude Precision Landing Blackout (t = 265..300s)
    ax3 = fig.add_subplot(gs[1, 0])
    clean_ax(ax3)
    zm = (t >= 265.0) & (t <= 300.0)
    ax3.plot(t[zm], trace["eh_A"][zm] * 100.0, color=c_A, lw=1.7, ls="--", label="(A) 기본 PnP (블랙아웃 발산)")
    ax3.plot(t[zm], trace["eh_B"][zm] * 100.0, color=c_B, lw=1.9, label="(B) EKF2 (IMU 드리프트 누적)")
    ax3.plot(t[zm], trace["eh_C"][zm] * 100.0, color=c_C, lw=2.4, zorder=4, label="(C) 제안 AM-ESKF + OV9281 KLT 광류")
    ax3.axhline(12.0, color=c_ink, lw=1.15, ls=":", label="정밀 착륙 허용 오차 한계 (12 cm)")

    ax3_r = ax3.twinx()
    ax3_r.plot(t[zm], z[zm], color="#5A7D9A", lw=1.4, ls="-.", alpha=0.82, label="비행 고도 $z$ (m)")
    ax3_r.fill_between(t[zm], 0, 0.60, color="#FDF2EC", alpha=0.45, zorder=0)
    ax3_r.set_ylabel("고도 $z$ (m)", color="#5A7D9A")
    ax3_r.set_ylim(0.0, 1.45)
    ax3_r.spines["top"].set_visible(False)
    ax3_r.spines["right"].set_color("#5A7D9A")
    ax3_r.tick_params(axis="y", colors="#5A7D9A")

    ax3.set_xlim(265, 300)
    ax3.set_ylim(0, max(38, float(np.max(trace["eh_B"][zm] * 100.0)) * 1.24))
    ax3.set_xlabel("임무 경과 시간 $t$ (s) — 정밀 착륙 하강 구간")
    ax3.set_ylabel("수평 위치 오차 (cm)")
    ax3.set_title("(c) 저고도($z<0.6\\,$m) 착륙 블랙아웃 구간 드리프트 억제 성능 확대", pad=8)
    surv_C = est["C_Proposed_AM_ESKF_Flow"]["blackout_survival_lt12cm_pct"]
    surv_B = est["B_MultiMarker_EKF2"]["blackout_survival_lt12cm_pct"]
    surv_A = est["A_Baseline_SinglePnP"]["blackout_survival_lt12cm_pct"]
    # Placed cleanly in open top-center pocket (t=277..289s, y=68..95cm) with ZERO overlap on altitude z(t) curve!
    ax3.text(
        0.53, 0.95,
        f"블랙아웃 생존율(<12 cm)\n(A) {surv_A:.1f}%  |  (B) {surv_B:.1f}%  |  (C) {surv_C:.1f}%",
        transform=ax3.transAxes, ha="center", va="top",
        fontsize=8.3, fontweight="bold", color=c_C, zorder=6,
        bbox=dict(boxstyle="square,pad=0.35", facecolor="#EEF2F7", edgecolor=c_C, linewidth=0.9, alpha=0.97),
    )
    ax3.legend(loc="upper left", fontsize=7.6)

    # Bottom-Right: Mahalanobis Chi^2 Innovation Gating Distribution
    ax4 = fig.add_subplot(gs[1, 1])
    clean_ax(ax4)
    d2 = trace["d2_C"]
    valid = np.isfinite(d2)
    log_clean = np.log10(np.clip(d2[valid & (~trace["out_multi"])], 0.05, 5000.0))
    log_out = np.log10(np.clip(d2[valid & trace["out_multi"]], 0.05, 5000.0))
    bins = np.linspace(-1.3, 3.6, 46)
    ax4.hist(log_clean, bins=bins, color="#5A7D9A", alpha=0.78, density=True, label="정상 관측 (Inlier)")
    ax4.hist(log_out, bins=bins, color=c_A, alpha=0.82, density=True, label="IPPE 플립/가림 이상치 (Outlier)")
    ax4.axvline(math.log10(12.838), color=c_ink, lw=2.0, ls="--", label="$\\chi^2_{0.995}(3) = 12.84$ 게이트")
    ax4.set_xticks([-1, 0, 1, 2, 3])
    ax4.set_xticklabels(["$10^{-1}$", "$10^{0}$", "$10^{1}$", "$10^{2}$", "$10^{3}$"])
    ax4.set_xlabel("마할라노비스 혁신 거리 $d_M^2 = \\mathbf{r}^\\top \\mathbf{S}^{-1} \\mathbf{r}$ (log scale)")
    ax4.set_ylabel("로그 공간 확률 밀도")
    ax4.set_title("(d) 마할라노비스 $\\chi^2$ 이상치 게이팅 분리 성능", pad=8)
    g = metrics["chi2_gating"]
    ax4.text(
        0.97, 0.58,
        f"이상치 차단율(Recall): {g['outlier_rejection_recall_pct']:.1f}%\n"
        f"정상 오차단율(FPR): {g['false_rejection_rate_pct']:.2f}%\n"
        f"전체 판별 정확도: {g['overall_gating_accuracy_pct']:.2f}%",
        transform=ax4.transAxes, ha="right", va="top", fontsize=8.3, fontweight="bold", color=c_ink,
        bbox=dict(boxstyle="square,pad=0.35", facecolor="#F8FAFC", edgecolor=c_ink, linewidth=0.85, alpha=0.96),
    )
    ax4.legend(loc="upper right", fontsize=7.9)

    add_header_and_footer(
        fig,
        "AM-ESKF + 소프트웨어 OV9281 KLT 광류 폴백 및 $\\chi^2$ 이상치 게이팅 위치추정 성능 비교",
        "10회 × 300초(총 90,000 비전 프레임) 3D 실내 임무 궤적, 180 Hz IMU + 30 Hz OV9281(HFOV 75°), Rangefinder·Optical Flow 미탑재",
        seed_note=f"Seed={SEED}, n_trials={metrics['n_trials']}",
    )
    save_figure(fig, "fig_20_eskf_localization_ablation.png")


def main() -> None:
    print("=== Running sim01_localization_eskf.py ===")
    rng = np.random.default_rng(SEED)
    df_vis = run_visibility_analysis(rng)
    metrics, trace = run_eskf_benchmark(rng, hfov_nom=75.0, n_trials=10)

    # Extract key visibility highlights into JSON
    v75_t0 = df_vis[(df_vis["hfov_deg"] == 75.0) & (df_vis["tilt_deg"] == 0.0)]
    v75_t15 = df_vis[(df_vis["hfov_deg"] == 75.0) & (df_vis["tilt_deg"] == 15.0)]
    metrics["visibility_highlights_hfov75"] = {
        "blackout_pct_z040_tilt0": round(float(v75_t0.iloc[(v75_t0["altitude_m"] - 0.40).abs().argmin()]["p_blackout_0"] * 100.0), 2),
        "blackout_pct_z060_tilt0": round(float(v75_t0.iloc[(v75_t0["altitude_m"] - 0.60).abs().argmin()]["p_blackout_0"] * 100.0), 2),
        "blackout_pct_z060_tilt15": round(float(v75_t15.iloc[(v75_t15["altitude_m"] - 0.60).abs().argmin()]["p_blackout_0"] * 100.0), 2),
        "multi_lock_pct_z120_tilt15": round(float(v75_t15.iloc[(v75_t15["altitude_m"] - 1.20).abs().argmin()]["p_multi_2plus"] * 100.0), 2),
    }

    save_json(metrics, "sim01_localization_metrics.json")
    plot_fig19_visibility_heatmap(df_vis)
    plot_fig20_eskf_ablation(metrics, trace)

    print("  [SUMMARY sim01]")
    for k, v in metrics["estimators"].items():
        print(f"    {k}: H-RMSE={v['horiz_rmse_cm']}cm, P95={v['horiz_p95_cm']}cm, P99={v['horiz_p99_cm']}cm, V-RMSE={v['vert_rmse_cm']}cm, LowAlt-RMSE={v['low_alt_lt06m_horiz_rmse_cm']}cm, Surv(<12cm)={v['blackout_survival_lt12cm_pct']}%")
    print(f"    Chi2 Gating: Recall={metrics['chi2_gating']['outlier_rejection_recall_pct']}%, FPR={metrics['chi2_gating']['false_rejection_rate_pct']}%")


if __name__ == "__main__":
    main()
