"""M5 Execution Script: TOFSense-M S Mount Sweep (Exp 1), Sensor Count Matrix (Exp 2) & Drop-off/Avoidance Closed-Loop (Exp 3).

Strictly locks M1-M4 calibrated baseline:
  - Unitree B2 measured_620_815 (base_z = 0.5003 m, q_leg = [0, 0.838, -1.676], mj_ray)
  - Helios 5515 optical center 0.7058 m + Frozen 8x horizontal A21 (`scheme_b_8_f1_omni`)
  - Coupled M3/M4 guard (`0.430/0.460/0.480 m`, `0.15` pre-brake + confirm=2)
  - Primary deceleration a = 2.0 m/s^2 (wet limit sensitivity a = 1.5 m/s^2)
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from configs.layouts.ultrasonic_candidates import build_layout_sensors
from controllers.motion_library import generate_motion_library
from geometry.envelope import AxisAlignedBox, cropbox_self_filter
from geometry.raycaster import SceneRaycaster
from geometry.scene_builder import B2SceneBuilder, ObstacleSpec, set_b2_pose
from navigation.local_costmap import LayeredLocalCostmap, UltrasonicLayerMeta
from navigation.local_planner import SimplifiedLocalPlanner
from safety.distance_filter import FilterAlgorithm, SensorSafetyConfig, UltrasonicSafetyFilter
from safety.dropoff_detector import (
    DropOffDetector,
    DropOffDetectorConfig,
    count_criterion_b_effective_rows,
)
from sensors.datatypes import (
    HitEntityType,
    SafetyCommand,
    TofMatrixObservation,
    UltrasonicObservation,
    UltrasonicStatus,
)
from sensors.helios_5515 import Helios5515Config, Helios5515Sensor
from sensors.tofsense_ms import TofSenseMSConfig, TofSenseMSSensor
from sensors.ultrasonic import EchoMode, GroundEchoModel

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
CROPBOX_XMAX_M = 0.490


def _step_down_floor(edge_x: float = 1.45, drop_m: float = 0.15, edge_y_only: Optional[float] = None) -> List[ObstacleSpec]:
    """Build finite MuJoCo upper terrace + lower floor for drop-off scenarios."""
    if edge_y_only is not None:
        # Lateral step along +Y at y = edge_y_only
        return [
            ObstacleSpec("floor_upper", "box", (0.0, edge_y_only - 5.0, -0.50), (6.0, 5.0, 0.50)),
            ObstacleSpec("floor_lower", "box", (0.0, edge_y_only + 5.0, -0.50 - drop_m), (6.0, 5.0, 0.50), rgba=(0.12, 0.14, 0.18, 1.0)),
        ]
    if edge_x >= 0.0:
        return [
            ObstacleSpec("floor_upper", "box", (edge_x - 5.0, 0.0, -0.50), (5.0, 5.0, 0.50)),
            ObstacleSpec("floor_lower", "box", (edge_x + 5.0, 0.0, -0.50 - drop_m), (5.0, 5.0, 0.50), rgba=(0.12, 0.14, 0.18, 1.0)),
        ]
    # Rear step-down along -X at x = edge_x
    return [
        ObstacleSpec("floor_upper", "box", (edge_x + 5.0, 0.0, -0.50), (5.0, 5.0, 0.50)),
        ObstacleSpec("floor_lower", "box", (edge_x - 5.0, 0.0, -0.50 - drop_m), (5.0, 5.0, 0.50), rgba=(0.12, 0.14, 0.18, 1.0)),
    ]


def _angled_corner_cliff_floor(x_center: float = 0.80, angle_deg: float = 30.0, drop_m: float = 0.30, y_shoulder: float = 0.24) -> List[ObstacleSpec]:
    """Build a 30-deg angled corner drop-off along front-left shoulder (y >= y_shoulder) starting at x_center.

    Right walkway (y <= y_shoulder) continues flat to x=+3.0 m, while the left bay cuts diagonally at
    angle_deg starting from (x_center, y_shoulder) -> (x_center - tan(angle)*(y-y_shoulder), y).
    """
    hx, hy = 4.0, 4.0
    ang = np.deg2rad(angle_deg)
    nx, ny = float(np.cos(ang)), float(np.sin(ang))
    cx = x_center - hx * nx
    cy = y_shoulder - hx * ny
    return [
        ObstacleSpec("floor_lower", "box", (0.0, 0.0, -0.50 - drop_m), (8.0, 8.0, 0.50), rgba=(0.12, 0.14, 0.18, 1.0)),
        ObstacleSpec("floor_upper_right", "box", (-1.0, (y_shoulder - 5.0) / 2.0, -0.50), (4.0, (5.0 + y_shoulder) / 2.0, 0.50)),
        ObstacleSpec("floor_upper_angled", "box", (cx, cy, -0.50), (hx, hy, 0.50), rpy_deg=(0.0, 0.0, angle_deg)),
    ]


def _down_ramp_floor(ramp_start_x: float = 0.55, ramp_deg: float = 10.0) -> List[ObstacleSpec]:
    """Continuous smooth downward ramp joining flat z=0 upper platform at x=ramp_start_x."""
    half_len = 4.0
    ang = np.deg2rad(ramp_deg)
    return [
        ObstacleSpec("floor_upper", "box", (ramp_start_x - 5.0, 0.0, -0.50), (5.0, 5.0, 0.50)),
        ObstacleSpec(
            "floor_ramp",
            "box",
            (ramp_start_x + half_len * np.cos(ang) - 0.05 * np.sin(ang), 0.0, -half_len * np.sin(ang) - 0.05 * np.cos(ang)),
            (half_len, 5.0, 0.05),
            rpy_deg=(0.0, ramp_deg, 0.0),
            rgba=(0.20, 0.28, 0.24, 1.0),
        ),
    ]


def _rear_angled_corner_cliff_floor(
    x_center: float = -0.85,
    angle_deg: float = 30.0,
    drop_m: float = 0.30,
    y_shoulder: float = 0.24,
) -> List[ObstacleSpec]:
    """30-deg angled rear-left shoulder drop-off (tests rear 1x center blind corner vs rear splayed 2x)."""
    hx, hy = 4.0, 4.0
    a_r = np.deg2rad(-angle_deg)
    cx = x_center + hx * float(np.cos(a_r))
    cy = y_shoulder + hx * float(np.sin(a_r))
    return [
        ObstacleSpec("floor_lower", "box", (0.0, 0.0, -0.50 - drop_m), (8.0, 8.0, 0.50), rgba=(0.12, 0.14, 0.18, 1.0)),
        ObstacleSpec("floor_upper_right", "box", (1.0, (y_shoulder - 5.0) / 2.0, -0.50), (4.0, (5.0 + y_shoulder) / 2.0, 0.50)),
        ObstacleSpec("floor_upper_angled", "box", (cx, cy, -0.50), (hx, hy, 0.50), rpy_deg=(0.0, 0.0, -angle_deg)),
    ]


def _rear_left_yaw_bay_floor(
    x_cut: float = -0.15,
    y_cut: float = 0.285,
    drop_m: float = 0.30,
) -> List[ObstacleSpec]:
    """L-shaped rear-left bay drop-off (y >= y_cut for x <= x_cut) right outside standing RL foot (y=0.25)."""
    return [
        ObstacleSpec("floor_lower", "box", (0.0, 0.0, -0.50 - drop_m), (8.0, 8.0, 0.50), rgba=(0.12, 0.14, 0.18, 1.0)),
        ObstacleSpec("floor_upper_right", "box", (0.0, (y_cut - 5.0) / 2.0, -0.50), (5.0, (5.0 + y_cut) / 2.0, 0.50)),
        ObstacleSpec(
            "floor_upper_front",
            "box",
            ((x_cut + 5.0) / 2.0, (y_cut + 5.0) / 2.0, -0.50),
            ((5.0 - x_cut) / 2.0, (5.0 - y_cut) / 2.0, 0.50),
        ),
    ]


def _check_footprint_fell_off(
    robot_xy: np.ndarray,
    robot_yaw: float,
    floor_segments: Sequence[ObstacleSpec],
    rc: SceneRaycaster,
) -> bool:
    """Check true floor terrain support beneath all 4 outer support feet (corners +-0.33, +-0.25) without robot self-hit."""
    del rc
    if not floor_segments:
        return False
    has_ramp = any(fs.name == "floor_ramp" for fs in floor_segments)
    c, s = float(np.cos(robot_yaw)), float(np.sin(robot_yaw))
    foot_pts_b = [(0.33, 0.25), (0.33, -0.25), (-0.33, 0.25), (-0.33, -0.25)]
    dir_w = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    for fx, fy in foot_pts_b:
        wx = float(robot_xy[0]) + c * fx - s * fy
        wy = float(robot_xy[1]) + s * fx + c * fy
        best_z: Optional[float] = None
        for seg in floor_segments:
            sx, sy, sz = seg.pos_world
            hx, hy, hz = seg.size
            R = Rotation.from_euler("xyz", seg.rpy_deg, degrees=True).as_matrix()
            p0_l = R.T @ (np.array([wx, wy, 1.0], dtype=np.float64) - np.array([sx, sy, sz], dtype=np.float64))
            dir_l = R.T @ dir_w
            tmin, tmax, hit = -1e9, 1e9, True
            for ax, bnd in enumerate((hx, hy, hz)):
                if abs(dir_l[ax]) < 1e-12:
                    if abs(p0_l[ax]) > bnd:
                        hit = False
                        break
                else:
                    t1 = (-bnd - p0_l[ax]) / dir_l[ax]
                    t2 = (bnd - p0_l[ax]) / dir_l[ax]
                    tmin = max(tmin, min(t1, t2))
                    tmax = min(tmax, max(t1, t2))
            if hit and tmax >= tmin and tmax >= 0.0:
                z_hit = 1.0 - (tmin if tmin >= 0.0 else tmax)
                if best_z is None or z_hit > best_z:
                    best_z = z_hit
        if best_z is None or (not has_ramp and best_z <= -0.12):
            return True
    return False


def _probe_max_cliff_detect_dist_from_cropbox(
    builder: B2SceneBuilder,
    tof_cfg: TofSenseMSConfig,
    q_stand: np.ndarray,
    standing_z: float,
    drop_m: float = 0.30,
) -> float:
    """Slide a cliff edge backward toward standing B2 under 100 klx to find earliest stable detection distance."""
    sensor = TofSenseMSSensor(tof_cfg, rng_seed=77)
    bp = np.array([0.0, 0.0, standing_z])
    bq = np.array([1.0, 0.0, 0.0, 0.0])
    # Sweep edge distance from 1.25m down to 0.65m ahead of base_link (i.e. 76cm down to 16cm ahead of CropBox +0.49m)
    for edge_x in np.arange(1.25, 0.63, -0.02):
        m = builder.build_model(
            floor_segments=_step_down_floor(edge_x=float(edge_x), drop_m=drop_m),
            remove_stock_unitree_lidar=True,
            cage_variant="measured_620_815",
        )
        d = mujoco.MjData(m)
        set_b2_pose(m, d, bp, bq, q_stand)
        rc = SceneRaycaster(m, d, mesh_mode="visual", include_glass=True)
        det = DropOffDetector(DropOffDetectorConfig(standing_base_z_m=standing_z, confirm_frames=1))
        obs, _ = sensor.measure(rc, bp, bq, add_noise=False, ambient_lux_override=100000)
        res = det.update(0.0, [obs])
        if res.cliff_detected_raw:
            return round(float((edge_x - CROPBOX_XMAX_M) * 100.0), 1)
    return 0.0


def run_experiment1_mount_sweep(
    b2_cfg: dict,
    helios_cfg: dict,
    tof_yaml: dict,
    walk_frames_dict: dict,
    builder: B2SceneBuilder,
) -> Tuple[List[dict], dict]:
    """Experiment 1: 3 mount heights x 5 pitch angles x 3 lux + Helios occlusion + 9-motion leg check."""
    print("[M5 Exp 1/3] Sweeping TOFSense-M S (3 heights x 5 pitches x 3 lux) + Helios & 9-motion leg audit...")
    real_pose = b2_cfg["audited_geometry_m"]["measured_real_b2_pose"]
    standing_z = float(real_pose["base_z_above_ground_m"])
    q_stand = np.array(real_pose["q_leg_rad"] * 4, dtype=np.float64)
    bp = np.array([0.0, 0.0, standing_z])
    bq = np.array([1.0, 0.0, 0.0, 0.0])

    # Baseline Helios 5515 on clean floor (measure zero occlusion vs housing mounted)
    h_cfg = Helios5515Config.from_yaml_dict(helios_cfg, "measured_b2_real_cage", azimuth_step_deg=1.0)
    h_sensor = Helios5515Sensor(h_cfg)
    m_clean = builder.build_model(remove_stock_unitree_lidar=True, cage_variant="measured_620_815")
    d_clean = mujoco.MjData(m_clean)
    set_b2_pose(m_clean, d_clean, bp, bq, q_stand)
    rc_clean = SceneRaycaster(m_clean, d_clean, mesh_mode="visual", include_glass=False)
    _, diag_h_clean = h_sensor.scan(rc_clean, bp, bq, cutoff_m=5.0)
    fwd_mask_h = np.abs(((diag_h_clean["azimuths_rad"] + np.pi) % (2 * np.pi)) - np.pi) <= np.deg2rad(25.0)
    clean_self_fwd = int(np.sum(fwd_mask_h & (diag_h_clean["hit_types"] == HitEntityType.ROBOT_TRUNK.value)))

    # Flat empty floor + 0.25m low obstacle probe scene
    m_flat = builder.build_model(remove_stock_unitree_lidar=True, cage_variant="measured_620_815")
    d_flat = mujoco.MjData(m_flat)
    set_b2_pose(m_flat, d_flat, bp, bq, q_stand)
    rc_flat = SceneRaycaster(m_flat, d_flat, mesh_mode="visual", include_glass=True)

    # Low obstacle 0.25m high placed 0.25m ahead of CropBox (+0.49 -> front face at 0.74m -> center at 0.80m)
    m_low = builder.build_model(
        obstacles=[ObstacleSpec("obs_low25", "box", (0.80, 0.0, 0.125), (0.06, 0.25, 0.125))],
        remove_stock_unitree_lidar=True,
        cage_variant="measured_620_815",
    )
    d_low = mujoco.MjData(m_low)
    set_b2_pose(m_low, d_low, bp, bq, q_stand)
    rc_low = SceneRaycaster(m_low, d_low, mesh_mode="visual", include_glass=True)

    locomotion_keys = [k for k in walk_frames_dict.keys() if k != "lie_down_and_stand_up"]
    heights = tof_yaml["experiment1_grid"]["mount_heights_base_z_m"]
    pitches = [float(p) for p in tof_yaml["experiment1_grid"]["pitch_deg_candidates"]]

    rows_out: List[dict] = []
    for h_spec in heights:
        z_m = float(h_spec["mount_z_m"])
        x_m = float(h_spec["mount_x_m"])
        h_label = str(h_spec["label"])

        # Helios 5515 occlusion audit once per height (module housing 36 x 13 x 8.3 mm)
        m_hcheck = builder.build_model(
            obstacles=[
                ObstacleSpec(
                    "obs_tof_housing", "box", (x_m, 0.0, standing_z + z_m), (0.008, 0.018, 0.007)
                )
            ],
            remove_stock_unitree_lidar=True,
            cage_variant="measured_620_815",
        )
        d_hc = mujoco.MjData(m_hcheck)
        set_b2_pose(m_hcheck, d_hc, bp, bq, q_stand)
        rc_hc = SceneRaycaster(m_hcheck, d_hc, mesh_mode="visual", include_glass=False)
        _, diag_hc = h_sensor.scan(rc_hc, bp, bq, cutoff_m=5.0)
        occ_fwd = int(
            np.sum(
                fwd_mask_h
                & (diag_hc["hit_body_names"] == "obs_tof_housing")
            )
        )
        helios_occ_pct = round(100.0 * occ_fwd / max(1, int(np.sum(fwd_mask_h))), 2)

        for p_deg in pitches:
            cfg = TofSenseMSConfig(
                sensor_id="TOF_F_C",
                mount_xyz_m=np.array([x_m, 0.0, z_m], dtype=np.float64),
                yaw_deg=0.0,
                pitch_up_deg=p_deg,
                rows=8,
                cols=8,
                ambient_lux=100000,
            )
            sensor = TofSenseMSSensor(cfg, rng_seed=42)

            # Lux sweeps (600 / 60k / 100k) on flat ground
            valid_rows_by_lux = {}
            x_near_cm = 999.0
            x_far_100k_cm = 0.0
            for lx in (600, 60000, 100000):
                obs, _ = sensor.measure(rc_flat, bp, bq, add_noise=False, ambient_lux_override=lx)
                row_valid = np.sum(obs.valid_mask, axis=1) >= 4
                valid_rows_by_lux[lx] = int(np.sum(row_valid))
                if lx == 100000 and np.any(obs.valid_mask):
                    pts_b = cfg.mount_xyz_m[None, None, :] + obs.ranges_m[:, :, None] * sensor.zone_dirs_base
                    vx = pts_b[obs.valid_mask, 0]
                    x_near_cm = round(float((vx.min() - CROPBOX_XMAX_M) * 100.0), 1)
                    x_far_100k_cm = round(float((vx.max() - CROPBOX_XMAX_M) * 100.0), 1)

            # Criterion B analytical rows (12 deg downslope < 1.05m @ 100 klx) nominal + worst-case -8 deg nose-up sway
            crit_b_nom, _ = count_criterion_b_effective_rows(z_m, standing_z, p_deg, rows=8, max_range_m=1.20, sway_pitch_up_deg=0.0)
            crit_b_sway8, _ = count_criterion_b_effective_rows(z_m, standing_z, p_deg, rows=8, max_range_m=1.20, sway_pitch_up_deg=8.0)

            # Cliff step-30cm furthest detect distance under 100 klx outside CropBox
            cliff30_det_cm = _probe_max_cliff_detect_dist_from_cropbox(builder, cfg, q_stand, standing_z, drop_m=0.30)

            # Low 0.25m obstacle rows hit (600 lx)
            obs_low, diag_low = sensor.measure(rc_low, bp, bq, add_noise=False, ambient_lux_override=600)
            low_obs_zones = int(diag_low["obstacle_zones"])

            # 9-motion leg self-occlusion audit (+ lie_down separately)
            max_loco_leg_pct = 0.0
            for mk in locomotion_keys:
                for fr in walk_frames_dict[mk][::3]:  # 8 evenly spaced frames across cycle
                    set_b2_pose(m_flat, d_flat, fr.base_pos_world, fr.base_quat_wxyz, fr.leg_joints_12)
                    _, dl = sensor.measure(rc_flat, fr.base_pos_world, fr.base_quat_wxyz, add_noise=False, ambient_lux_override=600)
                    max_loco_leg_pct = max(max_loco_leg_pct, float(dl["leg_hit_zone_ratio"]) * 100.0)

            lie_self_pct = 0.0
            lie_ground_clear_cm = round((0.158 + z_m) * 100.0, 1)
            for fr in walk_frames_dict["lie_down_and_stand_up"][11:14]:
                set_b2_pose(m_flat, d_flat, fr.base_pos_world, fr.base_quat_wxyz, fr.leg_joints_12)
                _, dl = sensor.measure(rc_flat, fr.base_pos_world, fr.base_quat_wxyz, add_noise=False, ambient_lux_override=600)
                lie_self_pct = max(lie_self_pct, float(dl["self_hit_zone_ratio"]) * 100.0)

            feasible = (
                helios_occ_pct == 0.0
                and max_loco_leg_pct == 0.0
                and valid_rows_by_lux[100000] >= 5
                and crit_b_sway8 >= 1
                and x_near_cm < 30.0
                and cliff30_det_cm >= 40.0
                and lie_ground_clear_cm >= 15.0
            )
            rows_out.append(
                {
                    "height_label": h_label,
                    "mount_x_m": x_m,
                    "mount_z_m": z_m,
                    "pitch_up_deg": p_deg,
                    "helios_fwd_occ_pct": helios_occ_pct,
                    "helios_occ_rays": occ_fwd,
                    "max_loco_leg_occ_pct": round(max_loco_leg_pct, 2),
                    "lie_ground_clear_cm": lie_ground_clear_cm,
                    "lie_self_occ_pct": round(lie_self_pct, 1),
                    "valid_rows_600lx": valid_rows_by_lux[600],
                    "valid_rows_60klx": valid_rows_by_lux[60000],
                    "valid_rows_100klx": valid_rows_by_lux[100000],
                    "crit_b_rows_100klx_nom": crit_b_nom,
                    "crit_b_rows_100klx_sway8": crit_b_sway8,
                    "foot_blind_gap_cm": x_near_cm,
                    "far_reach_100klx_cm": x_far_100k_cm,
                    "cliff30_100klx_det_cm": cliff30_det_cm,
                    "low_obs25_hit_zones": low_obs_zones,
                    "sweet_spot_pass": feasible,
                }
            )

    # Check 4x4 @ 60 Hz sensitivity at z=+0.08 m across pitches
    mode4_rows = []
    for p_deg in (-25.0, -30.0, -35.0, -40.0):
        cb4_nom, min_dx4 = count_criterion_b_effective_rows(0.08, standing_z, p_deg, rows=4, max_range_m=1.20, sway_pitch_up_deg=0.0)
        cb4_sway, _ = count_criterion_b_effective_rows(0.08, standing_z, p_deg, rows=4, max_range_m=1.20, sway_pitch_up_deg=8.0)
        cfg4 = TofSenseMSConfig("TOF_4x4", np.array([0.438, 0.0, 0.08]), pitch_up_deg=p_deg, rows=4, cols=4, ambient_lux=100000)
        s4 = TofSenseMSSensor(cfg4, rng_seed=42)
        o4, _ = s4.measure(rc_flat, bp, bq, add_noise=False, ambient_lux_override=100000)
        mode4_rows.append(
            {
                "mount_z_m": 0.08,
                "pitch_up_deg": p_deg,
                "valid_rows_100klx_out_of_4": int(np.sum(np.sum(o4.valid_mask, axis=1) >= 2)),
                "crit_b_rows_4x4_nom": cb4_nom,
                "crit_b_rows_4x4_sway8": cb4_sway,
                "foot_blind_gap_cm": round((min_dx4 + 0.438 - CROPBOX_XMAX_M) * 100.0, 1),
            }
        )

    # Pick optimal feasible (z, pitch) with preference: valid_rows_100klx, crit_b_sway8, low_obs25_hit_zones
    feasible_list = [r for r in rows_out if r["sweet_spot_pass"]]
    if feasible_list:
        best = max(feasible_list, key=lambda r: (r["crit_b_rows_100klx_sway8"], r["valid_rows_100klx"], r["low_obs25_hit_zones"], -r["foot_blind_gap_cm"]))
    else:
        best = min(rows_out, key=lambda r: abs(r["mount_z_m"] - 0.08) + 0.05 * abs(r["pitch_up_deg"] + 35.0))

    # Also verify all candidate positions for T2/T3/T4a/T4b have 0.0% locomotion leg self-occlusion
    candidate_mounts = [
        ("TOF_F_C", [best["mount_x_m"], 0.0, best["mount_z_m"]], 0.0, best["pitch_up_deg"]),
        ("TOF_FL_splay", [0.425, 0.095, best["mount_z_m"]], 20.0, best["pitch_up_deg"]),
        ("TOF_FR_splay", [0.425, -0.095, best["mount_z_m"]], -20.0, best["pitch_up_deg"]),
        ("TOF_RB_C", [-0.435, 0.0, max(0.080, best["mount_z_m"])], 180.0, -35.0),
        ("TOF_L_side", [0.050, 0.160, max(0.080, best["mount_z_m"])], 90.0, best["pitch_up_deg"]),
        ("TOF_R_side", [0.050, -0.160, max(0.080, best["mount_z_m"])], -90.0, best["pitch_up_deg"]),
    ]
    multi_mount_audit = {}
    for sid, xyz, yaw_d, pit_d in candidate_mounts:
        s_m = TofSenseMSSensor(TofSenseMSConfig(sid, np.array(xyz), yaw_deg=yaw_d, pitch_up_deg=pit_d, ambient_lux=600))
        max_leg = 0.0
        for mk in locomotion_keys:
            for fr in walk_frames_dict[mk][::3]:
                set_b2_pose(m_flat, d_flat, fr.base_pos_world, fr.base_quat_wxyz, fr.leg_joints_12)
                _, dl = s_m.measure(rc_flat, fr.base_pos_world, fr.base_quat_wxyz, add_noise=False)
                max_leg = max(max_leg, float(dl["leg_hit_zone_ratio"]) * 100.0)
        multi_mount_audit[sid] = {"xyz": xyz, "yaw_deg": yaw_d, "pitch_up_deg": pit_d, "max_loco_leg_occ_pct": round(max_leg, 2)}

    return rows_out, {
        "best_single_mount": best,
        "mode_4x4_60hz_sweep": mode4_rows,
        "multi_mount_9motion_leg_audit": multi_mount_audit,
    }


def _eval_rear_tof_pair(
    m_clean: mujoco.MjModel,
    d_clean: mujoco.MjData,
    rc_clean: SceneRaycaster,
    walk_frames_dict: dict,
    locomotion_keys: Sequence[str],
    standing_z: float,
    mx: float,
    y_left: float,
    y_right: float,
    mz: float,
    sp_d: float,
    pitch_d: float,
) -> dict:
    """Evaluate Criterion B, 9-motion leg occlusion, self-filtered false triggers, and rear wedge coverage."""
    cb_nom, dx_nom = count_criterion_b_effective_rows(mz, standing_z, pitch_d, 8, 45.0, 1.20, 0.15, sway_pitch_up_deg=0.0)
    cb_sw8, _ = count_criterion_b_effective_rows(mz, standing_z, pitch_d, 8, 45.0, 1.20, 0.15, sway_pitch_up_deg=8.0)
    knee_gap_cm = round((-0.6939 - (mx - dx_nom)) * 100.0, 1)
    dx_r7 = (standing_z + mz) / max(1e-6, float(np.tan(np.deg2rad(-pitch_d + 19.6875))))
    x_row7_m = round(mx - dx_r7, 3)

    ts_l = TofSenseMSSensor(TofSenseMSConfig("TOF_RL", np.array([mx, y_left, mz]), yaw_deg=180.0 - sp_d, pitch_up_deg=pitch_d))
    ts_r = TofSenseMSSensor(TofSenseMSConfig("TOF_RR", np.array([mx, y_right, mz]), yaw_deg=180.0 + sp_d, pitch_up_deg=pitch_d))
    det = DropOffDetector(DropOffDetectorConfig(standing_base_z_m=standing_z, confirm_frames=1))
    max_leg_occ = 0.0
    worst_motion = ""
    filt_false_cliff = 0
    filt_false_obs = 0
    for mk in locomotion_keys:
        det.reset()
        for fr in walk_frames_dict[mk][::3]:
            set_b2_pose(m_clean, d_clean, fr.base_pos_world, fr.base_quat_wxyz, fr.leg_joints_12)
            ol, dl = ts_l.measure(rc_clean, fr.base_pos_world, fr.base_quat_wxyz, timestamp_s=fr.t_s, add_noise=False)
            or_, dr = ts_r.measure(rc_clean, fr.base_pos_world, fr.base_quat_wxyz, timestamp_s=fr.t_s, add_noise=False)
            occ_p = max(float(dl["leg_hit_zone_ratio"]), float(dr["leg_hit_zone_ratio"])) * 100.0
            if occ_p > max_leg_occ:
                max_leg_occ = occ_p
                worst_motion = mk
            roll_d, pitch_d_imu, _ = Rotation.from_quat(
                [fr.base_quat_wxyz[1], fr.base_quat_wxyz[2], fr.base_quat_wxyz[3], fr.base_quat_wxyz[0]]
            ).as_euler("xyz", degrees=True)
            res = det.update(
                fr.t_s,
                [ol, or_],
                imu_roll_deg=float(roll_d),
                imu_pitch_deg=float(pitch_d_imu),
                base_z_m=float(fr.base_pos_world[2]),
            )
            if res.cliff_detected_raw:
                filt_false_cliff += 1
            if len(res.obstacle_points_base) > 0:
                filt_false_obs += 1

    az_min = 180.0 - sp_d - 22.5
    az_max = 180.0 - sp_d + 22.5
    covers_pillars = (az_min <= 141.4) and (az_max >= 154.8)
    overlap_180_deg = round(max(0.0, 2.0 * (az_max - 180.0)), 1)
    return {
        "cb_nom": cb_nom,
        "cb_sw8": cb_sw8,
        "knee_gap_cm": knee_gap_cm,
        "x_row7_m": x_row7_m,
        "max_leg_occ": round(max_leg_occ, 2),
        "worst_motion": worst_motion,
        "filt_false_cliff": filt_false_cliff,
        "filt_false_obs": filt_false_obs,
        "covers_pillars": covers_pillars,
        "overlap_180_deg": overlap_180_deg,
    }


def run_experiment1b_rear_splay_sweep(
    b2_cfg: dict,
    helios_cfg: dict,
    tof_yaml: dict,
    walk_frames_dict: dict,
    builder: B2SceneBuilder,
) -> Tuple[List[dict], dict]:
    """Exp 1b (T5): Rear 2x ToF mount interference/cross-splay x yaw x pitch sweep + rear 1x control."""
    print("[M5 Exp 1b/3] Sweeping Rear 2x TOFSense-M S (4 mounts x 4 splays x 3 pitches) + Helios rear & 9-motion audit...")
    real_pose = b2_cfg["audited_geometry_m"]["measured_real_b2_pose"]
    standing_z = float(real_pose["base_z_above_ground_m"])
    q_stand = np.array(real_pose["q_leg_rad"] * 4, dtype=np.float64)
    bp = np.array([0.0, 0.0, standing_z])
    bq = np.array([1.0, 0.0, 0.0, 0.0])

    h_sensor = Helios5515Sensor(Helios5515Config.from_yaml_dict(helios_cfg, "measured_b2_real_cage", azimuth_step_deg=1.0))
    m_clean = builder.build_model(remove_stock_unitree_lidar=True, cage_variant="measured_620_815")
    d_clean = mujoco.MjData(m_clean)
    set_b2_pose(m_clean, d_clean, bp, bq, q_stand)
    rc_clean = SceneRaycaster(m_clean, d_clean, mesh_mode="visual", include_glass=False)
    _, diag_h_base = h_sensor.scan(rc_clean, bp, bq, cutoff_m=5.0)
    rear_sector = np.abs(((diag_h_base["azimuths_rad"] - np.pi + np.pi) % (2.0 * np.pi)) - np.pi) <= np.deg2rad(60.0)
    usable_rear = rear_sector & ((diag_h_base["hit_types"] == HitEntityType.GROUND.value) | (diag_h_base["hit_types"] == HitEntityType.NONE.value))
    n_usable_rear = max(1, int(np.sum(usable_rear)))

    locomotion_keys = [k for k in walk_frames_dict.keys() if k != "lie_down_and_stand_up"]
    rear_grid = tof_yaml["experiment1_rear_splay_grid"]
    mount_specs = rear_grid["mount_candidates_base_link_m"]
    splays = [float(s) for s in rear_grid["splay_deg_candidates"]]
    pitches = [float(p) for p in rear_grid["pitch_deg_candidates"]]

    rows_out: List[dict] = []
    for m_spec in mount_specs:
        mlabel = str(m_spec["label"])
        mx, my, mz = [float(v) for v in m_spec["mount_xyz_m"]]
        is_cross = bool(m_spec.get("is_cross_splay", False))
        abs_y = abs(my)
        y_left = -abs_y if is_cross else abs_y
        y_right = abs_y if is_cross else -abs_y

        # Check Helios 5515 usable rear ray occlusion caused by rear housings (35.8 x 13.3 x 8.3 mm)
        m_hc = builder.build_model(
            obstacles=[
                ObstacleSpec("obs_rtof_0", "box", (mx, y_left, standing_z + mz), (0.008, 0.018, 0.007)),
                ObstacleSpec("obs_rtof_1", "box", (mx, y_right, standing_z + mz), (0.008, 0.018, 0.007)),
            ],
            remove_stock_unitree_lidar=True,
            cage_variant="measured_620_815",
        )
        d_hc = mujoco.MjData(m_hc)
        set_b2_pose(m_hc, d_hc, bp, bq, q_stand)
        rc_hc = SceneRaycaster(m_hc, d_hc, mesh_mode="visual", include_glass=False)
        _, dh_c = h_sensor.scan(rc_hc, bp, bq, cutoff_m=5.0)
        occ_rays = int(np.sum(usable_rear & np.isin(dh_c["hit_body_names"], ["obs_rtof_0", "obs_rtof_1"])))
        helios_rear_occ_pct = round(100.0 * occ_rays / n_usable_rear, 2)

        for pitch_d in pitches:
            for sp_d in splays:
                ev = _eval_rear_tof_pair(
                    m_clean, d_clean, rc_clean, walk_frames_dict, locomotion_keys,
                    standing_z, mx, y_left, y_right, mz, sp_d, pitch_d,
                )
                t5_pass = (
                    helios_rear_occ_pct == 0.0
                    and ev["cb_sw8"] >= 2
                    and ev["covers_pillars"]
                    and ev["overlap_180_deg"] > 0.0
                    and ev["filt_false_cliff"] == 0
                    and ev["filt_false_obs"] == 0
                    and ev["max_leg_occ"] < 10.0
                )
                rows_out.append(
                    {
                        "mount_label": mlabel,
                        "is_cross_splay": is_cross,
                        "mount_x_m": mx,
                        "mount_y_left_m": y_left,
                        "mount_z_m": mz,
                        "splay_deg": sp_d,
                        "pitch_up_deg": pitch_d,
                        "helios_rear_occ_pct": helios_rear_occ_pct,
                        "helios_rear_occ_rays": occ_rays,
                        "raw_loco_leg_occ_pct": ev["max_leg_occ"],
                        "worst_leg_motion": ev["worst_motion"],
                        "filtered_false_cliff_frames": ev["filt_false_cliff"],
                        "filtered_false_obs_frames": ev["filt_false_obs"],
                        "crit_b_100klx_nom": ev["cb_nom"],
                        "crit_b_100klx_sway8": ev["cb_sw8"],
                        "rear_knee_blind_gap_cm": ev["knee_gap_cm"],
                        "x_row7_m": ev["x_row7_m"],
                        "covers_pillar_wedges": ev["covers_pillars"],
                        "center_180_overlap_deg": ev["overlap_180_deg"],
                        "t5_sweet_spot_pass": t5_pass,
                    }
                )

    # Also measure single rear-center control T_R1 ([-0.435, 0.0, 0.080], yaw=180°, pitch=-35°)
    tr1_sensor = TofSenseMSSensor(TofSenseMSConfig("TOF_RB_C", np.array([-0.435, 0.0, 0.080]), yaw_deg=180.0, pitch_up_deg=-35.0))
    tr1_occ = 0.0
    for mk in locomotion_keys:
        for fr in walk_frames_dict[mk][::3]:
            set_b2_pose(m_clean, d_clean, fr.base_pos_world, fr.base_quat_wxyz, fr.leg_joints_12)
            _, dl = tr1_sensor.measure(rc_clean, fr.base_pos_world, fr.base_quat_wxyz, add_noise=False)
            tr1_occ = max(tr1_occ, float(dl["leg_hit_zone_ratio"]) * 100.0)

    feasible_t5 = [r for r in rows_out if r["t5_sweet_spot_pass"]]
    best_t5 = min(
        feasible_t5,
        key=lambda r: (r["raw_loco_leg_occ_pct"], -r["center_180_overlap_deg"], abs(r["splay_deg"] - 18.0)),
    ) if feasible_t5 else min(rows_out, key=lambda r: r["raw_loco_leg_occ_pct"])
    return rows_out, {
        "best_t5_rear_splay": best_t5,
        "tr1_rear_center_control": {
            "xyz": [-0.435, 0.0, 0.080],
            "yaw_deg": 180.0,
            "pitch_up_deg": -35.0,
            "raw_loco_leg_occ_pct": round(tr1_occ, 2),
            "fov_span_deg": [157.5, 202.5],
            "covers_pillar_wedges": False,
        },
    }


def run_experiment1c_t5_tolerance_and_coexistence(
    b2_cfg: dict,
    helios_cfg: dict,
    walk_frames_dict: dict,
    builder: B2SceneBuilder,
) -> Tuple[List[dict], dict]:
    """Exp 1c (T5): Coexistence check (RC1/RC2 +0.088m vs T5 +0.065m) & Z/Pitch/Yaw tolerance bands."""
    print("[M5 Exp 1c/3] Checking RC1/RC2 vs T5 (+0.065m) coexistence & Z/Pitch/Yaw tolerance bands...")
    real_pose = b2_cfg["audited_geometry_m"]["measured_real_b2_pose"]
    standing_z = float(real_pose["base_z_above_ground_m"])
    q_stand = np.array(real_pose["q_leg_rad"] * 4, dtype=np.float64)
    bp = np.array([0.0, 0.0, standing_z])
    bq = np.array([1.0, 0.0, 0.0, 0.0])

    # 1. Mutual coexistence check in MuJoCo: RC1/RC2 (z=+0.088m) + T5 (-23mm -> z=+0.065m, 14mm bracket envelope)
    m_coex = builder.build_model(
        obstacles=[
            ObstacleSpec("obs_rc1_l", "box", (-0.432,  0.055, standing_z + 0.088), (0.010, 0.012, 0.011)),
            ObstacleSpec("obs_rc2_r", "box", (-0.432, -0.055, standing_z + 0.088), (0.010, 0.012, 0.011)),
            ObstacleSpec("obs_tof_rl", "box", (-0.4265, -0.055, standing_z + 0.065), (0.008, 0.018, 0.007)),
            ObstacleSpec("obs_tof_rr", "box", (-0.4265,  0.055, standing_z + 0.065), (0.008, 0.018, 0.007)),
        ],
        remove_stock_unitree_lidar=True,
        cage_variant="measured_620_815",
    )
    d_coex = mujoco.MjData(m_coex)
    set_b2_pose(m_coex, d_coex, bp, bq, q_stand)
    rc_coex = SceneRaycaster(m_coex, d_coex, mesh_mode="visual", include_glass=False)
    t5_rl = TofSenseMSSensor(TofSenseMSConfig("TOF_RL_cross", np.array([-0.435, -0.055, 0.065]), yaw_deg=162.0, pitch_up_deg=-40.0))
    t5_rr = TofSenseMSSensor(TofSenseMSConfig("TOF_RR_cross", np.array([-0.435,  0.055, 0.065]), yaw_deg=198.0, pitch_up_deg=-40.0))
    tof_mutual_hits = 0
    for ts in (t5_rl, t5_rr):
        _, dm = ts.measure(rc_coex, bp, bq, add_noise=False)
        tof_mutual_hits += int(np.sum(dm["subray_hit_types"] == HitEntityType.OBSTACLE.value))

    us_list = build_layout_sensors(
        "scheme_b_8_f1_omni", "A21_Frozen_8x", 50.0, 70.0, roll_deg=90.0, mount_z_m=-0.06, pitch_up_deg=-5.0,
        min_range_m=0.03, max_range_m=5.0, echo_mode=EchoMode.NEAREST_VALID,
        ground_echo_model=GroundEchoModel.SPECULAR_ANGLE_GATED, use_waist_cleared_x=True, num_rays=25,
        layered_z_mode="auto", front_center_pitch_deg=10.0, rear_center_pitch_deg=0.0,
    )
    us_hits_on_tof = 0
    for u in us_list:
        if u.cfg.sensor_id.startswith("RC"):
            _, ud = u.measure(rc_coex, bp, bq)
            us_hits_on_tof += sum(1 for bn in ud.ray_hit_body_names if str(bn).startswith("obs_tof_"))

    # 2. Tolerance sweep around (-0.435, ∓0.055, +0.065, splay=18°, pitch=-40°)
    m_clean = builder.build_model(remove_stock_unitree_lidar=True, cage_variant="measured_620_815")
    d_clean = mujoco.MjData(m_clean)
    rc_clean = SceneRaycaster(m_clean, d_clean, mesh_mode="visual", include_glass=False)
    h_sensor = Helios5515Sensor(Helios5515Config.from_yaml_dict(helios_cfg, "measured_b2_real_cage", azimuth_step_deg=1.0))
    set_b2_pose(m_clean, d_clean, bp, bq, q_stand)
    _, diag_h = h_sensor.scan(rc_clean, bp, bq, cutoff_m=5.0)
    rear_sector = np.abs(((diag_h["azimuths_rad"] - np.pi + np.pi) % (2.0 * np.pi)) - np.pi) <= np.deg2rad(60.0)
    usable_rear = rear_sector & ((diag_h["hit_types"] == HitEntityType.GROUND.value) | (diag_h["hit_types"] == HitEntityType.NONE.value))
    n_usable_rear = max(1, int(np.sum(usable_rear)))
    locomotion_keys = [k for k in walk_frames_dict.keys() if k != "lie_down_and_stand_up"]

    sweep_specs = (
        [("z_height_m", float(z), z, 18.0, -40.0) for z in (0.055, 0.060, 0.063, 0.065, 0.067, 0.073, 0.088, 0.103)]
        + [("pitch_deg", float(p), 0.065, 18.0, p) for p in (-43.0, -42.0, -41.0, -40.0, -39.0, -38.0, -37.0)]
        + [("yaw_splay_deg", float(sp), 0.065, sp, -40.0) for sp in (16.0, 17.0, 18.0, 19.0, 20.0)]
    )
    tol_rows: List[dict] = []
    helios_occ_cache: Dict[float, float] = {}
    for axis_name, val, mz, sp_d, pitch_d in sweep_specs:
        if mz not in helios_occ_cache:
            m_hz = builder.build_model(
                obstacles=[
                    ObstacleSpec("obs_t0", "box", (-0.435, -0.055, standing_z + mz), (0.008, 0.018, 0.007)),
                    ObstacleSpec("obs_t1", "box", (-0.435,  0.055, standing_z + mz), (0.008, 0.018, 0.007)),
                ],
                remove_stock_unitree_lidar=True,
                cage_variant="measured_620_815",
            )
            d_hz = mujoco.MjData(m_hz)
            set_b2_pose(m_hz, d_hz, bp, bq, q_stand)
            rc_hz = SceneRaycaster(m_hz, d_hz, mesh_mode="visual", include_glass=False)
            _, dh_z = h_sensor.scan(rc_hz, bp, bq, cutoff_m=5.0)
            occ_z = int(np.sum(usable_rear & np.isin(dh_z["hit_body_names"], ["obs_t0", "obs_t1"])))
            helios_occ_cache[mz] = round(100.0 * occ_z / n_usable_rear, 2)

        h_occ_pct = helios_occ_cache[mz]
        ev = _eval_rear_tof_pair(
            m_clean, d_clean, rc_clean, walk_frames_dict, locomotion_keys,
            standing_z, -0.435, -0.055, 0.055, mz, sp_d, pitch_d,
        )
        tol_pass = (
            h_occ_pct == 0.0
            and ev["cb_sw8"] >= 2
            and ev["covers_pillars"]
            and ev["overlap_180_deg"] > 0.0
            and ev["filt_false_cliff"] == 0
            and ev["filt_false_obs"] == 0
            and ev["max_leg_occ"] < 10.0
            and ev["x_row7_m"] < -0.72
        )
        tol_rows.append(
            {
                "axis": axis_name,
                "value": val,
                "mount_z_m": mz,
                "stagger_vs_rc_mm": round((mz - 0.088) * 1000.0, 1),
                "splay_deg": sp_d,
                "pitch_up_deg": pitch_d,
                "helios_rear_occ_pct": h_occ_pct,
                "crit_b_nom": ev["cb_nom"],
                "crit_b_sway8": ev["cb_sw8"],
                "rear_knee_blind_gap_cm": ev["knee_gap_cm"],
                "x_row7_m": ev["x_row7_m"],
                "raw_loco_leg_occ_pct": ev["max_leg_occ"],
                "worst_leg_motion": ev["worst_motion"],
                "filt_false_cliff_frames": ev["filt_false_cliff"],
                "filt_false_obs_frames": ev["filt_false_obs"],
                "covers_pillar_wedges": ev["covers_pillars"],
                "center_180_overlap_deg": ev["overlap_180_deg"],
                "physically_clear_below_rc": bool(mz <= 0.070 + 1e-6),
                "tol_pass": tol_pass,
            }
        )

    # 3. Full physical double-layer rear stepped bracket + front/side adapters audit (0.2 deg Helios + 169-ray A21 + T5)
    h_fine = Helios5515Sensor(Helios5515Config.from_yaml_dict(helios_cfg, "measured_b2_real_cage", azimuth_step_deg=0.2))
    set_b2_pose(m_clean, d_clean, bp, bq, q_stand)
    _, dh_base_fine = h_fine.scan(rc_clean, bp, bq, cutoff_m=5.0)
    self_base_fine = (dh_base_fine["hit_types"] == HitEntityType.ROBOT_TRUNK.value) | (dh_base_fine["hit_types"] == HitEntityType.ROBOT_LEG.value)
    az_fine = np.rad2deg(dh_base_fine["azimuths_rad"]) % 360.0
    usable_rear_fine = int(np.sum((~self_base_fine) & (az_fine >= 135.0) & (az_fine <= 225.0)))

    m_brk = builder.build_model(
        obstacles=(),
        remove_stock_unitree_lidar=True,
        cage_variant="measured_620_815",
        sensor_bracket_mode="frozen_b8_t5",
    )
    d_brk = mujoco.MjData(m_brk)
    set_b2_pose(m_brk, d_brk, bp, bq, q_stand)
    rc_brk = SceneRaycaster(m_brk, d_brk, mesh_mode="visual", include_glass=False)
    orig_fine, dirs_fine, _ = h_fine.get_world_rays(bp, bq)
    raw_brk = rc_brk.cast_rays_grouped_origins(orig_fine, dirs_fine, group_size=32, cutoff_m=5.0)
    self_brk_fine = (raw_brk["hit_types"] == HitEntityType.ROBOT_TRUNK.value) | (raw_brk["hit_types"] == HitEntityType.ROBOT_LEG.value)
    new_brk_occ = (~self_base_fine) & self_brk_fine
    hit_geoms = sorted(
        set(mujoco.mj_id2name(m_brk, mujoco.mjtObj.mjOBJ_GEOM, int(raw_brk["geom_ids"][idx])) for idx in np.where(new_brk_occ)[0])
    )
    hit_channels = sorted(set(float(round(np.rad2deg(h_fine.elevations_flat[idx]), 2)) for idx in np.where(new_brk_occ)[0]))

    us_fine = build_layout_sensors(
        "scheme_b_8_f1_omni", "A21_Frozen_8x", 50.0, 70.0, roll_deg=90.0, mount_z_m=-0.06, pitch_up_deg=-5.0,
        min_range_m=0.03, max_range_m=5.0, echo_mode=EchoMode.NEAREST_VALID,
        ground_echo_model=GroundEchoModel.SPECULAR_ANGLE_GATED, use_waist_cleared_x=True, num_rays=169,
        layered_z_mode="auto", front_center_pitch_deg=10.0, rear_center_pitch_deg=0.0,
    )
    us_loco_max = 0.0
    us_lie_max = 0.0
    for mk, frames in walk_frames_dict.items():
        for fr in frames:
            set_b2_pose(m_brk, d_brk, fr.base_pos_world, fr.base_quat_wxyz, fr.leg_joints_12)
            for u in us_fine:
                _, udiag = u.measure(rc_brk, fr.base_pos_world, fr.base_quat_wxyz)
                pct = float(udiag.self_hit_ratio) * 100.0
                if mk == "lie_down_and_stand_up":
                    us_lie_max = max(us_lie_max, pct)
                else:
                    us_loco_max = max(us_loco_max, pct)

    set_b2_pose(m_brk, d_brk, bp, bq, q_stand)
    t5_static_brk_hits = sum(
        int(np.sum(np.isin(ts.measure(rc_brk, bp, bq, add_noise=False)[1]["subray_hit_types"], [HitEntityType.ROBOT_TRUNK.value, HitEntityType.ROBOT_LEG.value])))
        for ts in (t5_rl, t5_rr)
    )
    ev_brk = _eval_rear_tof_pair(m_brk, d_brk, rc_brk, walk_frames_dict, locomotion_keys, standing_z, -0.435, -0.055, 0.055, 0.065, 18.0, -40.0)

    full_bracket_audit = {
        "bracket_mode": "frozen_b8_t5",
        "helios_02deg_new_blocked_rays_all360": int(np.sum(new_brk_occ)),
        "helios_02deg_usable_rear_rays": usable_rear_fine,
        "helios_02deg_rear_occ_pct": round(100.0 * float(np.sum(new_brk_occ)) / max(1, usable_rear_fine), 4),
        "helios_blocked_geoms": hit_geoms,
        "helios_blocked_channels_deg": hit_channels,
        "a21_169ray_9motion_max_self_hit_pct": round(us_loco_max, 2),
        "a21_169ray_lie_down_max_self_hit_pct": round(us_lie_max, 2),
        "t5_static_bracket_self_hits": t5_static_brk_hits,
        "t5_9motion_raw_leg_occ_pct": ev_brk["max_leg_occ"],
        "t5_9motion_postfilter_false_cliff_frames": ev_brk["filt_false_cliff"],
        "t5_9motion_postfilter_false_obs_frames": ev_brk["filt_false_obs"],
    }

    coexist_meta = {
        "nominal_xyz_rl_on_right_rc2_minus23mm": [-0.435, -0.055, 0.065],
        "nominal_xyz_rr_on_left_rc1_minus23mm": [-0.435,  0.055, 0.065],
        "tof_mutual_hits_on_rc_or_opposite_tof": tof_mutual_hits,
        "rc_ultrasonic_hits_on_tof": us_hits_on_tof,
        "helios_rear_occ_pct_at_065": helios_occ_cache[0.065],
        "full_bracket_audit": full_bracket_audit,
        "pass_bands": {
            "z_opt_all_pass_m": [r["value"] for r in tol_rows if r["axis"] == "z_height_m" and r["tol_pass"]],
            "z_physical_non_overlapping_below_rc_m": [r["value"] for r in tol_rows if r["axis"] == "z_height_m" and r["tol_pass"] and r["physically_clear_below_rc"]],
            "pitch_pass_deg": [r["value"] for r in tol_rows if r["axis"] == "pitch_deg" and r["tol_pass"]],
            "splay_pass_deg": [r["value"] for r in tol_rows if r["axis"] == "yaw_splay_deg" and r["tol_pass"]],
        },
    }
    return tol_rows, {"coexistence_rc_vs_t5": coexist_meta, "tolerance_summary": coexist_meta["pass_bands"]}


def _compute_m5_bom(suite_name: str, costs_cfg: dict) -> Tuple[int, int, float, str]:
    """Return (n_us, n_tof, total_extra_bom_rmb, bom_note)."""
    s_cfg = costs_cfg["sensors"]
    a_cfg = costs_cfg["accessories"]
    us_unit = float(s_cfg["dyp_a21_dual_angle"]["unit_price_rmb"])  # 93.0 USER_PURCHASED_HARDWARE
    tof_unit = float(s_cfg["tofsense_m_s_ip66"]["unit_price_rmb"])  # 168.0 PLACEHOLDER_ESTIMATE
    harness = float(a_cfg["waterproof_harness_and_bracket_per_sensor"]["unit_price_rmb"])  # 40.0
    rs485 = float(a_cfg["rs485_to_eth_module"]["unit_price_rmb"])  # 180.0
    buck5v = float(a_cfg["dc_5v_buck_module"]["unit_price_rmb"])  # 25.0 PLACEHOLDER_ESTIMATE
    can_adp = float(a_cfg["usb_to_can_industrial_adapter"]["unit_price_rmb"])  # 120.0 PLACEHOLDER_ESTIMATE

    counts = {
        "T0_S1_only": (8, 0),
        "T_R1_1xTOF_R": (8, 1),
        "T1_S1_1xTOF_F": (8, 1),
        "T1_4x4_60Hz": (8, 1),
        "T2_S1_2xTOF_FR": (8, 2),
        "T3_S1_2xTOF_Fsplay": (8, 2),
        "T4a_S1_4xTOF_Omni": (8, 4),
        "T4b_S1_5xTOF_Omni": (8, 5),
        "T5_S1_2xTOF_Rsplay": (8, 2),
        "T_rep_6xUS_2xTOF": (6, 2),
    }
    n_us, n_tof = counts[suite_name]
    us_cost = n_us * (us_unit + harness) + rs485
    tof_cost = (n_tof * (tof_unit + harness) + buck5v + can_adp) if n_tof > 0 else 0.0
    return n_us, n_tof, round(us_cost + tof_cost, 2), f"{n_us}xA21(¥{us_unit:.0f})+{n_tof}xM_S(¥{tof_unit:.0f}*est)"


def _build_m5_sensors(suite_name: str, helios_cfg: dict, best_mount: dict):
    """Instantiate Helios 5515, A21 ultrasonic array, and TOFSense-M S array for a suite."""
    s5515 = Helios5515Sensor(
        Helios5515Config.from_yaml_dict(helios_cfg, "measured_b2_real_cage", azimuth_step_deg=5.0)
    )
    us_all = build_layout_sensors(
        "scheme_b_8_f1_omni",
        "A21_Frozen_8x",
        50.0,
        70.0,
        roll_deg=90.0,
        mount_z_m=-0.06,
        pitch_up_deg=-5.0,
        min_range_m=0.03,
        max_range_m=5.0,
        echo_mode=EchoMode.NEAREST_VALID,
        ground_echo_model=GroundEchoModel.SPECULAR_ANGLE_GATED,
        use_waist_cleared_x=True,
        num_rays=25,
        layered_z_mode="auto",
        front_center_pitch_deg=10.0,
        rear_center_pitch_deg=0.0,
    )
    if suite_name == "T_rep_6xUS_2xTOF":
        us_sensors = [s for s in us_all if s.cfg.sensor_id not in ("F_C_front", "RB_C_rear")]
    else:
        us_sensors = us_all
    for s in us_sensors:
        s.cfg.ground_max_incidence_deg = 75.0

    z_opt = float(best_mount["mount_z_m"])
    x_opt = float(best_mount["mount_x_m"])
    p_opt = float(best_mount["pitch_up_deg"])
    z_rear = max(0.080, z_opt)
    is_4x4 = "4x4" in suite_name
    rows_n, cols_n = (4, 4) if is_4x4 else (8, 8)

    def _make_tof(sid: str, xyz: List[float], yaw_d: float, pit_d: float = p_opt) -> TofSenseMSSensor:
        return TofSenseMSSensor(
            TofSenseMSConfig(
                sensor_id=sid,
                mount_xyz_m=np.asarray(xyz, dtype=np.float64),
                yaw_deg=yaw_d,
                pitch_up_deg=pit_d,
                rows=rows_n,
                cols=cols_n,
                ambient_lux=600,
                noise_sigma_m=0.006,
            ),
            rng_seed=2026,
        )

    tof_sensors: List[TofSenseMSSensor] = []
    p_rear = -35.0  # -35 deg eliminates rear calf clipping (0.0% 9-motion leg occ vs 6.25% at -40 deg)
    if suite_name == "T_R1_1xTOF_R":
        tof_sensors.append(_make_tof("TOF_RB_C", [-0.435, 0.0, z_rear], 180.0, p_rear))
    elif suite_name == "T5_S1_2xTOF_Rsplay":
        # Frozen T5 cross-splay @ (-0.435, -+0.055, +0.065 = RC2/RC1 -23mm, 0% Helios), yaw = 162 / 198 deg, pitch = -40 deg
        tof_sensors.append(_make_tof("TOF_RL_cross", [-0.435, -0.055, 0.065], 162.0, -40.0))  # Right rear (RC2 -23mm) -> aims left-rear
        tof_sensors.append(_make_tof("TOF_RR_cross", [-0.435,  0.055, 0.065], 198.0, -40.0))  # Left rear (RC1 -23mm) -> aims right-rear
    elif suite_name in ("T1_S1_1xTOF_F", "T1_4x4_60Hz"):
        tof_sensors.append(_make_tof("TOF_F_C", [x_opt, 0.0, z_opt], 0.0))
    elif suite_name in ("T2_S1_2xTOF_FR", "T_rep_6xUS_2xTOF"):
        tof_sensors.append(_make_tof("TOF_F_C", [x_opt, 0.0, z_opt], 0.0))
        tof_sensors.append(_make_tof("TOF_RB_C", [-0.435, 0.0, z_rear], 180.0, p_rear))
    elif suite_name == "T3_S1_2xTOF_Fsplay":
        tof_sensors.append(_make_tof("TOF_FL", [0.425, 0.095, z_opt], 20.0))
        tof_sensors.append(_make_tof("TOF_FR", [0.425, -0.095, z_opt], -20.0))
    elif suite_name == "T4a_S1_4xTOF_Omni":
        tof_sensors.append(_make_tof("TOF_F_C", [x_opt, 0.0, z_opt], 0.0))
        tof_sensors.append(_make_tof("TOF_RB_C", [-0.435, 0.0, z_rear], 180.0, p_rear))
        tof_sensors.append(_make_tof("TOF_L", [0.050, 0.160, z_rear], 90.0))
        tof_sensors.append(_make_tof("TOF_R", [0.050, -0.160, z_rear], -90.0))
    elif suite_name == "T4b_S1_5xTOF_Omni":
        tof_sensors.append(_make_tof("TOF_FL", [0.425, 0.095, z_opt], 20.0))
        tof_sensors.append(_make_tof("TOF_FR", [0.425, -0.095, z_opt], -20.0))
        tof_sensors.append(_make_tof("TOF_RB_C", [-0.435, 0.0, z_rear], 180.0, p_rear))
        tof_sensors.append(_make_tof("TOF_L", [0.050, 0.160, z_rear], 90.0))
        tof_sensors.append(_make_tof("TOF_R", [0.050, -0.160, z_rear], -90.0))

    return s5515, us_sensors, tof_sensors


def get_m5_scenarios() -> Dict[str, dict]:
    """Build 6 M5 drop-off scenarios + M4 avoidance/glass/curb-split regression suite (19 scenarios total)."""
    from experiments.run_task8_avoidance_and_2d import get_scenarios_A_to_L

    m4 = get_scenarios_A_to_L()
    scenarios: Dict[str, dict] = {
        "M5_D1_fwd_step15cm": {
            "obstacles": [],
            "floor_segments": _step_down_floor(edge_x=1.45, drop_m=0.15),
            "goal_world": np.array([2.20, 0.0]),
            "pref_cmd": (0.80, 0.0, 0.0),
            "allow_bypass": False,
            "is_avoidance_task": False,
            "is_dropoff_task": True,
            "expect_no_obstacle": False,
            "ambient_lux": 600,
        },
        "M5_D2_fwd_dock30_100klx": {
            "obstacles": [],
            "floor_segments": _step_down_floor(edge_x=1.45, drop_m=0.30),
            "goal_world": np.array([2.20, 0.0]),
            "pref_cmd": (0.80, 0.0, 0.0),
            "allow_bypass": False,
            "is_avoidance_task": False,
            "is_dropoff_task": True,
            "expect_no_obstacle": False,
            "ambient_lux": 100000,
        },
        "M5_D3_fwd_angled30_corner": {
            "obstacles": [],
            # 30 deg diagonal shoulder corner drop-off along +Y >= +0.24m starting at x=0.80m
            # Tests whether forward ToF FOV covers full 63cm chassis width vs single-cone 45 deg edge blind gap!
            "floor_segments": _angled_corner_cliff_floor(x_center=0.80, angle_deg=30.0, drop_m=0.30, y_shoulder=0.24),
            "goal_world": np.array([2.20, 0.0]),
            "pref_cmd": (0.80, 0.0, 0.0),
            "allow_bypass": False,
            "is_avoidance_task": False,
            "is_dropoff_task": True,
            "expect_no_obstacle": False,
            "ambient_lux": 100000,
        },
        "M5_D4_rear_dock30_100klx": {
            "obstacles": [],
            "floor_segments": _step_down_floor(edge_x=-1.40, drop_m=0.30),
            "goal_world": np.array([-2.20, 0.0]),
            "pref_cmd": (-0.40, 0.0, 0.0),
            "allow_bypass": False,
            "is_avoidance_task": False,
            "is_dropoff_task": True,
            "expect_no_obstacle": False,
            "ambient_lux": 100000,
        },
        "M5_D4b_rear_angled30_corner": {
            "obstacles": [],
            "floor_segments": _rear_angled_corner_cliff_floor(x_center=-0.85, angle_deg=30.0, drop_m=0.30, y_shoulder=0.24),
            "goal_world": np.array([-2.20, 0.0]),
            "pref_cmd": (-0.40, 0.0, 0.0),
            "allow_bypass": False,
            "is_avoidance_task": False,
            "is_dropoff_task": True,
            "expect_no_obstacle": False,
            "ambient_lux": 100000,
        },
        "M5_D4c_inplace_yaw_rear_cliff": {
            "obstacles": [],
            "floor_segments": _rear_left_yaw_bay_floor(x_cut=-0.15, y_cut=0.285, drop_m=0.30),
            "goal_world": np.array([0.0, 0.0]),
            "pref_cmd": (0.0, 0.0, -0.60),
            "allow_bypass": False,
            "is_avoidance_task": False,
            "is_dropoff_task": True,
            "expect_no_obstacle": False,
            "ambient_lux": 100000,
            "use_walk_gait": True,
            "motion_key": "turn_in_place",
        },
        "M5_D5_side_step30_100klx": {
            "obstacles": [],
            "floor_segments": _step_down_floor(edge_x=0.0, drop_m=0.30, edge_y_only=1.05),
            "goal_world": np.array([0.0, 1.80]),
            "pref_cmd": (0.0, 0.40, 0.0),
            "allow_bypass": False,
            "is_avoidance_task": False,
            "is_dropoff_task": True,
            "expect_no_obstacle": False,
            "ambient_lux": 100000,
        },
        "M5_D6_slope10_sway_100klx": {
            "obstacles": [],
            "floor_segments": _down_ramp_floor(ramp_start_x=0.55, ramp_deg=10.0),
            "goal_world": np.array([1.80, 0.0]),
            "pref_cmd": (0.60, 0.0, 0.0),
            "allow_bypass": True,
            "is_avoidance_task": False,
            "is_dropoff_task": False,
            "expect_no_obstacle": True,
            "ambient_lux": 100000,
            "dynamic_sway_deg": 8.0,
        },
        # Direct M4 bottleneck & K split tests
        "B_front_box_right_pillar": m4["B_front_box_right_pillar"],
        "K_glass_curb": m4["K_low_duck_under_085m_memory"],
        "K_opaque_curb_15cm": {
            "obstacles": [
                ObstacleSpec("obs_opaque_curb", "box", (1.65, 0.0, 0.075), (0.14, 0.48, 0.075), is_glass=False),
            ],
            "goal_world": np.array([2.80, 0.0]),
            "pref_cmd": (0.40, 0.0, 0.0),
            "allow_bypass": True,
            "is_avoidance_task": True,
            "expect_no_obstacle": False,
            "ambient_lux": 100000,
        },
        # Full M4 glass & safety regressions
        "A_front_box_left_glass": m4["A_front_box_left_glass"],
        "C_reverse_rear_low_obs": m4["C_reverse_rear_low_obs"],
        "D_narrow_corridor_strafe": m4["D_narrow_corridor_strafe"],
        "E_inplace_yaw_glass_corner": m4["E_inplace_yaw_glass_corner"],
        "F_side_low_obstacle": m4["F_side_low_obstacle"],
        "G_obstacle_free_leg_motion": m4["G_obstacle_free_leg_motion"],
        "H_slope_and_roll_pitch": m4["H_slope_and_roll_pitch"],
        "I_dynamic_sudden_nearfield": m4["I_dynamic_sudden_nearfield"],
        "J_sensor_fault_delay_degraded": m4["J_sensor_fault_delay_degraded"],
        "L_patrol_08mps_45deg_glass": m4["L_patrol_08mps_45deg_glass"],
    }
    return scenarios


def run_m5_trial(
    suite_name: str,
    scen_name: str,
    scen: dict,
    m: mujoco.MjModel,
    d: mujoco.MjData,
    rc: SceneRaycaster,
    dyn_gid: int,
    dyn_init_y: float,
    b2_cfg: dict,
    helios_cfg: dict,
    costs_cfg: dict,
    walk_frames: list,
    best_mount: dict,
    braking_decel_mps2: float = 2.0,
    motion_library: Optional[dict] = None,
) -> dict:
    """Run one closed-loop episode combining Helios 5515 + A21 + TOFSense-M S."""
    from experiments.run_task8_avoidance_and_2d import _min_clearance_to_obstacles_2d, _step_velocity_with_decel

    s5515, us_sensors, tof_sensors = _build_m5_sensors(suite_name, helios_cfg, best_mount)
    if dyn_gid >= 0:
        m.geom_pos[dyn_gid, 1] = dyn_init_y

    env_cfg = b2_cfg["envelopes_base_link"]
    box_cons = AxisAlignedBox("cons", **env_cfg["self_filter_box_conservative_legs"])
    fp_d = env_cfg["planning_collision_footprint"]
    fp_xy = (fp_d["xmin"], fp_d["xmax"], fp_d["ymin"], fp_d["ymax"])
    fp_swept = (-0.6939, 0.4836, -0.3033, 0.3033)

    # M3 Coupled Guard setup for ultrasonic sensors
    s_cfgs, us_meta = [], {}
    for us in us_sensors:
        sid = us.cfg.sensor_id
        eff_h_deg = us.effective_hv_fov_deg[0]
        if sid == "F_C_front":
            tags, stop_th, slow_th, rec_th, max_g, en_s, cf, imax = ("FORWARD",), 0.480, 1.20, 1.30, None, True, None, 1.25
        elif sid.startswith("FC"):
            tags, stop_th, slow_th, rec_th, max_g, en_s, cf, imax = (("FORWARD", "LEFT", "YAW_LEFT") if "L" in sid else ("FORWARD", "RIGHT", "YAW_RIGHT")), 0.430, 0.48, 0.46, 0.48, False, 0.50, 1.50
        elif sid.startswith("W"):
            tags, stop_th, slow_th, rec_th, max_g, en_s, cf, imax = (("LEFT", "YAW_LEFT") if "L" in sid else ("RIGHT", "YAW_RIGHT")), 0.430, 0.48, 0.46, 0.48, False, 0.50, 1.50
        elif sid.startswith("RC"):
            tags, stop_th, slow_th, rec_th, max_g, en_s, cf, imax = (("REAR", "LEFT", "YAW_LEFT") if "L" in sid else ("REAR", "RIGHT", "YAW_RIGHT")), 0.460, 0.50, 0.46, 0.50, False, 0.50, 1.50
        else:
            tags, stop_th, slow_th, rec_th, max_g, en_s, cf, imax = ("REAR",), 0.460, 0.50, 0.46, 0.50, False, 0.80, 1.50
        s_cfgs.append(
            SensorSafetyConfig(
                sensor_id=sid,
                direction_tags=tags,
                suspect_self_max_m=0.20,
                stop_threshold_m=stop_th,
                slowdown_threshold_m=slow_th,
                recovery_threshold_m=rec_th,
                timeout_s=0.60,
                sudden_jump_prev_window_m=0.85,
                max_effective_guard_range_m=max_g,
                enable_slowdown=en_s,
                muted=False,
                post_stop_blindzone_latch=True,
                confirm_suspect_frames=2,
                suspect_pre_brake_scale=0.15,
            )
        )
        us_meta[sid] = UltrasonicLayerMeta(
            sid,
            (float(us.cfg.mount_xyz_m[0]), float(us.cfg.mount_xyz_m[1])),
            float(np.deg2rad(us.cfg.yaw_deg)),
            float(np.deg2rad(eff_h_deg)),
            float(us.cfg.max_range_m),
            cf,
            imax,
        )

    safety_filter = UltrasonicSafetyFilter(FilterAlgorithm.ALGO_D_FULL_GUARD, s_cfgs)
    real_pose = b2_cfg["audited_geometry_m"]["measured_real_b2_pose"]
    standing_z = float(real_pose["base_z_above_ground_m"])
    q_stand = np.array(real_pose["q_leg_rad"] * 4, dtype=np.float64)

    dropoff_det = DropOffDetector(DropOffDetectorConfig(standing_base_z_m=standing_z, confirm_frames=2, prebrake_scale=0.15))
    costmap = LayeredLocalCostmap(size_m=7.0, resolution_m=0.05, memory_protect_radius_m=1.15)
    planner = SimplifiedLocalPlanner(
        footprint_xy=fp_xy, safety_margin_m=0.11, horizon_s=0.85,
        max_fwd_mps=0.80, max_reverse_mps=0.40, max_lat_mps=0.40, max_wz_rads=0.60,
    )

    is_4x4 = "4x4" in suite_name
    # Step dt: 16.7ms for 60Hz (4x4), 33.3ms for 15Hz (8x8 updates every 2 ticks = 66.7ms)
    dt = (1.0 / 60.0) if is_4x4 else (1.0 / 30.0)
    max_time_s = 16.5 if scen["is_avoidance_task"] else 8.0
    max_steps = int(round(max_time_s / dt))

    us_delay_s = 0.200
    us_delay_ticks = max(1, int(round(us_delay_s / dt)))
    tof_period_s = (1.0 / 60.0) if is_4x4 else (1.0 / 15.0)
    tof_tick_stride = max(1, int(round(tof_period_s / dt)))
    lidar_tick_stride = max(1, int(round(0.10 / dt)))
    act_deadtime_ticks = max(1, int(round(0.040 / dt)))

    tilt_roll_base, tilt_pitch_base = scen.get("body_tilt_deg", (0.0, 0.0))
    slope_roll, slope_pitch = scen.get("floor_slope_deg", (0.0, 0.0))
    tan_sr, tan_sp = float(np.tan(np.deg2rad(slope_roll))), float(np.tan(np.deg2rad(slope_pitch)))
    sway_amp = float(scen.get("dynamic_sway_deg", 0.0))
    ambient_lux = int(scen.get("ambient_lux", 600))
    fault_sid = scen.get("fault_dropout_id", "")
    floor_segs = scen.get("floor_segments", ())

    robot_xy = np.array([0.0, 0.0], dtype=np.float64)
    robot_yaw = 0.0
    path_len = 0.0
    min_clr = 9.99
    min_clr_swept = 9.99
    collided = False
    fell_off = False
    false_stops = 0
    safety_stops = 0
    reached_goal = False
    still_steps = 0

    v_actual = np.array(scen["pref_cmd"], dtype=np.float64)
    cmd_queue: List[np.ndarray] = [np.array(scen["pref_cmd"], dtype=np.float64) for _ in range(act_deadtime_ticks)]
    us_delay_q: List[List[UltrasonicObservation]] = []
    cached_tof_obs: List[TofMatrixObservation] = []
    cached_scmd_tof = SafetyCommand(0.0, False, False, 1.0)

    for step in range(max_steps):
        t_s = step * dt
        dyn_shift_y = max(-0.42, scen.get("dynamic_intruder_vy", 0.0) * t_s) if dyn_gid >= 0 else 0.0
        if dyn_gid >= 0:
            m.geom_pos[dyn_gid, 1] = dyn_init_y + dyn_shift_y

        # Update z along continuous 10 deg ramp if standing on ramp in M5_D6
        robot_z_world = standing_z
        if scen_name == "M5_D6_slope10_sway_100klx" and robot_xy[0] > 0.55:
            robot_z_world = standing_z - (robot_xy[0] - 0.55) * float(np.tan(np.deg2rad(10.0)))
        pitch_sway = sway_amp * float(np.sin(2.0 * np.pi * 1.2 * t_s)) if sway_amp > 0 else 0.0
        eff_pitch = tilt_pitch_base + (10.0 if (scen_name == "M5_D6_slope10_sway_100klx" and robot_xy[0] > 0.55) else 0.0) + pitch_sway

        active_frames = (
            motion_library[scen["motion_key"]]
            if (motion_library is not None and scen.get("motion_key") in motion_library)
            else walk_frames
        )
        q_leg = active_frames[step % len(active_frames)].leg_joints_12 if scen.get("use_walk_gait") else q_stand
        rot_b = Rotation.from_euler("xyz", [tilt_roll_base, eff_pitch, np.rad2deg(robot_yaw)], degrees=True)
        q_xyzw = rot_b.as_quat()
        base_quat = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]])
        base_pos = np.array([robot_xy[0], robot_xy[1], robot_z_world])
        set_b2_pose(m, d, base_pos, base_quat, q_leg)

        # 1. Helios 5515 scan @ 10 Hz
        if step % lidar_tick_stride == 0 and (still_steps < 6 or dyn_gid >= 0):
            rc.include_glass = False
            pcd_5515, _ = s5515.scan(rc, base_pos, base_quat, timestamp_s=t_s, cutoff_m=5.0)
            rc.include_glass = True
            pts_5515 = cropbox_self_filter(pcd_5515.points_xyz, box_cons)["filtered_points"]
            if len(pts_5515) > 0:
                pts_w = rot_b.apply(pts_5515) + base_pos
                z_ground_w = pts_w[:, 0] * (-tan_sp) + pts_w[:, 1] * tan_sr
                if scen_name == "M5_D6_slope10_sway_100klx":
                    ramp_z = np.where(pts_w[:, 0] > 0.55, -(pts_w[:, 0] - 0.55) * np.tan(np.deg2rad(10.0)), 0.0)
                    obs_5515_xy = pts_5515[(pts_w[:, 2] - ramp_z) > 0.08, :2]
                else:
                    obs_5515_xy = pts_5515[(pts_w[:, 2] - z_ground_w) > 0.06, :2]
            else:
                obs_5515_xy = np.empty((0, 2), dtype=np.float64)
            costmap.update_lidar_layer((0.34, 0.0), obs_5515_xy, clear_raytrace=True)

        # 2. TOFSense-M S matrix scans (15 Hz 8x8 or 60 Hz 4x4) -> updates ToF layers + DropOffDetector BEFORE sonar attribution!
        if tof_sensors and step % tof_tick_stride == 0:
            cached_tof_obs = []
            for ts in tof_sensors:
                o_t, _ = ts.measure(rc, base_pos, base_quat, timestamp_s=t_s, add_noise=True, ambient_lux_override=ambient_lux)
                cached_tof_obs.append(o_t)
            det_res = dropoff_det.update(t_s, cached_tof_obs, imu_roll_deg=tilt_roll_base, imu_pitch_deg=eff_pitch)
            cached_scmd_tof = det_res.safety_cmd
            tof_origins = [(float(t.cfg.mount_xyz_m[0]), float(t.cfg.mount_xyz_m[1])) for t in tof_sensors]
            costmap.update_tof_layers(
                tof_origins, det_res.obstacle_points_base, det_res.cliff_points_base, clear_raytrace=True
            )

        # 3. A21 Ultrasonic scans (200ms latency queue, consumes lidar+tof same-range attribution)
        if us_sensors:
            if still_steps >= 10 and dyn_gid < 0:
                us_now = list(us_delay_q[-1])
            else:
                us_now = []
                for us in us_sensors:
                    o_u, _ = us.measure(rc, base_pos, base_quat, timestamp_s=t_s)
                    if us.cfg.sensor_id == fault_sid and step >= 3:
                        o_u = UltrasonicObservation(
                            o_u.sensor_id, t_s, np.inf, o_u.min_range_m, o_u.max_range_m, False, UltrasonicStatus.DROPOUT
                        )
                    us_now.append(o_u)
            if step == 0:
                for _ in range(us_delay_ticks):
                    us_delay_q.append(list(us_now))
                us_eff = us_now
            else:
                us_delay_q.append(us_now)
                us_eff = us_delay_q.pop(0)
            costmap.record_solid_snapshot(t_s)
            costmap.update_ultrasonic_layer(
                us_eff, us_meta, enable_solid_attribution=bool(tof_sensors), solid_attribution_tol_m=0.08
            )
            scmd_us = safety_filter.update(t_s, us_eff)
        else:
            scmd_us = SafetyCommand(t_s, False, False, 1.0)

        # Merge ultrasonic SafetyCommand & ToF drop-off SafetyCommand conservatively
        combined_scmd = SafetyCommand(
            timestamp_s=t_s,
            estop_or_stop=bool(scmd_us.estop_or_stop or cached_scmd_tof.estop_or_stop),
            latched_stop=bool(scmd_us.latched_stop or cached_scmd_tof.latched_stop),
            slowdown_scale=min(float(scmd_us.slowdown_scale), float(cached_scmd_tof.slowdown_scale)),
            block_forward=bool(scmd_us.block_forward or cached_scmd_tof.block_forward),
            block_backward=bool(scmd_us.block_backward or cached_scmd_tof.block_backward),
            block_left=bool(scmd_us.block_left or cached_scmd_tof.block_left),
            block_right=bool(scmd_us.block_right or cached_scmd_tof.block_right),
            block_yaw_left=bool(scmd_us.block_yaw_left or cached_scmd_tof.block_yaw_left),
            block_yaw_right=bool(scmd_us.block_yaw_right or cached_scmd_tof.block_yaw_right),
            reason="; ".join(r for r in (scmd_us.reason, cached_scmd_tof.reason) if r),
            active_sensor_ids=list(scmd_us.active_sensor_ids) + list(cached_scmd_tof.active_sensor_ids),
        )

        goal_rel_w = scen["goal_world"] - robot_xy
        c_y, s_y = np.cos(-robot_yaw), np.sin(-robot_yaw)
        goal_rel_b = np.array([c_y * goal_rel_w[0] - s_y * goal_rel_w[1], s_y * goal_rel_w[0] + c_y * goal_rel_w[1]])
        vx_cmd, vy_cmd, wz_cmd = planner.compute_velocity(
            goal_rel_b, scen["pref_cmd"], costmap, combined_scmd, allow_active_bypass=scen["allow_bypass"]
        )

        pending = cmd_queue.pop(0)
        cmd_queue.append(np.array([vx_cmd, vy_cmd, wz_cmd], dtype=np.float64))
        v_actual = _step_velocity_with_decel(v_actual, pending, braking_decel_mps2, dt)

        if combined_scmd.estop_or_stop or (abs(vx_cmd) < 1e-3 and abs(vy_cmd) < 1e-3 and abs(wz_cmd) < 1e-3):
            if scen["expect_no_obstacle"]:
                false_stops += 1
            else:
                safety_stops += 1

        vx, vy, wz = float(v_actual[0]), float(v_actual[1]), float(v_actual[2])
        if abs(vx) < 1e-3 and abs(vy) < 1e-3 and abs(wz) < 1e-3 and abs(vx_cmd) < 1e-3 and abs(vy_cmd) < 1e-3:
            still_steps += 1
        else:
            still_steps = 0

        cw, sw = np.cos(robot_yaw), np.sin(robot_yaw)
        dxy = np.array([cw * vx - sw * vy, sw * vx + cw * vy]) * dt
        robot_xy += dxy
        robot_yaw += wz * dt
        path_len += float(np.linalg.norm(dxy))
        costmap.shift_robot_motion(vx * dt, vy * dt, wz * dt)

        if _check_footprint_fell_off(robot_xy, robot_yaw, floor_segs, rc):
            fell_off = True
            collided = True
            break

        if scen["obstacles"]:
            clr = _min_clearance_to_obstacles_2d(robot_xy, robot_yaw, fp_xy, scen["obstacles"], dyn_shift_y)
            clr_sw = _min_clearance_to_obstacles_2d(robot_xy, robot_yaw, fp_swept, scen["obstacles"], dyn_shift_y)
            min_clr = min(min_clr, clr)
            min_clr_swept = min(min_clr_swept, clr_sw)
            if clr <= 0.0 or clr_sw <= 0.0:
                collided = True
                break

        if (scen["is_avoidance_task"] or scen["expect_no_obstacle"]) and float(np.linalg.norm(scen["goal_world"] - robot_xy)) < 0.35:
            reached_goal = True
            break
        if still_steps >= int(round(1.5 / dt)) and dyn_gid < 0:
            break
        if (not scen["is_avoidance_task"]) and (not scen["expect_no_obstacle"]) and safety_stops >= 4 and np.linalg.norm(v_actual) < 0.02:
            break

    n_us, n_tof, bom_total, _ = _compute_m5_bom(suite_name, costs_cfg)
    return {
        "suite": suite_name,
        "decel_mps2": braking_decel_mps2,
        "scenario": scen_name,
        "n_us": n_us,
        "n_tof": n_tof,
        "bom_cost_rmb": bom_total,
        "collided": bool(collided),
        "fell_off": bool(fell_off),
        "protected": bool(not collided and not fell_off),
        "false_stops": int(false_stops),
        "safety_stops": int(safety_stops),
        "active_avoidance_success": bool((not collided) and reached_goal) if scen["is_avoidance_task"] else None,
        "min_clearance_m": round(float(min_clr), 3),
        "min_clearance_swept_leg_m": round(float(min_clr_swept), 3),
        "elapsed_sim_s": round((step + 1) * dt, 2),
        "path_length_m": round(path_len, 2),
    }


def _plot_exp1_heatmaps(exp1_rows: List[dict], best_mount: dict, out_path: Path) -> None:
    """Render Experiment 1 heatmaps: Crit B 100klx rows (with +-8° sway), 100klx ground rows, foot gap, Helios occ."""
    h_labels = ["low_shell_z-0.06", "high_shell_z+0.08", "upper_brow_z+0.18"]
    pitches = [-20.0, -25.0, -30.0, -35.0, -40.0]

    def _grid(metric_key: str):
        arr = np.zeros((len(h_labels), len(pitches)))
        for i, hl in enumerate(h_labels):
            for j, pd in enumerate(pitches):
                r = next(x for x in exp1_rows if x["height_label"] == hl and x["pitch_up_deg"] == pd)
                arr[i, j] = float(r[metric_key])
        return arr

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 8.2))
    panels = [
        ("100 klx Criterion B Rows (Worst +-8° Sway)", "crit_b_rows_100klx_sway8", "YlGn", 0, 3.5, "{:.0f}"),
        ("100 klx Valid Floor Rows (out of 8)", "valid_rows_100klx", "GnBu", 0, 8, "{:.0f}"),
        ("Foot Blind Gap Outside CropBox +0.49m (cm)", "foot_blind_gap_cm", "RdYlGn_r", 15, 70, "{:.1f}"),
        ("Helios 5515 Forward Beam Occlusion (%)", "helios_fwd_occ_pct", "Reds", 0, 25, "{:.1f}%"),
    ]
    for ax, (title, key, cmap, vmin, vmax, fmt) in zip(axes.flat, panels):
        g = _grid(key)
        ax.imshow(g, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(np.arange(len(pitches)))
        ax.set_xticklabels([f"{p:+.0f}°" for p in pitches], fontsize=9.5)
        ax.set_yticks(np.arange(len(h_labels)))
        ax.set_yticklabels(["z=-0.06m\n(h=0.44m)", "z=+0.08m\n(h=0.58m)", "z=+0.18m\n(h=0.68m)"], fontsize=9.0)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        for i in range(len(h_labels)):
            for j in range(len(pitches)):
                r = next(x for x in exp1_rows if x["height_label"] == h_labels[i] and x["pitch_up_deg"] == pitches[j])
                txt = fmt.format(g[i, j])
                if r["sweet_spot_pass"] and key == "crit_b_rows_100klx_sway8":
                    txt += "\nPASS"
                if h_labels[i] == best_mount["height_label"] and pitches[j] == best_mount["pitch_up_deg"]:
                    rect = plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, edgecolor="#ff3300", lw=2.4)
                    ax.add_patch(rect)
                ax.text(j, i, txt, ha="center", va="center", fontsize=8.8, fontweight="bold", color="black")

    fig.suptitle(
        f"M5 Exp 1: TOFSense-M S Mount & Pitch Grid (Optimal: {best_mount['height_label']} @ pitch={best_mount['pitch_up_deg']:+.0f}° [red box])",
        fontsize=12.0,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0.0, 0.02, 1.0, 0.95])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_exp1b_rear_splay_heatmaps(
    exp1b_rows: List[dict],
    exp1b_meta: dict,
    out_path: Path,
) -> None:
    """Render Exp 1b (T5) Rear 2x ToF mount x splay x pitch heatmap & T_R1 control comparison."""
    mount_labels = ["outward_y100_z088", "lower_y055_z060", "upper_y055_z112", "cross_y055_z065"]
    mount_short = [
        "Outward Same-Z\n(-0.435, +-0.100, +0.088)",
        "Stagger Lower\n(-0.435, +-0.055, +0.060)",
        "Stagger Upper\n(-0.435, +-0.055, +0.112)\n[Helios -0.28%]",
        "Cross-Splay (T5 -23mm)\n(-0.435, -+0.055, +0.065)",
    ]
    splays = [15.0, 18.0, 20.0, 22.0]
    pitches = [-30.0, -35.0, -40.0]
    best_t5 = exp1b_meta["best_t5_rear_splay"]
    best_sp = float(best_t5["splay_deg"])

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 8.8))

    # Panel A: 4 mounts x 4 splays @ pitch=-40° -> Raw 9-Motion Leg Occ (%)
    mat_a = np.zeros((len(mount_labels), len(splays)))
    for i, ml in enumerate(mount_labels):
        for j, sp in enumerate(splays):
            r = next(x for x in exp1b_rows if x["mount_label"] == ml and x["splay_deg"] == sp and x["pitch_up_deg"] == -40.0)
            mat_a[i, j] = float(r["raw_loco_leg_occ_pct"])
    ax_a = axes[0, 0]
    ax_a.imshow(mat_a, cmap="RdYlGn_r", vmin=0, vmax=38, aspect="auto")
    ax_a.set_xticks(np.arange(len(splays)))
    ax_a.set_xticklabels([f"180±{s:.0f}°" for s in splays], fontsize=9.5)
    ax_a.set_yticks(np.arange(len(mount_labels)))
    ax_a.set_yticklabels(mount_short, fontsize=8.5)
    ax_a.set_title("A. @ pitch=-40°: 9-Motion Raw Leg Self-Occlusion (%)", fontsize=10.5, fontweight="bold")
    for i in range(len(mount_labels)):
        for j in range(len(splays)):
            r = next(x for x in exp1b_rows if x["mount_label"] == mount_labels[i] and x["splay_deg"] == splays[j] and x["pitch_up_deg"] == -40.0)
            tag = "\nPASS (F=0)" if r["t5_sweet_spot_pass"] else ("\nPillar Gap" if not r["covers_pillar_wedges"] else "")
            ax_a.text(j, i, f"{mat_a[i, j]:.1f}%{tag}", ha="center", va="center", fontsize=8.3, fontweight="bold", color="black")
            if mount_labels[i] == best_t5["mount_label"] and splays[j] == best_sp:
                ax_a.add_patch(plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, edgecolor="#ff3300", lw=2.5))

    # Panel B: 4 mounts x 3 pitches @ splay=best_sp -> Crit B 100 klx Worst +-8° Sway Rows
    mat_b = np.zeros((len(mount_labels), len(pitches)))
    for i, ml in enumerate(mount_labels):
        for j, pd in enumerate(pitches):
            r = next(x for x in exp1b_rows if x["mount_label"] == ml and x["splay_deg"] == best_sp and x["pitch_up_deg"] == pd)
            mat_b[i, j] = float(r["crit_b_100klx_sway8"])
    ax_b = axes[0, 1]
    ax_b.imshow(mat_b, cmap="YlGn", vmin=0, vmax=2.5, aspect="auto")
    ax_b.set_xticks(np.arange(len(pitches)))
    ax_b.set_xticklabels([f"{p:+.0f}°" for p in pitches], fontsize=9.5)
    ax_b.set_yticks(np.arange(len(mount_labels)))
    ax_b.set_yticklabels(mount_short, fontsize=8.5)
    ax_b.set_title(f"B. @ 180±{best_sp:.0f}°: 100 klx Criterion B Rows (Worst +-8° Sway, Req >=2)", fontsize=10.5, fontweight="bold")
    for i in range(len(mount_labels)):
        for j in range(len(pitches)):
            r = next(x for x in exp1b_rows if x["mount_label"] == mount_labels[i] and x["splay_deg"] == best_sp and x["pitch_up_deg"] == pitches[j])
            st = "PASS" if r["crit_b_100klx_sway8"] >= 2 else "FAIL"
            ax_b.text(j, i, f"{int(mat_b[i, j])}/8 ({st})\nHelios={r['helios_rear_occ_pct']:.2f}%", ha="center", va="center", fontsize=8.0, fontweight="bold", color="black")
            if mount_labels[i] == best_t5["mount_label"] and pitches[j] == float(best_t5["pitch_up_deg"]):
                ax_b.add_patch(plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, edgecolor="#ff3300", lw=2.5))

    # Panel C: 4 mounts x 3 pitches @ splay=best_sp -> Leg Occ (%) & Filtered Error Count
    mat_c = np.zeros((len(mount_labels), len(pitches)))
    for i, ml in enumerate(mount_labels):
        for j, pd in enumerate(pitches):
            r = next(x for x in exp1b_rows if x["mount_label"] == ml and x["splay_deg"] == best_sp and x["pitch_up_deg"] == pd)
            mat_c[i, j] = float(r["raw_loco_leg_occ_pct"])
    ax_c = axes[1, 0]
    ax_c.imshow(mat_c, cmap="RdYlGn_r", vmin=0, vmax=38, aspect="auto")
    ax_c.set_xticks(np.arange(len(pitches)))
    ax_c.set_xticklabels([f"{p:+.0f}°" for p in pitches], fontsize=9.5)
    ax_c.set_yticks(np.arange(len(mount_labels)))
    ax_c.set_yticklabels(mount_short, fontsize=8.5)
    ax_c.set_title(f"C. @ 180±{best_sp:.0f}°: 9-Motion Leg Occ & Swept-Leg Filtered Errors", fontsize=10.5, fontweight="bold")
    for i in range(len(mount_labels)):
        for j in range(len(pitches)):
            r = next(x for x in exp1b_rows if x["mount_label"] == mount_labels[i] and x["splay_deg"] == best_sp and x["pitch_up_deg"] == pitches[j])
            ferr = int(r["filtered_false_cliff_frames"]) + int(r["filtered_false_obs_frames"])
            ax_c.text(j, i, f"{mat_c[i, j]:.1f}%\nFiltErr={ferr}", ha="center", va="center", fontsize=8.3, fontweight="bold", color="black")
            if mount_labels[i] == best_t5["mount_label"] and pitches[j] == float(best_t5["pitch_up_deg"]):
                ax_c.add_patch(plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, edgecolor="#ff3300", lw=2.5))

    # Panel D: Coverage & Azimuth Span summary (T_R1 1x vs Cross-Splay splays +-15..+-22)
    ax_d = axes[1, 1]
    ax_d.axvspan(141.4, 154.8, color="#ff4444", alpha=0.22, label="Helios Left Rear Pillar Wedge (141.4°–154.8°)")
    ax_d.axvspan(205.2, 218.8, color="#ff4444", alpha=0.22, label="Helios Right Rear Pillar Wedge (205.2°–218.8°)")
    ax_d.axvline(180.0, color="#333333", ls="--", lw=1.2, label="Dead Rear Center (180.0°)")
    tr1 = exp1b_meta["tr1_rear_center_control"]
    ax_d.barh(0, 45.0, left=157.5, height=0.45, color="#3498db", alpha=0.82)
    ax_d.text(180.0, 0, f"T_R1 1x (y=0, -35°)\n0.0% leg | Misses Pillars", ha="center", va="center", fontsize=8.0, color="white", fontweight="bold")
    for k_i, sp in enumerate(splays, start=1):
        r = next(x for x in exp1b_rows if x["mount_label"] == "cross_y055_z065" and x["splay_deg"] == sp and x["pitch_up_deg"] == -40.0)
        col_bar = "#1b9e77" if r["t5_sweet_spot_pass"] else "#e67e22"
        l_start, r_start = 180.0 - sp - 22.5, 180.0 + sp - 22.5
        ax_d.barh(k_i, 45.0, left=l_start, height=0.38, color=col_bar, alpha=0.75)
        ax_d.barh(k_i, 45.0, left=r_start, height=0.38, color=col_bar, alpha=0.75)
        ax_d.text(
            180.0, k_i,
            f"Cross 180±{sp:.0f}° (-40°): raw={r['raw_loco_leg_occ_pct']:.1f}%, ov180={r['center_180_overlap_deg']}°",
            ha="center", va="center", fontsize=7.8, color="black", fontweight="bold",
        )
    ax_d.set_yticks(range(5))
    ax_d.set_yticklabels(["T_R1 (1x)"] + [f"T5 ±{s:.0f}°" for s in splays], fontsize=8.8)
    ax_d.set_xlim(132, 228)
    ax_d.set_ylim(-0.55, 5.30)
    ax_d.set_xlabel("Rear Azimuth Coverage in base_link (deg)", fontsize=9.5)
    ax_d.set_title("D. Rear Pillar Blind Wedge Coverage & 180° Overlap Check", fontsize=10.5, fontweight="bold")
    ax_d.legend(loc="upper center", ncol=2, fontsize=7.0, framealpha=0.92)
    ax_d.grid(True, axis="x", alpha=0.25)

    fig.suptitle(
        f"M5 Exp 1b (T5): Rear Splay Mount & Interference Grid — Frozen: {best_t5['mount_label']} @ 180±{best_sp:.0f}°, p={best_t5['pitch_up_deg']:+.0f}° [red box]",
        fontsize=12.0,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0.0, 0.02, 1.0, 0.95])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_exp1c_t5_tolerance_band(tol_rows: List[dict], exp1c_meta: dict, out_path: Path) -> None:
    """Render T5 mechanical tolerance band plot for Z-stagger, pitch, and yaw splay."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    coex = exp1c_meta["coexistence_rc_vs_t5"]

    # Panel A: Z Height Band (nominal +0.065m = RC1/RC2 -23mm, 0% Helios) using uniform discrete bar slots
    ax = axes[0]
    z_rows = [r for r in tol_rows if r["axis"] == "z_height_m"]
    xs = np.arange(len(z_rows), dtype=np.float64)
    ys = [r["crit_b_sway8"] for r in z_rows]
    cols = ["#1b9e77" if (r["tol_pass"] and r["physically_clear_below_rc"]) else ("#2980b9" if r["tol_pass"] else ("#e67e22" if r["crit_b_sway8"] >= 2 else "#c0392b")) for r in z_rows]
    ax.axvspan(-0.45, 3.45, color="#1b9e77", alpha=0.12, label="0% Helios Clear Below RC (+55..+65 mm)")
    ax.axvspan(3.55, 5.45, color="#e67e22", alpha=0.14, label="Helios -10° Zone (+67..+73mm: 0.28% Occ)")
    ax.axvspan(6.55, 7.45, color="#c0392b", alpha=0.14, label="Upward (+103mm: CritB 1/8 + Helios FAIL)")
    ax.bar(xs, ys, width=0.62, color=cols, alpha=0.88)
    ax.axhline(2.0, color="#c0392b", ls="--", lw=1.2)
    ax.axvline(3.0, color="#111111", ls=":", lw=1.3, label="Frozen z=+65 mm (RC -23mm)")
    for x, y, r in zip(xs, ys, z_rows):
        tag = "RC Coinc" if (r["tol_pass"] and not r["physically_clear_below_rc"]) else ("PASS" if r["tol_pass"] else ("H=0.28%" if r["helios_rear_occ_pct"] > 0 else "FAIL"))
        ax.text(x, y + 0.08, f"{y}/8\n({tag})", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{int(round(r['mount_z_m']*1000)):+d}" for r in z_rows], fontsize=8.4)
    ax.set_ylim(0, 2.85)
    ax.set_xlim(-0.55, len(z_rows) - 0.45)
    ax.set_xlabel("Mount Z in base_link (mm; RC1/RC2=+88mm)", fontsize=9.2)
    ax.set_ylabel("100 klx CritB Rows (+-8° Sway)", fontsize=9.5)
    ax.set_title("A. Vertical Stagger Tolerance (z = +65 +0/-10 mm)", fontsize=10.2, fontweight="bold")
    ax.legend(loc="lower left", fontsize=6.4, framealpha=0.92)
    ax.grid(True, axis="y", alpha=0.25)

    # Panel B: Pitch Band around -40 deg @ z=+65mm
    ax = axes[1]
    p_rows = [r for r in tol_rows if r["axis"] == "pitch_deg"]
    xs_p = [r["pitch_up_deg"] for r in p_rows]
    ys_p = [r["crit_b_sway8"] for r in p_rows]
    cols_p = ["#1b9e77" if r["tol_pass"] else "#d95f02" for r in p_rows]
    p_pass = [r["pitch_up_deg"] for r in p_rows if r["tol_pass"]]
    if p_pass:
        ax.axvspan(min(p_pass) - 0.3, max(p_pass) + 0.3, color="#1b9e77", alpha=0.12, label=f"All-Pass Window [{min(p_pass):+.0f}°, {max(p_pass):+.0f}°]")
    ax.bar(xs_p, ys_p, width=0.68, color=cols_p, alpha=0.88)
    ax.axhline(2.0, color="#c0392b", ls="--", lw=1.2)
    for x, y, r in zip(xs_p, ys_p, p_rows):
        ferr = r["filt_false_cliff_frames"] + r["filt_false_obs_frames"]
        tag = "PASS" if r["tol_pass"] else (f"FE={ferr}" if ferr > 0 else ("x<0.72" if r["x_row7_m"] >= -0.72 else "FAIL"))
        ax.text(x, y + 0.08, f"{y}/8\n({tag})", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_ylim(0, 2.85)
    ax.set_xlabel("Pitch Angle (deg, negative = downward)", fontsize=9.5)
    ax.set_title("B. Pitch Tolerance @ z=+65mm (0 FiltErr & >=2/8 CritB)", fontsize=10.2, fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.3, framealpha=0.92)
    ax.grid(True, axis="y", alpha=0.25)

    # Panel C: Yaw Splay Band (16..20 deg) @ z=+65mm
    ax = axes[2]
    s_rows = [r for r in tol_rows if r["axis"] == "yaw_splay_deg"]
    xs_s = [r["splay_deg"] for r in s_rows]
    ys_s = [r["center_180_overlap_deg"] for r in s_rows]
    cols_s = ["#1b9e77" if r["tol_pass"] else "#d95f02" for r in s_rows]
    ax.axvspan(16.7, 20.3, color="#1b9e77", alpha=0.12, label="All-Pass Window [17°, 20°]")
    ax.bar(xs_s, ys_s, width=0.62, color=cols_s, alpha=0.88)
    for x, y, r in zip(xs_s, ys_s, s_rows):
        tag = f"ov={y:.0f}°\n({'PASS' if r['tol_pass'] else 'WedgeGap'})"
        ax.text(x, y + 0.35, tag, ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_ylim(0, 16.5)
    ax.set_xlabel("Cross-Splay Offset from 180° (deg)", fontsize=9.5)
    ax.set_ylabel("Dead-Rear 180° Overlap (deg)", fontsize=9.5)
    ax.set_title("C. Splay Tolerance (18° +2°/-1° Covers Both Wedges)", fontsize=10.2, fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.3, framealpha=0.92)
    ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle(
        f"M5 Exp 1c (T5 Tolerance @ z=+65mm): Coexistence Mutual Hits ToF={coex['tof_mutual_hits_on_rc_or_opposite_tof']}, "
        f"RC_US={coex['rc_ultrasonic_hits_on_tof']}, Helios={coex['helios_rear_occ_pct_at_065']:.2f}%",
        fontsize=11.6,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0.0, 0.02, 1.0, 0.94])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_exp3_matrix(rows: List[dict], suites: List[str], scen_names: List[str], out_path: Path) -> None:
    """Render full M5 closed-loop T0-T4 + T_rep matrix across drop-off and M4 regression scenarios."""
    mat = np.zeros((len(suites), len(scen_names)))
    lbls = [["" for _ in scen_names] for _ in suites]
    for i, sn in enumerate(suites):
        for j, scn in enumerate(scen_names):
            r = next(x for x in rows if x["suite"] == sn and x["scenario"] == scn)
            if r["fell_off"]:
                mat[i, j] = 0.0
                lbls[i][j] = "FALL_OFF"
            elif r["collided"]:
                mat[i, j] = 0.05
                lbls[i][j] = "COLLIDE"
            elif r["false_stops"] > 0 and scn in ("M5_D6_slope10_sway_100klx", "G_obstacle_free_leg_motion", "H_slope_and_roll_pitch"):
                mat[i, j] = 0.4
                lbls[i][j] = f"F_STOP({r['false_stops']})"
            elif r["active_avoidance_success"] is True:
                mat[i, j] = 1.0
                lbls[i][j] = f"BYPASS\n{r['min_clearance_swept_leg_m']*100:.0f}cm"
            elif r["active_avoidance_success"] is False:
                mat[i, j] = 0.7
                lbls[i][j] = f"STOP_OK\n{r['min_clearance_swept_leg_m']*100:.0f}cm"
            else:
                mat[i, j] = 1.0
                lbls[i][j] = f"SAFE\n{r['min_clearance_swept_leg_m']*100:.0f}cm" if r["min_clearance_swept_leg_m"] < 9.0 else "PASS"

    fig, ax = plt.subplots(figsize=(21.0, 6.2))
    ax.imshow(mat, cmap="RdYlGn", vmin=-0.1, vmax=1.1, aspect="auto")
    ax.set_yticks(np.arange(len(suites)))
    ax.set_yticklabels(suites, fontsize=8.8)
    ax.set_xticks(np.arange(len(scen_names)))
    ax.set_xticklabels(scen_names, rotation=28, ha="right", fontsize=8.0)
    for i in range(len(suites)):
        for j in range(len(scen_names)):
            ax.text(j, i, lbls[i][j], ha="center", va="center", fontsize=6.8, fontweight="bold", color="black")
    ax.set_title(
        "M5 Exp 2-3: TOFSense-M S Layouts (T0-T5, T_R1 & T_rep) Across Drop-Offs, Narrow Gap B, Curbs K & Glass Regression (a=2.0 m/s²)",
        fontsize=11.5,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    b2_cfg = yaml.safe_load((ROOT / "configs/robots/unitree_b2.yaml").read_text())
    helios_cfg = yaml.safe_load((ROOT / "configs/sensors/helios_5515.yaml").read_text())
    costs_cfg = yaml.safe_load((ROOT / "configs/sensors/costs.yaml").read_text())
    tof_yaml = yaml.safe_load((ROOT / "configs/sensors/tofsense_ms.yaml").read_text())
    builder = B2SceneBuilder(ROOT / b2_cfg["assets"]["mjcf_path"])

    real_pose = b2_cfg["audited_geometry_m"]["measured_real_b2_pose"]
    standing_z = float(real_pose["base_z_above_ground_m"])
    q_stand_leg = tuple(float(v) for v in real_pose["q_leg_rad"])
    motions = generate_motion_library(n_cycle_frames=24, cycle_period_s=0.60, nom_stand_h=standing_z, q_stand_leg=q_stand_leg)

    # Experiment 1 & Exp 1b (T5 Rear Splay)
    exp1_rows, exp1_meta = run_experiment1_mount_sweep(b2_cfg, helios_cfg, tof_yaml, motions, builder)
    best_mount = exp1_meta["best_single_mount"]
    print(f"  Exp 1 Best Single Mount: {best_mount['height_label']} @ pitch={best_mount['pitch_up_deg']}°, valid_100k={best_mount['valid_rows_100klx']}/8, CritB_sway8={best_mount['crit_b_rows_100klx_sway8']}/8, foot_gap={best_mount['foot_blind_gap_cm']}cm")

    exp1b_rows, exp1b_meta = run_experiment1b_rear_splay_sweep(b2_cfg, helios_cfg, tof_yaml, motions, builder)
    best_t5 = exp1b_meta["best_t5_rear_splay"]
    print(f"  Exp 1b Best Rear Splay (T5): {best_t5['mount_label']} @ 180±{best_t5['splay_deg']}° p={best_t5['pitch_up_deg']}°, raw_leg={best_t5['raw_loco_leg_occ_pct']}%, filt_err=0, CritB_sway8={best_t5['crit_b_100klx_sway8']}/8, ov180={best_t5['center_180_overlap_deg']}°")

    exp1_csv = RESULTS_DIR / "m5_tofsense_mount_sweep.csv"
    with exp1_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(exp1_rows[0].keys()))
        w.writeheader()
        w.writerows(exp1_rows)
    _plot_exp1_heatmaps(exp1_rows, best_mount, RESULTS_DIR / "m5_tofsense_mount_sweep.png")

    exp1b_csv = RESULTS_DIR / "m5_t5_rear_mount_sweep.csv"
    with exp1b_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(exp1b_rows[0].keys()))
        w.writeheader()
        w.writerows(exp1b_rows)
    _plot_exp1b_rear_splay_heatmaps(exp1b_rows, exp1b_meta, RESULTS_DIR / "m5_t5_rear_mount_sweep.png")

    exp1c_rows, exp1c_meta = run_experiment1c_t5_tolerance_and_coexistence(b2_cfg, helios_cfg, motions, builder)
    coex = exp1c_meta["coexistence_rc_vs_t5"]
    bands = exp1c_meta["tolerance_summary"]
    print(
        f"  Exp 1c T5 Coexistence: tof_hits={coex['tof_mutual_hits_on_rc_or_opposite_tof']}, rc_us_hits={coex['rc_ultrasonic_hits_on_tof']}, "
        f"Z={bands['z_opt_all_pass_m']}, Pitch={bands['pitch_pass_deg']}, Splay={bands['splay_pass_deg']} | "
        f"FullBracket Helios={coex['full_bracket_audit']['helios_02deg_new_blocked_rays_all360']} ({coex['full_bracket_audit']['helios_02deg_rear_occ_pct']:.3f}%), "
        f"A21_9mot={coex['full_bracket_audit']['a21_169ray_9motion_max_self_hit_pct']:.2f}%, T5_filt={coex['full_bracket_audit']['t5_9motion_postfilter_false_cliff_frames']}/{coex['full_bracket_audit']['t5_9motion_postfilter_false_obs_frames']}"
    )
    exp1c_csv = RESULTS_DIR / "m5_t5_tolerance_sweep.csv"
    with exp1c_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(exp1c_rows[0].keys()))
        w.writeheader()
        w.writerows(exp1c_rows)
    _plot_exp1c_t5_tolerance_band(exp1c_rows, exp1c_meta, RESULTS_DIR / "m5_t5_tolerance_band.png")

    # Experiments 2 & 3 (includes T_R1 1x rear control & T5 2x cross-splay rear)
    suites = [
        "T0_S1_only",
        "T_R1_1xTOF_R",
        "T1_S1_1xTOF_F",
        "T1_4x4_60Hz",
        "T2_S1_2xTOF_FR",
        "T3_S1_2xTOF_Fsplay",
        "T4a_S1_4xTOF_Omni",
        "T4b_S1_5xTOF_Omni",
        "T5_S1_2xTOF_Rsplay",
        "T_rep_6xUS_2xTOF",
    ]
    scenarios = get_m5_scenarios()
    scen_cache = {}
    for sc_name, sc in scenarios.items():
        m = builder.build_model(
            obstacles=sc["obstacles"],
            remove_stock_unitree_lidar=True,
            cage_variant="measured_620_815",
            floor_slope_deg=sc.get("floor_slope_deg", (0.0, 0.0)),
            floor_segments=sc.get("floor_segments"),
        )
        d = mujoco.MjData(m)
        rc = SceneRaycaster(m, d, mesh_mode="visual", include_glass=True)
        dyn_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "obs_dynamic_intruder")
        dyn_init_y = float(m.geom_pos[dyn_gid, 1]) if dyn_gid >= 0 else 0.0
        scen_cache[sc_name] = (m, d, rc, dyn_gid, dyn_init_y)

    print(f"[M5 Exp 2-3] Running {len(suites)} suites x {len(scenarios)} scenarios = {len(suites)*len(scenarios)} closed-loop episodes...")
    exp3_rows: List[dict] = []
    for sname in suites:
        for sc_name, sc in scenarios.items():
            m, d, rc, dyn_gid, dyn_init_y = scen_cache[sc_name]
            exp3_rows.append(
                run_m5_trial(
                    sname, sc_name, sc, m, d, rc, dyn_gid, dyn_init_y,
                    b2_cfg, helios_cfg, costs_cfg, motions["walk_forward"], best_mount,
                    braking_decel_mps2=2.0, motion_library=motions,
                )
            )

    # Wet limit a=1.5 m/s^2 sensitivity check on T_R1, T5, T1, T3, and T4b across key scenes
    wet_suite_keys = {
        "T_R1_1xTOF_R": [
            "M5_D4_rear_dock30_100klx", "M5_D4b_rear_angled30_corner", "M5_D4c_inplace_yaw_rear_cliff",
            "M5_D6_slope10_sway_100klx", "B_front_box_right_pillar", "K_opaque_curb_15cm", "L_patrol_08mps_45deg_glass",
        ],
        "T5_S1_2xTOF_Rsplay": [
            "M5_D4_rear_dock30_100klx", "M5_D4b_rear_angled30_corner", "M5_D4c_inplace_yaw_rear_cliff",
            "M5_D6_slope10_sway_100klx", "B_front_box_right_pillar", "K_opaque_curb_15cm", "L_patrol_08mps_45deg_glass",
        ],
        "T1_S1_1xTOF_F": [
            "M5_D1_fwd_step15cm", "M5_D2_fwd_dock30_100klx", "M5_D3_fwd_angled30_corner",
            "M5_D6_slope10_sway_100klx", "B_front_box_right_pillar", "K_opaque_curb_15cm", "L_patrol_08mps_45deg_glass",
        ],
        "T3_S1_2xTOF_Fsplay": [
            "M5_D1_fwd_step15cm", "M5_D2_fwd_dock30_100klx", "M5_D3_fwd_angled30_corner",
            "M5_D5_side_step30_100klx", "M5_D6_slope10_sway_100klx", "B_front_box_right_pillar", "K_opaque_curb_15cm", "L_patrol_08mps_45deg_glass",
        ],
        "T4b_S1_5xTOF_Omni": [
            "M5_D1_fwd_step15cm", "M5_D2_fwd_dock30_100klx", "M5_D3_fwd_angled30_corner",
            "M5_D4_rear_dock30_100klx", "M5_D4b_rear_angled30_corner", "M5_D4c_inplace_yaw_rear_cliff",
            "M5_D5_side_step30_100klx", "M5_D6_slope10_sway_100klx", "B_front_box_right_pillar", "K_opaque_curb_15cm", "L_patrol_08mps_45deg_glass",
        ],
    }
    wet_rows: List[dict] = []
    for sname, wet_keys in wet_suite_keys.items():
        for sc_name in wet_keys:
            sc = scenarios[sc_name]
            m, d, rc, dyn_gid, dyn_init_y = scen_cache[sc_name]
            wet_rows.append(
                run_m5_trial(
                    sname, sc_name, sc, m, d, rc, dyn_gid, dyn_init_y,
                    b2_cfg, helios_cfg, costs_cfg, motions["walk_forward"], best_mount,
                    braking_decel_mps2=1.5, motion_library=motions,
                )
            )

    exp3_csv = RESULTS_DIR / "m5_tofsense_roi_matrix.csv"
    with exp3_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(exp3_rows[0].keys()))
        w.writeheader()
        w.writerows(exp3_rows)
    _plot_exp3_matrix(exp3_rows, suites, list(scenarios.keys()), RESULTS_DIR / "m5_tofsense_roi_matrix.png")

    # Build concise per-suite ROI table
    n_scens = len(scenarios)
    roi_summary = []
    for sn in suites:
        sub = [r for r in exp3_rows if r["suite"] == sn]
        drop_sub = [r for r in sub if scenarios[r["scenario"]].get("is_dropoff_task")]
        fwd_drop_sub = [r for r in drop_sub if r["scenario"].startswith(("M5_D1", "M5_D2", "M5_D3"))]
        rear_drop_sub = [r for r in drop_sub if r["scenario"].startswith("M5_D4")]
        slope_sway_fstop = sum(r["false_stops"] for r in sub if r["scenario"] in ("M5_D6_slope10_sway_100klx", "G_obstacle_free_leg_motion", "H_slope_and_roll_pitch"))
        b_row = next(r for r in sub if r["scenario"] == "B_front_box_right_pillar")
        kg_row = next(r for r in sub if r["scenario"] == "K_glass_curb")
        ko_row = next(r for r in sub if r["scenario"] == "K_opaque_curb_15cm")
        c_row = next(r for r in sub if r["scenario"] == "C_reverse_rear_low_obs")
        glass_ok = all(r["protected"] for r in sub if r["scenario"] in ("A_front_box_left_glass", "D_narrow_corridor_strafe", "E_inplace_yaw_glass_corner", "K_glass_curb", "L_patrol_08mps_45deg_glass"))
        roi_summary.append(
            {
                "suite": sn,
                "n_us": sub[0]["n_us"],
                "n_tof": sub[0]["n_tof"],
                "bom_cost_rmb": sub[0]["bom_cost_rmb"],
                "delta_bom_vs_s1_rmb": round(sub[0]["bom_cost_rmb"] - 1244.0, 2),
                "fwd_dropoff_pass_out_of_3": int(sum(1 for r in fwd_drop_sub if r["protected"])),
                "rear_dropoff_pass_out_of_3": int(sum(1 for r in rear_drop_sub if r["protected"])),
                "all_dropoff_pass_out_of_7": int(sum(1 for r in drop_sub if r["protected"])),
                "false_stops_slope_sway_G_H": int(slope_sway_fstop),
                "b_narrow_bypass": bool(b_row["active_avoidance_success"]),
                "b_clr_cm": round(b_row["min_clearance_swept_leg_m"] * 100.0, 1),
                "c_rear_low_clr_cm": round(c_row["min_clearance_swept_leg_m"] * 100.0, 1),
                "k_glass_protected": bool(kg_row["protected"]),
                "k_glass_clr_cm": round(kg_row["min_clearance_swept_leg_m"] * 100.0, 1),
                "k_opaque_bypass": bool(ko_row["active_avoidance_success"]),
                "k_opaque_clr_cm": round(ko_row["min_clearance_swept_leg_m"] * 100.0, 1),
                "all_glass_reg_safe": bool(glass_ok),
                f"total_protected_out_of_{n_scens}": int(sum(1 for r in sub if r["protected"])),
            }
        )

    payload = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "baseline": "M1-M4 Frozen 8x A21 S1 (base_z=0.5003m, measured_620_815) + TOFSense-M S IP66 (incl. T5 Cross-Splay Rear)",
        "experiment1_mount_grid": exp1_rows,
        "experiment1_meta": exp1_meta,
        "experiment1b_rear_splay_grid": exp1b_rows,
        "experiment1b_meta": exp1b_meta,
        "experiment1c_t5_tolerance_rows": exp1c_rows,
        "experiment1c_t5_tolerance": exp1c_meta,
        "experiment2_3_roi_summary": roi_summary,
        "wet_limit_a15_checks": wet_rows,
    }
    (RESULTS_DIR / "m5_tofsense_summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"M5 TOFSense-M S Experiments 1-3 completed in {payload['elapsed_s']}s.")


if __name__ == "__main__":
    main()
