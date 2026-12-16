"""M2 Revised Physical Limit, Stratified Height & Anti-Glass Experiment (DYP-A21BYY4W-V1.0).

Implements all requirements from the M2 Revised Specification:
  1. DYP-A21BYY4W-V1.0 physical 90-deg horizontal mount:
       - Nominal rotated90: 70 deg (H) x 50 deg (V), min_range = 0.03 m
       - Narrow kit rotated90 (E08/E09 bound): 65 deg (H) x 40 deg (V), min_range = 0.03 m
       - Legacy upright control: 50 deg (H) x 70 deg (V)
  2. Ground reflection limit sweep (0.02 m step) across Smooth (<=55°) & Rough (<=75°) floors
     measuring exact blind gap strictly outside conservative CropBox for h={0.15, 0.30, 0.50} m.
  3. Stratified assessment:
       - L1 (h=0.15 m): Near-field reference
       - L2 (h=0.30 m): Hard collision core KPI outside CropBox + 10 cm (0-1 m) + 4-pillar fill
       - L3 (h=0.50 m & 0.95 m): Pure ultrasonic 360° transparent glass coverage (±15°/±25°)
  4. Omnidirectional Schemes A (8x), B (9x), B2 (9x sym), C (10x) + full 10-motion leg check.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import ListedColormap, BoundaryNorm
import mujoco
import numpy as np
import yaml

from configs.layouts.ultrasonic_candidates import build_layout_sensors
from controllers.motion_library import generate_motion_library
from geometry.coverage import (
    CELL_DETECTED_POST_FILTER,
    CELL_ROBOT_OCCUPIED,
    Robot3DCollisionChecker,
    evaluate_obstacle_grid_coverage,
    ray_aabb_first_hit,
)
from geometry.envelope import AxisAlignedBox
from geometry.raycaster import SceneRaycaster
from geometry.scene_builder import B2SceneBuilder, set_b2_pose
from geometry.ultrasonic_coverage import (
    compute_outside_cropbox_metrics,
    evaluate_ultrasonic_layout,
)
from sensors.datatypes import HitEntityType
from sensors.helios_5515 import Helios5515Config, Helios5515Sensor
from sensors.ultrasonic import EchoMode, GroundEchoModel, UltrasonicConfig, UltrasonicSensor

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"


def _measure_cropbox_edge_gap_lateral(
    rc_flat: SceneRaycaster,
    base_pos: np.ndarray,
    box_cons: AxisAlignedBox,
    mount_z_m: float,
    pitch_up_deg: float,
    h_fov_native: float,
    v_fov_native: float,
    roll_deg: float,
    obs_height_m: float,
    ground_echo_model: GroundEchoModel,
    ground_max_inc_deg: float,
) -> float | None:
    """Measure exact nearest obstacle gap (m) outside conservative CropBox Y-edge (0.315 m) at 0.02 m step."""
    ys = np.round(np.arange(box_cons.ymax + 0.095, 3.00 + 1e-9, 0.02), 2)
    half_xy = 0.075
    s = UltrasonicSensor(
        UltrasonicConfig(
            sensor_id="W_probe",
            model_name="A21",
            mount_xyz_m=np.array([-0.03, 0.160, mount_z_m]),
            yaw_deg=90.0,
            pitch_up_deg=pitch_up_deg,
            roll_deg=roll_deg,
            h_fov_deg=h_fov_native,
            v_fov_deg=v_fov_native,
            min_range_m=0.03,
            max_range_m=5.0,
            echo_mode=EchoMode.NEAREST_VALID,
            ground_echo_model=ground_echo_model,
            ground_max_incidence_deg=ground_max_inc_deg,
            num_rays=169,
        )
    )
    origin_w = base_pos + s.t_base_sensor
    dirs_w = s.dirs_base
    raw = rc_flat.cast_rays(origin_w, dirs_w, cutoff_m=5.0)
    env_dists = np.where(raw["distances_m"] >= 0.0, raw["distances_m"], np.inf)
    types = raw["hit_types"]
    inc_deg = np.rad2deg(np.arccos(np.clip(np.abs(np.sum(-dirs_w * raw["normals_world"], axis=1)), 0.0, 1.0)))
    is_self = (types == HitEntityType.ROBOT_TRUNK.value) | (types == HitEntityType.ROBOT_LEG.value)
    is_ground = types == HitEntityType.GROUND.value
    ground_eff = is_ground & ((ground_echo_model == GroundEchoModel.IDEAL_GEOMETRIC) | (inc_deg <= ground_max_inc_deg))
    clutter_mask = (is_self | ground_eff) & (env_dists >= 0.03) & (env_dists <= 5.0)
    first_clutter = float(np.min(env_dists[clutter_mask])) if np.any(clutter_mask) else np.inf

    for y_center in ys:
        bmin = np.array([-0.03 - half_xy, float(y_center) - half_xy, 0.0], dtype=np.float64)
        bmax = np.array([-0.03 + half_xy, float(y_center) + half_xy, obs_height_m], dtype=np.float64)
        hmask, t_enter = ray_aabb_first_hit(origin_w, dirs_w, bmin, bmax)
        phys_hit = hmask & (t_enter < env_dists) & (t_enter >= 0.03) & (t_enter <= 5.0)
        if np.any(phys_hit) and float(np.min(t_enter[phys_hit])) < first_clutter:
            obs_near_y = float(y_center - half_xy)
            return round(max(0.0, obs_near_y - float(box_cons.ymax)), 3)
    return None


def _measure_cropbox_edge_gap_rear(
    rc_flat: SceneRaycaster,
    base_pos: np.ndarray,
    box_cons: AxisAlignedBox,
    mount_z_m: float,
    pitch_up_deg: float,
    h_fov_native: float,
    v_fov_native: float,
    roll_deg: float,
    obs_height_m: float,
    ground_echo_model: GroundEchoModel,
    ground_max_inc_deg: float,
) -> float | None:
    """Measure exact nearest obstacle gap (m) strictly behind CropBox X-min (-0.670 m) at 0.02 m step."""
    xs = np.round(np.arange(box_cons.xmin - 0.075, -3.00 - 1e-9, -0.02), 2)
    half_xy = 0.075
    s = UltrasonicSensor(
        UltrasonicConfig(
            sensor_id="R_probe",
            model_name="A21",
            mount_xyz_m=np.array([-0.435, 0.0, mount_z_m]),
            yaw_deg=180.0,
            pitch_up_deg=pitch_up_deg,
            roll_deg=roll_deg,
            h_fov_deg=h_fov_native,
            v_fov_deg=v_fov_native,
            min_range_m=0.03,
            max_range_m=5.0,
            echo_mode=EchoMode.NEAREST_VALID,
            ground_echo_model=ground_echo_model,
            ground_max_incidence_deg=ground_max_inc_deg,
            num_rays=169,
        )
    )
    origin_w = base_pos + s.t_base_sensor
    dirs_w = s.dirs_base
    raw = rc_flat.cast_rays(origin_w, dirs_w, cutoff_m=5.0)
    env_dists = np.where(raw["distances_m"] >= 0.0, raw["distances_m"], np.inf)
    types = raw["hit_types"]
    inc_deg = np.rad2deg(np.arccos(np.clip(np.abs(np.sum(-dirs_w * raw["normals_world"], axis=1)), 0.0, 1.0)))
    is_self = (types == HitEntityType.ROBOT_TRUNK.value) | (types == HitEntityType.ROBOT_LEG.value)
    is_ground = types == HitEntityType.GROUND.value
    ground_eff = is_ground & ((ground_echo_model == GroundEchoModel.IDEAL_GEOMETRIC) | (inc_deg <= ground_max_inc_deg))
    clutter_mask = (is_self | ground_eff) & (env_dists >= 0.03) & (env_dists <= 5.0)
    first_clutter = float(np.min(env_dists[clutter_mask])) if np.any(clutter_mask) else np.inf

    for x_center in xs:
        bmin = np.array([float(x_center) - half_xy, -half_xy, 0.0], dtype=np.float64)
        bmax = np.array([float(x_center) + half_xy, +half_xy, obs_height_m], dtype=np.float64)
        hmask, t_enter = ray_aabb_first_hit(origin_w, dirs_w, bmin, bmax)
        phys_hit = hmask & (t_enter < env_dists) & (t_enter >= 0.03) & (t_enter <= 5.0)
        if np.any(phys_hit) and float(np.min(t_enter[phys_hit])) < first_clutter:
            obs_near_x = float(x_center + half_xy)
            return round(max(0.0, float(box_cons.xmin) - obs_near_x), 3)
    return None


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    b2_cfg = yaml.safe_load((ROOT / "configs/robots/unitree_b2.yaml").read_text())
    helios_cfg = yaml.safe_load((ROOT / "configs/sensors/helios_5515.yaml").read_text())
    pose_cfg = b2_cfg["audited_geometry_m"]["measured_real_b2_pose"]
    standing_z = float(pose_cfg["base_z_above_ground_m"])
    q_stand_leg = tuple(float(v) for v in pose_cfg["q_leg_rad"])
    q_stand = list(q_stand_leg) * 4
    base_pos = np.array([0.0, 0.0, standing_z])
    base_quat = np.array([1.0, 0.0, 0.0, 0.0])

    env_cfg = b2_cfg["envelopes_base_link"]
    box_cons = AxisAlignedBox("cons", **env_cfg["self_filter_box_conservative_legs"])
    box_body = AxisAlignedBox("body", **env_cfg["self_filter_box_body_only"])
    trunk_xy = (box_body.xmin, box_body.xmax, box_body.ymin, box_body.ymax)
    sector_ref_xy = (-0.4234, 0.4310, -0.2291, 0.2291)

    builder = B2SceneBuilder(ROOT / b2_cfg["assets"]["mjcf_path"])
    m_flat = builder.build_model(obstacles=(), remove_stock_unitree_lidar=True, cage_variant="measured_620_815")
    d_flat = mujoco.MjData(m_flat)
    set_b2_pose(m_flat, d_flat, base_pos, base_quat, q_stand)
    rc_flat = SceneRaycaster(m_flat, d_flat, mesh_mode="visual")

    m_slope = builder.build_model(
        obstacles=(), remove_stock_unitree_lidar=True, floor_slope_deg=(5.0, 0.0), cage_variant="measured_620_815"
    )
    d_slope = mujoco.MjData(m_slope)
    set_b2_pose(m_slope, d_slope, base_pos, base_quat, q_stand)
    rc_slope = SceneRaycaster(m_slope, d_slope, mesh_mode="visual")

    # ------------------------------------------------------------------
    # Part 1: Ground Reflection Sweep (H70xV50 vs H65xV40, z=-0.06 & +0.03)
    # ------------------------------------------------------------------
    print("[1/5] Sweeping horizontal A21 ground-clutter limits (V=50° vs V=40°, z=-0.06m vs +0.03m)...")
    beam_specs = [
        ("A21_H70xV50_rot90", 50.0, 70.0, 90.0),
        ("A21_H65xV40_rot90", 40.0, 65.0, 90.0),
    ]
    pitches = list(np.arange(-15.0, 25.0 + 1e-6, 5.0))
    sweep_rows = []
    for blabel, hf_nat, vf_nat, roll_deg in beam_specs:
        for z_m in (-0.06, 0.03):
            for p_deg in pitches:
                cfg_chk = UltrasonicConfig(
                    sensor_id="W_chk",
                    model_name=blabel,
                    mount_xyz_m=np.array([-0.03, 0.160, z_m]),
                    yaw_deg=90.0,
                    pitch_up_deg=float(p_deg),
                    roll_deg=roll_deg,
                    h_fov_deg=hf_nat,
                    v_fov_deg=vf_nat,
                    min_range_m=0.03,
                    max_range_m=5.0,
                    echo_mode=EchoMode.NEAREST_VALID,
                    ground_echo_model=GroundEchoModel.IDEAL_GEOMETRIC,
                    num_rays=169,
                )
                _, dg_f = UltrasonicSensor(cfg_chk).measure(rc_flat, base_pos, base_quat)
                o_s, dg_s = UltrasonicSensor(cfg_chk).measure(rc_slope, base_pos, base_quat)

                is_gf = dg_f.ray_hit_types == HitEntityType.GROUND.value
                is_gs = dg_s.ray_hit_types == HitEntityType.GROUND.value
                min_inc_f = float(np.rad2deg(np.min(dg_f.ray_incidence_rad[is_gf]))) if np.any(is_gf) else 90.0
                min_inc_s = float(np.rad2deg(np.min(dg_s.ray_incidence_rad[is_gs]))) if np.any(is_gs) else 90.0

                g15_lat = _measure_cropbox_edge_gap_lateral(
                    rc_flat, base_pos, box_cons, z_m, float(p_deg), hf_nat, vf_nat, roll_deg, 0.15,
                    GroundEchoModel.SPECULAR_ANGLE_GATED, 55.0,
                )
                g30_lat = _measure_cropbox_edge_gap_lateral(
                    rc_flat, base_pos, box_cons, z_m, float(p_deg), hf_nat, vf_nat, roll_deg, 0.30,
                    GroundEchoModel.SPECULAR_ANGLE_GATED, 55.0,
                )
                g50_lat = _measure_cropbox_edge_gap_lateral(
                    rc_flat, base_pos, box_cons, z_m, float(p_deg), hf_nat, vf_nat, roll_deg, 0.50,
                    GroundEchoModel.SPECULAR_ANGLE_GATED, 55.0,
                )
                g30_rear = _measure_cropbox_edge_gap_rear(
                    rc_flat, base_pos, box_cons, z_m, float(p_deg), hf_nat, vf_nat, roll_deg, 0.30,
                    GroundEchoModel.SPECULAR_ANGLE_GATED, 55.0,
                )

                eff_h, eff_v = UltrasonicSensor(cfg_chk).effective_hv_fov_deg
                sweep_rows.append(
                    {
                        "beam": blabel,
                        "eff_h_fov_deg": round(eff_h, 1),
                        "eff_v_fov_deg": round(eff_v, 1),
                        "mount_z_m": z_m,
                        "sensor_world_z_m": round(standing_z + z_m, 4),
                        "pitch_up_deg": float(p_deg),
                        "bottom_edge_deg": round(float(p_deg) - 0.5 * eff_v, 1),
                        "min_inc_flat_deg": round(min_inc_f, 1),
                        "min_inc_slope5_deg": round(min_inc_s, 1),
                        "zero_smooth55_flat": min_inc_f > 55.0,
                        "zero_smooth55_slope5": min_inc_s > 55.0,
                        "zero_rough75_flat": min_inc_f > 75.0,
                        "zero_rough75_slope5": min_inc_s > 75.0,
                        "h15_cropbox_gap_lat_m": g15_lat,
                        "h30_cropbox_gap_lat_m": g30_lat,
                        "h50_cropbox_gap_lat_m": g50_lat,
                        "h30_cropbox_gap_rear_m": g30_rear,
                        "h30_lat_within_10cm": (g30_lat is not None and g30_lat <= 0.10),
                    }
                )

    csv_sw = RESULTS_DIR / "m2_physical_limit_ground_sweep.csv"
    with csv_sw.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sweep_rows[0].keys()))
        w.writeheader()
        w.writerows(sweep_rows)

    # ------------------------------------------------------------------
    # Part 2: Stratified L1 (0.15m), L2 (0.30m), L3 (0.50 & 0.95m Glass)
    # ------------------------------------------------------------------
    print("[2/5] Evaluating Schemes A/B/B2/C + Narrow/Rough/Legacy across L1(0.15m), L2(0.30m), L3(0.50+0.95m Glass)...")
    checker = Robot3DCollisionChecker(m_flat, d_flat, mesh_mode="visual")
    s_5515 = Helios5515Sensor(
        Helios5515Config.from_yaml_dict(helios_cfg, "measured_b2_real_cage", azimuth_step_deg=0.2)
    )

    # 0.05m encrypted near-field grid for L1 (0.15m) & L2 (0.30m)
    gx_005 = np.round(np.arange(-1.60, 1.60 + 1e-9, 0.05), 2)
    gy_005 = np.round(np.arange(-1.40, 1.40 + 1e-9, 0.05), 2)
    lidar_005 = evaluate_obstacle_grid_coverage(
        s_5515, rc_flat, base_pos, base_quat, checker, sector_ref_xy, box_cons, [0.15, 0.30], gx_005, gy_005, probe_width_xy=0.15
    )

    # 0.10m full 0-3m baseline: load [0.15, 0.30, 0.50] from M1 NPZ + compute 0.95m directly
    m1_npz = np.load(RESULTS_DIR / "task1_per_cell_primary_0.2deg.npz")
    gx_f, gy_f = m1_npz["grid_x"], m1_npz["grid_y"]
    m1_heights = [float(x) for x in m1_npz["heights_m"]]
    lidar_095 = evaluate_obstacle_grid_coverage(
        s_5515, rc_flat, base_pos, base_quat, checker, sector_ref_xy, box_cons, [0.95], gx_f, gy_f, probe_width_xy=0.15
    )
    all_heights = [0.15, 0.30, 0.50, 0.95]
    lidar_full = {
        "grid_x": gx_f,
        "grid_y": gy_f,
        "grids_by_height": {
            0.15: m1_npz["cause_grids"][m1_heights.index(0.15)],
            0.30: m1_npz["cause_grids"][m1_heights.index(0.30)],
            0.50: m1_npz["cause_grids"][m1_heights.index(0.50)],
            0.95: lidar_095["grids_by_height"][0.95],
        },
        "occupied_by_height": {
            0.15: m1_npz["occupied_by_height"][m1_heights.index(0.15)],
            0.30: m1_npz["occupied_by_height"][m1_heights.index(0.30)],
            0.50: m1_npz["occupied_by_height"][m1_heights.index(0.50)],
            0.95: lidar_095["occupied_by_height"][0.95],
        },
    }
    lidar_det_030 = lidar_full["grids_by_height"][0.30] == CELL_DETECTED_POST_FILTER
    lidar_det_030_005 = lidar_005["grids_by_height"][0.30] == CELL_DETECTED_POST_FILTER

    pillar_intervals = json.loads((RESULTS_DIR / "task1_summary.json").read_text())["pillar_shadow_azimuth_intervals_deg"]
    Xf, Yf = np.meshgrid(gx_f, gy_f, indexing="ij")
    az_grid_deg = np.mod(np.rad2deg(np.arctan2(Yf, Xf - 0.34218)), 360.0)
    r_grid_m = np.hypot(Xf - 0.34218, Yf)
    front_pw_mask = (((az_grid_deg >= 55.2) & (az_grid_deg <= 67.4)) | ((az_grid_deg >= 292.6) & (az_grid_deg <= 304.8))) & (r_grid_m <= 3.0)
    rear_pw_mask = (((az_grid_deg >= 141.4) & (az_grid_deg <= 154.8)) | ((az_grid_deg >= 205.2) & (az_grid_deg <= 218.8))) & (r_grid_m <= 3.0)
    all4_pw_mask = front_pw_mask | rear_pw_mask

    # Candidate matrix: (short_key, layout_type, hf_nat, vf_nat, roll, z_m, pitch_deg, gmax_inc, layer_mode, fc_p, rc_p)
    cand_matrix = [
        ("Legacy_Upright_6x_V70xH50", "6_2L2R2B", 70.0, 50.0, 90.0, 0.03, 5.0, 55.0, "uniform", None, None),
        ("SchemeA_8x_H70xV50_Smooth", "scheme_a_8_omni", 50.0, 70.0, 90.0, -0.06, -5.0, 55.0, "auto", None, None),
        ("SchemeB_9x_H70xV50_Smooth", "scheme_b_9_omni", 50.0, 70.0, 90.0, -0.06, -5.0, 55.0, "auto", None, None),
        ("SchemeB2_9sym_H70xV50_Smooth", "scheme_b2_9_sym", 50.0, 70.0, 90.0, -0.06, -5.0, 55.0, "auto", None, None),
        ("SchemeC_10x_H70xV50_Smooth", "scheme_c_10_omni", 50.0, 70.0, 90.0, -0.06, -5.0, 55.0, "auto", None, None),
        ("SchemeC_10x_H65xV40_Smooth", "scheme_c_10_omni", 40.0, 65.0, 90.0, -0.06, -10.0, 55.0, "auto", None, None),
        ("SchemeB_9x_H70xV50_Rough75", "scheme_b_9_omni", 50.0, 70.0, 90.0, -0.06, 15.0, 75.0, "auto", None, None),
        ("SchemeB_9x_H65xV40_Rough75", "scheme_b_9_omni", 40.0, 65.0, 90.0, -0.06, 10.0, 75.0, "auto", None, None),
        ("SchemeB8_F1_8x_H70xV50_Allp-5", "scheme_b_8_f1_omni", 50.0, 70.0, 90.0, -0.06, -5.0, 55.0, "auto", -5.0, -5.0),
        ("SchemeB8_F1_8x_H70xV50_Fc0Rc0", "scheme_b_8_f1_omni", 50.0, 70.0, 90.0, -0.06, -5.0, 55.0, "auto", 0.0, 0.0),
        ("SchemeB8_F1_8x_H70xV50_Fc5Rc0", "scheme_b_8_f1_omni", 50.0, 70.0, 90.0, -0.06, -5.0, 55.0, "auto", 5.0, 0.0),
        ("SchemeB8_F1_8x_H70xV50_Fc10Rc0", "scheme_b_8_f1_omni", 50.0, 70.0, 90.0, -0.06, -5.0, 55.0, "auto", 10.0, 0.0),
        ("SchemeB8_F1_8x_H65xV40_Fc5Rc0", "scheme_b_8_f1_omni", 40.0, 65.0, 90.0, -0.06, -5.0, 55.0, "auto", 5.0, 0.0),
        ("SchemeB8_F1_8x_H70xV50_Fc5Rc0_Rough75", "scheme_b_8_f1_omni", 50.0, 70.0, 90.0, -0.06, -5.0, 75.0, "auto", 5.0, 0.0),
    ]

    layout_summary = {}
    visual_005_cache = {}
    for key, ltype, hf_nat, vf_nat, roll_d, z_m, p_deg, gmax_inc, lmode, fc_p, rc_p in cand_matrix:
        ss = build_layout_sensors(
            ltype, key, hf_nat, vf_nat, roll_deg=roll_d, mount_z_m=z_m, pitch_up_deg=p_deg,
            min_range_m=0.03, max_range_m=5.0, sample_period_s=0.055, output_delay_s=0.015,
            use_waist_cleared_x=True, num_rays=169, layered_z_mode=lmode,
            front_center_pitch_deg=fc_p, rear_center_pitch_deg=rc_p,
            front_cheek_pitch_deg=(-5.0 if "Allp-5" in key else None),
            waist_pitch_deg=(-5.0 if "Allp-5" in key else None),
        )
        for s in ss:
            s.cfg.ground_max_incidence_deg = gmax_inc

        u005 = evaluate_ultrasonic_layout(
            ss, rc_flat, base_pos, base_quat, lidar_005["occupied_by_height"], sector_ref_xy,
            lidar_005["grids_by_height"], [0.15, 0.30], gx_005, gy_005, glass_eval=False,
        )
        ufull = evaluate_ultrasonic_layout(
            ss, rc_flat, base_pos, base_quat, lidar_full["occupied_by_height"], sector_ref_xy,
            lidar_full["grids_by_height"], all_heights, gx_f, gy_f, glass_eval=True,
        )
        visual_005_cache[key] = u005

        l2_010m = compute_outside_cropbox_metrics(
            gx_f, gy_f, base_pos, lidar_full["occupied_by_height"][0.30], sector_ref_xy, box_cons,
            lidar_det_030, ufull["us_eff_by_height"][0.30], margin_m=0.10,
        )
        l2_005m = compute_outside_cropbox_metrics(
            gx_005, gy_005, base_pos, lidar_005["occupied_by_height"][0.30], sector_ref_xy, box_cons,
            lidar_det_030_005, u005["us_eff_by_height"][0.30], margin_m=0.10,
        )

        # Pillar fill breakdown at h=0.30 and h=0.50
        pw_info = {}
        for hv in (0.30, 0.50):
            l_miss = (lidar_full["grids_by_height"][hv] != CELL_DETECTED_POST_FILTER) & (~lidar_full["occupied_by_height"][hv])
            ue = ufull["us_eff_by_height"][hv]
            nf, nff = int(np.sum(front_pw_mask & l_miss)), int(np.sum(front_pw_mask & l_miss & ue))
            nr, nrf = int(np.sum(rear_pw_mask & l_miss)), int(np.sum(rear_pw_mask & l_miss & ue))
            na, naf = int(np.sum(all4_pw_mask & l_miss)), int(np.sum(all4_pw_mask & l_miss & ue))
            pw_info[f"h{int(round(hv*100)):03d}"] = {
                "front_2pillar_fill_pct": round(100.0 * nff / max(1, nf), 2),
                "rear_2pillar_fill_pct": round(100.0 * nrf / max(1, nr), 2),
                "all_4pillar_fill_pct": round(100.0 * naf / max(1, na), 2),
            }

        eff_h, eff_v = ss[0].effective_hv_fov_deg
        r15_05 = next(r for r in u005["summary_by_height"] if abs(r["height_m"] - 0.15) < 1e-4)
        r30_10 = next(r for r in ufull["summary_by_height"] if abs(r["height_m"] - 0.30) < 1e-4)
        r50_10 = next(r for r in ufull["summary_by_height"] if abs(r["height_m"] - 0.50) < 1e-4)
        r95_10 = next(r for r in ufull["summary_by_height"] if abs(r["height_m"] - 0.95) < 1e-4)

        layout_summary[key] = {
            "num_sensors": ufull["num_sensors"],
            "effective_fov_hv_deg": [round(eff_h, 1), round(eff_v, 1)],
            "pitch_up_deg": p_deg,
            "ground_max_inc_deg": gmax_inc,
            "min_trigger_groups": ufull["min_trigger_groups"],
            "worst_case_grouped_latency_ms": ufull["worst_case_grouped_latency_ms"],
            "mean_self_hit_ratio_pct": ufull["mean_self_hit_ratio_pct"],
            "mean_ground_eff_ratio_pct": ufull["mean_ground_eff_ratio_pct"],
            "L1_h015_ref_005m": {
                "all_0_1m_combined_pct": r15_05["all_0_1m_combined_eff_pct"],
                "rlr_0_1m_combined_pct": r15_05["rear_left_right_0_1m_combined_eff_pct"],
                "rlr_0_1m_blind_fill_pct": r15_05["rear_left_right_0_1m_blindspot_filled_eff_pct"],
            },
            "L2_h030_core": {
                "outside_cropbox_10cm_010m_grid": l2_010m,
                "outside_cropbox_10cm_005m_grid": l2_005m,
                "all_0_1m_combined_pct": r30_10["all_0_1m_combined_eff_pct"],
                "rear_0_1m_combined_pct": r30_10["rear_0_1m_combined_eff_pct"],
                "pillar_fill_h030": pw_info["h030"],
            },
            "L3_glass_pure_us": {
                "h050_all_0_3m_pure_us_eff_pct": r50_10["all_0_3m_us_only_eff_pct"],
                "h050_all_0_3m_glass25_rad_pct": r50_10["all_0_3m_pure_us_glass25_rad_pct"],
                "h050_all_0_3m_glass15_rad_pct": r50_10["all_0_3m_pure_us_glass15_rad_pct"],
                "h050_all_0_3m_glass25_axis_pct": r50_10["all_0_3m_pure_us_glass25_axis_pct"],
                "h050_front_0_3m_glass25_rad_pct": r50_10["front_0_3m_pure_us_glass25_rad_pct"],
                "h050_rear_0_3m_glass25_rad_pct": r50_10["rear_0_3m_pure_us_glass25_rad_pct"],
                "h095_all_0_3m_pure_us_eff_pct": r95_10["all_0_3m_us_only_eff_pct"],
                "h095_all_0_3m_glass25_rad_pct": r95_10["all_0_3m_pure_us_glass25_rad_pct"],
                "h095_all_0_3m_glass15_rad_pct": r95_10["all_0_3m_pure_us_glass15_rad_pct"],
                "h095_front_0_3m_glass25_rad_pct": r95_10["front_0_3m_pure_us_glass25_rad_pct"],
                "h095_rear_0_3m_glass25_rad_pct": r95_10["rear_0_3m_pure_us_glass25_rad_pct"],
                "h095_5515_plus_us_all_0_3m_pct": r95_10["all_0_3m_combined_eff_pct"],
                "pillar_fill_h050": pw_info["h050"],
            },
        }

    # ------------------------------------------------------------------
    # Part 3: Mandatory 10-Motion Dynamic Self-Hit Audit (walk_forward + sway)
    # ------------------------------------------------------------------
    print("[3/5] Running full 10-motion leg-clearance audit (layered safe vs uniform z=-0.06m)...")
    motions = generate_motion_library(n_cycle_frames=24, cycle_period_s=0.60, nom_stand_h=standing_z, q_stand_leg=q_stand_leg)
    motion_audit = {}
    audit_cases = [
        ("SchemeA_8x_LayeredSafe_p-5", "scheme_a_8_omni", 50.0, 70.0, -0.06, -5.0, "auto", None, None),
        ("SchemeB_9x_LayeredSafe_p-5", "scheme_b_9_omni", 50.0, 70.0, -0.06, -5.0, "auto", None, None),
        ("SchemeB8_F1_H70xV50_Fc5Rc0", "scheme_b_8_f1_omni", 50.0, 70.0, -0.06, -5.0, "auto", 5.0, 0.0),
        ("SchemeB8_F1_H70xV50_Fc10Rc0", "scheme_b_8_f1_omni", 50.0, 70.0, -0.06, -5.0, "auto", 10.0, 0.0),
        ("SchemeB8_F1_H70xV50_Allp-5", "scheme_b_8_f1_omni", 50.0, 70.0, -0.06, -5.0, "auto", -5.0, -5.0),
        ("SchemeB8_F1_H65xV40_Fc5Rc0", "scheme_b_8_f1_omni", 40.0, 65.0, -0.06, -5.0, "auto", 5.0, 0.0),
        ("SchemeB2_9sym_LayeredSafe_p-5", "scheme_b2_9_sym", 50.0, 70.0, -0.06, -5.0, "auto", None, None),
        ("SchemeC_10x_LayeredSafe_p-5", "scheme_c_10_omni", 50.0, 70.0, -0.06, -5.0, "auto", None, None),
        ("SchemeC_10x_H65xV40_Layered_p-10", "scheme_c_10_omni", 40.0, 65.0, -0.06, -10.0, "auto", None, None),
        ("SchemeA_8x_UNIFORM_z-0.06_p-5_UNSAFE", "scheme_a_8_omni", 50.0, 70.0, -0.06, -5.0, "uniform", None, None),
        ("SchemeC_10x_LieSafe_p-5", "scheme_c_10_omni", 50.0, 70.0, -0.06, -5.0, "lie_safe", None, None),
    ]
    for name, ltype, hf_n, vf_n, z_m, p_d, lmode, fc_p, rc_p in audit_cases:
        ss = build_layout_sensors(
            ltype, name, hf_n, vf_n, roll_deg=90.0, mount_z_m=z_m, pitch_up_deg=p_d,
            min_range_m=0.03, max_range_m=5.0, num_rays=81, layered_z_mode=lmode,
            front_center_pitch_deg=fc_p, rear_center_pitch_deg=rc_p,
            front_cheek_pitch_deg=(-5.0 if "Allp-5" in name else None),
            waist_pitch_deg=(-5.0 if "Allp-5" in name else None),
        )
        walk_max = sway_max = gait9_max = lie_max = 0.0
        gait9_worst = lie_worst = ""
        for mn, frames in motions.items():
            for s in ss:
                mv = 0.0
                for fr in frames:
                    set_b2_pose(m_flat, d_flat, fr.base_pos_world, fr.base_quat_wxyz, fr.leg_joints_12)
                    _, dg = s.measure(rc_flat, fr.base_pos_world, fr.base_quat_wxyz)
                    mv = max(mv, 100.0 * dg.self_hit_ratio)
                if mn == "walk_forward":
                    walk_max = max(walk_max, mv)
                if mn == "roll_pitch_sway":
                    sway_max = max(sway_max, mv)
                if mn == "lie_down_and_stand_up":
                    if mv > lie_max:
                        lie_max, lie_worst = mv, s.cfg.sensor_id
                else:
                    if mv > gait9_max:
                        gait9_max, gait9_worst = mv, f"{mn}:{s.cfg.sensor_id}"
        motion_audit[name] = {
            "walk_forward_max_pct": round(walk_max, 2),
            "roll_pitch_sway_max_pct": round(sway_max, 2),
            "all_9_locomotion_max_pct": round(gait9_max, 2),
            "worst_locomotion_sensor": gait9_worst,
            "lie_down_max_pct": round(lie_max, 2),
            "worst_lie_sensor": lie_worst,
            "sensor_coords": {s.cfg.sensor_id: [round(float(v), 3) for v in s.cfg.mount_xyz_m] + [round(s.cfg.yaw_deg, 1)] for s in ss},
        }
    set_b2_pose(m_flat, d_flat, base_pos, base_quat, q_stand)

    # ------------------------------------------------------------------
    # Part 4: Render Comprehensive Matplotlib Comparison Sheet
    # ------------------------------------------------------------------
    print("[4/5] Rendering comparative summary chart & CSV outputs...")
    fig = plt.figure(figsize=(19.0, 10.2))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.05, 1.0], hspace=0.36, wspace=0.30)

    # Panel 1 (top-left, span 2): CropBox lateral gap vs pitch for h=0.30m (H70xV50 vs H65xV40)
    ax1 = fig.add_subplot(gs[0, :2])
    styles = [
        ("A21_H70xV50_rot90", -0.06, "#2ecc71", "-", "H70xV50 z=-0.06m (0.44m world)"),
        ("A21_H70xV50_rot90", 0.03, "#27ae60", "--", "H70xV50 z=+0.03m (0.53m world)"),
        ("A21_H65xV40_rot90", -0.06, "#3498db", "-", "H65xV40 z=-0.06m (0.44m world, narrow)"),
        ("A21_H65xV40_rot90", 0.03, "#2980b9", "--", "H65xV40 z=+0.03m (0.53m world, narrow)"),
    ]
    for bl, zv, col, ls, lbl in styles:
        sub = sorted([r for r in sweep_rows if r["beam"] == bl and abs(r["mount_z_m"] - zv) < 1e-4 and r["h30_cropbox_gap_lat_m"] is not None], key=lambda x: x["pitch_up_deg"])
        ax1.plot([r["pitch_up_deg"] for r in sub], [100.0 * r["h30_cropbox_gap_lat_m"] for r in sub], color=col, ls=ls, marker="o", lw=2.0, label=lbl)
    ax1.axhline(10.0, color="#111111", ls="-.", lw=1.6, label="10 cm Outside-CropBox Target Line")
    ax1.axvspan(-15.0, -5.0, color="#f39c12", alpha=0.14, label="5° Slope Clutter (H65xV40 safe >= -10°)")
    ax1.axvspan(-5.0, 10.0, color="#e67e22", alpha=0.08, label="Rough 75° Slope Clutter (V40>=+10°, V50>=+15°)")
    ax1.set_xlim(-16.0, 21.0)
    ax1.set_ylim(0.0, 120.0)
    ax1.set_xlabel("Ultrasonic Pitch Up Angle (deg) [+Up / -Down]")
    ax1.set_ylabel("L2 (h=0.30m) Blind Gap Outside CropBox (cm)")
    ax1.set_title("Horizontal A21 Ground Limit: Gap Outside CropBox (0.315m) vs Pitch", fontsize=10.5)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=7.6, loc="upper left")

    # Panel 2 (top-right, span 2): KPI bars across Schemes (L2 CropBox+10cm, Rear Pillar, L3 Glass 25°/15°)
    ax2 = fig.add_subplot(gs[0, 2:])
    bar_keys = [
        ("Legacy\n6x V70", "Legacy_Upright_6x_V70xH50"),
        ("Scheme A\n8x H70", "SchemeA_8x_H70xV50_Smooth"),
        ("Scheme B\n9x H70", "SchemeB_9x_H70xV50_Smooth"),
        ("B8-F1 8x\nFc0Rc0", "SchemeB8_F1_8x_H70xV50_Fc0Rc0"),
        ("B8-F1 8x\nFc5Rc0", "SchemeB8_F1_8x_H70xV50_Fc5Rc0"),
        ("B8-F1 8x\nFc+10 (Frozen)", "SchemeB8_F1_8x_H70xV50_Fc10Rc0"),
        ("B8-F1 8x\nH65 Fc5", "SchemeB8_F1_8x_H65xV40_Fc5Rc0"),
        ("Scheme C\n10x H70", "SchemeC_10x_H70xV50_Smooth"),
        ("Rough 9x\nUp+15°", "SchemeB_9x_H70xV50_Rough75"),
    ]
    l2_cov = [layout_summary[k]["L2_h030_core"]["outside_cropbox_10cm_010m_grid"]["all_0_1m"]["combined_coverage_pct"] for _, k in bar_keys]
    r_pw = [layout_summary[k]["L2_h030_core"]["pillar_fill_h030"]["rear_2pillar_fill_pct"] for _, k in bar_keys]
    g25 = [layout_summary[k]["L3_glass_pure_us"]["h050_all_0_3m_glass25_rad_pct"] for _, k in bar_keys]
    g15 = [layout_summary[k]["L3_glass_pure_us"]["h050_all_0_3m_glass15_rad_pct"] for _, k in bar_keys]
    xp = np.arange(len(bar_keys))
    wb = 0.20
    ax2.bar(xp - 1.5 * wb, l2_cov, width=wb, color="#2ecc71", label="L2 h=0.3m Outside CropBox+10cm (%)")
    ax2.bar(xp - 0.5 * wb, r_pw, width=wb, color="#9b59b6", label="Rear 2-Pillar Fill h=0.3m (%)")
    ax2.bar(xp + 0.5 * wb, g25, width=wb, color="#3498db", label="L3 Pure-US Glass <=25° (h=0.5m, 0-3m)")
    ax2.bar(xp + 1.5 * wb, g15, width=wb, color="#16a085", label="L3 Pure-US Glass <=15° (h=0.5m, 0-3m)")
    for idx_b in range(len(xp)):
        ax2.text(xp[idx_b] - 1.5 * wb, l2_cov[idx_b] + 1.2, f"{l2_cov[idx_b]:.0f}", ha="center", fontsize=6.8)
        ax2.text(xp[idx_b] - 0.5 * wb, r_pw[idx_b] + 1.2, f"{r_pw[idx_b]:.0f}", ha="center", fontsize=6.8)
        ax2.text(xp[idx_b] + 0.5 * wb, g25[idx_b] + 1.2, f"{g25[idx_b]:.0f}", ha="center", fontsize=6.8)
        ax2.text(xp[idx_b] + 1.5 * wb, g15[idx_b] + 1.2, f"{g15[idx_b]:.0f}", ha="center", fontsize=6.8)
    ax2.set_xticks(xp)
    ax2.set_xticklabels([lbl for lbl, _ in bar_keys], fontsize=8.0)
    ax2.set_ylim(0, 115)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_title("Stratified KPIs: L2 Hard Collision (>=CropBox+10cm), Rear Pillar, L3 Pure-US Glass", fontsize=10.5)
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend(fontsize=7.6, ncol=2, loc="lower right")

    # Bottom row: 4 0.05m near-field h=0.30m maps with orange CropBox & white CropBox+10cm
    colors = ["#2c3e50", "#e74c3c", "#3498db", "#2ecc71", "#16a085", "#9b59b6"]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5], cmap.N)
    dx, dy = float(gx_005[1] - gx_005[0]), float(gy_005[1] - gy_005[0])
    extent = [float(gx_005[0] - dx / 2), float(gx_005[-1] + dx / 2), float(gy_005[0] - dy / 2), float(gy_005[-1] + dy / 2)]
    l_grid30 = lidar_005["grids_by_height"][0.30]
    l_det30 = l_grid30 == CELL_DETECTED_POST_FILTER
    foot30 = l_grid30 == CELL_ROBOT_OCCUPIED

    bottom_panels = [
        ("Legacy Upright 6x\n(V70xH50, z=+0.03, p=+5°)", "Legacy_Upright_6x_V70xH50"),
        ("Scheme A 8x Omni\n(H70xV50, Smooth p=-5°)", "SchemeA_8x_H70xV50_Smooth"),
        ("Scheme B 9x Omni\n(H70xV50, Smooth p=-5°)", "SchemeB_9x_H70xV50_Smooth"),
        ("Scheme B 9x Rough-Safe\n(H70xV50, Rough p=+15°)", "SchemeB_9x_H70xV50_Rough75"),
    ]
    for pidx, (ptitle, k_id) in enumerate(bottom_panels):
        ax = fig.add_subplot(gs[1, pidx])
        u005 = visual_005_cache[k_id]
        u_cnt = u005["us_count_by_height"][0.30]
        u_eff = u005["us_eff_by_height"][0.30]
        cat = np.ones_like(l_grid30, dtype=np.int32)
        cat[l_det30 & (~u_eff)] = 2
        cat[(~l_det30) & u_eff & (u_cnt == 1)] = 3
        cat[(~l_det30) & u_eff & (u_cnt >= 2)] = 4
        cat[l_det30 & u_eff] = 5
        cat[foot30] = 0
        ax.imshow(cat.T, origin="lower", extent=extent, cmap=cmap, norm=norm, interpolation="nearest")
        ax.add_patch(patches.Rectangle((box_cons.xmin, box_cons.ymin), box_cons.xmax - box_cons.xmin, box_cons.ymax - box_cons.ymin, fill=False, edgecolor="#ff9900", lw=1.4))
        ax.add_patch(patches.Rectangle((box_cons.xmin - 0.10, box_cons.ymin - 0.10), (box_cons.xmax - box_cons.xmin) + 0.20, (box_cons.ymax - box_cons.ymin) + 0.20, fill=False, edgecolor="white", ls="--", lw=1.2))
        l2m = layout_summary[k_id]["L2_h030_core"]["outside_cropbox_10cm_005m_grid"]["all_0_1m"]
        ax.set_title(
            f"{ptitle}\n>Box+10cm: {l2m['combined_coverage_pct']:.1f}% ({l2m['remaining_blind_cells']} blind)",
            fontsize=8.8,
        )
        ax.set_xlabel("X base_link (m)")
        if pidx == 0:
            ax.set_ylabel("Y base_link (m)")

    fig.suptitle("M2 Revised: DYP-A21BYY4W-V1.0 Horizontal Mount, L2 CropBox+10cm (h=0.30m) & L3 Anti-Glass Evaluation", fontsize=12.5, fontweight="bold")
    fig.savefig(RESULTS_DIR / "m2_physical_limit_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Save JSON summary
    summary_out = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "standing_base_height_m": standing_z,
        "sensor_model": "DYP-A21BYY4W-V1.0 (min_range=0.03m, rotated90 horizontal-wide)",
        "layout_summary": layout_summary,
        "ten_motion_leg_audit": motion_audit,
    }
    (RESULTS_DIR / "m2_physical_limit_summary.json").write_text(json.dumps(summary_out, indent=2, ensure_ascii=False))

    # ------------------------------------------------------------------
    # Part 5: Offscreen 3D Top-Down Renders for Schemes A, B, C (Section 6.2)
    # ------------------------------------------------------------------
    print("[5/5] Rendering 3D top-down previews for Schemes A/B/C (h=0.30m Fused & h=0.50m Pure-US Glass)...")
    from visualization.m2_interactive_viewer import build_m2_viewer_context, populate_m2_user_scene

    render_specs = [
        ("Scheme A (8x)", "scheme_a_8_h70v50_p-5", 0.30, False, "m2_3d_top_scheme_a_h030.png"),
        ("Scheme B (9x)", "scheme_b_9_h70v50_p-5", 0.30, False, "m2_3d_top_scheme_b_h030.png"),
        ("Scheme C (10x)", "scheme_c_10_h70v50_p-5", 0.30, False, "m2_3d_top_scheme_c_h030.png"),
        ("Scheme A (8x Glass)", "scheme_a_8_h70v50_p-5", 0.50, True, "m2_3d_top_scheme_a_h050_glass.png"),
        ("Scheme B (9x Glass)", "scheme_b_9_h70v50_p-5", 0.50, True, "m2_3d_top_scheme_b_h050_glass.png"),
        ("Scheme C (10x Glass)", "scheme_c_10_h70v50_p-5", 0.50, True, "m2_3d_top_scheme_c_h050_glass.png"),
    ]
    imgs = []
    for ttl, lkey, eh, gonly, fname in render_specs:
        ctx = build_m2_viewer_context(lkey, eval_height=eh, glass_only=gonly)
        m_v, d_v = ctx["model"], ctx["data"]
        w_off = min(640, int(getattr(m_v.vis.global_, "offwidth", 640)) or 640)
        h_off = min(480, int(getattr(m_v.vis.global_, "offheight", 480)) or 480)
        renderer = mujoco.Renderer(m_v, height=h_off, width=w_off)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [-0.08, 0.0, 0.15]
        cam.distance = 4.6
        cam.azimuth = -90.0
        cam.elevation = -88.0
        opt = mujoco.MjvOption()
        mujoco.mjv_defaultOption(opt)
        opt.geomgroup[4] = 1
        opt.geomgroup[5] = 1
        renderer.update_scene(d_v, camera=cam, scene_option=opt)
        populate_m2_user_scene(renderer._scene, ctx, frame_idx=0, base_ngeom=renderer._scene.ngeom)
        img = renderer.render()
        renderer.close()
        plt.imsave(RESULTS_DIR / fname, img)
        imgs.append((ttl, img))

    fig3, axes3 = plt.subplots(2, 3, figsize=(15.5, 9.5))
    for idx_r, (ttl, img) in enumerate(imgs):
        ax = axes3[idx_r // 3, idx_r % 3]
        ax.imshow(img)
        ax.set_title(ttl, fontsize=11, fontweight="bold")
        ax.axis("off")
    fig3.suptitle("M2 3D Top-Down Inspection: Schemes A/B/C (Top: h=0.30m Fused | Bottom: h=0.50m Pure-US Glass)", fontsize=12.5, fontweight="bold")
    plt.tight_layout(rect=[0.0, 0.02, 1.0, 0.96])
    fig3.savefig(RESULTS_DIR / "m2_scheme_abc_topdown_render.png", dpi=160)
    plt.close(fig3)

    # Frozen Scheme B8-F1 vs Scheme B (9x) side-by-side 3D comparison
    b8_specs = [
        ("Scheme B (9x)", "scheme_b_9_h70v50_p-5", 0.30, False),
        ("B8-F1 (8x, Fc=+5°)", "scheme_b_8_f1_h70v50_fc5", 0.30, False),
        ("B8-F1 (8x, Fc=+10° Frozen)", "scheme_b_8_f1_h70v50_fc10", 0.30, False),
        ("Scheme B (9x Glass)", "scheme_b_9_h70v50_p-5", 0.50, True),
        ("B8-F1 (8x Glass Fc=+5°)", "scheme_b_8_f1_h70v50_fc5", 0.50, True),
        ("B8-F1 (8x Glass Fc=+10°)", "scheme_b_8_f1_h70v50_fc10", 0.50, True),
    ]
    b8_imgs = []
    for ttl, lkey, eh, gonly in b8_specs:
        ctx = build_m2_viewer_context(lkey, eval_height=eh, glass_only=gonly)
        m_v, d_v = ctx["model"], ctx["data"]
        w_off = min(640, int(getattr(m_v.vis.global_, "offwidth", 640)) or 640)
        h_off = min(480, int(getattr(m_v.vis.global_, "offheight", 480)) or 480)
        renderer = mujoco.Renderer(m_v, height=h_off, width=w_off)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [-0.08, 0.0, 0.15]
        cam.distance = 4.6
        cam.azimuth = -90.0
        cam.elevation = -88.0
        opt = mujoco.MjvOption()
        mujoco.mjv_defaultOption(opt)
        opt.geomgroup[4] = 1
        opt.geomgroup[5] = 1
        renderer.update_scene(d_v, camera=cam, scene_option=opt)
        populate_m2_user_scene(renderer._scene, ctx, frame_idx=0, base_ngeom=renderer._scene.ngeom)
        b8_imgs.append((ttl, renderer.render()))
        renderer.close()

    fig4, axes4 = plt.subplots(2, 3, figsize=(15.5, 9.5))
    for idx_r, (ttl, img) in enumerate(b8_imgs):
        ax = axes4[idx_r // 3, idx_r % 3]
        ax.imshow(img)
        ax.set_title(ttl, fontsize=11, fontweight="bold")
        ax.axis("off")
    fig4.suptitle("M2 Freeze Validation: Scheme B (9x) vs Scheme B8-F1 (8x Frozen)", fontsize=12.5, fontweight="bold")
    plt.tight_layout(rect=[0.0, 0.02, 1.0, 0.96])
    fig4.savefig(RESULTS_DIR / "m2_scheme_b8_topdown_render.png", dpi=160)
    plt.close(fig4)
    print(f"M2 Revised Physical Limit & Omni Experiment completed in {round(time.perf_counter() - t0, 2)}s.")


if __name__ == "__main__":
    main()
