"""Interactive 3D MuJoCo Simulator Viewer for M5 TOFSense-M S (IP66) + A21 + Helios 5515 Fusion.

Visualizes the M5 frozen hardware coordinates (base_link, base_z=0.5003 m, measured_620_815 cage):
  - Single Front (`TOF_F_C`):          [0.438,  0.000, +0.080] m, yaw=  0 deg, pitch=-40 deg
  - Front Splayed (`TOF_FL/FR_splay`): [0.425, +-0.095, +0.080] m, yaw=+-20 deg, pitch=-40 deg (T3)
  - Rear Center Control (`T_R1`):      [-0.435, 0.000, +0.080] m, yaw=180 deg, pitch=-35 deg (0.0% rear-leg occ)
  - Rear Cross-Splay (`T5`, Frozen):   [-0.435, -0.055/+0.055, +0.065] m (RC2/RC1 -23mm, 0% Helios), yaw=162/198 deg, pitch=-40 deg (outer swept-leg self-filter)
  - Left/Right Side (`TOF_L/R_side`):  [0.050, +-0.160, +0.080] m, yaw=+-90 deg, pitch=-40 deg
  - Helios 5515 (optical_z=0.7058 m) ground/obstacle point cloud (showing 0-0.68 m blind ring)
  - Frozen 8x A21 horizontal ultrasonic probes (`scheme_b_8_f1_omni`) & transparent-glass arcs
  - Live TOFSense-M S 8x8 / 4x4 ray matrix, 100 klx (1.2 m) sunlight cutoff, DropOffDetector status & 10-motion gait

Usage:
    cd "/home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim"
    PYTHONPATH=. .venv/bin/python visualization/m5_interactive_viewer.py --suite T5 --scene rear_corner30 --motion walk_backward --azimuth 135
    PYTHONPATH=. .venv/bin/python visualization/m5_interactive_viewer.py --suite T5 --scene rear_yaw_cliff --motion turn_in_place --azimuth 135
    PYTHONPATH=. .venv/bin/python visualization/m5_interactive_viewer.py --suite T3 --scene cliff_step --lux 100000
    PYTHONPATH=. .venv/bin/python visualization/m5_interactive_viewer.py --suite T4b --scene cliff_corner30 --motion walk_forward
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import mujoco
import mujoco.viewer
import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from controllers.motion_library import generate_motion_library
from experiments.run_m5_tofsense_dropoff import (
    _angled_corner_cliff_floor,
    _build_m5_sensors,
    _down_ramp_floor,
    _rear_angled_corner_cliff_floor,
    _rear_left_yaw_bay_floor,
    _step_down_floor,
    get_m5_scenarios,
)
from geometry.envelope import AxisAlignedBox
from geometry.raycaster import SceneRaycaster
from geometry.scene_builder import B2SceneBuilder, ObstacleSpec, set_b2_pose
from safety.dropoff_detector import DropOffDetector, DropOffDetectorConfig
from sensors.datatypes import HitEntityType, TofZoneStatus
from sensors.helios_5515 import Helios5515Config, Helios5515Sensor
from sensors.tofsense_ms import TofSenseMSConfig, TofSenseMSSensor, resolve_tof_max_range_m
from visualization.m1_interactive_viewer import (
    _add_box_tile,
    _add_box_wireframe,
    _add_cylinder,
    _add_segment,
    _add_sphere,
)

ROOT = Path(__file__).resolve().parent.parent

SUITE_ALIASES: Dict[str, str] = {
    "T0": "T0_S1_only",
    "T_R1": "T_R1_1xTOF_R",
    "T1": "T1_S1_1xTOF_F",
    "T1_4x4": "T1_4x4_60Hz",
    "T2": "T2_S1_2xTOF_FR",
    "T3": "T3_S1_2xTOF_Fsplay",
    "T4a": "T4a_S1_4xTOF_Omni",
    "T4b": "T4b_S1_5xTOF_Omni",
    "T5": "T5_S1_2xTOF_Rsplay",
    "T_rep": "T_rep_6xUS_2xTOF",
}

FROZEN_BEST_MOUNT: Dict[str, float | str] = {
    "height_label": "high_shell_z+0.08",
    "mount_x_m": 0.438,
    "mount_z_m": 0.08,
    "pitch_up_deg": -40.0,
}

SCENE_CHOICES = (
    "flat",
    "cliff_step",
    "cliff_corner30",
    "rear_cliff",
    "rear_corner30",
    "rear_yaw_cliff",
    "slope10",
    "narrow_gap_b",
    "glass_curb",
)


def _resolve_suite_name(suite_arg: str) -> str:
    return SUITE_ALIASES.get(suite_arg, suite_arg)


def _build_scene_geometry(scene_key: str) -> Tuple[List[ObstacleSpec], Optional[List[ObstacleSpec]]]:
    """Return (obstacles, floor_segments) for the selected M5 interactive viewer scene."""
    if scene_key == "flat":
        return [], None
    if scene_key == "cliff_step":
        return [], _step_down_floor(edge_x=0.90, drop_m=0.30)
    if scene_key == "cliff_corner30":
        return [], _angled_corner_cliff_floor(x_center=0.80, angle_deg=30.0, drop_m=0.30, y_shoulder=0.24)
    if scene_key == "rear_cliff":
        return [], _step_down_floor(edge_x=-0.90, drop_m=0.30)
    if scene_key == "rear_corner30":
        return [], _rear_angled_corner_cliff_floor(x_center=-0.85, angle_deg=30.0, drop_m=0.30, y_shoulder=0.24)
    if scene_key == "rear_yaw_cliff":
        return [], _rear_left_yaw_bay_floor(x_cut=-0.15, y_cut=0.285, drop_m=0.30)
    if scene_key == "slope10":
        return [], _down_ramp_floor(ramp_start_x=0.55, ramp_deg=10.0)
    if scene_key == "narrow_gap_b":
        sc = get_m5_scenarios()["B_front_box_right_pillar"]
        return list(sc["obstacles"]), None
    if scene_key == "glass_curb":
        return [
            ObstacleSpec("obs_glass_wall_left", "box", (1.25, 0.55, 0.45), (0.02, 0.45, 0.45), is_glass=True, rgba=(0.55, 0.85, 0.98, 0.35)),
            ObstacleSpec("obs_opaque_curb_front", "box", (1.15, -0.30, 0.075), (0.14, 0.38, 0.075), is_glass=False, rgba=(0.82, 0.52, 0.25, 0.95)),
        ], None
    raise ValueError(f"Unsupported scene_key: {scene_key}")


def _rebuild_tof_with_overrides(
    tof_sensors: List[TofSenseMSSensor],
    ambient_lux: int,
    tof_mode: str,
) -> List[TofSenseMSSensor]:
    """Apply interactive --lux and --tof-mode (8x8 vs 4x4) overrides to frozen suite ToF configs."""
    rows, cols = (4, 4) if tof_mode == "4x4" else (8, 8)
    out: List[TofSenseMSSensor] = []
    for s in tof_sensors:
        cfg = TofSenseMSConfig(
            sensor_id=s.cfg.sensor_id,
            mount_xyz_m=s.cfg.mount_xyz_m.copy(),
            yaw_deg=s.cfg.yaw_deg,
            pitch_up_deg=s.cfg.pitch_up_deg,
            roll_deg=s.cfg.roll_deg,
            rows=rows,
            cols=cols,
            ambient_lux=int(ambient_lux),
            noise_sigma_m=0.0,  # deterministic visualization ray lengths
        )
        out.append(TofSenseMSSensor(cfg, rng_seed=2026))
    return out


def build_m5_viewer_context(
    suite_arg: str = "T3",
    scene_key: str = "flat",
    motion_name: str = "walk_forward",
    ambient_lux: int = 100000,
    tof_mode: str = "8x8",
    robot_offset_xyz_yaw: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    show_brackets: bool = True,
) -> dict:
    """Build MuJoCo model, calibrated sensors, motion frames, and DropOffDetector for M5 GUI."""
    suite_name = _resolve_suite_name(suite_arg)
    b2_cfg = yaml.safe_load((ROOT / "configs/robots/unitree_b2.yaml").read_text())
    helios_cfg = yaml.safe_load((ROOT / "configs/sensors/helios_5515.yaml").read_text())

    real_pose = b2_cfg["audited_geometry_m"]["measured_real_b2_pose"]
    standing_z = float(real_pose["base_z_above_ground_m"])
    q_stand_leg = tuple(float(v) for v in real_pose["q_leg_rad"])
    box_cons = AxisAlignedBox("CropBox", **b2_cfg["envelopes_base_link"]["self_filter_box_conservative_legs"])

    obstacles, floor_segments = _build_scene_geometry(scene_key)
    bracket_mode = "none"
    if show_brackets and "T_rep" not in suite_name:
        bracket_mode = "frozen_b8_t5" if "T5" in suite_name else "frozen_b8_us"
    builder = B2SceneBuilder(ROOT / b2_cfg["assets"]["mjcf_path"])
    model = builder.build_model(
        obstacles=obstacles,
        floor_segments=floor_segments,
        remove_stock_unitree_lidar=True,
        cage_variant="measured_620_815",
        sensor_bracket_mode=bracket_mode,
    )
    data = mujoco.MjData(model)
    rc = SceneRaycaster(model, data, mesh_mode="visual", include_glass=True)

    _, us_sensors, tof_sensors_raw = _build_m5_sensors(suite_name, helios_cfg, dict(FROZEN_BEST_MOUNT))
    tof_sensors = _rebuild_tof_with_overrides(tof_sensors_raw, ambient_lux=ambient_lux, tof_mode=tof_mode)
    s5515 = Helios5515Sensor(
        Helios5515Config.from_yaml_dict(helios_cfg, "measured_b2_real_cage", azimuth_step_deg=4.0)
    )

    motions = generate_motion_library(
        n_cycle_frames=24, cycle_period_s=0.60, nom_stand_h=standing_z, q_stand_leg=q_stand_leg
    )
    frames = motions[motion_name]

    # Offset motion frames by optional user world placement (x, y, yaw_deg)
    off_x, off_y, off_yaw_deg = robot_offset_xyz_yaw
    if abs(off_x) > 1e-6 or abs(off_y) > 1e-6 or abs(off_yaw_deg) > 1e-6:
        r_off = Rotation.from_euler("z", off_yaw_deg, degrees=True)
        shifted = []
        for fr in frames:
            r_fr = Rotation.from_quat([fr.base_quat_wxyz[1], fr.base_quat_wxyz[2], fr.base_quat_wxyz[3], fr.base_quat_wxyz[0]])
            q_new = (r_off * r_fr).as_quat()
            p_new = r_off.apply(fr.base_pos_world) + np.array([off_x, off_y, 0.0])
            fr_copy = type(fr)(
                t_s=fr.t_s,
                base_pos_world=p_new,
                base_quat_wxyz=np.array([q_new[3], q_new[0], q_new[1], q_new[2]], dtype=np.float64),
                leg_joints_12=fr.leg_joints_12,
                motion_name=fr.motion_name,
                source_tag=fr.source_tag,
            )
            shifted.append(fr_copy)
        frames = shifted

    set_b2_pose(model, data, frames[0].base_pos_world, frames[0].base_quat_wxyz, frames[0].leg_joints_12)
    detector = DropOffDetector(DropOffDetectorConfig(standing_base_z_m=standing_z, confirm_frames=1))

    return {
        "model": model,
        "data": data,
        "raycaster": rc,
        "helios": s5515,
        "us_sensors": us_sensors,
        "tof_sensors": tof_sensors,
        "detector": detector,
        "frames": frames,
        "box_cons": box_cons,
        "suite_name": suite_name,
        "scene_key": scene_key,
        "motion_name": motion_name,
        "ambient_lux": int(ambient_lux),
        "tof_mode": tof_mode,
        "helios_mount_xyz": np.array([0.34218, 0.0, 0.1420], dtype=np.float64),
    }


def _draw_tof_frustum_wireframe(
    scn: mujoco.MjvScene,
    orig_w: np.ndarray,
    R_wb: np.ndarray,
    sensor: TofSenseMSSensor,
    vis_range_m: float,
    rgba: Tuple[float, float, float, float],
) -> None:
    d = sensor.zone_dirs_base
    corners = [
        orig_w + vis_range_m * (R_wb @ d[0, 0]),
        orig_w + vis_range_m * (R_wb @ d[0, -1]),
        orig_w + vis_range_m * (R_wb @ d[-1, -1]),
        orig_w + vis_range_m * (R_wb @ d[-1, 0]),
    ]
    for c in corners:
        _add_segment(scn, orig_w, c, 0.0022, rgba, mujoco.mjtGeom.mjGEOM_CAPSULE)
    for i in range(4):
        _add_segment(scn, corners[i], corners[(i + 1) % 4], 0.0020, rgba, mujoco.mjtGeom.mjGEOM_CAPSULE)


def populate_m5_user_scene(
    scn: mujoco.MjvScene,
    ctx: dict,
    frame_idx: int = 0,
    show_cropbox: bool = True,
    show_tof_frustum: bool = True,
    show_tof_rays: bool = True,
    show_us: bool = True,
    show_us_rays: bool = True,
    show_lidar: bool = True,
    base_ngeom: int = 0,
) -> dict:
    """Populate MuJoCo overlay scene in priority order and return live DropOffDetector telemetry."""
    fr = ctx["frames"][frame_idx % len(ctx["frames"])]
    base_pos = fr.base_pos_world
    base_quat = fr.base_quat_wxyz
    R_wb = Rotation.from_quat([base_quat[1], base_quat[2], base_quat[3], base_quat[0]]).as_matrix()
    rc: SceneRaycaster = ctx["raycaster"]

    scn.ngeom = base_ngeom

    # 1. Conservative CropBox wireframe (orange)
    if show_cropbox:
        _add_box_wireframe(scn, ctx["box_cons"], base_pos, (1.0, 0.55, 0.0, 0.85), width=0.003)

    # 2. TOFSense-M S housings, 45x45 deg frustums, live 8x8/4x4 hit dots, & DropOffDetector overlay
    tof_obs_list = []
    max_leg_occ_pct = 0.0
    eff_max = resolve_tof_max_range_m(ctx["ambient_lux"])
    for ts in ctx["tof_sensors"]:
        orig_w = base_pos + R_wb @ ts.t_base_sensor
        bore_w = R_wb @ ts.R_base_sensor[:, 0]
        _add_sphere(scn, orig_w, 0.011, (1.0, 0.45, 0.05, 1.0))
        _add_segment(scn, orig_w, orig_w + 0.07 * bore_w, 0.0045, (1.0, 0.92, 0.80, 1.0))

        if show_tof_frustum:
            _draw_tof_frustum_wireframe(scn, orig_w, R_wb, ts, min(eff_max, 1.45), (1.0, 0.55, 0.12, 0.55))

        obs, diag = ts.measure(rc, base_pos, base_quat, timestamp_s=fr.t_s, add_noise=False)
        tof_obs_list.append(obs)
        max_leg_occ_pct = max(max_leg_occ_pct, 100.0 * float(diag["leg_hit_zone_ratio"]))

        if show_tof_rays:
            sub_types = diag["subray_hit_types"]
            sub_per = ts.n_sub_per_zone
            for r_i in range(ts.rows):
                for c_i in range(ts.cols):
                    idx_z = r_i * ts.cols + c_i
                    dir_w = R_wb @ ts.zone_dirs_base[r_i, c_i]
                    ztypes = sub_types[idx_z * sub_per : (idx_z + 1) * sub_per]
                    is_self = np.any((ztypes == HitEntityType.ROBOT_LEG.value) | (ztypes == HitEntityType.ROBOT_TRUNK.value))
                    is_obs = np.any((ztypes == HitEntityType.OBSTACLE.value) | (ztypes == HitEntityType.GLASS_FRAME.value))

                    if obs.valid_mask[r_i, c_i]:
                        dist = float(obs.ranges_m[r_i, c_i])
                        p_hit = orig_w + dist * dir_w
                        if is_self:
                            col_ray = (1.0, 0.12, 0.12, 0.95)
                            col_dot = (1.0, 0.12, 0.12, 1.0)
                        elif is_obs:
                            col_ray = (1.0, 0.78, 0.12, 0.78)
                            col_dot = (1.0, 0.85, 0.15, 1.0)
                        else:
                            col_ray = (0.18, 0.92, 0.36, 0.58)
                            col_dot = (0.15, 0.96, 0.35, 0.95)
                        _add_segment(scn, orig_w, p_hit, 0.0016, col_ray, mujoco.mjtGeom.mjGEOM_CAPSULE)
                        _add_sphere(scn, p_hit, 0.011, col_dot)
                    elif obs.zone_statuses[r_i, c_i] == TofZoneStatus.SUNLIGHT_OUT_OF_RANGE.value:
                        p_cap = orig_w + eff_max * dir_w
                        _add_segment(scn, orig_w, p_cap, 0.0011, (0.62, 0.45, 0.78, 0.25), mujoco.mjtGeom.mjGEOM_CAPSULE)

    drop_res = None
    if tof_obs_list:
        roll_deg, pitch_deg, _ = Rotation.from_matrix(R_wb).as_euler("xyz", degrees=True)
        drop_res = ctx["detector"].update(
            fr.t_s,
            tof_obs_list,
            imu_roll_deg=float(roll_deg),
            imu_pitch_deg=float(pitch_deg),
            base_z_m=float(fr.base_pos_world[2]),
        )
        for pt in drop_res.cliff_points_base:
            pw = base_pos + R_wb @ np.array([pt[0], pt[1], -base_pos[2] + 0.02])
            _add_box_tile(scn, pw, (0.025, 0.025, 0.02), (1.0, 0.12, 0.18, 0.95))
        for pt in drop_res.obstacle_points_base:
            pw = base_pos + R_wb @ np.array([pt[0], pt[1], -base_pos[2] + 0.06])
            _add_box_tile(scn, pw, (0.022, 0.022, 0.04), (1.0, 0.85, 0.10, 0.88))

    # 3. Frozen 8x A21 ultrasonic probes & glass-aware cones
    if show_us:
        for us in ctx["us_sensors"]:
            orig_w = base_pos + R_wb @ us.t_base_sensor
            bore_w = R_wb @ us.bore_dir_base
            _add_sphere(scn, orig_w, 0.014, (0.10, 0.75, 0.95, 0.95))
            _add_segment(scn, orig_w, orig_w + 0.05 * bore_w, 0.005, (0.90, 0.95, 1.0, 0.95))
            _, udiag = us.measure(rc, base_pos, base_quat, timestamp_s=fr.t_s)
            if show_us_rays:
                dirs_w = (R_wb @ us.dirs_base.T).T
                step = max(1, len(dirs_w) // 20)
                for idx in range(0, len(dirs_w), step):
                    ht = udiag.ray_hit_types[idx]
                    dist = float(udiag.ray_distances_m[idx])
                    if ht in (HitEntityType.OBSTACLE.value, HitEntityType.GLASS.value, HitEntityType.GLASS_FRAME.value):
                        _add_segment(scn, orig_w, orig_w + dist * dirs_w[idx], 0.0018, (0.15, 0.92, 0.55, 0.65))
                    elif ht in (HitEntityType.ROBOT_LEG.value, HitEntityType.ROBOT_TRUNK.value):
                        _add_segment(scn, orig_w, orig_w + dist * dirs_w[idx], 0.0018, (1.0, 0.15, 0.15, 0.85))
                else:
                    _add_segment(scn, orig_w, orig_w + 1.15 * dirs_w[idx], 0.0013, (0.20, 0.85, 1.0, 0.18))

    # 4. Helios 5515 housing + ground/obstacle near-field points (showing 0-0.68 m ring gap)
    if show_lidar:
        mount_w = base_pos + R_wb @ ctx["helios_mount_xyz"]
        _add_cylinder(scn, mount_w + R_wb @ np.array([0.0, 0.0, 0.014]), 0.050, 0.014, (0.76, 0.78, 0.80, 1.0))
        _add_cylinder(scn, mount_w + R_wb @ np.array([0.0, 0.0, 0.0605]), 0.0498, 0.0325, (0.07, 0.08, 0.10, 1.0))
        _add_cylinder(scn, mount_w + R_wb @ np.array([0.0, 0.0, 0.0965]), 0.0495, 0.0035, (0.78, 0.80, 0.82, 1.0))
        pcd_h, _ = ctx["helios"].scan(rc, base_pos, base_quat, cutoff_m=3.5)
        pts_w = base_pos + (R_wb @ pcd_h.points_xyz.T).T
        htypes = pcd_h.sim_hit_types
        # Subsample ground hits gently to keep plenty of headroom inside MjvScene.maxgeom
        g_idx = np.flatnonzero(htypes == HitEntityType.GROUND.value)[::2]
        o_idx = np.flatnonzero((htypes == HitEntityType.OBSTACLE.value) | (htypes == HitEntityType.GLASS_FRAME.value))
        for idx in g_idx:
            _add_sphere(scn, pts_w[idx], 0.0085, (0.22, 0.72, 1.0, 0.70))
        for idx in o_idx:
            _add_sphere(scn, pts_w[idx], 0.011, (0.95, 0.90, 0.25, 0.92))

    return {
        "max_leg_occ_pct": max_leg_occ_pct,
        "cliff_raw": bool(drop_res.cliff_detected_raw) if drop_res is not None else False,
        "crit_a": int(drop_res.criterion_a_hits) if drop_res is not None else 0,
        "crit_b": int(drop_res.criterion_b_hits) if drop_res is not None else 0,
        "triggered": list(drop_res.triggered_sensors) if drop_res is not None else [],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive M5 3D MuJoCo Viewer (TOFSense-M S + 8x A21 + Helios 5515).")
    parser.add_argument(
        "--suite",
        default="T5",
        choices=[
            "T0", "T_R1", "T1", "T1_4x4", "T2", "T3", "T4a", "T4b", "T5", "T_rep",
            "T0_S1_only", "T_R1_1xTOF_R", "T1_S1_1xTOF_F", "T1_4x4_60Hz", "T2_S1_2xTOF_FR",
            "T3_S1_2xTOF_Fsplay", "T4a_S1_4xTOF_Omni", "T4b_S1_5xTOF_Omni", "T5_S1_2xTOF_Rsplay",
            "T_rep_6xUS_2xTOF",
        ],
        help="Sensor layout preset (default: T5 rear cross-splay 162/198 deg, pitch=-40 deg).",
    )
    parser.add_argument("--scene", default="flat", choices=list(SCENE_CHOICES), help="3D inspection environment preset.")
    parser.add_argument(
        "--motion",
        default="walk_forward",
        choices=[
            "normal_standing", "low_standing", "walk_forward", "walk_backward",
            "strafe_left", "strafe_right", "turn_in_place", "turn_arc_left_right",
            "lie_down_and_stand_up", "roll_pitch_sway",
        ],
    )
    parser.add_argument("--lux", type=int, choices=[600, 60000, 100000], default=100000, help="Ambient light (600=4m, 60k=2m, 100k=1.2m).")
    parser.add_argument("--tof-mode", choices=["8x8", "4x4"], default="8x8", help="TOFSense-M S resolution mode.")
    parser.add_argument("--robot-x", type=float, default=0.0, help="Robot world X offset (m).")
    parser.add_argument("--robot-y", type=float, default=0.0, help="Robot world Y offset (m).")
    parser.add_argument("--robot-yaw", type=float, default=0.0, help="Robot world yaw offset (deg).")
    parser.add_argument("--no-lidar", action="store_true", help="Hide Helios 5515 housing and point cloud.")
    parser.add_argument("--no-us", action="store_true", help="Hide frozen 8x A21 ultrasonic probes and cones.")
    parser.add_argument("--no-us-rays", action="store_true", help="Hide ultrasonic beam rays while keeping A21 spheres/mounts visible.")
    parser.add_argument("--no-tof-frustum", action="store_true", help="Hide TOFSense-M S 45x45 deg frustum wireframes.")
    parser.add_argument("--no-tof-rays", action="store_true", help="Hide TOFSense-M S live 8x8/4x4 hit rays & dots.")
    parser.add_argument("--no-cropbox", action="store_true", help="Hide orange CropBox wireframe.")
    parser.add_argument("--no-brackets", action="store_true", help="Hide physical rear stepped bracket & flush sensor adapters.")
    parser.add_argument("--screenshot", type=str, default="", help="Optional offscreen PNG render path instead of opening GUI.")
    parser.add_argument("--azimuth", type=float, default=-55.0)
    parser.add_argument("--elevation", type=float, default=-26.0)
    parser.add_argument("--distance", type=float, default=3.1)
    args = parser.parse_args()

    ctx = build_m5_viewer_context(
        suite_arg=args.suite,
        scene_key=args.scene,
        motion_name=args.motion,
        ambient_lux=args.lux,
        tof_mode=args.tof_mode,
        robot_offset_xyz_yaw=(args.robot_x, args.robot_y, args.robot_yaw),
        show_brackets=not args.no_brackets,
    )
    m, d = ctx["model"], ctx["data"]
    print(
        f"[M5 Viewer] suite={ctx['suite_name']} scene={args.scene} motion={args.motion} "
        f"lux={args.lux}lx (max={resolve_tof_max_range_m(args.lux):.2f}m) tof_mode={args.tof_mode} n_tof={len(ctx['tof_sensors'])}"
    )
    for ts in ctx["tof_sensors"]:
        p = ts.cfg.mount_xyz_m
        print(f"  - {ts.cfg.sensor_id:10s}: xyz=[{p[0]:+.3f}, {p[1]:+.3f}, {p[2]:+.3f}] m, yaw={ts.cfg.yaw_deg:+.1f} deg, pitch={ts.cfg.pitch_up_deg:+.1f} deg")

    if args.screenshot:
        w_off = int(getattr(m.vis.global_, "offwidth", 640)) or 640
        h_off = int(getattr(m.vis.global_, "offheight", 480)) or 480
        renderer = mujoco.Renderer(m, height=min(480, h_off), width=min(640, w_off))
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [args.robot_x + 0.15, args.robot_y, 0.25]
        cam.distance = args.distance
        cam.azimuth = args.azimuth
        cam.elevation = args.elevation
        opt = mujoco.MjvOption()
        mujoco.mjv_defaultOption(opt)
        opt.geomgroup[4] = 1
        opt.geomgroup[5] = 1
        renderer.update_scene(d, camera=cam, scene_option=opt)
        stats = populate_m5_user_scene(
            renderer._scene,
            ctx,
            frame_idx=0,
            show_cropbox=not args.no_cropbox,
            show_tof_frustum=not args.no_tof_frustum,
            show_tof_rays=not args.no_tof_rays,
            show_us=not args.no_us,
            show_us_rays=not args.no_us_rays,
            show_lidar=not args.no_lidar,
            base_ngeom=renderer._scene.ngeom,
        )
        img = renderer.render()
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        out_p = Path(args.screenshot)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        plt.imsave(out_p, img)
        renderer.close()
        print(f"Saved M5 MuJoCo screenshot to {out_p} | {stats}")
        return

    print(
        "Legend:\n"
        "  * TOFSense-M S: Orange-Gold sphere+frustum | Green rays/dots=Valid Ground | Yellow=Obstacle | Red=Leg Hit | Purple=100klx Cutoff\n"
        "  * DropOffDetector: Red floor cubes=Detected Cliff | Yellow cubes=Obstacle\n"
        "  * Frozen 8x A21: Teal cones | Helios 5515: Cyan-Blue floor rings (0-0.68 m shadow around B2) | Orange Wire=CropBox"
    )
    frames = ctx["frames"]
    with mujoco.viewer.launch_passive(m, d) as viewer:
        viewer.opt.geomgroup[4] = 1
        viewer.opt.geomgroup[5] = 1
        viewer.cam.lookat[:] = [args.robot_x + 0.15, args.robot_y, 0.25]
        viewer.cam.distance = args.distance
        viewer.cam.azimuth = args.azimuth
        viewer.cam.elevation = args.elevation
        f_idx = 0
        last_log_t = 0.0
        while viewer.is_running():
            fr = frames[f_idx % len(frames)]
            with viewer.lock():
                set_b2_pose(m, d, fr.base_pos_world, fr.base_quat_wxyz, fr.leg_joints_12)
                stats = populate_m5_user_scene(
                    viewer.user_scn,
                    ctx,
                    frame_idx=f_idx,
                    show_cropbox=not args.no_cropbox,
                    show_tof_frustum=not args.no_tof_frustum,
                    show_tof_rays=not args.no_tof_rays,
                    show_us=not args.no_us,
                    show_us_rays=not args.no_us_rays,
                    show_lidar=not args.no_lidar,
                    base_ngeom=0,
                )
            viewer.sync()
            now_wall = time.monotonic()
            if now_wall - last_log_t >= 1.0:
                print(
                    f"  [t={fr.t_s:.2f}s] cliff={stats['cliff_raw']} (A={stats['crit_a']}, B={stats['crit_b']}) "
                    f"leg_occ={stats['max_leg_occ_pct']:.2f}% triggered={stats['triggered']}",
                    flush=True,
                )
                last_log_t = now_wall
            f_idx += 1
            time.sleep(0.05)


if __name__ == "__main__":
    main()
