"""Interactive 3D MuJoCo Simulator Viewer for M2 Ultrasonic Coverage, Glass & Leg Inspection.

Visualizes:
  - Calibrated Unitree B2 (620-815 mm, base_z=0.5003 m) + Helios 5515 + extended guard cage & RTK
  - Candidate ultrasonic transducers mounted on nose/cheek/waist/rear + 3D elliptical/conical ray cones
  - Stratified evaluation height (--eval-height {0.15, 0.30, 0.50, 0.95})
  - Pure-ultrasonic transparent glass mode (--glass-only) hiding Helios 5515 contribution
  - Conservative CropBox (orange) AND CropBox + 10cm boundary wireframe (cyan-white) for naked-eye verification
  - Dynamic 10-motion playback (--motion walk_forward / roll_pitch_sway / lie_down_and_stand_up / etc.)

Usage:
    cd "/home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim"
    PYTHONPATH=. .venv/bin/python visualization/m2_interactive_viewer.py --layout scheme_a_8_h70v50_p-5 --eval-height 0.30
    PYTHONPATH=. .venv/bin/python visualization/m2_interactive_viewer.py --layout scheme_b_9_h70v50_p-5 --eval-height 0.50 --glass-only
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

from configs.layouts.ultrasonic_candidates import build_layout_sensors
from controllers.motion_library import generate_motion_library
from geometry.coverage import (
    CELL_DETECTED_POST_FILTER,
    CELL_ROBOT_OCCUPIED,
    Robot3DCollisionChecker,
    evaluate_obstacle_grid_coverage,
)
from geometry.envelope import AxisAlignedBox
from geometry.raycaster import SceneRaycaster
from geometry.scene_builder import B2SceneBuilder, ObstacleSpec, set_b2_pose
from geometry.ultrasonic_coverage import evaluate_ultrasonic_layout
from sensors.datatypes import HitEntityType
from sensors.helios_5515 import Helios5515Config, Helios5515Sensor
from sensors.ultrasonic import UltrasonicSensor
from visualization.m1_interactive_viewer import (
    _add_box_tile,
    _add_box_wireframe,
    _add_cylinder,
    _add_segment,
    _add_sphere,
)

ROOT = Path(__file__).resolve().parent.parent

# Preset format: (layout_type, label, h_fov_native, v_fov_native, roll_deg, min_r, max_r, waist_cl, def_z, def_pitch, layered_mode)
# Note: native [50, 70] + roll=90 -> Horizontal 70 deg x Vertical 50 deg (horizontal wide A21 mount)
#       native [40, 65] + roll=90 -> Horizontal 65 deg x Vertical 40 deg (E08/E09 narrow-kit A21 mount)
# Per-preset (front_center_pitch_deg, rear_center_pitch_deg) overrides when center sensors differ from base pitch
LAYOUT_CENTER_PITCH_OVERRIDES: Dict[str, Tuple[float, float]] = {
    "scheme_b_8_f1_h70v50_fc10": (10.0, 0.0),
    "scheme_b_8_f1_h70v50_fc0": (0.0, 0.0),
    "scheme_b_8_f1_h70v50_fc5": (5.0, 0.0),
    "scheme_b_8_f1_h70v50_p-5": (-5.0, -5.0),
    "scheme_b_8_f1_h65v40_fc5": (5.0, 0.0),
}

LAYOUT_PRESETS: Dict[str, Tuple[str, str, float, float, float, float, float, bool, float, float, str]] = {
    "scheme_b_8_f1_h70v50_fc10": ("scheme_b_8_f1_omni", "A21_H70xV50_rot90", 50.0, 70.0, 90.0, 0.03, 5.0, True, -0.06, -5.0, "auto"),
    "scheme_b_8_f1_h70v50_fc0": ("scheme_b_8_f1_omni", "A21_H70xV50_rot90", 50.0, 70.0, 90.0, 0.03, 5.0, True, -0.06, -5.0, "auto"),
    "scheme_b_8_f1_h70v50_fc5": ("scheme_b_8_f1_omni", "A21_H70xV50_rot90", 50.0, 70.0, 90.0, 0.03, 5.0, True, -0.06, -5.0, "auto"),
    "scheme_b_8_f1_h70v50_p-5": ("scheme_b_8_f1_omni", "A21_H70xV50_rot90", 50.0, 70.0, 90.0, 0.03, 5.0, True, -0.06, -5.0, "auto"),
    "scheme_b_8_f1_h65v40_fc5": ("scheme_b_8_f1_omni", "A21_H65xV40_rot90", 40.0, 65.0, 90.0, 0.03, 5.0, True, -0.06, -5.0, "auto"),
    "scheme_a_8_h70v50_p-5": ("scheme_a_8_omni", "A21_H70xV50_rot90", 50.0, 70.0, 90.0, 0.03, 5.0, True, -0.06, -5.0, "auto"),
    "scheme_b_9_h70v50_p-5": ("scheme_b_9_omni", "A21_H70xV50_rot90", 50.0, 70.0, 90.0, 0.03, 5.0, True, -0.06, -5.0, "auto"),
    "scheme_b2_9sym_h70v50_p-5": ("scheme_b2_9_sym", "A21_H70xV50_rot90", 50.0, 70.0, 90.0, 0.03, 5.0, True, -0.06, -5.0, "auto"),
    "scheme_c_10_h70v50_p-5": ("scheme_c_10_omni", "A21_H70xV50_rot90", 50.0, 70.0, 90.0, 0.03, 5.0, True, -0.06, -5.0, "auto"),
    "scheme_c_10_h65v40_p-10": ("scheme_c_10_omni", "A21_H65xV40_rot90", 40.0, 65.0, 90.0, 0.03, 5.0, True, -0.06, -10.0, "auto"),
    "scheme_b_9_h70v50_rough_p+15": ("scheme_b_9_omni", "A21_H70xV50_rot90", 50.0, 70.0, 90.0, 0.03, 5.0, True, -0.06, 15.0, "auto"),
    "scheme_b_9_h65v40_rough_p+10": ("scheme_b_9_omni", "A21_H65xV40_rot90", 40.0, 65.0, 90.0, 0.03, 5.0, True, -0.06, 10.0, "auto"),
    "6_2L2R2B_A21_r90": ("6_2L2R2B", "A21_70x50_r90", 70.0, 50.0, 90.0, 0.03, 5.0, True, 0.03, 5.0, "uniform"),
    "8_pillar_zlow_A21_r90": ("8_pillar_targeted", "A21_70x50_r90", 70.0, 50.0, 90.0, 0.03, 5.0, True, -0.06, 5.0, "uniform"),
    "6_pillar_zlow_A21_r90": ("6_front_rear_pillar", "A21_70x50_r90", 70.0, 50.0, 90.0, 0.03, 5.0, True, -0.06, 5.0, "uniform"),
    "8_pillar_zlow_rough_safe": ("8_pillar_targeted", "A21_70x50_r90", 70.0, 50.0, 90.0, 0.03, 5.0, True, -0.06, 20.0, "uniform"),
    "6_corner_hybrid_A21_r90": ("6_corner_hybrid", "A21_70x50_r90", 70.0, 50.0, 90.0, 0.03, 5.0, True, 0.03, 5.0, "uniform"),
    "6_2L2R2B_A22_50x50": ("6_2L2R2B", "A22_50x50", 50.0, 50.0, 0.0, 0.02, 3.0, True, 0.03, 5.0, "uniform"),
    "4_1L1R2B_A22_50x50": ("4_1L1R2B", "A22_50x50", 50.0, 50.0, 0.0, 0.02, 3.0, True, 0.03, 5.0, "uniform"),
}


def _compute_layered_floor_tiles(
    sensors: List[UltrasonicSensor],
    m_floor: mujoco.MjModel,
    d_floor: mujoco.MjData,
    rc_floor: SceneRaycaster,
    base_pos: np.ndarray,
    base_quat: np.ndarray,
    box_cons: AxisAlignedBox,
    helios_cfg: dict,
    height_m: float,
    glass_only: bool = False,
    radius_m: float = 2.0,
) -> List[Tuple[np.ndarray, Tuple[float, float, float, float]]]:
    """Compute M1+M2 layered coverage tiles or pure-ultrasonic glass coverage tiles around B2."""
    if height_m <= 0.0:
        return []

    npz_path = ROOT / "results/task1_per_cell_primary_0.2deg.npz"
    gx = gy = cgrid = occ = None
    if npz_path.exists():
        m1_npz = np.load(npz_path, allow_pickle=True)
        heights = [float(x) for x in m1_npz["heights_m"]]
        matches = [idx for idx, hv in enumerate(heights) if abs(hv - height_m) < 1e-4]
        if matches:
            h_idx = matches[0]
            gx_full = m1_npz["grid_x"]
            gy_full = m1_npz["grid_y"]
            x_mask = np.abs(gx_full) <= radius_m + 1e-6
            y_mask = np.abs(gy_full) <= radius_m + 1e-6
            gx = gx_full[x_mask]
            gy = gy_full[y_mask]
            cgrid = m1_npz["cause_grids"][h_idx][np.ix_(x_mask, y_mask)]
            occ = m1_npz["occupied_by_height"][h_idx][np.ix_(x_mask, y_mask)]

    if gx is None:
        gx = np.round(np.arange(-radius_m, radius_m + 1e-6, 0.10), 2)
        gy = np.round(np.arange(-radius_m, radius_m + 1e-6, 0.10), 2)
        checker = Robot3DCollisionChecker(m_floor, d_floor, mesh_mode="visual")
        if glass_only:
            occ = np.zeros((len(gx), len(gy)), dtype=bool)
            half_w = 0.075
            for ix, cx in enumerate(gx):
                for iy, cy in enumerate(gy):
                    bmin = np.array([float(cx) - half_w, float(cy) - half_w, 0.0], dtype=np.float64)
                    bmax = np.array([float(cx) + half_w, float(cy) + half_w, float(height_m)], dtype=np.float64)
                    occ[ix, iy] = checker.intersects_box(bmin, bmax)
            cgrid = np.where(occ, CELL_ROBOT_OCCUPIED, -99)
        else:
            s_5515 = Helios5515Sensor(Helios5515Config.from_yaml_dict(helios_cfg, "measured_b2_real_cage", azimuth_step_deg=0.2))
            lres = evaluate_obstacle_grid_coverage(
                s_5515, rc_floor, base_pos, base_quat, checker, (-0.4234, 0.4310, -0.2291, 0.2291),
                box_cons, [float(height_m)], gx, gy, probe_width_xy=0.15,
            )
            cgrid = lres["grids_by_height"][float(height_m)]
            occ = lres["occupied_by_height"][float(height_m)]

    ures = evaluate_ultrasonic_layout(
        sensors,
        rc_floor,
        base_pos,
        base_quat,
        {float(height_m): occ},
        (-0.4234, 0.4310, -0.2291, 0.2291),
        {float(height_m): cgrid},
        [float(height_m)],
        gx,
        gy,
        glass_eval=glass_only,
    )
    u_eff = ures["us_eff_by_height"][float(height_m)]
    u_g25 = ures["us_glass25_by_height"][float(height_m)] if glass_only else None
    u_g15 = ures["us_glass15_by_height"][float(height_m)] if glass_only else None
    l_det = np.zeros_like(u_eff, dtype=bool) if glass_only else (cgrid == CELL_DETECTED_POST_FILTER)
    foot = occ

    tiles = []
    for ix, x in enumerate(gx):
        for iy, y in enumerate(gy):
            if foot[ix, iy]:
                continue
            if glass_only:
                if bool(u_g15[ix, iy]):
                    col = (0.08, 0.85, 0.55, 0.72)   # Bright teal-green: Glass specular <=15 deg (high confidence)
                elif bool(u_g25[ix, iy]):
                    col = (0.45, 0.88, 0.28, 0.65)   # Green: Glass specular <=25 deg
                elif bool(u_eff[ix, iy]):
                    col = (0.95, 0.58, 0.12, 0.52)   # Amber: Oblique >25 deg geometric hit (glass risk)
                else:
                    col = (0.92, 0.20, 0.20, 0.68)   # Red: Pure ultrasonic glass blind spot
            else:
                ld = bool(l_det[ix, iy])
                ue = bool(u_eff[ix, iy])
                if (not ld) and ue:
                    col = (0.15, 0.85, 0.40, 0.72)  # Green: Ultrasonic filled M1 blind spot
                elif ld and ue:
                    col = (0.60, 0.35, 0.85, 0.42)  # Purple: Both 5515 + Ultrasonic overlap
                elif ld:
                    col = (0.20, 0.58, 0.90, 0.32)  # Blue: 5515 LiDAR only
                else:
                    col = (0.92, 0.20, 0.20, 0.65)  # Red: Remaining blind spot
            tiles.append((np.array([float(x), float(y), 0.002], dtype=np.float64), col))
    return tiles


def build_m2_viewer_context(
    layout_key: str,
    motion_name: str = "normal_standing",
    mount_z_m: Optional[float] = None,
    pitch_up_deg: Optional[float] = None,
    eval_height: float = 0.30,
    glass_only: bool = False,
    layered_mode: Optional[str] = None,
    show_brackets: bool = True,
) -> dict:
    """Build MuJoCo model, calibrated 620-815mm B2 + Helios 5515, ultrasonic layout, and optional motion frames."""
    b2_cfg = yaml.safe_load((ROOT / "configs/robots/unitree_b2.yaml").read_text())
    helios_cfg = yaml.safe_load((ROOT / "configs/sensors/helios_5515.yaml").read_text())
    pose_cfg = b2_cfg["audited_geometry_m"]["measured_real_b2_pose"]
    standing_z = float(pose_cfg["base_z_above_ground_m"])
    q_stand_leg = tuple(float(v) for v in pose_cfg["q_leg_rad"])
    box_cons = AxisAlignedBox("cons_legs", **b2_cfg["envelopes_base_link"]["self_filter_box_conservative_legs"])
    box_cons_10cm = AxisAlignedBox(
        "cons_plus_10cm",
        xmin=box_cons.xmin - 0.10,
        xmax=box_cons.xmax + 0.10,
        ymin=box_cons.ymin - 0.10,
        ymax=box_cons.ymax + 0.10,
        zmin=box_cons.zmin,
        zmax=box_cons.zmax,
    )

    ltype, bname, hf, vf, roll_deg, rmin, rmax, waist_cl, def_z, def_p, def_layer = LAYOUT_PRESETS[layout_key]
    eff_z = def_z if mount_z_m is None else mount_z_m
    eff_p = def_p if pitch_up_deg is None else pitch_up_deg
    eff_layer = def_layer if layered_mode is None else layered_mode
    fc_p, rb_p = LAYOUT_CENTER_PITCH_OVERRIDES.get(layout_key, (None, None)) if pitch_up_deg is None else (None, None)
    fc_side_p = (-5.0 if layout_key == "scheme_b_8_f1_h70v50_p-5" else None) if pitch_up_deg is None else pitch_up_deg
    w_side_p = (-5.0 if layout_key == "scheme_b_8_f1_h70v50_p-5" else None) if pitch_up_deg is None else pitch_up_deg
    sensors = build_layout_sensors(
        ltype, bname, hf, vf, roll_deg=roll_deg, mount_z_m=eff_z, pitch_up_deg=eff_p,
        min_range_m=rmin, max_range_m=rmax, use_waist_cleared_x=waist_cl, num_rays=81,
        layered_z_mode=eff_layer,
        front_center_pitch_deg=fc_p,
        rear_center_pitch_deg=rb_p,
        front_cheek_pitch_deg=fc_side_p,
        waist_pitch_deg=w_side_p,
    )

    if glass_only:
        obstacles = [
            ObstacleSpec("glass_front_door", "box", (1.25, 0.0, 0.50), (0.012, 0.65, 0.50), is_glass=True, rgba=(0.55, 0.88, 0.98, 0.35)),
            ObstacleSpec("glass_left_wall", "box", (-0.05, 1.05, 0.50), (0.85, 0.012, 0.50), is_glass=True, rgba=(0.55, 0.88, 0.98, 0.35)),
        ]
    else:
        obstacles = [
            ObstacleSpec("obs_low_left_030", "box", (-0.10, 0.72, eval_height * 0.5), (0.25, 0.075, eval_height * 0.5), rgba=(0.25, 0.85, 0.45, 0.95)),
            ObstacleSpec("obs_rear_low_030", "box", (-1.05, 0.0, eval_height * 0.5), (0.075, 0.30, eval_height * 0.5), rgba=(0.90, 0.30, 0.30, 0.95)),
        ]

    bracket_mode = "frozen_b8_us" if (show_brackets and layout_key.startswith("scheme_b_8_f1")) else "none"
    builder = B2SceneBuilder(ROOT / b2_cfg["assets"]["mjcf_path"])
    model = builder.build_model(
        obstacles=obstacles,
        remove_stock_unitree_lidar=True,
        cage_variant="measured_620_815",
        sensor_bracket_mode=bracket_mode,
    )
    data = mujoco.MjData(model)
    rc = SceneRaycaster(model, data, mesh_mode="visual", include_glass=True)

    # Empty floor model for accurate M1+M2 coverage tile overlay
    m_floor = builder.build_model(
        obstacles=(),
        remove_stock_unitree_lidar=True,
        cage_variant="measured_620_815",
        sensor_bracket_mode=bracket_mode,
    )
    d_floor = mujoco.MjData(m_floor)
    base_pos = np.array([0.0, 0.0, standing_z], dtype=np.float64)
    base_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    set_b2_pose(m_floor, d_floor, base_pos, base_quat, list(q_stand_leg) * 4)
    rc_floor = SceneRaycaster(m_floor, d_floor, mesh_mode="visual", include_glass=False)
    tiles = _compute_layered_floor_tiles(
        sensors, m_floor, d_floor, rc_floor, base_pos, base_quat, box_cons, helios_cfg, eval_height, glass_only=glass_only
    )

    motions = generate_motion_library(
        n_cycle_frames=24, cycle_period_s=0.60, nom_stand_h=standing_z, q_stand_leg=q_stand_leg
    )
    frames = motions[motion_name]
    set_b2_pose(model, data, frames[0].base_pos_world, frames[0].base_quat_wxyz, frames[0].leg_joints_12)

    return {
        "model": model,
        "data": data,
        "raycaster": rc,
        "sensors": sensors,
        "frames": frames,
        "box_cons": box_cons,
        "box_cons_10cm": box_cons_10cm,
        "blind_tiles": tiles,
        "layout_key": layout_key,
        "motion_name": motion_name,
        "eval_height": eval_height,
        "glass_only": glass_only,
        "helios_mount_xyz": np.array([0.34218, 0.0, 0.1420], dtype=np.float64),
    }


def populate_m2_user_scene(
    scn: mujoco.MjvScene,
    ctx: dict,
    frame_idx: int = 0,
    show_tiles: bool = True,
    show_rays: bool = True,
    base_ngeom: int = 0,
) -> None:
    """Draw M2 layered floor tiles, CropBox + 10cm outer guide, ultrasonic mounts, and 3D beam cones."""
    frames = ctx["frames"]
    fr = frames[frame_idx % len(frames)]
    base_pos = fr.base_pos_world
    base_quat = fr.base_quat_wxyz
    R_wb = Rotation.from_quat([base_quat[1], base_quat[2], base_quat[3], base_quat[0]]).as_matrix()

    scn.ngeom = base_ngeom

    # 1. Floor coverage tiles
    if show_tiles and ctx["blind_tiles"]:
        for tpos, tcol in ctx["blind_tiles"]:
            _add_box_tile(scn, tpos, (0.044, 0.044, 0.002), tcol)

    # 2. Conservative CropBox (Orange) + CropBox + 10cm Acceptance Perimeter (Cyan-White)
    _add_box_wireframe(scn, ctx["box_cons"], base_pos, (1.0, 0.55, 0.0, 0.85), width=0.003)
    c10: AxisAlignedBox = ctx["box_cons_10cm"]
    floor_box = AxisAlignedBox("floor_10cm", c10.xmin, c10.xmax, c10.ymin, c10.ymax, -base_pos[2] + 0.015, -base_pos[2] + 0.025)
    _add_box_wireframe(scn, floor_box, base_pos, (0.85, 0.95, 1.0, 0.92), width=0.0028)

    # 3. Helios 5515 housing (dimmed translucent when glass-only mode hides LiDAR contribution)
    mount_w = base_pos + R_wb @ ctx["helios_mount_xyz"]
    alpha_h = 0.22 if ctx["glass_only"] else 1.0
    _add_cylinder(scn, mount_w + R_wb @ np.array([0.0, 0.0, 0.014]), 0.050, 0.014, (0.76, 0.78, 0.80, alpha_h))
    _add_cylinder(scn, mount_w + R_wb @ np.array([0.0, 0.0, 0.0605]), 0.0498, 0.0325, (0.07, 0.08, 0.10, alpha_h))
    _add_cylinder(scn, mount_w + R_wb @ np.array([0.0, 0.0, 0.0965]), 0.0495, 0.0035, (0.78, 0.80, 0.82, alpha_h))

    # 4. Ultrasonic transducers + live 3D beam rays
    rc: SceneRaycaster = ctx["raycaster"]
    for s in ctx["sensors"]:
        orig_w = base_pos + R_wb @ s.t_base_sensor
        bore_w = R_wb @ s.bore_dir_base
        _add_sphere(scn, orig_w, 0.016, (0.10, 0.72, 0.95, 1.0))
        _add_segment(scn, orig_w, orig_w + 0.05 * bore_w, 0.006, (0.95, 0.95, 0.98, 1.0))

        if show_rays:
            _, diag = s.measure(rc, base_pos, base_quat, timestamp_s=fr.t_s)
            dirs_w = (R_wb @ s.dirs_base.T).T
            step = max(1, len(dirs_w) // 36)
            for idx in range(0, len(dirs_w), step):
                ht = diag.ray_hit_types[idx]
                dist = float(diag.ray_distances_m[idx])
                if ht in (HitEntityType.ROBOT_LEG.value, HitEntityType.ROBOT_TRUNK.value):
                    col = (1.0, 0.15, 0.15, 0.88)  # Red: self/leg hit
                    vis_len = dist
                elif ht in (HitEntityType.OBSTACLE.value, HitEntityType.GLASS.value, HitEntityType.GLASS_FRAME.value):
                    col = (0.15, 0.95, 0.35, 0.85)  # Green: obstacle/glass hit
                    vis_len = dist
                elif ht == HitEntityType.GROUND.value:
                    col = (1.0, 0.82, 0.15, 0.65)  # Yellow: ground hit
                    vis_len = min(dist, 1.9)
                else:
                    col = (0.25, 0.85, 1.0, 0.30)   # Cyan: free air cone
                    vis_len = 1.45
                _add_segment(scn, orig_w, orig_w + vis_len * dirs_w[idx], 0.0022, col, mujoco.mjtGeom.mjGEOM_CAPSULE)


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive M2 3D MuJoCo Viewer (Stratified Height + Glass Mode + 10cm Guide).")
    parser.add_argument("--layout", choices=list(LAYOUT_PRESETS.keys()), default="scheme_a_8_h70v50_p-5")
    parser.add_argument(
        "--motion",
        default="normal_standing",
        choices=[
            "normal_standing", "low_standing", "walk_forward", "walk_backward",
            "strafe_left", "strafe_right", "turn_in_place", "turn_arc_left_right",
            "lie_down_and_stand_up", "roll_pitch_sway",
        ],
    )
    parser.add_argument("--mount-z", type=float, default=None, help="Override mount Z (default uses layout preset).")
    parser.add_argument("--pitch-up", type=float, default=None, help="Override pitch deg (default uses layout preset).")
    parser.add_argument(
        "--eval-height",
        "--blindspot-height",
        dest="eval_height",
        type=float,
        choices=[0.15, 0.30, 0.50, 0.95],
        default=0.30,
        help="Stratified obstacle assessment height (m): {0.15, 0.30, 0.50, 0.95}.",
    )
    parser.add_argument(
        "--glass-only",
        action="store_true",
        help="Hide Helios 5515 contribution to inspect pure-ultrasonic 360-deg transparent glass coverage.",
    )
    parser.add_argument("--no-rays", action="store_true")
    parser.add_argument("--no-tiles", action="store_true")
    parser.add_argument("--no-brackets", action="store_true")
    parser.add_argument("--screenshot", type=str, default="")
    parser.add_argument("--azimuth", type=float, default=-90.0)
    parser.add_argument("--elevation", type=float, default=-88.0)
    parser.add_argument("--distance", type=float, default=4.5)
    args = parser.parse_args()

    ctx = build_m2_viewer_context(
        args.layout,
        motion_name=args.motion,
        mount_z_m=args.mount_z,
        pitch_up_deg=args.pitch_up,
        eval_height=args.eval_height,
        glass_only=args.glass_only,
        show_brackets=not args.no_brackets,
    )
    eff_z = float(ctx["sensors"][0].cfg.mount_xyz_m[2])
    eff_p = float(ctx["sensors"][0].cfg.pitch_up_deg)
    m, d = ctx["model"], ctx["data"]
    print(
        f"[M2 Viewer] layout={args.layout} h={args.eval_height:.2f}m glass_only={args.glass_only} "
        f"motion={args.motion} pitch={eff_p:+.1f}deg (front_z={eff_z:+.2f}m)"
    )

    if args.screenshot:
        w_off = int(getattr(m.vis.global_, "offwidth", 640)) or 640
        h_off = int(getattr(m.vis.global_, "offheight", 480)) or 480
        renderer = mujoco.Renderer(m, height=min(480, h_off), width=min(640, w_off))
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [-0.08, 0.0, 0.15]
        cam.distance = args.distance
        cam.azimuth = args.azimuth
        cam.elevation = args.elevation
        opt = mujoco.MjvOption()
        mujoco.mjv_defaultOption(opt)
        opt.geomgroup[4] = 1
        opt.geomgroup[5] = 1
        renderer.update_scene(d, camera=cam, scene_option=opt)
        populate_m2_user_scene(
            renderer._scene, ctx, frame_idx=0, show_tiles=not args.no_tiles, show_rays=not args.no_rays, base_ngeom=renderer._scene.ngeom
        )
        img = renderer.render()
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        out_p = Path(args.screenshot)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        plt.imsave(out_p, img)
        renderer.close()
        print(f"Saved M2 MuJoCo screenshot to {out_p}")
        return

    if args.glass_only:
        print(
            "Legend (--glass-only PURE ULTRASONIC GLASS MODE):\n"
            "  * Tiles: Teal-Green=<=15° Specular Glass | Lime-Green=<=25° Glass | Amber=>25° Oblique Loss | Red=Glass Blind Spot\n"
            "  * Guides: Orange=CropBox | White-Cyan=CropBox + 10cm"
        )
    else:
        print(
            "Legend (FUSED 5515 + ULTRASONIC MODE):\n"
            "  * Tiles: Green=Ultrasonic Filled | Red=Remaining Blind Spot | Blue=5515 Only | Purple=Both Overlap\n"
            "  * Guides: Orange=CropBox | White-Cyan=CropBox + 10cm"
        )
    frames = ctx["frames"]
    with mujoco.viewer.launch_passive(m, d) as viewer:
        viewer.opt.geomgroup[4] = 1
        viewer.opt.geomgroup[5] = 1
        viewer.cam.lookat[:] = [-0.08, 0.0, 0.15]
        viewer.cam.distance = args.distance
        viewer.cam.azimuth = args.azimuth
        viewer.cam.elevation = args.elevation
        f_idx = 0
        while viewer.is_running():
            fr = frames[f_idx % len(frames)]
            with viewer.lock():
                set_b2_pose(m, d, fr.base_pos_world, fr.base_quat_wxyz, fr.leg_joints_12)
                populate_m2_user_scene(
                    viewer.user_scn, ctx, frame_idx=f_idx, show_tiles=not args.no_tiles, show_rays=not args.no_rays, base_ngeom=0
                )
            viewer.sync()
            f_idx += 1
            time.sleep(0.05)


if __name__ == "__main__":
    main()
