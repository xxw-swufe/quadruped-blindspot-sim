"""Interactive 3D MuJoCo Simulator Viewer for M1 Audit & Helios 5515 Blind-Spot Inspection.

Lets you orbit, zoom, pan inside MuJoCo GUI and inspect M1 coverage & blind spots on ALL 4 SIDES:
  - Unitree B2 official visual/collision model at audited standing height (z=0.5807m)
  - Helios 5515 housing (top of front cage vs inside-cage virtual control) + RX=34.98mm emission ring
  - 8-direction 32-channel vertical beam fans (Front, Rear, Left, Right + 4 Diagonals)
  - Continuous concentric ground laser rings that physically break at B2 shoulder/thigh/trunk shadows
  - Floor-projected M1 blind-spot tiles (from Task 1 0.2deg 3D baseline) showing exact Left/Right/Rear blind zones
  - Color-coded 5515 point cloud + orange conservative_legs CropBox wireframe

Usage:
    cd "/home/w/桌面/调研盲区与防跌落/quadruped_blindspot_sim"
    PYTHONPATH=. .venv/bin/python visualization/m1_interactive_viewer.py                    # defaults to real_5515 (620-815mm)
    PYTHONPATH=. .venv/bin/python visualization/m1_interactive_viewer.py --scene real_5515
    PYTHONPATH=. .venv/bin/python visualization/m1_interactive_viewer.py --scene overview
    PYTHONPATH=. .venv/bin/python visualization/m1_interactive_viewer.py --scene stock_b2
    PYTHONPATH=. .venv/bin/python visualization/m1_interactive_viewer.py --scene cropbox_poles
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time
from typing import Optional, Tuple

import mujoco
import mujoco.viewer
import numpy as np
import yaml

from geometry.coverage import (
    CELL_DELETED_BY_CROPBOX,
    CELL_DETECTED_POST_FILTER,
    CELL_OCCLUDED_BY_LEG,
    CELL_OCCLUDED_BY_TRUNK,
    CELL_ROBOT_OCCUPIED,
    Robot3DCollisionChecker,
    evaluate_obstacle_grid_coverage,
)
from geometry.envelope import AxisAlignedBox, cropbox_self_filter
from geometry.raycaster import SceneRaycaster
from geometry.scene_builder import B2SceneBuilder, ObstacleSpec, set_b2_pose
from sensors.datatypes import HitEntityType
from sensors.helios_5515 import Helios5515Config, Helios5515Sensor

ROOT = Path(__file__).resolve().parent.parent


def _add_sphere(scn: mujoco.MjvScene, pos: np.ndarray, radius: float, rgba: Tuple[float, float, float, float]) -> None:
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(
        g,
        mujoco.mjtGeom.mjGEOM_SPHERE,
        np.array([radius, 0.0, 0.0], dtype=np.float64),
        np.asarray(pos, dtype=np.float64),
        np.eye(3, dtype=np.float64).reshape(-1),
        np.asarray(rgba, dtype=np.float32),
    )
    scn.ngeom += 1


def _add_cylinder(
    scn: mujoco.MjvScene,
    pos: np.ndarray,
    radius: float,
    half_len: float,
    rgba: Tuple[float, float, float, float],
) -> None:
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(
        g,
        mujoco.mjtGeom.mjGEOM_CYLINDER,
        np.array([radius, half_len, 0.0], dtype=np.float64),
        np.asarray(pos, dtype=np.float64),
        np.eye(3, dtype=np.float64).reshape(-1),
        np.asarray(rgba, dtype=np.float32),
    )
    scn.ngeom += 1


def _add_box_tile(
    scn: mujoco.MjvScene,
    pos: np.ndarray,
    half_extents: Tuple[float, float, float],
    rgba: Tuple[float, float, float, float],
) -> None:
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(
        g,
        mujoco.mjtGeom.mjGEOM_BOX,
        np.asarray(half_extents, dtype=np.float64),
        np.asarray(pos, dtype=np.float64),
        np.eye(3, dtype=np.float64).reshape(-1),
        np.asarray(rgba, dtype=np.float32),
    )
    scn.ngeom += 1


def _add_segment(
    scn: mujoco.MjvScene,
    p0: np.ndarray,
    p1: np.ndarray,
    width: float,
    rgba: Tuple[float, float, float, float],
    geom_type: int = mujoco.mjtGeom.mjGEOM_CAPSULE,
) -> None:
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(
        g,
        geom_type,
        np.zeros(3, dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        np.eye(3, dtype=np.float64).reshape(-1),
        np.asarray(rgba, dtype=np.float32),
    )
    mujoco.mjv_connector(g, geom_type, width, np.asarray(p0, dtype=np.float64), np.asarray(p1, dtype=np.float64))
    scn.ngeom += 1


def _add_box_wireframe(
    scn: mujoco.MjvScene,
    box: AxisAlignedBox,
    base_pos: np.ndarray,
    rgba: Tuple[float, float, float, float],
    width: float = 0.004,
) -> None:
    xs = [box.xmin + base_pos[0], box.xmax + base_pos[0]]
    ys = [box.ymin + base_pos[1], box.ymax + base_pos[1]]
    zs = [box.zmin + base_pos[2], box.zmax + base_pos[2]]
    edges = [
        ((xs[0], ys[0], zs[0]), (xs[1], ys[0], zs[0])),
        ((xs[1], ys[0], zs[0]), (xs[1], ys[1], zs[0])),
        ((xs[1], ys[1], zs[0]), (xs[0], ys[1], zs[0])),
        ((xs[0], ys[1], zs[0]), (xs[0], ys[0], zs[0])),
        ((xs[0], ys[0], zs[1]), (xs[1], ys[0], zs[1])),
        ((xs[1], ys[0], zs[1]), (xs[1], ys[1], zs[1])),
        ((xs[1], ys[1], zs[1]), (xs[0], ys[1], zs[1])),
        ((xs[0], ys[1], zs[1]), (xs[0], ys[0], zs[1])),
        ((xs[0], ys[0], zs[0]), (xs[0], ys[0], zs[1])),
        ((xs[1], ys[0], zs[0]), (xs[1], ys[0], zs[1])),
        ((xs[1], ys[1], zs[0]), (xs[1], ys[1], zs[1])),
        ((xs[0], ys[1], zs[0]), (xs[0], ys[1], zs[1])),
    ]
    for p0, p1 in edges:
        _add_segment(scn, np.array(p0), np.array(p1), width, rgba, mujoco.mjtGeom.mjGEOM_CAPSULE)


def _cause_grid_to_tiles(gx: np.ndarray, gy: np.ndarray, causes: np.ndarray, radius_m: float):
    tiles = []
    for ix, x in enumerate(gx):
        if abs(x) > radius_m:
            continue
        for iy, y in enumerate(gy):
            if abs(y) > radius_m:
                continue
            code = int(causes[ix, iy])
            if code in (CELL_ROBOT_OCCUPIED, CELL_DETECTED_POST_FILTER):
                continue
            if code == CELL_DELETED_BY_CROPBOX:
                col = (1.0, 0.80, 0.05, 0.72)  # Yellow: CropBox false deletion zone
            elif code in (CELL_OCCLUDED_BY_TRUNK, CELL_OCCLUDED_BY_LEG):
                col = (0.95, 0.18, 0.18, 0.65)  # Red: Trunk/leg/pillar occlusion blind zone
            else:
                col = (0.85, 0.25, 0.55, 0.58)  # Crimson-magenta: Outside -55° FOV / vertical gap
            tiles.append((np.array([float(x), float(y), 0.002]), col))
    return tiles


def _load_floor_blindspot_tiles(height_m: float, radius_m: float = 2.0):
    """Load precomputed Task 1 0.2deg floor blind-spot classification near robot."""
    npz_path = ROOT / "results/task1_per_cell_primary_0.2deg.npz"
    if height_m <= 0.0 or not npz_path.exists():
        return []
    data = np.load(npz_path, allow_pickle=True)
    heights = data["heights_m"]
    idx = int(np.argmin(np.abs(heights - height_m)))
    return _cause_grid_to_tiles(data["grid_x"], data["grid_y"], data["cause_grids"][idx], radius_m)


def _compute_live_floor_blindspot_tiles(
    m_floor: mujoco.MjModel,
    d_floor: mujoco.MjData,
    rc_floor: SceneRaycaster,
    sensor_cfg: Helios5515Config,
    base_pos: np.ndarray,
    base_quat: np.ndarray,
    box_cons: AxisAlignedBox,
    mesh_mode: str,
    height_m: float,
    radius_m: float = 1.8,
):
    """Evaluate real-time 0.2deg near-field M1 blind-spot floor tiles for the active hardware scene."""
    if height_m <= 0.0:
        return []
    fine_cfg = Helios5515Config(
        vertical_angles_deg=sensor_cfg.vertical_angles_deg.copy(),
        min_range_m=sensor_cfg.min_range_m,
        max_range_m=sensor_cfg.max_range_m,
        scan_freq_hz=sensor_cfg.scan_freq_hz,
        mount_xyz_m=sensor_cfg.mount_xyz_m.copy(),
        mount_rpy_deg=sensor_cfg.mount_rpy_deg.copy(),
        optical_origin_offset_m=sensor_cfg.optical_origin_offset_m.copy(),
        radial_emission_offset_m=sensor_cfg.radial_emission_offset_m,
        calibration_source=sensor_cfg.calibration_source,
        azimuth_step_deg=0.2,
    )
    sensor_02 = Helios5515Sensor(fine_cfg)
    checker = Robot3DCollisionChecker(m_floor, d_floor, mesh_mode=mesh_mode)
    gx = np.round(np.arange(-radius_m, radius_m + 1e-6, 0.10), 4)
    gy = np.round(np.arange(-radius_m, radius_m + 1e-6, 0.10), 4)
    res = evaluate_obstacle_grid_coverage(
        sensor_02,
        rc_floor,
        base_pos,
        base_quat,
        checker,
        (-0.4234, 0.4310, -0.2291, 0.2291),
        box_cons,
        [float(height_m)],
        gx,
        gy,
        probe_width_xy=0.15,
    )
    return _cause_grid_to_tiles(gx, gy, res["grids_by_height"][float(height_m)], radius_m)


def _build_and_pose_scene(
    builder: B2SceneBuilder,
    obstacles,
    base_pos: np.ndarray,
    base_quat: np.ndarray,
    q_leg: list[float],
    keep_stock_lidar: bool,
    cage_variant: str = "stock",
):
    """Build MuJoCo model and set B2 pose; keep stock unitree_ladar visible (group=2) when requested."""
    model = builder.build_model(
        obstacles=obstacles,
        remove_stock_unitree_lidar=not keep_stock_lidar,
        cage_variant=cage_variant,
    )
    if keep_stock_lidar:
        # Move unitree_ladar mesh into visual-only group=2 so MuJoCo renders it inside the cage
        # while SceneRaycaster(mesh_mode='visual', group=1) still hits cage pillars, body, and legs.
        ladar_mesh_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MESH, "unitree_ladar")
        for gid in range(model.ngeom):
            if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH and model.geom_dataid[gid] == ladar_mesh_id:
                model.geom_group[gid] = 2
    data = mujoco.MjData(model)
    set_b2_pose(model, data, base_pos, base_quat, q_leg)
    return model, data


def build_m1_scene_and_scan(
    scene_name: str,
    mesh_mode: str = "visual",
    blindspot_height: Optional[float] = 0.15,
):
    """Build selected M1 audit scene, inject physical obstacles, and compute dense 32-line scan."""
    b2_cfg = yaml.safe_load((ROOT / "configs/robots/unitree_b2.yaml").read_text())
    helios_cfg = yaml.safe_load((ROOT / "configs/sensors/helios_5515.yaml").read_text())

    if scene_name == "real_5515":
        pose_cfg = b2_cfg["audited_geometry_m"]["measured_real_b2_pose"]
        cage_variant = "measured_620_815"
    else:
        pose_cfg = b2_cfg["audited_geometry_m"]["nominal_standing_pose"]
        cage_variant = "stock"

    standing_z = float(pose_cfg["base_z_above_ground_m"])
    q_leg = pose_cfg["q_leg_rad"] * 4
    base_pos = np.array([0.0, 0.0, standing_z], dtype=np.float64)
    base_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    keep_stock_lidar = scene_name == "stock_b2"
    if scene_name == "stock_b2":
        extrinsic_key = "unitree_b2_official_lidar_link"
        sensor_cfg = Helios5515Config.from_yaml_dict(helios_cfg, "assumed_b2_inside_front_cage", azimuth_step_deg=1.0)
        sensor_cfg.mount_xyz_m = np.array([0.34218, 0.0, 0.17851], dtype=np.float64)
        sensor_cfg.optical_origin_offset_m = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        sensor_cfg.calibration_source = "UNITREE_B2_OFFICIAL_URDF"
    elif scene_name == "real_5515":
        extrinsic_key = "measured_b2_real_cage"
        sensor_cfg = Helios5515Config.from_yaml_dict(helios_cfg, extrinsic_key, azimuth_step_deg=1.0)
    else:
        extrinsic_key = "assumed_b2_inside_front_cage" if scene_name == "inside_cage" else "assumed_b2_top_of_front_mount"
        sensor_cfg = Helios5515Config.from_yaml_dict(helios_cfg, extrinsic_key, azimuth_step_deg=1.0)

    if scene_name == "cropbox_poles":
        obstacles = [
            ObstacleSpec("obs_waist_left_pole", "box", (0.10, 0.22, 0.425), (0.03, 0.03, 0.425), rgba=(0.95, 0.65, 0.1, 0.9)),
            ObstacleSpec("obs_waist_right_pole", "box", (0.10, -0.22, 0.425), (0.03, 0.03, 0.425), rgba=(0.95, 0.65, 0.1, 0.9)),
            ObstacleSpec("obs_rear_crotch_pole", "box", (-0.50, 0.0, 0.425), (0.03, 0.03, 0.425), rgba=(0.95, 0.65, 0.1, 0.9)),
        ]
    else:
        obstacles = [
            # 1) Left-side -55 deg blind pocket obstacle (h=0.15m at (0.30, +0.35), missed by 5515!)
            ObstacleSpec("obs_side_left_low_blind", "box", (0.30, 0.35, 0.075), (0.06, 0.06, 0.075), rgba=(0.85, 0.25, 0.65, 0.95)),
            # 2) M1 counterexample 1: Left-rear h=0.20m box (does NOT touch leg; kept hits)
            ObstacleSpec("obs_left_rear_h020", "box", (-0.60, 0.30, 0.10), (0.075, 0.075, 0.10), rgba=(0.2, 0.8, 0.4, 0.95)),
            # 3) Rear low h=0.15m box inside 5515 trunk shadow
            ObstacleSpec("obs_rear_low_h015", "box", (-1.10, 0.0, 0.075), (0.075, 0.075, 0.075), rgba=(0.9, 0.25, 0.25, 0.95)),
            # 4) Right waist 6cm x 85cm pole at x=+0.10m (100% deleted by conservative CropBox, outside pillar wedge)
            ObstacleSpec("obs_waist_right_pole", "box", (0.10, -0.22, 0.425), (0.03, 0.03, 0.425), rgba=(0.95, 0.65, 0.1, 0.9)),
            # 5) Front obstacle for baseline reference
            ObstacleSpec("obs_front_box", "box", (1.20, 0.0, 0.25), (0.10, 0.20, 0.25), rgba=(0.45, 0.55, 0.65, 0.9)),
        ]

    builder = B2SceneBuilder(ROOT / b2_cfg["assets"]["mjcf_path"])
    model, data = _build_and_pose_scene(
        builder, obstacles, base_pos, base_quat, q_leg, keep_stock_lidar, cage_variant=cage_variant
    )

    rc = SceneRaycaster(model, data, mesh_mode=mesh_mode, include_glass=False)
    # 1.0 deg step gives 360 clean ring points per channel and crisp 8-direction fans at zero lag
    sensor_5515 = Helios5515Sensor(sensor_cfg)
    pcd, diag = sensor_5515.scan(rc, base_pos, base_quat, timestamp_s=0.0, cutoff_m=4.5)

    # Empty-floor scan (robot only, no obstacles) to extract pure continuous ground rings showing B2 shadow!
    m_floor, d_floor = _build_and_pose_scene(
        builder, (), base_pos, base_quat, q_leg, keep_stock_lidar, cage_variant=cage_variant
    )
    rc_floor = SceneRaycaster(m_floor, d_floor, mesh_mode=mesh_mode, include_glass=False)
    pcd_floor, diag_floor = sensor_5515.scan(rc_floor, base_pos, base_quat, timestamp_s=0.0, cutoff_m=4.0)

    box_cons = AxisAlignedBox("cons_legs", **b2_cfg["envelopes_base_link"]["self_filter_box_conservative_legs"])
    box_body = AxisAlignedBox("body_only", **b2_cfg["envelopes_base_link"]["self_filter_box_body_only"])
    flt = cropbox_self_filter(pcd.points_xyz, box_cons)
    in_box_mask = ~flt["kept_mask"]

    if scene_name == "real_5515":
        tiles = _compute_live_floor_blindspot_tiles(
            m_floor,
            d_floor,
            rc_floor,
            sensor_cfg,
            base_pos,
            base_quat,
            box_cons,
            mesh_mode,
            blindspot_height or 0.0,
            radius_m=1.8,
        )
    elif scene_name == "overview":
        tiles = _load_floor_blindspot_tiles(blindspot_height or 0.0, radius_m=1.9)
    else:
        tiles = []

    return {
        "scene_name": scene_name,
        "model": model,
        "data": data,
        "base_pos": base_pos,
        "sensor": sensor_5515,
        "pcd": pcd,
        "diag": diag,
        "pcd_floor": pcd_floor,
        "diag_floor": diag_floor,
        "in_box_mask": in_box_mask,
        "box_cons": box_cons,
        "box_body": box_body,
        "extrinsic_key": extrinsic_key,
        "blind_tiles": tiles,
    }


def populate_m1_user_scene(
    scn: mujoco.MjvScene,
    ctx: dict,
    show_rays: bool = True,
    show_rings: bool = True,
    show_blind_tiles: bool = True,
    base_ngeom: int = 0,
) -> None:
    """Populate MuJoCo MjvScene user geometries with all-around 5515 fans, ground rings, and M1 hits."""
    base_pos = ctx["base_pos"]
    sensor: Helios5515Sensor = ctx["sensor"]
    pcd = ctx["pcd"]
    in_box = ctx["in_box_mask"]
    box_cons: AxisAlignedBox = ctx["box_cons"]

    scn.ngeom = base_ngeom

    # 1. Floor-projected Task 1 blind-spot tiles (drawn first so rings/boxes layer cleanly above)
    if show_blind_tiles and ctx["blind_tiles"]:
        for tpos, tcol in ctx["blind_tiles"]:
            _add_box_tile(scn, tpos, (0.045, 0.045, 0.002), tcol)

    # 2. CropBox wireframe (Orange)
    _add_box_wireframe(scn, box_cons, base_pos, (1.0, 0.55, 0.0, 0.95), width=0.004)

    # 3. Sensor visualization:
    #    - real_5515: multi-band Helios 5515 (642-670mm silver cooling base, 670-735mm black optical window, 735-742mm silver cap)
    #    - stock_b2 : real unitree_ladar mesh sits inside the cage directly in group=2
    #    - others   : semi-transparent 100mm blue Helios 5515 overlay + optical sphere
    opt_w = base_pos + sensor.optical_origin_base
    if ctx.get("scene_name") == "real_5515":
        mount_w = base_pos + sensor.t_base_mount
        _add_cylinder(scn, mount_w + np.array([0.0, 0.0, 0.014]), 0.050, 0.014, (0.76, 0.78, 0.80, 1.0))
        _add_cylinder(scn, mount_w + np.array([0.0, 0.0, 0.0605]), 0.0498, 0.0325, (0.07, 0.08, 0.10, 1.0))
        _add_cylinder(scn, mount_w + np.array([0.0, 0.0, 0.0965]), 0.0495, 0.0035, (0.78, 0.80, 0.82, 1.0))
    elif ctx.get("scene_name") != "stock_b2":
        housing_center_w = base_pos + sensor.t_base_mount + np.array([0.0, 0.0, 0.050])
        _add_cylinder(scn, housing_center_w, 0.050, 0.050, (0.15, 0.25, 0.85, 0.72))
        _add_sphere(scn, opt_w, 0.015, (0.1, 0.4, 1.0, 1.0))

    # 4. ALL-AROUND 8-direction 32-channel vertical beam fans (Front, Rear, Left, Right + 4 Diagonals!)
    if show_rays:
        az_deg_arr = np.rad2deg(sensor.azimuths_rad)
        fan_specs = [
            (0.0, (0.35, 0.82, 1.0, 0.65), 0.0024),     # Front: cyan-blue
            (180.0, (1.0, 0.85, 0.15, 0.72), 0.0024),   # Rear: yellow
            (90.0, (1.0, 0.25, 0.85, 0.78), 0.0026),    # Left (+Y): magenta
            (270.0, (1.0, 0.25, 0.85, 0.78), 0.0026),   # Right (-Y): magenta
            (45.0, (0.82, 0.78, 1.0, 0.38), 0.0016),    # Front-Left diagonal
            (135.0, (0.82, 0.78, 1.0, 0.38), 0.0016),   # Rear-Left diagonal
            (225.0, (0.82, 0.78, 1.0, 0.38), 0.0016),   # Rear-Right diagonal
            (315.0, (0.82, 0.78, 1.0, 0.38), 0.0016),   # Front-Right diagonal
        ]
        for az_deg, col, wid in fan_specs:
            az_idx = int(np.argmin(np.abs(az_deg_arr - az_deg)))
            sl = slice(az_idx * 32, (az_idx + 1) * 32)
            origs = base_pos[None, :] + sensor.origins_base_flat[sl]
            dirs = sensor.dirs_base_flat[sl]
            dists = ctx["diag"]["distances_m"][sl]
            # Draw dense bottom downward channels (-55° ~ -10°) + sparse upper horizontal rays
            chan_indices = [i for i in range(32) if sensor.cfg.vertical_angles_deg[i] <= -8.0] + [0, 5, 9]
            for ci in chan_indices:
                dist = float(dists[ci])
                L = dist if dist > 0 else 2.2
                _add_segment(
                    scn,
                    origs[ci],
                    origs[ci] + min(L, 2.3) * dirs[ci],
                    wid,
                    col,
                    mujoco.mjtGeom.mjGEOM_CAPSULE,
                )

    # 5. Continuous concentric Ground Scan Rings showing exact Left/Right/Rear leg & trunk shadow cutouts!
    if show_rings:
        n_az = sensor.n_az
        df = ctx["diag_floor"]
        dists_f = df["distances_m"].reshape(n_az, 32)
        types_f = df["hit_types"].reshape(n_az, 32)
        orig_f = (base_pos[None, :] + sensor.origins_base_flat).reshape(n_az, 32, 3)
        dir_f = sensor.dirs_base_flat.reshape(n_az, 32, 3)
        # Connect adjacent azimuths along each downward ring (1 deg step -> 360 segs/ring)
        for ch in range(32):
            if sensor.cfg.vertical_angles_deg[ch] > -10.0:
                continue
            is_gnd_ch = (types_f[:, ch] == HitEntityType.GROUND.value) & (dists_f[:, ch] > 0.2) & (dists_f[:, ch] < 3.6)
            pts_ch = orig_f[:, ch, :] + np.maximum(dists_f[:, ch], 0.0)[:, None] * dir_f[:, ch, :]
            # Downsample step=2 deg around ring so <= 180 segments/ring fits easily in 10k Renderer cap
            idx_list = range(0, n_az, 2)
            for ia in idx_list:
                ib = (ia + 2) % n_az
                if is_gnd_ch[ia] and is_gnd_ch[ib]:
                    if np.linalg.norm(pts_ch[ib] - pts_ch[ia]) < 0.30:
                        _add_segment(
                            scn,
                            pts_ch[ia] + np.array([0.0, 0.0, 0.005]),
                            pts_ch[ib] + np.array([0.0, 0.0, 0.005]),
                            0.0022,
                            (0.0, 0.90, 1.0, 0.88),
                            mujoco.mjtGeom.mjGEOM_CAPSULE,
                        )

    # 6. Color-coded 5515 obstacle & self-hit point cloud
    pts_w = pcd.points_xyz + base_pos[None, :]
    types = pcd.sim_hit_types

    is_self = np.isin(types, [HitEntityType.ROBOT_TRUNK.value, HitEntityType.ROBOT_LEG.value])
    is_obs = types == HitEntityType.OBSTACLE.value

    obs_kept = np.flatnonzero(is_obs & (~in_box))
    obs_del = np.flatnonzero(is_obs & in_box)
    self_idx = np.flatnonzero(is_self)

    step_del = max(1, len(obs_del) // 180)
    for i in obs_del[::step_del]:
        _add_sphere(scn, pts_w[i], 0.011, (1.0, 0.85, 0.0, 1.0))  # Yellow: CropBox falsely deleted
    step_kept = max(1, len(obs_kept) // 180)
    for i in obs_kept[::step_kept]:
        _add_sphere(scn, pts_w[i], 0.012, (0.1, 0.95, 0.35, 1.0))  # Green: kept post-filter hits
    step_self = max(1, len(self_idx) // 220)
    for i in self_idx[::step_self]:
        _add_sphere(scn, pts_w[i], 0.009, (0.95, 0.2, 0.2, 0.9))   # Red: robot trunk/leg self-hits


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive M1 3D MuJoCo Viewer (4-side fans, ground rings & blindspot tiles).")
    parser.add_argument(
        "--scene",
        choices=["real_5515", "overview", "stock_b2", "cropbox_poles", "inside_cage"],
        default="real_5515",
        help="M1 inspection scene preset (defaults to user-measured 620-815mm real B2 + Helios 5515).",
    )
    parser.add_argument("--mesh-mode", choices=["visual", "collision"], default="visual")
    parser.add_argument(
        "--blindspot-height",
        type=float,
        default=0.15,
        help="Floor-projected M1 blind-spot height in meters (e.g. 0.05, 0.15, or 0 to hide).",
    )
    parser.add_argument("--no-rays", action="store_true", help="Hide 8-direction 32-channel vertical fans.")
    parser.add_argument("--no-rings", action="store_true", help="Hide continuous cyan ground rings.")
    parser.add_argument("--screenshot", type=str, default="", help="Render offscreen preview PNG and exit.")
    parser.add_argument("--azimuth", type=float, default=None, help="Initial camera azimuth deg (for screenshot/view).")
    parser.add_argument("--elevation", type=float, default=-28.0, help="Initial camera elevation deg.")
    args = parser.parse_args()

    ctx = build_m1_scene_and_scan(args.scene, mesh_mode=args.mesh_mode, blindspot_height=args.blindspot_height)
    pts_obs = ctx["pcd"].sim_hit_types == HitEntityType.OBSTACLE.value
    n_obs_total = int(np.sum(pts_obs))
    n_obs_kept = int(np.sum(pts_obs & (~ctx["in_box_mask"])))
    n_obs_del = int(np.sum(pts_obs & ctx["in_box_mask"]))
    n_self = int(np.sum(np.isin(ctx["pcd"].sim_hit_types, [HitEntityType.ROBOT_TRUNK.value, HitEntityType.ROBOT_LEG.value])))
    print(
        f"[M1 Viewer] scene={args.scene} mount={ctx['extrinsic_key']} blind_h={args.blindspot_height}m | "
        f"5515 self_hits={n_self}, obs_kept={n_obs_kept}/{n_obs_total} (green), CropBox_deleted={n_obs_del} (yellow)"
    )

    cam_az = args.azimuth if args.azimuth is not None else (-118.0 if args.scene in ("real_5515", "inside_cage", "stock_b2") else -135.0)

    if args.screenshot:
        m, d = ctx["model"], ctx["data"]
        w_off = int(getattr(m.vis.global_, "offwidth", 640)) or 640
        h_off = int(getattr(m.vis.global_, "offheight", 480)) or 480
        renderer = mujoco.Renderer(m, height=min(480, h_off), width=min(640, w_off))
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [-0.15, 0.0, 0.25]
        cam.distance = 3.2
        cam.azimuth = cam_az
        cam.elevation = args.elevation
        opt = mujoco.MjvOption()
        mujoco.mjv_defaultOption(opt)
        opt.geomgroup[4] = 1
        opt.geomgroup[5] = 1
        renderer.update_scene(d, camera=cam, scene_option=opt)
        populate_m1_user_scene(
            renderer._scene,
            ctx,
            show_rays=not args.no_rays,
            show_rings=not args.no_rings,
            show_blind_tiles=args.blindspot_height > 0.0,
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
        print(f"Saved M1 MuJoCo screenshot to {out_p}")
        return

    print("Opening interactive MuJoCo 3D viewer... Close window to exit.")
    print(
        "Legend:\n"
        "  * Laser fans : Cyan=Front(0°), Yellow=Rear(180°), Magenta=Left/Right(±90°), Lavender=Diagonals(±45°/±135°)\n"
        "  * Floor rings: Cyan concentric rings break where B2 thighs/trunk block -55°~-10° channels\n"
        "  * Floor tiles: Red=5515 trunk/leg shadow | Pink-Magenta=Outside -55° FOV/gap | Yellow=CropBox false delete\n"
        "  * Points     : Green=Kept obstacles | Yellow=CropBox deleted | Red=Robot self-hits"
    )
    with mujoco.viewer.launch_passive(ctx["model"], ctx["data"]) as viewer:
        viewer.opt.geomgroup[4] = 1
        viewer.opt.geomgroup[5] = 1
        viewer.cam.lookat[:] = [-0.15, 0.0, 0.25]
        viewer.cam.distance = 3.2
        viewer.cam.azimuth = cam_az
        viewer.cam.elevation = args.elevation
        while viewer.is_running():
            with viewer.lock():
                populate_m1_user_scene(
                    viewer.user_scn,
                    ctx,
                    show_rays=not args.no_rays,
                    show_rings=not args.no_rings,
                    show_blind_tiles=args.blindspot_height > 0.0,
                    base_ngeom=0,
                )
            viewer.sync()
            time.sleep(0.03)


if __name__ == "__main__":
    main()
