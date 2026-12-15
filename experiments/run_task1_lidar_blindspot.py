"""M1 Execution Script: Research Task 1 - Helios 5515 Real Geometric Occlusion & Blind-Spot Analysis.

Primary hardware baseline: User-measured Unitree B2 normal stance (base_z=0.5003m,
620-815mm extended 4-pillar guard + Helios 5515 inside cage + upper RTK bracket) using
exact per-ray mujoco.mj_ray (left-right symmetric).

Includes:
  1. Primary baseline (measured_b2_real_cage, 620-815mm extended guard, visual mesh, 0.2 deg,
     RX=0.03498m, 3D height-dependent occupancy, separated miss attribution, per-cell CSV/NPZ).
  2. Reproducible CropBox waist & rear-crotch false-deletion scene check (6cm x 85cm poles).
  3. Radial emission geometry ablation (RX=0.0 vs RX=0.03498m, incl. 6cm x 10cm side poles).
  4. Spatial grid shift convergence (+5cm X/Y/XY & 0.05m fine grid) + Azimuth density check.
  5. Narrow pole (0.06m) pillar-shadow sensitivity & exact 4-pillar azimuth interval extraction.
  6. Visual Mesh vs Collision Mesh occlusion comparison.
  7. Open-top reference comparison (assumed_b2_top_of_front_mount, zero guard pillars).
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
import mujoco
import numpy as np
import yaml

from geometry.coverage import (
    CELL_CAUSE_NAMES,
    Robot3DCollisionChecker,
    evaluate_obstacle_grid_coverage,
)
from geometry.envelope import AxisAlignedBox, cropbox_self_filter
from geometry.raycaster import SceneRaycaster
from geometry.scene_builder import B2SceneBuilder, ObstacleSpec, set_b2_pose
from sensors.datatypes import HitEntityType
from sensors.helios_5515 import Helios5515Config, Helios5515Sensor
from visualization.heatmaps import plot_directional_coverage_bars, plot_multi_height_heatmaps

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"


def load_configs():
    b2_cfg = yaml.safe_load((ROOT / "configs/robots/unitree_b2.yaml").read_text())
    helios_cfg = yaml.safe_load((ROOT / "configs/sensors/helios_5515.yaml").read_text())
    return b2_cfg, helios_cfg


def box_from_dict(name: str, d: dict) -> AxisAlignedBox:
    return AxisAlignedBox(name, d["xmin"], d["xmax"], d["ymin"], d["ymax"], d["zmin"], d["zmax"])


def export_per_cell_data(res: dict, csv_path: Path, npz_path: Path) -> None:
    """Export per-cell hit counts, 3D height-dependent occupancy, and separated miss attribution."""
    gx = res["grid_x"]
    gy = res["grid_y"]
    occ_by_h = res["occupied_by_height"]
    in_cb = res["in_cropbox_xy"]
    heights = sorted(res["grids_by_height"].keys())

    # Save compact NPZ for fast M2 loading
    np.savez_compressed(
        npz_path,
        grid_x=gx,
        grid_y=gy,
        heights_m=np.asarray(heights, dtype=np.float64),
        occupied_by_height=np.stack([occ_by_h[h] for h in heights], axis=0),
        in_cropbox_xy=in_cb,
        cause_grids=np.stack([res["grids_by_height"][h] for h in heights], axis=0),
        pre_hits=np.stack([res["pre_hits_by_height"][h] for h in heights], axis=0),
        post_hits=np.stack([res["post_hits_by_height"][h] for h in heights], axis=0),
    )

    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "height_m",
                "ix",
                "iy",
                "x_m",
                "y_m",
                "in_robot_occupied_3d",
                "in_cropbox_xy",
                "pre_filter_hits",
                "post_filter_hits",
                "cause_code",
                "cause_name",
            ]
        )
        for h in heights:
            cgrid = res["grids_by_height"][h]
            in_occ = occ_by_h[h]
            pre = res["pre_hits_by_height"][h]
            post = res["post_hits_by_height"][h]
            for ix in range(len(gx)):
                for iy in range(len(gy)):
                    code = int(cgrid[ix, iy])
                    writer.writerow(
                        [
                            h,
                            ix,
                            iy,
                            float(gx[ix]),
                            float(gy[iy]),
                            int(in_occ[ix, iy]),
                            int(in_cb[ix, iy]),
                            int(pre[ix, iy]),
                            int(post[ix, iy]),
                            code,
                            CELL_CAUSE_NAMES.get(code, "UNKNOWN"),
                        ]
                    )


def extract_pillar_azimuth_intervals(
    sensor: Helios5515Sensor,
    raycaster: SceneRaycaster,
    base_pos: np.ndarray,
    base_quat: np.ndarray,
) -> list[dict]:
    """Extract exact 4-pillar blocked azimuth intervals (deg) in sensor/base_link XY for M2 layout planning."""
    _, diag = sensor.scan(raycaster, base_pos, base_quat, cutoff_m=10.0)
    n_az = sensor.n_az
    d_ray = diag["distances_m"].reshape(n_az, 32)
    az_deg = np.rad2deg(sensor.azimuths_rad)
    ch0 = int(np.argmin(np.abs(sensor.cfg.vertical_angles_deg)))
    ch_band = [i for i, el in enumerate(sensor.cfg.vertical_angles_deg) if -37.0 <= el <= 15.0]
    blk_el0 = (d_ray[:, ch0] > 0.0) & (d_ray[:, ch0] < 0.15)
    blk_band = np.any((d_ray[:, ch_band] > 0.0) & (d_ray[:, ch_band] < 0.15), axis=1)

    labels = ["front_left_pillar", "rear_left_pillar", "rear_right_pillar", "front_right_pillar"]
    intervals = []
    idx = np.flatnonzero(blk_band)
    splits = np.where(np.diff(idx) > 1)[0] + 1
    for i, grp in enumerate(np.split(idx, splits)):
        if len(grp) == 0:
            continue
        a_start = float(az_deg[grp[0]])
        a_end = float(az_deg[grp[-1]])
        width = float(a_end - a_start + sensor.cfg.azimuth_step_deg)
        intervals.append(
            {
                "label": labels[i] if i < len(labels) else f"pillar_{i}",
                "az_min_deg": round(a_start, 2),
                "az_max_deg": round(a_end, 2),
                "width_deg": round(width, 2),
                "center_deg": round(0.5 * (a_start + a_end), 2),
                "matches_el0_exactly": bool(np.array_equal(blk_el0[grp], blk_band[grp])),
            }
        )
    return intervals


def run_reproducible_cropbox_pole_check(
    builder: B2SceneBuilder,
    helios_cfg: dict,
    box_body: AxisAlignedBox,
    box_cons: AxisAlignedBox,
    base_pos: np.ndarray,
    base_quat: np.ndarray,
    q_leg: list[float],
) -> list[dict]:
    """Reproducible MuJoCo scene check for CropBox false-deletion on 6cm x 85cm poles."""
    cases = [
        ("waist_left_pole_0.06x0.85", 0.10, 0.22, 0.03, 0.85),
        ("waist_right_pole_0.06x0.85", 0.10, -0.22, 0.03, 0.85),
        ("rear_crotch_pole_0.06x0.85", -0.50, 0.0, 0.03, 0.85),
    ]
    sensor = Helios5515Sensor(
        Helios5515Config.from_yaml_dict(helios_cfg, "measured_b2_real_cage", azimuth_step_deg=0.2)
    )
    records = []
    for name, px, py, hw, h in cases:
        obs = [ObstacleSpec(name=f"obs_{name}", shape="box", pos_world=(px, py, h / 2.0), size=(hw, hw, h / 2.0))]
        m = builder.build_model(obstacles=obs, remove_stock_unitree_lidar=True, cage_variant="measured_620_815")
        d = mujoco.MjData(m)
        set_b2_pose(m, d, base_pos, base_quat, q_leg)
        rc = SceneRaycaster(m, d, mesh_mode="visual")
        pcd, _ = sensor.scan(rc, base_pos, base_quat, cutoff_m=5.0)

        res_cons = cropbox_self_filter(pcd.points_xyz, box_cons, pcd.sim_hit_types)
        res_body = cropbox_self_filter(pcd.points_xyz, box_body, pcd.sim_hit_types)
        records.append(
            {
                "scene_name": name,
                "pole_center_xy_m": [px, py],
                "pole_size_wh_m": [2 * hw, h],
                "pre_filter_obstacle_hits": res_cons["stats"]["true_external_obstacle_points"],
                "cons_box_post_filter_hits": (
                    res_cons["stats"]["true_external_obstacle_points"]
                    - res_cons["stats"]["false_deleted_external_points"]
                ),
                "cons_box_false_deleted": res_cons["stats"]["false_deleted_external_points"],
                "cons_box_false_del_rate": res_cons["stats"]["false_deletion_rate"],
                "cons_box_leaked_robot_pts": res_cons["stats"]["leaked_robot_points"],
                "body_box_post_filter_hits": (
                    res_body["stats"]["true_external_obstacle_points"]
                    - res_body["stats"]["false_deleted_external_points"]
                ),
                "body_box_leaked_robot_pts": res_body["stats"]["leaked_robot_points"],
            }
        )
    return records


def run_radial_offset_pole_check(
    builder: B2SceneBuilder,
    helios_cfg: dict,
    box_cons: AxisAlignedBox,
    base_pos: np.ndarray,
    base_quat: np.ndarray,
    q_leg: list[float],
) -> list[dict]:
    """Direct ablation on a 6cm x 10cm low side pole comparing RX=0 vs RX=0.03498m."""
    test_poles = [
        ("side_pole_0.06x0.10_y0p75", 0.34, 0.75, 0.03, 0.10),
        ("side_pole_0.06x0.10_y0p95", 0.34, 0.95, 0.03, 0.10),
        ("rear_side_0.06x0.10", -0.80, 0.50, 0.03, 0.10),
    ]
    out = []
    for pname, px, py, hw, h in test_poles:
        obs = [ObstacleSpec(name=f"obs_{pname}", shape="box", pos_world=(px, py, h / 2.0), size=(hw, hw, h / 2.0))]
        m = builder.build_model(obstacles=obs, remove_stock_unitree_lidar=True, cage_variant="measured_620_815")
        d = mujoco.MjData(m)
        set_b2_pose(m, d, base_pos, base_quat, q_leg)
        rc = SceneRaycaster(m, d, mesh_mode="visual")
        row = {"pole_name": pname, "xy_m": [px, py], "size_wh_m": [2 * hw, h]}
        for label, rx_val in [("rx_0.0000", 0.0), ("rx_0.03498", 0.03498)]:
            s = Helios5515Sensor(
                Helios5515Config.from_yaml_dict(
                    helios_cfg, "measured_b2_real_cage", azimuth_step_deg=0.2, radial_offset_override_m=rx_val
                )
            )
            pcd, _ = s.scan(rc, base_pos, base_quat, cutoff_m=5.0)
            st = cropbox_self_filter(pcd.points_xyz, box_cons, pcd.sim_hit_types)["stats"]
            row[f"{label}_hits"] = st["true_external_obstacle_points"] - st["false_deleted_external_points"]
        out.append(row)
    return out


def plot_3d_and_side_lidar_rays(
    sensor: Helios5515Sensor,
    raycaster: SceneRaycaster,
    base_pos: np.ndarray,
    base_quat: np.ndarray,
    cropbox: AxisAlignedBox,
    out_path: Path,
) -> None:
    """Render top-down & side-view point-cloud / self-occlusion attribution plot."""
    pcd, _ = sensor.scan(raycaster, base_pos, base_quat, cutoff_m=4.0)
    pts = pcd.points_xyz
    types = pcd.sim_hit_types
    filtered = cropbox_self_filter(pts, cropbox, types)
    kept_mask = filtered["kept_mask"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    ax = axes[0]
    m_ground = types == HitEntityType.GROUND.value
    m_trunk = types == HitEntityType.ROBOT_TRUNK.value
    m_leg = types == HitEntityType.ROBOT_LEG.value
    m_del_g = m_ground & (~kept_mask)
    m_kept_g = m_ground & kept_mask

    ax.scatter(pts[m_kept_g, 0], pts[m_kept_g, 1], s=1.0, c="#2ecc71", alpha=0.55, label="Ground rings (Kept)")
    ax.scatter(pts[m_del_g, 0], pts[m_del_g, 1], s=2.0, c="#f1c40f", alpha=0.8, label="Ground inside CropBox")
    ax.scatter(pts[m_trunk, 0], pts[m_trunk, 1], s=2.5, c="#e74c3c", alpha=0.85, label="Self: Trunk hits")
    ax.scatter(pts[m_leg, 0], pts[m_leg, 1], s=2.5, c="#e67e22", alpha=0.85, label="Self: Leg hits")
    ax.plot(sensor.optical_origin_base[0], sensor.optical_origin_base[1], "b*", markersize=11, label="5515 Origin (RX=35mm)")

    ax.add_patch(
        patches.Rectangle(
            (cropbox.xmin, cropbox.ymin),
            cropbox.xmax - cropbox.xmin,
            cropbox.ymax - cropbox.ymin,
            fill=False,
            edgecolor="cyan",
            lw=1.5,
            ls="--",
            label="Conservative CropBox",
        )
    )
    ax.set_xlim(-3.2, 3.2)
    ax.set_ylim(-3.2, 3.2)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("X base_link (m) [+Front]")
    ax.set_ylabel("Y base_link (m) [+Left]")
    ax.set_title("Top-Down Laser Rings & Robot Shadows (Empty Floor)")
    ax.legend(loc="upper right", fontsize=8, markerscale=3)

    ax = axes[1]
    side_mask = np.abs(pts[:, 1]) < 0.25
    for tval, color, lbl in [
        (HitEntityType.GROUND.value, "#2ecc71", "Ground hits (|Y|<0.25m)"),
        (HitEntityType.ROBOT_TRUNK.value, "#e74c3c", "Trunk hits"),
        (HitEntityType.ROBOT_LEG.value, "#e67e22", "Leg hits"),
    ]:
        mm = side_mask & (types == tval)
        ax.scatter(pts[mm, 0], pts[mm, 2], s=4.0, c=color, alpha=0.75, label=lbl)

    ox, oz = sensor.optical_origin_base[0], sensor.optical_origin_base[2]
    r_off = sensor.cfg.radial_emission_offset_m
    for el_deg in [-55, -43, -31, -19, -10, -4, 0, 15]:
        r_len = 3.5
        dx = r_len * np.cos(np.deg2rad(el_deg))
        dz = r_len * np.sin(np.deg2rad(el_deg))
        ax.plot([ox - r_off, ox - r_off - dx], [oz, oz + dz], color="#bdc3c7", lw=0.6, alpha=0.7)
        ax.plot([ox + r_off, ox + r_off + dx], [oz, oz + dz], color="#bdc3c7", lw=0.6, alpha=0.7)

    ax.axhline(-base_pos[2], color="black", lw=1.2, ls="-", label=f"Ground (z={-base_pos[2]:.3f}m)")
    ax.plot(ox, oz, "b*", markersize=11)
    ax.set_xlim(-3.2, 2.5)
    ax.set_ylim(-0.70, 0.80)
    ax.set_xlabel("X base_link (m) [+Front / -Rear]")
    ax.set_ylabel("Z base_link (m)")
    ax.set_title("Side XZ Profile (|Y|<0.25m): Trunk Occlusion Shadow Behind Robot")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=8, markerscale=2)

    fig.suptitle(f"Helios 5515 Self-Hits & Ground Rings (RX={r_off*1000:.2f}mm, {sensor.cfg.calibration_source})", fontsize=12, fontweight="bold")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    b2_cfg, helios_cfg = load_configs()

    b2_mjcf = ROOT / b2_cfg["assets"]["mjcf_path"]
    builder = B2SceneBuilder(b2_mjcf)
    model = builder.build_model(obstacles=(), remove_stock_unitree_lidar=True, cage_variant="measured_620_815")
    data = mujoco.MjData(model)

    pose_cfg = b2_cfg["audited_geometry_m"]["measured_real_b2_pose"]
    standing_z = float(pose_cfg["base_z_above_ground_m"])
    q_leg = pose_cfg["q_leg_rad"] * 4
    base_pos = np.array([0.0, 0.0, standing_z])
    base_quat = np.array([1.0, 0.0, 0.0, 0.0])
    set_b2_pose(model, data, base_pos, base_quat, q_leg)

    # Build exact 3D height-dependent mesh-vs-AABB robot collision checkers (visual & collision)
    robot_occ = Robot3DCollisionChecker(model, data, mesh_mode="visual")
    robot_occ_coll = Robot3DCollisionChecker(model, data, mesh_mode="collision")

    env_cfg = b2_cfg["envelopes_base_link"]
    box_body = box_from_dict("body_only", env_cfg["self_filter_box_body_only"])
    box_cons = box_from_dict("conservative_legs", env_cfg["self_filter_box_conservative_legs"])
    trunk_xy = (box_body.xmin, box_body.xmax, box_body.ymin, box_body.ymax)
    cons_xy = (box_cons.xmin, box_cons.xmax, box_cons.ymin, box_cons.ymax)
    sector_ref_xy = (-0.4234, 0.4310, -0.2291, 0.2291)

    heights_m = [0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 1.00]
    grid_x = np.round(np.arange(-3.60, 3.50 + 1e-9, 0.10), 2)
    grid_y = np.round(np.arange(-3.30, 3.30 + 1e-9, 0.10), 2)

    all_experiments = {}

    # 1. Primary baseline: User-measured 620-815mm real B2 hardware (visual mesh, 0.2 deg, RX=0.03498m)
    print("[1/7] Primary Baseline (measured_b2_real_cage 620-815mm, visual, 0.2 deg, RX=0.03498m)...")
    rc_vis = SceneRaycaster(model, data, mesh_mode="visual")
    s_real_full = Helios5515Sensor(
        Helios5515Config.from_yaml_dict(helios_cfg, "measured_b2_real_cage", azimuth_step_deg=0.2)
    )
    pillar_intervals = extract_pillar_azimuth_intervals(s_real_full, rc_vis, base_pos, base_quat)
    res_primary = evaluate_obstacle_grid_coverage(
        s_real_full, rc_vis, base_pos, base_quat, robot_occ, sector_ref_xy, box_cons, heights_m, grid_x, grid_y, probe_width_xy=0.15
    )
    all_experiments["primary_measured_620_815_visual_0.2deg_rx35_consbox"] = res_primary["summary_by_height"]

    export_per_cell_data(
        res_primary,
        RESULTS_DIR / "task1_per_cell_primary_0.2deg.csv",
        RESULTS_DIR / "task1_per_cell_primary_0.2deg.npz",
    )
    plot_multi_height_heatmaps(
        res_primary,
        heights_m,
        trunk_xy,
        cons_xy,
        "Task 1 Primary: Measured B2 620-815mm Extended 4-Pillar Guard + Helios 5515 (0.2 deg, RX=34.98mm)",
        RESULTS_DIR / "task1_heatmaps_primary_0.2deg.png",
    )
    plot_directional_coverage_bars(
        res_primary["summary_by_height"],
        RESULTS_DIR / "task1_directional_coverage_primary.png",
        "Task 1: Measured 620-815mm B2 + Helios 5515 Coverage (base_z=0.5003m, opt=0.7058m)",
    )
    plot_3d_and_side_lidar_rays(
        s_real_full, rc_vis, base_pos, base_quat, box_cons, RESULTS_DIR / "task1_5515_self_rays_and_rings.png"
    )

    # 2. CropBox comparison: body_only vs conservative_legs + reproducible 6cm x 85cm waist/crotch poles
    print("[2/7] CropBox sensitivity & reproducible 6cm x 85cm waist/rear-crotch pole check...")
    res_bodybox = evaluate_obstacle_grid_coverage(
        s_real_full, rc_vis, base_pos, base_quat, robot_occ, sector_ref_xy, box_body, heights_m, grid_x, grid_y, probe_width_xy=0.15
    )
    all_experiments["primary_measured_620_815_visual_0.2deg_rx35_bodybox"] = res_bodybox["summary_by_height"]
    cropbox_pole_records = run_reproducible_cropbox_pole_check(
        builder, helios_cfg, box_body, box_cons, base_pos, base_quat, q_leg
    )

    # 3. Radial offset ablation: RX=0.0 vs RX=0.03498m (full grid + 6cm x 10cm side poles)
    print("[3/7] Radial emission offset ablation (RX=0.0 vs RX=0.03498m)...")
    s_real_rx0 = Helios5515Sensor(
        Helios5515Config.from_yaml_dict(
            helios_cfg, "measured_b2_real_cage", azimuth_step_deg=0.2, radial_offset_override_m=0.0
        )
    )
    res_rx0 = evaluate_obstacle_grid_coverage(
        s_real_rx0, rc_vis, base_pos, base_quat, robot_occ, sector_ref_xy, box_cons, heights_m, grid_x, grid_y, probe_width_xy=0.15
    )
    all_experiments["ablation_measured_620_815_rx0_consbox"] = res_rx0["summary_by_height"]
    radial_pole_records = run_radial_offset_pole_check(builder, helios_cfg, box_cons, base_pos, base_quat, q_leg)

    # 4. Spatial grid shift convergence (+5cm X, +5cm Y, +5cm XY, and 0.05m fine grid) + Azimuth density check
    print("[4/7] Spatial grid shift (+5cm) & 0.05m fine grid convergence + Azimuth density check...")
    for dx_s, dy_s, tag in [(0.05, 0.0, "shift_x0p05"), (0.0, 0.05, "shift_y0p05"), (0.05, 0.05, "shift_xy0p05")]:
        r_sh = evaluate_obstacle_grid_coverage(
            s_real_full, rc_vis, base_pos, base_quat, robot_occ, sector_ref_xy, box_cons,
            [0.05, 0.10, 0.15, 0.20], grid_x + dx_s, grid_y + dy_s, probe_width_xy=0.15
        )
        all_experiments[f"spatial_{tag}_0.10m"] = r_sh["summary_by_height"]

    gx_fine = np.round(np.arange(-1.60, 1.60 + 1e-9, 0.05), 2)
    gy_fine = np.round(np.arange(-1.40, 1.40 + 1e-9, 0.05), 2)
    r_fine = evaluate_obstacle_grid_coverage(
        s_real_full, rc_vis, base_pos, base_quat, robot_occ, sector_ref_xy, box_cons,
        [0.05, 0.10, 0.15, 0.20], gx_fine, gy_fine, probe_width_xy=0.15
    )
    all_experiments["spatial_fine_0.05m_nearfield"] = r_fine["summary_by_height"]

    for az_step in (1.0, 0.5):
        s_ds = Helios5515Sensor(
            Helios5515Config.from_yaml_dict(helios_cfg, "measured_b2_real_cage", azimuth_step_deg=az_step)
        )
        r_ds = evaluate_obstacle_grid_coverage(
            s_ds, rc_vis, base_pos, base_quat, robot_occ, sector_ref_xy, box_cons, heights_m, grid_x, grid_y, probe_width_xy=0.15
        )
        all_experiments[f"convergence_measured_620_815_{az_step}deg"] = r_ds["summary_by_height"]

    # 5. Narrow pole (0.06m) check at 0.2 deg with RX=0.03498m
    print("[5/7] Narrow pole (0.06m x 0.06m) check...")
    r_pole_02 = evaluate_obstacle_grid_coverage(
        s_real_full, rc_vis, base_pos, base_quat, robot_occ, sector_ref_xy, box_cons,
        [0.10, 0.20, 0.50, 1.00], grid_x, grid_y, probe_width_xy=0.06
    )
    all_experiments["narrow_pole_0.06m_measured_0.2deg_rx35"] = r_pole_02["summary_by_height"]

    # 6. Visual mesh vs Collision mesh occlusion check
    print("[6/7] Visual Mesh vs Collision Mesh occlusion comparison...")
    rc_coll = SceneRaycaster(model, data, mesh_mode="collision")
    res_coll = evaluate_obstacle_grid_coverage(
        s_real_full, rc_coll, base_pos, base_quat, robot_occ_coll, sector_ref_xy, box_cons, heights_m, grid_x, grid_y, probe_width_xy=0.15
    )
    all_experiments["comparison_measured_collision_0.2deg_rx35"] = res_coll["summary_by_height"]

    # 7. Open-top reference comparison (assumed_b2_top_of_front_mount on stock cage, zero pillar occlusion)
    print("[7/7] Open-top reference comparison (assumed_b2_top_of_front_mount, no pillars)...")
    m_stock = builder.build_model(obstacles=(), remove_stock_unitree_lidar=True, cage_variant="stock")
    d_stock = mujoco.MjData(m_stock)
    set_b2_pose(m_stock, d_stock, base_pos, base_quat, q_leg)
    rc_stock = SceneRaycaster(m_stock, d_stock, mesh_mode="visual")
    occ_stock = Robot3DCollisionChecker(m_stock, d_stock, mesh_mode="visual")
    s_top_ref = Helios5515Sensor(
        Helios5515Config.from_yaml_dict(helios_cfg, "assumed_b2_top_of_front_mount", azimuth_step_deg=0.2)
    )
    res_top_ref = evaluate_obstacle_grid_coverage(
        s_top_ref, rc_stock, base_pos, base_quat, occ_stock, sector_ref_xy, box_cons, heights_m, grid_x, grid_y, probe_width_xy=0.15
    )
    all_experiments["reference_open_top_mount_no_pillars_0.2deg"] = res_top_ref["summary_by_height"]
    plot_multi_height_heatmaps(
        res_top_ref,
        [0.05, 0.15, 0.30, 1.00],
        trunk_xy,
        cons_xy,
        "Task 1 Reference: Open Top-of-Cage Mount (No 4-Pillar Shadows, Same base_z=0.5003m)",
        RESULTS_DIR / "task1_heatmaps_top_mount_ref.png",
    )

    # Save CSV across all experiments
    all_keys = ["experiment"]
    for rows in all_experiments.values():
        for r in rows:
            for k in r.keys():
                if k not in all_keys:
                    all_keys.append(k)
    csv_path = RESULTS_DIR / "task1_coverage_metrics.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=all_keys)
        writer.writeheader()
        for exp_name, rows in all_experiments.items():
            for r in rows:
                writer.writerow({"experiment": exp_name, **r})

    summary_payload = {
        "metadata": {
            "robot": "Unitree B2 (measured 620-815mm hardware stance + extended 4-pillar Helios 5515 guard + RTK)",
            "standing_base_height_m": standing_z,
            "helios_optical_origin_world_z_m": round(float(base_pos[2] + s_real_full.optical_origin_base[2]), 4),
            "radial_emission_offset_m": 0.03498,
            "radial_offset_source": "RoboSense rs_driver decoder_RSHELIOS.hpp#L139 & Helios32.pdf p.11",
            "raycaster_mode": "exact_per_ray_mj_ray",
            "primary_extrinsic": helios_cfg["extrinsics"]["measured_b2_real_cage"],
            "open_top_reference_extrinsic": helios_cfg["extrinsics"]["assumed_b2_top_of_front_mount"],
            "elapsed_s": round(time.perf_counter() - t0, 2),
        },
        "pillar_shadow_azimuth_intervals_deg": pillar_intervals,
        "empty_floor_raw_rays_primary": res_primary["raw_ray_hit_counts"],
        "empty_floor_cropbox_conservative_legs": res_primary["empty_floor_cropbox_stats"],
        "empty_floor_cropbox_body_only": res_bodybox["empty_floor_cropbox_stats"],
        "reproducible_cropbox_pole_checks": cropbox_pole_records,
        "radial_offset_low_pole_ablation": radial_pole_records,
        "experiments": all_experiments,
    }
    (RESULTS_DIR / "task1_summary.json").write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False))
    print(f"Task 1 (M1 620-815mm primary baseline) completed in {summary_payload['metadata']['elapsed_s']}s.")


if __name__ == "__main__":
    main()
