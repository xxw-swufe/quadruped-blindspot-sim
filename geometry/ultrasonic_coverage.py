"""Task 2: Volumetric ultrasonic coverage, 5515 blind-spot complement, and crosstalk grouping."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from geometry.coverage import (
    CELL_DETECTED_POST_FILTER,
    build_common_sector_masks,
    ray_aabb_first_hit,
)
from sensors.datatypes import HitEntityType
from sensors.ultrasonic import GroundEchoModel, UltrasonicSensor


def compute_min_crosstalk_groups(sensors: Sequence[UltrasonicSensor], safety_margin_deg: float = 15.0) -> int:
    """Greedy graph coloring to find minimum non-crosstalk trigger groups.

    Two sensors conflict (cannot trigger simultaneously) if they are on the same
    side / angularly within (half_fov_i + half_fov_j + safety_margin) in XY or 3D.
    """
    n = len(sensors)
    if n == 0:
        return 0
    adj = [set() for _ in range(n)]
    for i in range(n):
        hi_eff = sensors[i].effective_hv_fov_deg[0]
        for j in range(i + 1, n):
            hj_eff = sensors[j].effective_hv_fov_deg[0]
            bi = sensors[i].bore_dir_base
            bj = sensors[j].bore_dir_base
            dot = float(np.clip(np.dot(bi, bj), -1.0, 1.0))
            ang_deg = float(np.rad2deg(np.arccos(dot)))
            half_sum = 0.5 * (hi_eff + hj_eff) + safety_margin_deg
            # Also check if they are close and pointing somewhat toward same hemisphere
            if ang_deg < min(140.0, half_sum):
                adj[i].add(j)
                adj[j].add(i)

    colors = [-1] * n
    for i in sorted(range(n), key=lambda k: len(adj[k]), reverse=True):
        used = {colors[nb] for nb in adj[i] if colors[nb] != -1}
        c = 0
        while c in used:
            c += 1
        colors[i] = c
    return max(colors) + 1


def evaluate_ultrasonic_layout(
    sensors: Sequence[UltrasonicSensor],
    raycaster,
    base_pos_world: np.ndarray,
    base_quat_wxyz: np.ndarray,
    occupied_by_height: Dict[float, np.ndarray],
    sector_ref_xy: Tuple[float, float, float, float],
    lidar_grids_by_height: Dict[float, np.ndarray],
    heights_m: List[float],
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    probe_width_xy: float = 0.15,
    glass_eval: bool = False,
) -> Dict[str, object]:
    """Evaluate an ultrasonic layout over the 2D grid using exact M1 3D height-dependent occupancy & sectors."""
    R_world_base = Rotation.from_quat(
        [base_quat_wxyz[1], base_quat_wxyz[2], base_quat_wxyz[3], base_quat_wxyz[0]]
    ).as_matrix()

    nx, ny = len(grid_x), len(grid_y)
    half_w = 0.5 * probe_width_xy

    # Step 1: Raycast every ultrasonic sensor on empty floor (robot + ground, NO body excluded)
    sensor_ray_data = []
    self_ratios = []
    leg_ratios = []
    ground_raw_ratios = []
    ground_eff_ratios = []

    for s in sensors:
        origin_world = base_pos_world + R_world_base @ s.t_base_sensor
        dirs_world = (R_world_base @ s.dirs_base.T).T
        raw = raycaster.cast_rays(origin_world, dirs_world, cutoff_m=s.cfg.max_range_m)
        dists = np.where(raw["distances_m"] >= 0.0, raw["distances_m"], np.inf)
        types = raw["hit_types"]
        normals = raw["normals_world"]
        cos_inc = np.clip(np.abs(np.sum(-dirs_world * normals, axis=1)), 0.0, 1.0)
        inc_deg = np.rad2deg(np.arccos(cos_inc))

        is_self = (types == HitEntityType.ROBOT_TRUNK.value) | (types == HitEntityType.ROBOT_LEG.value)
        is_leg = types == HitEntityType.ROBOT_LEG.value
        is_ground = types == HitEntityType.GROUND.value

        ground_eff = is_ground & (
            (s.cfg.ground_echo_model == GroundEchoModel.IDEAL_GEOMETRIC)
            | (inc_deg <= s.cfg.ground_max_incidence_deg)
        )
        # Nearest clutter (self or effective ground) that would mask a farther obstacle under NEAREST_VALID
        clutter_mask = (is_self | ground_eff) & (dists >= s.cfg.min_range_m) & (dists <= s.cfg.max_range_m)
        first_clutter_dist = float(np.min(dists[clutter_mask])) if np.any(clutter_mask) else np.inf

        self_ratios.append(float(np.mean(is_self)))
        leg_ratios.append(float(np.mean(is_leg)))
        ground_raw_ratios.append(float(np.mean(is_ground)))
        ground_eff_ratios.append(float(np.mean(ground_eff)))

        sensor_ray_data.append(
            {
                "sensor": s,
                "origin_world": origin_world,
                "dirs_world": dirs_world,
                "env_dists": dists,
                "first_clutter_dist": first_clutter_dist,
            }
        )

    # Step 2: Evaluate cell coverage across heights
    us_count_by_height: Dict[float, np.ndarray] = {}
    us_eff_by_height: Dict[float, np.ndarray] = {}
    us_glass25_by_height: Dict[float, np.ndarray] = {}
    us_glass15_by_height: Dict[float, np.ndarray] = {}
    us_glass25_axis_by_height: Dict[float, np.ndarray] = {}
    summary_by_height: List[dict] = []

    for h in heights_m:
        us_cnt = np.zeros((nx, ny), dtype=np.int32)
        us_eff = np.zeros((nx, ny), dtype=bool)
        us_g25 = np.zeros((nx, ny), dtype=bool)
        us_g15 = np.zeros((nx, ny), dtype=bool)
        us_g25_ax = np.zeros((nx, ny), dtype=bool)
        lidar_det = lidar_grids_by_height[float(h)] == CELL_DETECTED_POST_FILTER
        in_occ_h = occupied_by_height[float(h)]

        cos_25 = float(np.cos(np.deg2rad(25.0)))
        cos_15 = float(np.cos(np.deg2rad(15.0)))

        for ix in range(nx):
            cx = float(grid_x[ix])
            for iy in range(ny):
                if in_occ_h[ix, iy]:
                    continue
                cy = float(grid_y[iy])
                bmin = np.array([cx - half_w, cy - half_w, 0.0], dtype=np.float64)
                bmax = np.array([cx + half_w, cy + half_w, float(h)], dtype=np.float64)
                box_center = np.array([cx, cy, 0.5 * h], dtype=np.float64)
                # Horizontal radial outward direction from robot base center to obstacle cell
                r_xy = box_center[:2] - base_pos_world[:2]
                r_norm = float(np.hypot(r_xy[0], r_xy[1]))
                u_rad_3d = np.array([r_xy[0] / max(1e-6, r_norm), r_xy[1] / max(1e-6, r_norm), 0.0], dtype=np.float64)
                # Dominant axis corridor normal (front/rear +/-X walls vs left/right +/-Y walls)
                u_ax_3d = np.array([1.0, 0.0, 0.0] if abs(r_xy[0]) >= abs(r_xy[1]) else [0.0, 1.0, 0.0], dtype=np.float64)

                hit_sensors = 0
                eff_detected = False
                g25_hit = False
                g15_hit = False
                g25_ax_hit = False
                for sd in sensor_ray_data:
                    s = sd["sensor"]
                    # Fast sphere bounding pre-check
                    vec_to_box = box_center - sd["origin_world"]
                    dist_c = float(np.linalg.norm(vec_to_box))
                    if dist_c > s.cfg.max_range_m + 0.35:
                        continue
                    # Quick cone half-angle pre-check
                    max_half_rad = np.deg2rad(0.5 * max(s.cfg.h_fov_deg, s.cfg.v_fov_deg)) + np.arcsin(
                        min(1.0, (0.5 * np.hypot(probe_width_xy * 1.45, h)) / max(0.05, dist_c))
                    )
                    if np.dot(vec_to_box / max(1e-6, dist_c), (R_world_base @ s.bore_dir_base)) < np.cos(max_half_rad):
                        continue

                    hmask, t_enter = ray_aabb_first_hit(sd["origin_world"], sd["dirs_world"], bmin, bmax)
                    phys_hit = hmask & (t_enter < sd["env_dists"]) & (t_enter >= s.cfg.min_range_m) & (t_enter <= s.cfg.max_range_m)
                    if np.any(phys_hit):
                        hit_sensors += 1
                        min_t_box = float(np.min(t_enter[phys_hit]))
                        if min_t_box < sd["first_clutter_dist"]:
                            eff_detected = True
                            if glass_eval:
                                valid_rays = phys_hit & (t_enter < sd["first_clutter_dist"])
                                d_hit = sd["dirs_world"][valid_rays]
                                cos_r = np.abs(d_hit @ u_rad_3d)
                                if np.any(cos_r >= cos_25):
                                    g25_hit = True
                                if np.any(cos_r >= cos_15):
                                    g15_hit = True
                                if np.any(np.abs(d_hit @ u_ax_3d) >= cos_25):
                                    g25_ax_hit = True

                us_cnt[ix, iy] = hit_sensors
                us_eff[ix, iy] = eff_detected
                if glass_eval:
                    us_g25[ix, iy] = g25_hit
                    us_g15[ix, iy] = g15_hit
                    us_g25_ax[ix, iy] = g25_ax_hit

        us_count_by_height[float(h)] = us_cnt
        us_eff_by_height[float(h)] = us_eff
        if glass_eval:
            us_glass25_by_height[float(h)] = us_g25
            us_glass15_by_height[float(h)] = us_g15
            us_glass25_axis_by_height[float(h)] = us_g25_ax

        us_geo = us_cnt > 0
        combined_geo = lidar_det | us_geo
        combined_eff = lidar_det | us_eff

        all_sectors = build_common_sector_masks(grid_x, grid_y, base_pos_world, in_occ_h, sector_ref_xy)
        sector_masks = {
            k: all_sectors[k]
            for k in (
                "front_0_1m",
                "left_flank_0_1m",
                "right_flank_0_1m",
                "rear_0_1m",
                "rear_left_right_0_1m",
                "all_0_1m",
                "front_0_3m",
                "rear_0_3m",
                "rear_left_right_0_3m",
                "all_0_3m",
            )
            if k in all_sectors
        }
        row = {"height_m": float(h)}
        for sname, smask in sector_masks.items():
            total = int(np.sum(smask))
            if total == 0:
                continue
            l_cov = lidar_det[smask]
            l_miss = ~l_cov
            n_miss = int(np.sum(l_miss))
            u_geo_m = us_geo[smask]
            u_eff_m = us_eff[smask]
            row[f"{sname}_lidar_only_pct"] = round(100.0 * float(np.mean(l_cov)), 2)
            row[f"{sname}_us_only_geo_pct"] = round(100.0 * float(np.mean(u_geo_m)), 2)
            row[f"{sname}_us_only_eff_pct"] = round(100.0 * float(np.mean(u_eff_m)), 2)
            row[f"{sname}_combined_geo_pct"] = round(100.0 * float(np.mean(combined_geo[smask])), 2)
            row[f"{sname}_combined_eff_pct"] = round(100.0 * float(np.mean(combined_eff[smask])), 2)
            row[f"{sname}_blindspot_filled_geo_pct"] = round(
                100.0 * float(np.sum(l_miss & u_geo_m)) / max(1, n_miss), 2
            )
            row[f"{sname}_blindspot_filled_eff_pct"] = round(
                100.0 * float(np.sum(l_miss & u_eff_m)) / max(1, n_miss), 2
            )
            row[f"{sname}_multi_us_overlap_pct"] = round(
                100.0 * float(np.mean(us_cnt[smask] >= 2)), 2
            )
            if glass_eval:
                row[f"{sname}_pure_us_glass25_rad_pct"] = round(100.0 * float(np.mean(us_g25[smask])), 2)
                row[f"{sname}_pure_us_glass15_rad_pct"] = round(100.0 * float(np.mean(us_g15[smask])), 2)
                row[f"{sname}_pure_us_glass25_axis_pct"] = round(100.0 * float(np.mean(us_g25_ax[smask])), 2)
        summary_by_height.append(row)

    min_groups = compute_min_crosstalk_groups(sensors)
    mean_period = float(np.mean([s.cfg.sample_period_s for s in sensors])) if sensors else 0.0
    mean_delay = float(np.mean([s.cfg.output_delay_s for s in sensors])) if sensors else 0.0

    out = {
        "num_sensors": len(sensors),
        "min_trigger_groups": min_groups,
        "grouped_cycle_period_ms": round(1000.0 * min_groups * mean_period, 1),
        "sequential_cycle_period_ms": round(1000.0 * len(sensors) * mean_period, 1),
        "worst_case_grouped_latency_ms": round(1000.0 * (min_groups * mean_period + mean_delay), 1),
        "mean_self_hit_ratio_pct": round(100.0 * float(np.mean(self_ratios)), 2),
        "max_self_hit_ratio_pct": round(100.0 * float(np.max(self_ratios)), 2),
        "mean_leg_hit_ratio_pct": round(100.0 * float(np.mean(leg_ratios)), 2),
        "mean_ground_raw_ratio_pct": round(100.0 * float(np.mean(ground_raw_ratios)), 2),
        "mean_ground_eff_ratio_pct": round(100.0 * float(np.mean(ground_eff_ratios)), 2),
        "us_count_by_height": us_count_by_height,
        "us_eff_by_height": us_eff_by_height,
        "summary_by_height": summary_by_height,
    }
    if glass_eval:
        out["us_glass25_by_height"] = us_glass25_by_height
        out["us_glass15_by_height"] = us_glass15_by_height
        out["us_glass25_axis_by_height"] = us_glass25_axis_by_height
    return out


def compute_outside_cropbox_metrics(
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    base_pos_world: np.ndarray,
    in_occ_h: np.ndarray,
    sector_ref_xy: Tuple[float, float, float, float],
    cropbox,
    lidar_det: np.ndarray,
    us_eff: np.ndarray,
    margin_m: float = 0.10,
) -> Dict[str, object]:
    """Quantify hard collision blind spots strictly outside CropBox + margin_m within 0-1 m (L2 KPI)."""
    gx_grid, gy_grid = np.meshgrid(grid_x, grid_y, indexing="ij")
    rel_x = gx_grid - base_pos_world[0]
    rel_y = gy_grid - base_pos_world[1]
    outside_margin = (
        (rel_x < cropbox.xmin - margin_m)
        | (rel_x > cropbox.xmax + margin_m)
        | (rel_y < cropbox.ymin - margin_m)
        | (rel_y > cropbox.ymax + margin_m)
    )
    sectors = build_common_sector_masks(grid_x, grid_y, base_pos_world, in_occ_h, sector_ref_xy)
    combined = lidar_det | us_eff

    res: Dict[str, object] = {}
    for key in ("all_0_1m", "rear_left_right_0_1m", "rear_0_1m", "left_flank_0_1m", "right_flank_0_1m", "front_0_1m"):
        mask = sectors[key] & outside_margin
        total = int(np.sum(mask))
        det_c = int(np.sum(combined[mask]))
        det_l = int(np.sum(lidar_det[mask]))
        blind_c = total - det_c
        res[key] = {
            "total_cells": total,
            "lidar_only_pct": round(100.0 * det_l / max(1, total), 2),
            "combined_detected_cells": det_c,
            "remaining_blind_cells": blind_c,
            "combined_coverage_pct": round(100.0 * det_c / max(1, total), 2),
        }
    return res
