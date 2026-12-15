"""Low-cost 2D single-line LiDAR simulation model (COIN-D6 & LDRobot STL-19P).

Explicitly handles transparent glass pass-through vs STL-19P +-5 deg normal-incidence hypothesis,
NEVER treating glass as ordinary opaque geometry by default.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from sensors.datatypes import HitEntityType, LaserScanData


class LidarGlassMode(str, Enum):
    GLASS_MISS_PENETRATE = "GLASS_MISS_PENETRATE"        # Passes through glass to rear wall
    GLASS_NO_RETURN = "GLASS_NO_RETURN"                  # Specular loss -> inf / no return
    GLASS_SPARSE_PARTIAL = "GLASS_SPARSE_PARTIAL"        # Only ~10% near-normal returns hit glass
    STL19P_NORMAL_5DEG = "STL19P_NORMAL_5DEG"            # Hypothesis: detects glass if |inc| <= 5 deg
    STL19P_DEGRADED_5DEG = "STL19P_DEGRADED_5DEG"        # Hypothesis: 40% miss even inside +-5 deg


@dataclass
class Lidar2DConfig:
    sensor_id: str
    model_name: str
    mount_xyz_m: np.ndarray
    mount_rpy_deg: np.ndarray
    angle_increment_deg: float
    min_range_m: float
    max_range_m: float
    supports_glass_hypothesis: bool = False
    glass_angle_limit_deg: float = 5.0
    glass_mode: LidarGlassMode = LidarGlassMode.GLASS_MISS_PENETRATE


class Lidar2DSensor:
    """360-degree 2D single-line LiDAR with physical self-occlusion and transparent glass modes."""

    def __init__(self, cfg: Lidar2DConfig, rng_seed: int = 123):
        self.cfg = cfg
        self.rng = np.random.default_rng(rng_seed)
        self.R_base_sensor = Rotation.from_euler("xyz", cfg.mount_rpy_deg, degrees=True).as_matrix()
        self.t_base_sensor = np.asarray(cfg.mount_xyz_m, dtype=np.float64)

        n_rays = int(round(360.0 / cfg.angle_increment_deg))
        self.angles_rad = np.linspace(0.0, 2.0 * np.pi, n_rays, endpoint=False)
        self.dirs_sensor = np.stack([np.cos(self.angles_rad), np.sin(self.angles_rad), np.zeros(n_rays)], axis=-1)
        self.dirs_base = (self.R_base_sensor @ self.dirs_sensor.T).T

    def scan(
        self,
        raycaster,
        base_pos_world: np.ndarray,
        base_quat_wxyz: np.ndarray,
        timestamp_s: float = 0.0,
    ) -> Tuple[LaserScanData, Dict[str, np.ndarray]]:
        """Execute two-pass glass-aware physical raycast (robot self NEVER excluded)."""
        R_world_base = Rotation.from_quat(
            [base_quat_wxyz[1], base_quat_wxyz[2], base_quat_wxyz[3], base_quat_wxyz[0]]
        ).as_matrix()
        origin_world = base_pos_world + R_world_base @ self.t_base_sensor
        dirs_world = (R_world_base @ self.dirs_base.T).T

        # Pass 1: Raycast WITH glass group=5 enabled (detects robot self, opaque obstacles, AND glass)
        res_with_glass = raycaster.cast_rays(
            origin_world, dirs_world, cutoff_m=self.cfg.max_range_m, include_glass_override=True
        )
        d_g = res_with_glass["distances_m"]
        t_g = res_with_glass["hit_types"]
        n_g = res_with_glass["normals_world"]

        # Start with Pass 1 hits; only cast Pass 2 (no-glass penetration) for rays that actually hit glass!
        final_dists = d_g.copy()
        final_types = t_g.copy()

        glass_mask = t_g == HitEntityType.GLASS.value
        if np.any(glass_mask):
            g_idx = np.flatnonzero(glass_mask)
            res_no_glass = raycaster.cast_rays(
                origin_world, dirs_world[g_idx], cutoff_m=self.cfg.max_range_m, include_glass_override=False
            )
            d_ng_g = res_no_glass["distances_m"]
            t_ng_g = res_no_glass["hit_types"]

            cos_inc = np.clip(np.abs(np.sum(-dirs_world[g_idx] * n_g[g_idx], axis=1)), 0.0, 1.0)
            inc_deg = np.rad2deg(np.arccos(cos_inc))

            mode = self.cfg.glass_mode
            if mode == LidarGlassMode.GLASS_MISS_PENETRATE:
                final_dists[g_idx] = d_ng_g
                final_types[g_idx] = t_ng_g
            elif mode == LidarGlassMode.GLASS_NO_RETURN:
                final_dists[g_idx] = -1.0
                final_types[g_idx] = HitEntityType.NONE.value
            elif mode == LidarGlassMode.GLASS_SPARSE_PARTIAL:
                keep_glass = (inc_deg <= 3.0) & (self.rng.random(len(g_idx)) < 0.15)
                pen_sub = ~keep_glass
                final_dists[g_idx[pen_sub]] = d_ng_g[pen_sub]
                final_types[g_idx[pen_sub]] = t_ng_g[pen_sub]
            elif mode == LidarGlassMode.STL19P_NORMAL_5DEG:
                if self.cfg.supports_glass_hypothesis:
                    keep_glass = inc_deg <= self.cfg.glass_angle_limit_deg
                else:
                    keep_glass = np.zeros(len(g_idx), dtype=bool)
                pen_sub = ~keep_glass
                final_dists[g_idx[pen_sub]] = d_ng_g[pen_sub]
                final_types[g_idx[pen_sub]] = t_ng_g[pen_sub]
            elif mode == LidarGlassMode.STL19P_DEGRADED_5DEG:
                if self.cfg.supports_glass_hypothesis:
                    keep_glass = (inc_deg <= self.cfg.glass_angle_limit_deg) & (self.rng.random(len(g_idx)) >= 0.40)
                else:
                    keep_glass = np.zeros(len(g_idx), dtype=bool)
                pen_sub = ~keep_glass
                final_dists[g_idx[pen_sub]] = d_ng_g[pen_sub]
                final_types[g_idx[pen_sub]] = t_ng_g[pen_sub]

        valid = (final_dists >= self.cfg.min_range_m) & (final_dists <= self.cfg.max_range_m) & (
            final_types != HitEntityType.NONE.value
        )
        ranges = np.where(valid, final_dists, np.inf)
        pts_base = self.t_base_sensor[None, :] + final_dists[valid, None] * self.dirs_base[valid]

        scan_msg = LaserScanData(
            frame_id="base_link",
            timestamp_s=timestamp_s,
            angle_min_rad=0.0,
            angle_max_rad=2.0 * np.pi - np.deg2rad(self.cfg.angle_increment_deg),
            angle_increment_rad=np.deg2rad(self.cfg.angle_increment_deg),
            range_min_m=self.cfg.min_range_m,
            range_max_m=self.cfg.max_range_m,
            ranges_m=ranges,
            points_xyz_base=pts_base,
        )
        diag = {
            "final_distances_m": final_dists,
            "final_hit_types": final_types,
            "raw_glass_rays": int(np.sum(glass_mask)),
            "detected_glass_rays": int(np.sum(valid & (final_types == HitEntityType.GLASS.value))),
            "penetrated_to_rear_rays": int(np.sum(glass_mask & (final_types != HitEntityType.GLASS.value) & valid)),
        }
        return scan_msg, diag
