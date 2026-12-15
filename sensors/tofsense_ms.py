"""Nooploop TOFSense-M S (IP66 solid-state 8x8 / 4x4 matrix dToF) sensor model.

Physics & anti-cheating invariants (M5):
  - 940 nm infrared laser strictly PENETRATES transparent glass panels (`HitEntityType.GLASS`),
    using two-pass `SceneRaycaster` (`mj_ray` per-ray) — NEVER treats glass as solid!
  - Ambient illuminance strictly caps effective max range:
      600 lx -> 4.00 m | 60 klx -> 2.00 m | 100 klx -> 1.20 m
    Any target beyond `max_range_m` yields `valid=False`, `range_m=np.inf`,
    `status=TofZoneStatus.SUNLIGHT_OUT_OF_RANGE` (distinguished cleanly by hardware range cutoff).
  - Never excludes robot trunk/leg geoms (`SceneRaycaster` includes self-geometry), capturing
    dynamic 9-motion leg self-occlusion accurately.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from sensors.datatypes import HitEntityType, TofMatrixObservation, TofZoneStatus

LUX_TO_MAX_RANGE_M: Dict[int, float] = {
    600: 4.00,
    60000: 2.00,
    100000: 1.20,
}


def resolve_tof_max_range_m(ambient_lux: int, override_max_range_m: Optional[float] = None) -> float:
    """Resolve TOFSense-M S max range from ambient illuminance."""
    if override_max_range_m is not None:
        return float(override_max_range_m)
    if ambient_lux in LUX_TO_MAX_RANGE_M:
        return LUX_TO_MAX_RANGE_M[ambient_lux]
    # Smoothly pick conservative tier when intermediate lux is supplied
    if ambient_lux >= 80000:
        return 1.20
    if ambient_lux >= 20000:
        return 2.00
    return 4.00


@dataclass
class TofSenseMSConfig:
    sensor_id: str
    mount_xyz_m: np.ndarray        # [x, y, z] in base_link
    yaw_deg: float = 0.0           # +CCW around +Z (0=fwd, 90=left, -90=right, 180=rear)
    pitch_up_deg: float = -35.0    # <0 tilts beam DOWNWARD, >0 tilts UPWARD
    roll_deg: float = 0.0
    rows: int = 8                  # 8 (8x8 @ 15Hz) or 4 (4x4 @ 60Hz)
    cols: int = 8
    h_fov_deg: float = 45.0
    v_fov_deg: float = 45.0
    min_range_m: float = 0.015
    ambient_lux: int = 600
    max_range_override_m: Optional[float] = None
    noise_sigma_m: float = 0.0075  # +-1.5 cm typical accuracy -> 2*sigma = 0.015 m
    sub_rays_per_axis: int = 2     # 2x2 sub-rays per zone (4 sub-rays -> 256 total for 8x8)
    model_name: str = "TOFSense-M S"

    @property
    def max_range_m(self) -> float:
        return resolve_tof_max_range_m(self.ambient_lux, self.max_range_override_m)

    @property
    def frame_rate_hz(self) -> float:
        return 60.0 if (self.rows <= 4 and self.cols <= 4) else 15.0

    @property
    def frame_period_s(self) -> float:
        return 1.0 / self.frame_rate_hz


class TofSenseMSSensor:
    """Multi-zone matrix dToF sensor with sub-zone divergence, glass pass-through & lux truncation."""

    def __init__(self, cfg: TofSenseMSConfig, rng_seed: int = 2025):
        self.cfg = cfg
        self.rng = np.random.default_rng(rng_seed)

        r_roll = Rotation.from_euler("x", cfg.roll_deg, degrees=True)
        r_pitch = Rotation.from_euler("y", -cfg.pitch_up_deg, degrees=True)
        r_yaw = Rotation.from_euler("z", cfg.yaw_deg, degrees=True)
        self.R_base_sensor = (r_yaw * r_pitch * r_roll).as_matrix()
        self.t_base_sensor = np.asarray(cfg.mount_xyz_m, dtype=np.float64)

        self.rows = int(cfg.rows)
        self.cols = int(cfg.cols)
        self.sub_k = max(1, int(cfg.sub_rays_per_axis))

        # Zone center directions (rows: top +v -> bottom -v; cols: left +h -> right -h)
        dv = float(cfg.v_fov_deg) / self.rows
        dh = float(cfg.h_fov_deg) / self.cols
        v_centers_deg = np.array([(0.5 * cfg.v_fov_deg) - (r + 0.5) * dv for r in range(self.rows)], dtype=np.float64)
        h_centers_deg = np.array([(0.5 * cfg.h_fov_deg) - (c + 0.5) * dh for c in range(self.cols)], dtype=np.float64)

        zone_dirs_s = np.zeros((self.rows, self.cols, 3), dtype=np.float64)
        for r_idx, vd in enumerate(v_centers_deg):
            for c_idx, hd in enumerate(h_centers_deg):
                vec = np.array([1.0, np.tan(np.deg2rad(hd)), np.tan(np.deg2rad(vd))], dtype=np.float64)
                zone_dirs_s[r_idx, c_idx] = vec / np.linalg.norm(vec)

        self.zone_dirs_sensor = zone_dirs_s
        self.zone_dirs_base = (self.R_base_sensor @ zone_dirs_s.reshape(-1, 3).T).T.reshape(self.rows, self.cols, 3)

        # Sub-rays per zone for realistic angular footprint sampling
        if self.sub_k == 1:
            sub_frac = np.array([0.0], dtype=np.float64)
        else:
            sub_frac = np.linspace(-0.28, 0.28, self.sub_k)

        sub_dirs: List[np.ndarray] = []
        sub_rc: List[Tuple[int, int]] = []
        for r_idx, vd in enumerate(v_centers_deg):
            for c_idx, hd in enumerate(h_centers_deg):
                for fv in sub_frac:
                    for fh in sub_frac:
                        vec = np.array(
                            [1.0, np.tan(np.deg2rad(hd + fh * dh)), np.tan(np.deg2rad(vd + fv * dv))],
                            dtype=np.float64,
                        )
                        sub_dirs.append(vec / np.linalg.norm(vec))
                        sub_rc.append((r_idx, c_idx))

        self.sub_dirs_sensor = np.asarray(sub_dirs, dtype=np.float64)
        self.sub_dirs_base = (self.R_base_sensor @ self.sub_dirs_sensor.T).T
        self.sub_rc = sub_rc
        self.n_sub_per_zone = self.sub_k * self.sub_k

    def measure(
        self,
        raycaster,
        base_pos_world: np.ndarray,
        base_quat_wxyz: np.ndarray,
        timestamp_s: float = 0.0,
        add_noise: bool = True,
        ambient_lux_override: Optional[int] = None,
    ) -> Tuple[TofMatrixObservation, Dict[str, object]]:
        """Execute two-pass glass-penetrating ToF matrix raycast in MuJoCo."""
        eff_max = resolve_tof_max_range_m(
            self.cfg.ambient_lux if ambient_lux_override is None else int(ambient_lux_override),
            self.cfg.max_range_override_m,
        )
        eff_lux = self.cfg.ambient_lux if ambient_lux_override is None else int(ambient_lux_override)

        R_world_base = Rotation.from_quat(
            [base_quat_wxyz[1], base_quat_wxyz[2], base_quat_wxyz[3], base_quat_wxyz[0]]
        ).as_matrix()
        origin_world = base_pos_world + R_world_base @ self.t_base_sensor
        dirs_world = (R_world_base @ self.sub_dirs_base.T).T

        # Cutoff far enough to capture true behind-glass / cliff depth beyond lux cap for status accuracy
        probe_cutoff = max(6.0, eff_max + 2.0)

        # Pass 1: Raycast with glass (group 5) enabled -> detects legs, trunk, opaque & glass
        res1 = raycaster.cast_rays(origin_world, dirs_world, cutoff_m=probe_cutoff, include_glass_override=True)
        dists = res1["distances_m"].copy()
        types = res1["hit_types"].copy()

        # Pass 2: Any ray hitting transparent GLASS MUST penetrate (940 nm IR ignores glass!)
        glass_mask = types == HitEntityType.GLASS.value
        n_glass_sub = int(np.sum(glass_mask))
        if n_glass_sub > 0:
            g_idx = np.flatnonzero(glass_mask)
            res2 = raycaster.cast_rays(
                origin_world, dirs_world[g_idx], cutoff_m=probe_cutoff, include_glass_override=False
            )
            dists[g_idx] = res2["distances_m"]
            types[g_idx] = res2["hit_types"]

        # Aggregate sub-rays per (row, col) zone
        ranges_out = np.full((self.rows, self.cols), np.inf, dtype=np.float64)
        valid_out = np.zeros((self.rows, self.cols), dtype=bool)
        status_out = np.full((self.rows, self.cols), TofZoneStatus.INVALID_NO_TARGET.value, dtype=object)

        self_zones = 0
        leg_zones = 0
        sunlight_clipped_zones = 0
        ground_zones = 0
        obstacle_zones = 0
        sub_per_zone = self.n_sub_per_zone

        for idx_z in range(self.rows * self.cols):
            r_idx = idx_z // self.cols
            c_idx = idx_z % self.cols
            s0 = idx_z * sub_per_zone
            s1 = s0 + sub_per_zone

            zdists = dists[s0:s1]
            ztypes = types[s0:s1]

            has_hit = (zdists >= 0.0) & (ztypes != HitEntityType.NONE.value)
            if not np.any(has_hit):
                status_out[r_idx, c_idx] = TofZoneStatus.INVALID_NO_TARGET.value
                continue

            # Self-geometry check first (strict physics: leg or trunk entering FOV)
            self_mask = has_hit & (
                (ztypes == HitEntityType.ROBOT_LEG.value) | (ztypes == HitEntityType.ROBOT_TRUNK.value)
            )
            leg_mask = has_hit & (ztypes == HitEntityType.ROBOT_LEG.value)
            if np.any(self_mask):
                self_zones += 1
                if np.any(leg_mask):
                    leg_zones += 1
                raw_d = float(np.min(zdists[self_mask]))
                d_noisy = raw_d + (float(np.clip(self.rng.normal(0.0, self.cfg.noise_sigma_m), -0.015, 0.015)) if add_noise else 0.0)
                if d_noisy < self.cfg.min_range_m:
                    status_out[r_idx, c_idx] = TofZoneStatus.MIN_RANGE_CLIP.value
                elif d_noisy > eff_max:
                    sunlight_clipped_zones += 1
                    status_out[r_idx, c_idx] = TofZoneStatus.SUNLIGHT_OUT_OF_RANGE.value
                else:
                    ranges_out[r_idx, c_idx] = d_noisy
                    valid_out[r_idx, c_idx] = True
                    status_out[r_idx, c_idx] = TofZoneStatus.OK.value
                continue

            # External environment hits
            ext_dists = zdists[has_hit]
            ext_types = ztypes[has_hit]
            # Average coherent sub-rays; only split sub-rays across genuine large step edges (>0.20m)
            raw_min = float(np.min(ext_dists))
            coherent = ext_dists <= raw_min + 0.20
            if int(np.sum(coherent)) * 2 >= len(ext_dists):
                raw_d = float(np.mean(ext_dists[coherent]))
            else:
                raw_d = float(np.median(ext_dists))

            if raw_d < self.cfg.min_range_m:
                status_out[r_idx, c_idx] = TofZoneStatus.MIN_RANGE_CLIP.value
                continue

            d_meas = raw_d
            if add_noise and self.cfg.noise_sigma_m > 0.0:
                d_meas = raw_d + float(np.clip(self.rng.normal(0.0, self.cfg.noise_sigma_m), -0.015, 0.015))
                d_meas = max(self.cfg.min_range_m, d_meas)

            if d_meas > eff_max:
                sunlight_clipped_zones += 1
                status_out[r_idx, c_idx] = TofZoneStatus.SUNLIGHT_OUT_OF_RANGE.value
                continue

            ranges_out[r_idx, c_idx] = d_meas
            valid_out[r_idx, c_idx] = True
            status_out[r_idx, c_idx] = TofZoneStatus.OK.value
            if np.any(ext_types == HitEntityType.OBSTACLE.value) or np.any(ext_types == HitEntityType.GLASS_FRAME.value):
                obstacle_zones += 1
            elif np.any(ext_types == HitEntityType.GROUND.value):
                ground_zones += 1

        obs = TofMatrixObservation(
            sensor_id=self.cfg.sensor_id,
            timestamp_s=timestamp_s,
            rows=self.rows,
            cols=self.cols,
            h_fov_deg=self.cfg.h_fov_deg,
            v_fov_deg=self.cfg.v_fov_deg,
            min_range_m=self.cfg.min_range_m,
            max_range_m=eff_max,
            ambient_lux=eff_lux,
            mount_xyz_m=self.t_base_sensor.copy(),
            mount_rpy_deg=np.array([self.cfg.roll_deg, -self.cfg.pitch_up_deg, self.cfg.yaw_deg], dtype=np.float64),
            ranges_m=ranges_out,
            valid_mask=valid_out,
            zone_statuses=status_out,
            zone_dirs_base=self.zone_dirs_base.copy(),
        )
        n_total = float(self.rows * self.cols)
        diag = {
            "self_hit_zone_ratio": self_zones / n_total,
            "leg_hit_zone_ratio": leg_zones / n_total,
            "sunlight_clipped_zones": sunlight_clipped_zones,
            "ground_zones": ground_zones,
            "obstacle_zones": obstacle_zones,
            "glass_penetrated_subrays": n_glass_sub,
            "subray_hit_types": types,
            "subray_distances_m": dists,
        }
        return obs, diag
