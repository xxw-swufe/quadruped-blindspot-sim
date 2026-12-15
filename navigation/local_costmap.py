"""Layered local costmap with strict sensor-layer separation.

CRITICAL SAFETY INVARIANT (Section 18):
  - `lidar_layer` and `ultrasonic_layer` have completely independent update and clearing rules.
  - LiDAR ray-clearing (e.g. laser shooting through transparent glass to hit a distant wall)
    MUST NEVER clear obstacles recorded in `ultrasonic_layer`!
  - Ultrasonic readings are NEVER collapsed to a single point; they populate a conservative
    directional uncertainty arc spanning +-h_fov/2, and a single no-echo NEVER clears the cone.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from sensors.datatypes import UltrasonicObservation, UltrasonicStatus


@dataclass
class UltrasonicLayerMeta:
    sensor_id: str
    mount_xy_base: Tuple[float, float]
    yaw_rad: float
    h_fov_rad: float
    max_range_m: float
    min_ground_clutter_range_m: Optional[float] = None  # Suppress known rough-floor echoes >= threshold
    costmap_ingest_max_range_m: Optional[float] = None  # Limit valid costmap write range (e.g. 2.0m)


class LayeredLocalCostmap:
    """2D robot-centric local occupancy grid in base_link frame (X forward, Y left)."""

    def __init__(
        self,
        size_m: float = 6.0,
        resolution_m: float = 0.05,
        inflation_radius_m: float = 0.12,
        memory_protect_radius_m: float = 1.15,
    ):
        self.size_m = float(size_m)
        self.res = float(resolution_m)
        self.inflation_radius_m = float(inflation_radius_m)
        self.memory_protect_radius_m = float(memory_protect_radius_m)
        self.n = int(round(self.size_m / self.res))
        self.half = 0.5 * self.n * self.res

        # Independent occupancy probabilities in [0.0, 1.0]
        self.lidar_layer = np.zeros((self.n, self.n), dtype=np.float32)
        self.ultrasonic_layer = np.zeros((self.n, self.n), dtype=np.float32)
        self.tof_obstacle_layer = np.zeros((self.n, self.n), dtype=np.float32)
        self.tof_cliff_layer = np.zeros((self.n, self.n), dtype=np.float32)
        self._us_clear_counters: Dict[str, int] = {}
        self._us_open_dur_s: Dict[str, float] = {}
        self._us_last_ts_s: Dict[str, float] = {}
        self._us_decay_accum_s: Dict[str, float] = {}
        self._us_obs_accum_s: Dict[str, float] = {}
        self._shift_rem_x: float = 0.0
        self._shift_rem_y: float = 0.0
        self._shift_rem_yaw: float = 0.0

        # Precompute cell center coordinates in base_link
        coords = np.linspace(-self.half + 0.5 * self.res, self.half - 0.5 * self.res, self.n)
        self.grid_x, self.grid_y = np.meshgrid(coords, coords, indexing="ij")

    def reset(self) -> None:
        self.lidar_layer.fill(0.0)
        self.ultrasonic_layer.fill(0.0)
        self.tof_obstacle_layer.fill(0.0)
        self.tof_cliff_layer.fill(0.0)
        self._us_clear_counters.clear()
        self._us_open_dur_s.clear()
        self._us_last_ts_s.clear()
        self._us_decay_accum_s.clear()
        self._us_obs_accum_s.clear()
        self._shift_rem_x = 0.0
        self._shift_rem_y = 0.0
        self._shift_rem_yaw = 0.0

    def shift_robot_motion(self, dx_base: float, dy_base: float, dyaw: float) -> None:
        """Transform both independent robot-centric layers with sub-cell accumulation (zero sticking)."""
        if abs(dx_base) < 1e-8 and abs(dy_base) < 1e-8 and abs(dyaw) < 1e-8:
            return
        self._shift_rem_yaw += float(dyaw)
        if abs(dyaw) > 1e-8:
            cy, sy_rot = np.cos(-dyaw), np.sin(-dyaw)
            rx = cy * self._shift_rem_x - sy_rot * self._shift_rem_y
            ry = sy_rot * self._shift_rem_x + cy * self._shift_rem_y
            self._shift_rem_x, self._shift_rem_y = float(rx), float(ry)
        self._shift_rem_x += float(dx_base)
        self._shift_rem_y += float(dy_base)

        if abs(self._shift_rem_yaw) >= 0.025:
            # Flush accumulated rotation + translation together
            c, s = np.cos(self._shift_rem_yaw), np.sin(self._shift_rem_yaw)
            old_x = c * self.grid_x - s * self.grid_y + self._shift_rem_x
            old_y = s * self.grid_x + c * self.grid_y + self._shift_rem_y
            ix = np.rint((old_x + self.half) / self.res - 0.5).astype(int)
            iy = np.rint((old_y + self.half) / self.res - 0.5).astype(int)
            ok = (ix >= 0) & (ix < self.n) & (iy >= 0) & (iy < self.n)
            new_lidar = np.zeros_like(self.lidar_layer)
            new_us = np.zeros_like(self.ultrasonic_layer)
            new_tof_obs = np.zeros_like(self.tof_obstacle_layer)
            new_tof_clf = np.zeros_like(self.tof_cliff_layer)
            new_lidar[ok] = self.lidar_layer[ix[ok], iy[ok]]
            new_us[ok] = self.ultrasonic_layer[ix[ok], iy[ok]]
            new_tof_obs[ok] = self.tof_obstacle_layer[ix[ok], iy[ok]]
            new_tof_clf[ok] = self.tof_cliff_layer[ix[ok], iy[ok]]
            self.lidar_layer = new_lidar
            self.ultrasonic_layer = new_us
            self.tof_obstacle_layer = new_tof_obs
            self.tof_cliff_layer = new_tof_clf
            self._shift_rem_x = 0.0
            self._shift_rem_y = 0.0
            self._shift_rem_yaw = 0.0
            return

        sx = int(np.rint(self._shift_rem_x / self.res))
        sy = int(np.rint(self._shift_rem_y / self.res))
        if sx == 0 and sy == 0:
            return
        self._shift_rem_x -= sx * self.res
        self._shift_rem_y -= sy * self.res

        new_lidar = np.zeros_like(self.lidar_layer)
        new_us = np.zeros_like(self.ultrasonic_layer)
        new_tof_obs = np.zeros_like(self.tof_obstacle_layer)
        new_tof_clf = np.zeros_like(self.tof_cliff_layer)
        if abs(sx) < self.n and abs(sy) < self.n:
            src_x0, src_x1 = max(0, sx), min(self.n, self.n + sx)
            dst_x0, dst_x1 = max(0, -sx), min(self.n, self.n - sx)
            src_y0, src_y1 = max(0, sy), min(self.n, self.n + sy)
            dst_y0, dst_y1 = max(0, -sy), min(self.n, self.n - sy)
            new_lidar[dst_x0:dst_x1, dst_y0:dst_y1] = self.lidar_layer[src_x0:src_x1, src_y0:src_y1]
            new_us[dst_x0:dst_x1, dst_y0:dst_y1] = self.ultrasonic_layer[src_x0:src_x1, src_y0:src_y1]
            new_tof_obs[dst_x0:dst_x1, dst_y0:dst_y1] = self.tof_obstacle_layer[src_x0:src_x1, src_y0:src_y1]
            new_tof_clf[dst_x0:dst_x1, dst_y0:dst_y1] = self.tof_cliff_layer[src_x0:src_x1, src_y0:src_y1]
        self.lidar_layer = new_lidar
        self.ultrasonic_layer = new_us
        self.tof_obstacle_layer = new_tof_obs
        self.tof_cliff_layer = new_tof_clf

    def _xy_to_ij(self, x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        ix = np.floor((x + self.half) / self.res).astype(int)
        iy = np.floor((y + self.half) / self.res).astype(int)
        valid = (ix >= 0) & (ix < self.n) & (iy >= 0) & (iy < self.n)
        return ix, iy, valid

    def update_lidar_layer(
        self,
        sensor_origin_xy: Tuple[float, float],
        points_xy_base: np.ndarray,
        clear_raytrace: bool = True,
    ) -> None:
        """Update ONLY `lidar_layer` with CropBox-filtered LiDAR points + raytracing clearing.

        NEVER touches `ultrasonic_layer`!
        """
        # Gentle temporal decay on lidar_layer only
        self.lidar_layer *= 0.65

        if points_xy_base.size == 0:
            return

        ox, oy = float(sensor_origin_xy[0]), float(sensor_origin_xy[1])
        if clear_raytrace:
            # Raytrace free space along each lidar beam up to 90% of its hit distance (in lidar_layer ONLY!)
            dx = points_xy_base[:, 0] - ox
            dy = points_xy_base[:, 1] - oy
            dists = np.hypot(dx, dy)
            # Sample free-space steps along beams
            for frac in (0.25, 0.45, 0.65, 0.82):
                fx = ox + frac * dx
                fy = oy + frac * dy
                ix, iy, ok = self._xy_to_ij(fx, fy)
                self.lidar_layer[ix[ok], iy[ok]] = np.maximum(0.0, self.lidar_layer[ix[ok], iy[ok]] - 0.55)

        ix, iy, ok = self._xy_to_ij(points_xy_base[:, 0], points_xy_base[:, 1])
        self.lidar_layer[ix[ok], iy[ok]] = 1.0

    def update_tof_layers(
        self,
        sensor_origins_xy: Sequence[Tuple[float, float]],
        obstacle_xy_base: np.ndarray,
        cliff_xy_base: np.ndarray,
        clear_raytrace: bool = True,
        ground_clear_xy_base: Optional[np.ndarray] = None,
    ) -> None:
        """Update ONLY `tof_obstacle_layer` & `tof_cliff_layer`.

        CRITICAL GLASS INVARIANT (M5):
          ToF ray-clearing operates strictly within `tof_obstacle_layer` and NEVER clears
          or decays `ultrasonic_layer` (where 940 nm ToF rays penetrate transparent glass).
        """
        self.tof_obstacle_layer *= 0.65
        self.tof_cliff_layer *= 0.72

        if clear_raytrace and sensor_origins_xy:
            ox, oy = float(sensor_origins_xy[0][0]), float(sensor_origins_xy[0][1])
            for pts in (obstacle_xy_base, ground_clear_xy_base):
                if pts is None or pts.size == 0:
                    continue
                dx = pts[:, 0] - ox
                dy = pts[:, 1] - oy
                for frac in (0.25, 0.45, 0.65, 0.82):
                    ix, iy, ok = self._xy_to_ij(ox + frac * dx, oy + frac * dy)
                    self.tof_obstacle_layer[ix[ok], iy[ok]] = np.maximum(
                        0.0, self.tof_obstacle_layer[ix[ok], iy[ok]] - 0.55
                    )

        if obstacle_xy_base.size > 0:
            ix, iy, ok = self._xy_to_ij(obstacle_xy_base[:, 0], obstacle_xy_base[:, 1])
            self.tof_obstacle_layer[ix[ok], iy[ok]] = 1.0

        if cliff_xy_base.size > 0:
            ix, iy, ok = self._xy_to_ij(cliff_xy_base[:, 0], cliff_xy_base[:, 1])
            self.tof_cliff_layer[ix[ok], iy[ok]] = 1.0

    def record_solid_snapshot(self, timestamp_s: float) -> None:
        """Record a timestamped solid (LiDAR | ToF) occupancy snapshot for delayed sonar attribution."""
        t_val = float(timestamp_s)
        hist = getattr(self, "_solid_history", None)
        prev_t = getattr(self, "_latest_sim_time_s", None)
        if hist is None or (prev_t is not None and (t_val <= 1e-6 or t_val < prev_t - 0.05)):
            hist = []
            self._solid_history = hist
        self._latest_sim_time_s = t_val
        solid_now = (self.lidar_layer >= 0.50) | (self.tof_obstacle_layer >= 0.50)
        hist.append((t_val, solid_now.copy()))
        if len(hist) > 40:
            del hist[:-40]

    def update_ultrasonic_layer(
        self,
        observations: Sequence[UltrasonicObservation],
        meta_map: Dict[str, UltrasonicLayerMeta],
        suspect_self_max_m: float = 0.20,
        arc_thickness_m: float = 0.06,
        enable_solid_attribution: bool = True,
        solid_attribution_tol_m: float = 0.08,
    ) -> None:
        """Update ONLY `ultrasonic_layer` from strictly isolated UltrasonicObservation list.

        - Marks a conservative directional uncertainty arc spanning +-h_fov/2 around range_m.
        - Single no-echo / invalid / suspect-self reading NEVER clears existing ultrasonic occupancy!
        """
        for obs in observations:
            meta = meta_map.get(obs.sensor_id)
            if meta is None:
                continue

            dx = self.grid_x - meta.mount_xy_base[0]
            dy = self.grid_y - meta.mount_xy_base[1]
            r_cell = np.hypot(dx, dy)
            ang_cell = np.arctan2(dy, dx)
            ang_diff = np.abs((ang_cell - meta.yaw_rad + np.pi) % (2.0 * np.pi) - np.pi)
            in_cone = ang_diff <= (0.5 * meta.h_fov_rad)

            sid = obs.sensor_id
            t_now = float(obs.timestamp_s)
            prev_ts = self._us_last_ts_s.get(sid)
            dt_step = (t_now - prev_ts) if (prev_ts is not None and 1e-4 < (t_now - prev_ts) < 0.5) else 0.05
            self._us_last_ts_s[sid] = t_now

            is_oor = obs.status == UltrasonicStatus.OUT_OF_RANGE
            is_valid = obs.valid and np.isfinite(obs.range_m) and obs.status not in (
                UltrasonicStatus.TIMEOUT,
                UltrasonicStatus.INVALID,
                UltrasonicStatus.DROPOUT,
            )
            if not is_valid and not is_oor:
                # Single/repeated fault/dropout MUST NOT clear ultrasonic occupancy!
                self._us_clear_counters[sid] = 0
                self._us_open_dur_s[sid] = 0.0
                continue

            r = float(meta.max_range_m) if is_oor else float(obs.range_m)
            if r < suspect_self_max_m or obs.status == UltrasonicStatus.SUSPECT_SELF_ECHO:
                # Suspect self-echo: NEVER clear existing occupancy!
                self._us_clear_counters[sid] = 0
                self._us_open_dur_s[sid] = 0.0
                continue

            if meta.min_ground_clutter_range_m is not None and (not is_oor) and r >= meta.min_ground_clutter_range_m:
                # Floorband clutter range on downward-pitched (-5 deg) sensors: ignore without
                # painting phantom rough-ground rings or prematurely clearing near-field memory!
                self._us_clear_counters[sid] = 0
                self._us_open_dur_s[sid] = 0.0
                continue

            eff_clear_thr = (
                min(meta.max_range_m, meta.costmap_ingest_max_range_m) - 0.05
                if meta.costmap_ingest_max_range_m is not None
                else meta.max_range_m - 0.05
            )
            if r >= eff_clear_thr:
                # Require >= 0.30s (6 ticks @ 20Hz) trusted open-air before gently decaying FAR cone,
                # and >= 1.10s (22 ticks @ 20Hz) before clearing narrow F_C forward boresight.
                # CRITICAL PHYSICS: rate-normalized across 20/30/60Hz so <1.15m curb memory never fades early!
                cnt = self._us_clear_counters.get(sid, 0) + 1
                self._us_clear_counters[sid] = cnt
                open_dur = self._us_open_dur_s.get(sid, 0.0) + dt_step
                self._us_open_dur_s[sid] = open_dur
                acc = self._us_decay_accum_s.get(sid, 0.0) + dt_step
                if acc >= 0.049:
                    self._us_decay_accum_s[sid] = max(0.0, acc - 0.05)
                    if open_dur >= 0.299:
                        cone_range = in_cone & (r_cell >= self.memory_protect_radius_m) & (r_cell <= meta.max_range_m)
                        self.ultrasonic_layer[cone_range] *= 0.85
                    if open_dur >= 1.099 and meta.min_ground_clutter_range_m is None:
                        bore = ang_diff <= min(0.5 * meta.h_fov_rad, float(np.deg2rad(10.0)))
                        self.ultrasonic_layer[bore & (r_cell <= meta.max_range_m)] *= 0.82
                else:
                    self._us_decay_accum_s[sid] = acc
                continue

            # Same-range solid attribution (+-8 cm): if optical solid hits (LiDAR or ToF) exist within
            # this sensor's cone (+14 deg lag margin for 200ms strafe boundary crossing) at the exact same
            # range (|r_solid - r| <= tol), narrow the new sonar write onto the matched solid azimuth (+-3 deg)
            # instead of smearing a wide arc into open bypass doorways. If no solid hit matches at r (+-tol),
            # preserve full conservative ultrasonic protection for transparent glass / low unseen curbs!
            arc_mask = in_cone & (np.abs(r_cell - r) <= 0.5 * arc_thickness_m)
            solid_matched_arc = None
            if enable_solid_attribution and np.any(arc_mask):
                attr_cone = ang_diff <= (0.5 * meta.h_fov_rad + float(np.deg2rad(14.0)))
                solid_occ = (self.lidar_layer >= 0.50) | (self.tof_obstacle_layer >= 0.50)
                hist = getattr(self, "_solid_history", None)
                latest_t = getattr(self, "_latest_sim_time_s", None)
                if hist and latest_t is not None and (latest_t - float(t_now)) >= 0.04:
                    best_ts, best_mask = min(hist, key=lambda x: abs(x[0] - float(t_now)))
                    if abs(best_ts - float(t_now)) <= 0.12:
                        solid_occ = solid_occ | best_mask
                same_range_solid = attr_cone & solid_occ & (np.abs(r_cell - r) <= float(solid_attribution_tol_m))
                if np.any(same_range_solid):
                    solid_ang = ang_cell[same_range_solid]
                    arc_angs = ang_cell[arc_mask]
                    ang_diffs = np.abs((arc_angs[:, None] - solid_ang[None, :] + np.pi) % (2.0 * np.pi) - np.pi)
                    matched_flat = np.any(ang_diffs <= float(np.deg2rad(3.0)), axis=1)
                    solid_matched_arc = np.zeros_like(arc_mask, dtype=bool)
                    solid_matched_arc[arc_mask] = matched_flat

            # Valid obstacle distance reading: gently clear strictly closer space ONLY along active core cone
            self._us_clear_counters[sid] = 0
            self._us_open_dur_s[sid] = 0.0
            core_deg = 12.0 if abs(np.cos(meta.yaw_rad)) > 0.90 else 9.0
            core_cone = ang_diff <= min(0.5 * meta.h_fov_rad, float(np.deg2rad(core_deg)))
            free_in_front = core_cone & (r_cell < max(0.0, r - 0.15)) & (r_cell > suspect_self_max_m)
            obs_acc = self._us_obs_accum_s.get(sid, 0.0) + dt_step
            if obs_acc >= 0.049:
                self._us_obs_accum_s[sid] = max(0.0, obs_acc - 0.05)
                self.ultrasonic_layer[free_in_front] *= 0.80
            else:
                self._us_obs_accum_s[sid] = obs_acc

            if solid_matched_arc is not None:
                self.ultrasonic_layer[solid_matched_arc] = np.maximum(self.ultrasonic_layer[solid_matched_arc], 0.90)
            else:
                core_arc = arc_mask & core_cone
                fringe_arc = arc_mask & (~core_cone)
                self.ultrasonic_layer[core_arc] = np.maximum(self.ultrasonic_layer[core_arc], 0.90)
                if np.any(fringe_arc):
                    self.ultrasonic_layer[fringe_arc] = np.minimum(0.42, self.ultrasonic_layer[fringe_arc] + 0.25)

    def get_fused_costmap(self) -> np.ndarray:
        """Fuse independent layers via conservative max() so LiDAR/ToF NEVER erase ultrasonic glass."""
        return np.maximum.reduce(
            [self.lidar_layer, self.ultrasonic_layer, self.tof_obstacle_layer, self.tof_cliff_layer]
        )

    def min_obstacle_distance_to_footprint(
        self,
        footprint_xy: Tuple[float, float, float, float],
        occ_threshold: float = 0.50,
    ) -> float:
        """Compute minimum Euclidean distance from occupied cells to robot footprint rectangle."""
        fused = self.get_fused_costmap()
        occ = fused >= occ_threshold
        if not np.any(occ):
            return np.inf
        ox = self.grid_x[occ]
        oy = self.grid_y[occ]
        fx0, fx1, fy0, fy1 = footprint_xy
        dx = np.maximum(0.0, np.maximum(fx0 - ox, ox - fx1))
        dy = np.maximum(0.0, np.maximum(fy0 - oy, oy - fy1))
        return float(np.min(np.hypot(dx, dy)))
