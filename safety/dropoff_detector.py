"""TOFSense-M S multi-zone cliff / drop-off detector & obstacle/ground separator.

Key M5 engineering invariants:
  - Strict physical isolation: consumes ONLY `TofMatrixObservation` + on-board IMU (roll, pitch).
    NEVER reads MuJoCo hit types or ground-truth obstacle/glass labels!
  - Distinguishes true cliff drops (>= 0.10-0.15 m) from:
      1) Continuous 5-10 deg traversable downslopes (slope-continuity + -12 deg margin),
      2) +/-8 deg gait roll/pitch sway (gravity-level IMU attitude compensation),
      3) 100 klx sunlight >= 1.20 m natural invalid upper pixels (Criterion B checks whether
         a pixel's theoretical <=12 deg downslope ground slant was strictly < max_range - 0.15 m).
  - Couples with M3/M4 braking: triggers `0.15x` strong pre-brake on Frame 1 (`dropoff_prebrake`)
    and hard directional E-stop + latch on Frame `confirm_frames` (default 2).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from sensors.datatypes import SafetyCommand, TofMatrixObservation, TofZoneStatus


@dataclass
class DropOffDetectorConfig:
    standing_base_z_m: float = 0.5003
    step_drop_threshold_m: float = 0.105        # Vertical drop threshold to flag real step/cliff
    max_traversable_slope_deg: float = 12.0     # Up to +-12 deg continuous ramp stays traversable
    inter_row_jump_slope_min: float = 0.34      # Min |dz/ds| slope jump across consecutive rows (> tan(18.8 deg))
    sunlight_void_margin_m: float = 0.15        # Conservative margin below sensor max_range_m (e.g. 1.20 - 0.15 = 1.05 m)
    min_trigger_zones: int = 2                  # Require >=2 cliff pixels per sensor frame to avoid single-pixel noise
    confirm_frames: int = 2                     # Frame 1 pre-brake (0.15x), Frame 2 hard E-stop latch
    prebrake_scale: float = 0.15
    latch_hold_s: float = 0.60
    obstacle_min_z_m: float = 0.095             # Height above local ground plane (immune to <=10 deg ramp crest hinges, catches >=15cm curbs)
    obstacle_max_z_m: float = 0.90              # Below overhead door lintels / above RTK crown
    robot_foot_box_xy: Tuple[float, float, float, float] = (-0.50, 0.38, -0.25, 0.25)


@dataclass
class DropOffDetectionResult:
    safety_cmd: SafetyCommand
    cliff_points_base: np.ndarray               # (M, 2) float64
    obstacle_points_base: np.ndarray            # (K, 2) float64
    cliff_detected_raw: bool
    criterion_a_hits: int
    criterion_b_hits: int
    triggered_sensors: List[str] = field(default_factory=list)


def _is_self_leg_or_body_point(pb: np.ndarray) -> bool:
    """Reject ToF hits inside B2's swept-leg envelope (purely base_link geometric self-filter)."""
    return (-0.72 <= float(pb[0]) <= 0.50) and (abs(float(pb[1])) <= 0.32) and (float(pb[2]) < 0.16)


def _direction_tags_for_yaw(yaw_deg: float) -> Tuple[str, ...]:
    """Map ToF sensor mount yaw to directional motion blocks."""
    y_rad = np.deg2rad(yaw_deg)
    cx, cy = float(np.cos(y_rad)), float(np.sin(y_rad))
    tags: List[str] = []
    if cx > 0.35:
        tags.append("FORWARD")
    elif cx < -0.35:
        tags.append("BACKWARD")
    if cy > 0.35:
        tags.append("LEFT")
        tags.append("YAW_LEFT")
    elif cy < -0.35:
        tags.append("RIGHT")
        tags.append("YAW_RIGHT")
    return tuple(tags) or ("FORWARD",)


def count_criterion_b_effective_rows(
    mount_z_m: float,
    standing_base_z_m: float,
    pitch_up_deg: float,
    rows: int = 8,
    v_fov_deg: float = 45.0,
    max_range_m: float = 1.20,
    margin_m: float = 0.15,
    sway_pitch_up_deg: float = 0.0,
    max_slope_deg: float = 12.0,
) -> Tuple[int, float]:
    """Analytical count of TOFSense rows whose <=12 deg downslope ground slant is < max_range - margin.

    Returns:
      (effective_rows, min_ground_dx_m_from_sensor)
    """
    h_world = float(standing_base_z_m) + float(mount_z_m)
    eff_pitch_up = float(pitch_up_deg) + float(sway_pitch_up_deg)
    dv = float(v_fov_deg) / int(rows)
    eff_cap = float(max_range_m) - float(margin_m)
    count = 0
    min_dx = np.inf

    for r in range(int(rows)):
        el_local = 0.5 * float(v_fov_deg) - (r + 0.5) * dv
        el_world = eff_pitch_up + el_local  # negative = downward
        if el_world >= -0.5:
            continue
        dep_deg = -el_world
        min_dx = min(min_dx, h_world / float(np.tan(np.deg2rad(dep_deg))))
        if dep_deg <= max_slope_deg + 1.0:
            continue
        d_12 = h_world * float(np.cos(np.deg2rad(max_slope_deg))) / float(np.sin(np.deg2rad(dep_deg - max_slope_deg)))
        if d_12 < eff_cap:
            count += 1
    return count, (float(min_dx) if np.isfinite(min_dx) else 9.99)


class DropOffDetector:
    """Multi-zone TOFSense-M S elevation discontinuity & void cliff detector."""

    def __init__(self, cfg: Optional[DropOffDetectorConfig] = None):
        self.cfg = cfg or DropOffDetectorConfig()
        self._confirm_streaks: Dict[str, int] = {}
        self._latch_until_s: Dict[str, float] = {}
        self._last_blocks: Dict[str, Tuple[str, ...]] = {}

    def reset(self) -> None:
        self._confirm_streaks.clear()
        self._latch_until_s.clear()
        self._last_blocks.clear()

    def update(
        self,
        now_s: float,
        observations: Sequence[TofMatrixObservation],
        imu_roll_deg: float = 0.0,
        imu_pitch_deg: float = 0.0,
        base_z_m: Optional[float] = None,
    ) -> DropOffDetectionResult:
        """Analyze ToF matrix frames for drop-offs and extract solid obstacles vs cliff edges."""
        # R_level maps a vector in base_link into gravity-level frame (yaw kept along base +X/+Y).
        R_level = Rotation.from_euler("xy", [imu_roll_deg, imu_pitch_deg], degrees=True).as_matrix()
        z_offset = float(base_z_m) if base_z_m is not None else float(self.cfg.standing_base_z_m)

        tan_slope_max = float(np.tan(np.deg2rad(self.cfg.max_traversable_slope_deg)))
        fx0, fx1, fy0, fy1 = self.cfg.robot_foot_box_xy

        cliff_pts: List[List[float]] = []
        obs_pts: List[List[float]] = []
        crit_a_total = 0
        crit_b_total = 0
        trig_sensors: List[str] = []

        blocks = {k: False for k in ("FORWARD", "BACKWARD", "LEFT", "RIGHT", "YAW_LEFT", "YAW_RIGHT")}
        any_estop = False
        any_latch = False
        min_scale = 1.0
        reasons: List[str] = []

        for obs in observations:
            sid = obs.sensor_id
            tags = _direction_tags_for_yaw(float(obs.mount_rpy_deg[2]))
            self._last_blocks[sid] = tags

            orig_g = R_level @ obs.mount_xyz_m + np.array([0.0, 0.0, z_offset], dtype=np.float64)
            dirs_g = (R_level @ obs.zone_dirs_base.reshape(-1, 3).T).T.reshape(obs.rows, obs.cols, 3)

            # Collect gravity-level hits for all valid zones
            pts_b = obs.mount_xyz_m[None, None, :] + obs.ranges_m[:, :, None] * obs.zone_dirs_base
            pts_g = orig_g[None, None, :] + obs.ranges_m[:, :, None] * dirs_g

            # Foot-anchor lower guard: even if all near pixels already fell into a -0.15m lower step,
            # ground at the robot's support edge along sensor yaw cannot validly start lower than foot level (-0.055m tol).
            yaw_rad_s = float(np.deg2rad(obs.mount_rpy_deg[2]))
            foot_edge_b = np.array(
                [0.33 * np.cos(yaw_rad_s), 0.20 * np.sin(yaw_rad_s), -z_offset],
                dtype=np.float64,
            )
            z_foot_edge = min(0.0, float((R_level @ foot_edge_b)[2] + z_offset))

            # Estimate near-field reference ground plane z(s) from bottom-half low pixels (handles driving ON 10° slope!)
            near_s: List[float] = []
            near_z: List[float] = []
            for r in range(obs.rows):
                for c in range(obs.cols):
                    if not obs.valid_mask[r, c]:
                        continue
                    pb = pts_b[r, c]
                    # Crop out inside-foot/swept-leg returns cleanly in base_link
                    if _is_self_leg_or_body_point(pb):
                        continue
                    pg = pts_g[r, c]
                    s_hor = float(np.hypot(pg[0] - orig_g[0], pg[1] - orig_g[1]))
                    if pg[2] >= self.cfg.obstacle_min_z_m and pg[2] <= self.cfg.obstacle_max_z_m:
                        obs_pts.append([float(pb[0]), float(pb[1])])
                    elif r >= obs.rows // 2 and (z_foot_edge - 0.135) <= pg[2] < 0.25 and s_hor <= 0.95:
                        near_s.append(s_hor)
                        near_z.append(float(pg[2]))

            # Fit bounded slope z_ref(s) = z_intercept + slope_ref * s (if >=2 near floor samples exist);
            # otherwise fall back to z_foot_edge flat reference so an immediate cliff under nose still triggers.
            if len(near_s) >= 2 and (max(near_s) - min(near_s)) > 0.06:
                s_arr = np.asarray(near_s, dtype=np.float64)
                z_arr = np.asarray(near_z, dtype=np.float64)
                z_upper = float(np.percentile(z_arr, 75))
                keep = z_arr >= (z_upper - 0.06)
                if int(np.sum(keep)) >= 2 and (s_arr[keep].max() - s_arr[keep].min()) > 0.05:
                    coef = np.polyfit(s_arr[keep], z_arr[keep], 1)
                    slope_ref = float(np.clip(coef[0], -tan_slope_max, tan_slope_max))
                    z0_ref = float(np.median(z_arr[keep] - slope_ref * s_arr[keep]))
                else:
                    slope_ref = 0.0
                    z0_ref = max(z_foot_edge - 0.05, min(0.05, float(np.median(z_arr))))
            elif len(near_s) == 1:
                slope_ref = 0.0
                z0_ref = max(z_foot_edge - 0.05, min(0.05, float(near_z[0])))
            else:
                slope_ref = 0.0
                z0_ref = z_foot_edge

            def z_pred_at_s(s_val: float) -> float:
                return max(z0_ref + slope_ref * s_val, z_foot_edge - 0.045 - tan_slope_max * max(0.0, s_val - 0.10))

            sensor_crit_a = 0
            sensor_crit_b = 0
            sensor_cliff_pts: List[List[float]] = []

            eff_cap = float(obs.max_range_m) - float(self.cfg.sunlight_void_margin_m)
            # 2. Scan column by column from near (bottom row r=rows-1) to far (top row r=0)
            for c in range(obs.cols):
                prev_valid_s: Optional[float] = None
                prev_valid_z: Optional[float] = None
                for r in range(obs.rows - 1, -1, -1):
                    dg = dirs_g[r, c]
                    st_val = obs.zone_statuses[r, c]
                    if obs.valid_mask[r, c]:
                        pg = pts_g[r, c]
                        pb = pts_b[r, c]
                        if _is_self_leg_or_body_point(pb):
                            continue
                        s_hor = float(np.hypot(pg[0] - orig_g[0], pg[1] - orig_g[1]))
                        z_g = float(pg[2])
                        if z_g >= self.cfg.obstacle_min_z_m:
                            # Positive obstacle blocks column continuity above; stop downward drop scan on wall
                            break

                        z_exp = z_pred_at_s(s_hor)
                        # Allowed extra slope tolerance at distance beyond standing foot box
                        dx_foot = max(0.0, fx0 - pg[0], pg[0] - fx1)
                        dy_foot = max(0.0, fy0 - pg[1], pg[1] - fy1)
                        s_out = float(np.hypot(dx_foot, dy_foot))
                        drop_below_pred = z_exp - z_g
                        # Check smooth continuous ramp allowance (if local inter-row slope is shallow <=14 deg, allow)
                        local_steep = True
                        if prev_valid_s is not None and prev_valid_z is not None:
                            ds = s_hor - prev_valid_s
                            dz = z_g - prev_valid_z
                            if ds > 0.03 and (-dz / ds) < self.cfg.inter_row_jump_slope_min:
                                local_steep = False
                        # When consecutive rows exhibit a sharp negative elevation jump (>= step_drop_threshold_m
                        # AND local_steep > tan(18.8°)), trigger immediately; apply slope tolerance only if no prior row.
                        if prev_valid_s is not None and local_steep:
                            tol = 0.0
                        elif prev_valid_s is not None:
                            tol = tan_slope_max * (0.25 * s_out)
                        else:
                            # Isolated first valid row: allow continuous <=12 deg downslope starting just ahead of chest
                            tol = tan_slope_max * max(0.0, s_hor - 0.10)
                        if drop_below_pred >= (self.cfg.step_drop_threshold_m + tol) and (
                            local_steep or prev_valid_s is None
                        ):
                            sensor_crit_a += 1
                            edge_s = prev_valid_s if prev_valid_s is not None else s_hor
                            scale_edge = edge_s / max(float(np.hypot(dg[0], dg[1])), 1e-6)
                            p_edge = obs.mount_xyz_m + scale_edge * obs.zone_dirs_base[r, c]
                            sensor_cliff_pts.append([float(p_edge[0]), float(p_edge[1])])
                        prev_valid_s = s_hor
                        prev_valid_z = z_g
                    elif st_val in (TofZoneStatus.SUNLIGHT_OUT_OF_RANGE.value, TofZoneStatus.INVALID_NO_TARGET.value):
                        # Criterion B: Only trigger deep void if a 12-deg downslope below reference WOULD hit < eff_cap!
                        hor_len = float(np.hypot(dg[0], dg[1]))
                        vz = float(dg[2])
                        if vz >= -0.05 or hor_len <= 1e-4:
                            continue
                        # Solve orig_z + d * vz = z0_ref + (slope_ref_eff) * (d * hor_len)
                        # Conservative allowable ground slope: min(slope_ref, -tan(12 deg))? No, relative to local plane allow extra -tan(12 deg)
                        # specifically z_ground_min(s) = z_pred(s) - tan(max_slope_eff)*s if flat ref, or -tan(12 deg) total if slope_ref>=0
                        eff_slope = min(slope_ref, -tan_slope_max) if slope_ref < 0.0 else -tan_slope_max
                        denom = (-vz) + eff_slope * hor_len
                        if denom <= 0.02:
                            continue
                        height_above_ref = float(orig_g[2]) - z0_ref
                        d_slope12 = height_above_ref / denom
                        if 0.05 < d_slope12 < eff_cap:
                            # Ray still hasn't hit ground at eff_cap (1.05m) / max_range (1.20m)! Check depth drop at max_range
                            d_check = float(obs.max_range_m)
                            z_at_cap = float(orig_g[2]) + d_check * vz
                            s_at_cap = d_check * hor_len
                            if (z_pred_at_s(s_at_cap) - tan_slope_max * (0.20 * s_at_cap) - z_at_cap) >= self.cfg.step_drop_threshold_m:
                                sensor_crit_b += 1
                                s_hit = min(s_at_cap, d_slope12 * hor_len)
                                p_edge = obs.mount_xyz_m + (s_hit / max(hor_len, 1e-6)) * obs.zone_dirs_base[r, c]
                                sensor_cliff_pts.append([float(p_edge[0]), float(p_edge[1])])

            crit_a_total += sensor_crit_a
            crit_b_total += sensor_crit_b
            sensor_hit = (sensor_crit_a + sensor_crit_b) >= self.cfg.min_trigger_zones
            if sensor_hit:
                cliff_pts.extend(sensor_cliff_pts)
                trig_sensors.append(sid)
                self._confirm_streaks[sid] = self._confirm_streaks.get(sid, 0) + 1
                streak = self._confirm_streaks[sid]
                if streak >= self.cfg.confirm_frames:
                    any_estop = True
                    any_latch = True
                    self._latch_until_s[sid] = now_s + self.cfg.latch_hold_s
                    for t in tags:
                        blocks[t] = True
                    reasons.append(f"CLIFF_STOP({sid}:A={sensor_crit_a},B={sensor_crit_b})")
                else:
                    min_scale = min(min_scale, self.cfg.prebrake_scale)
                    reasons.append(f"dropoff_prebrake({sid}:A={sensor_crit_a},B={sensor_crit_b})")
            else:
                self._confirm_streaks[sid] = 0
                if now_s <= self._latch_until_s.get(sid, -1.0):
                    any_estop = True
                    any_latch = True
                    for t in tags:
                        blocks[t] = True
                    reasons.append(f"CLIFF_LATCH({sid})")

        scmd = SafetyCommand(
            timestamp_s=now_s,
            estop_or_stop=any_estop,
            latched_stop=any_latch,
            slowdown_scale=0.0 if any_estop else min_scale,
            block_forward=blocks["FORWARD"],
            block_backward=blocks["BACKWARD"],
            block_left=blocks["LEFT"],
            block_right=blocks["RIGHT"],
            block_yaw_left=blocks["YAW_LEFT"],
            block_yaw_right=blocks["YAW_RIGHT"],
            reason="; ".join(reasons),
            active_sensor_ids=trig_sensors,
        )
        return DropOffDetectionResult(
            safety_cmd=scmd,
            cliff_points_base=np.asarray(cliff_pts, dtype=np.float64).reshape(-1, 2),
            obstacle_points_base=np.asarray(obs_pts, dtype=np.float64).reshape(-1, 2),
            cliff_detected_raw=bool((crit_a_total + crit_b_total) >= self.cfg.min_trigger_zones),
            criterion_a_hits=crit_a_total,
            criterion_b_hits=crit_b_total,
            triggered_sensors=trig_sensors,
        )
