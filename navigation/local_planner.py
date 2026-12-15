"""Simplified DWA-style local planner + directional velocity guard (standalone simulation module).

NOTE (Section 18): This is an independent simplified local planner for reproducible sensor suite
comparison (S0-S5). It does NOT claim equivalence to the company's production navigation software.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

from navigation.local_costmap import LayeredLocalCostmap
from sensors.datatypes import SafetyCommand


class SimplifiedLocalPlanner:
    """Sampling local velocity planner consuming ONLY fused layered costmap + SafetyCommand."""

    def __init__(
        self,
        footprint_xy: Tuple[float, float, float, float] = (-0.70, 0.50, -0.32, 0.32),
        safety_margin_m: float = 0.15,
        horizon_s: float = 0.90,
        max_fwd_mps: float = 0.80,
        max_reverse_mps: float = 0.40,
        max_lat_mps: float = 0.40,
        max_wz_rads: float = 0.60,
        pre_brake_threshold: float = 0.20,
    ):
        self.footprint_xy = footprint_xy
        self.safety_margin_m = float(safety_margin_m)
        self.horizon_s = float(horizon_s)
        self.max_fwd_mps = float(max_fwd_mps)
        self.max_reverse_mps = float(max_reverse_mps)
        self.max_lat_mps = float(max_lat_mps)
        self.max_wz_rads = float(max_wz_rads)
        self.pre_brake_threshold = float(pre_brake_threshold)
        self._detour_sign = 0  # Persistent +1 (left) or -1 (right) detour commitment to avoid local minima
        self._last_cmd: Tuple[float, float, float] = (0.0, 0.0, 0.0)

    def _footprint_cost(
        self,
        costmap: LayeredLocalCostmap,
        dx: float,
        dy: float,
        dyaw: float,
    ) -> float:
        """Check minimum clearance of shifted/rotated robot footprint on fused costmap."""
        fused = costmap.get_fused_costmap()
        occ = fused >= 0.50
        if not np.any(occ):
            return 3.0
        ox = costmap.grid_x[occ]
        oy = costmap.grid_y[occ]
        # Transform occupied points into predicted robot frame at (dx, dy, dyaw)
        c, s = np.cos(-dyaw), np.sin(-dyaw)
        rx = c * (ox - dx) - s * (oy - dy)
        ry = s * (ox - dx) + c * (oy - dy)
        fx0, fx1, fy0, fy1 = self.footprint_xy
        ddx = np.maximum(0.0, np.maximum(fx0 - rx, rx - fx1))
        ddy = np.maximum(0.0, np.maximum(fy0 - ry, ry - fy1))
        return float(np.min(np.hypot(ddx, ddy)))

    def compute_velocity(
        self,
        goal_rel_base_xy: np.ndarray,
        preferred_cmd: Tuple[float, float, float],
        costmap: LayeredLocalCostmap,
        safety_cmd: SafetyCommand,
        allow_active_bypass: bool = True,
    ) -> Tuple[float, float, float]:
        """Select safe (vx, vy, wz) command honoring directional safety limits and costmap clearance."""
        pvx, pvy, pwz = preferred_cmd

        # Apply directional safety blocks from UltrasonicSafetyFilter (Algo D)
        def is_blocked(vx: float, vy: float, wz: float) -> bool:
            if safety_cmd.block_forward and vx > 0.02:
                return True
            if safety_cmd.block_backward and vx < -0.02:
                return True
            if safety_cmd.block_left and vy > 0.02:
                return True
            if safety_cmd.block_right and vy < -0.02:
                return True
            if safety_cmd.block_yaw_left and wz > 0.05:
                return True
            if safety_cmd.block_yaw_right and wz < -0.05:
                return True
            return False

        if not allow_active_bypass:
            # Pure guard mode: follow preferred_cmd if not blocked by EITHER safety_cmd OR layered costmap!
            if is_blocked(pvx, pvy, pwz) or safety_cmd.estop_or_stop:
                return (0.0, 0.0, 0.0)
            sc = safety_cmd.slowdown_scale
            svx, svy, swz = pvx * sc, pvy * sc, pwz * sc
            clr_mid = self._footprint_cost(costmap, svx * 0.45 * self.horizon_s, svy * 0.45 * self.horizon_s, swz * 0.45 * self.horizon_s)
            clr_end = self._footprint_cost(costmap, svx * 0.85 * self.horizon_s, svy * 0.85 * self.horizon_s, swz * 0.85 * self.horizon_s)
            if min(clr_mid, clr_end) < self.safety_margin_m:
                return (0.0, 0.0, 0.0)
            return (svx, svy, swz)

        goal_dist_now = float(np.linalg.norm(goal_rel_base_xy))
        clr_now = self._footprint_cost(costmap, 0.0, 0.0, 0.0)

        # Detect whether direct straight-ahead path toward goal is blocked within lookahead window
        goal_dir = goal_rel_base_xy / max(goal_dist_now, 1e-6)
        step1 = min(0.24, 0.45 * goal_dist_now)
        step2 = min(0.55, 0.75 * goal_dist_now)
        step3 = min(0.80, 0.90 * goal_dist_now)
        clr_ahead_near = self._footprint_cost(costmap, step1 * goal_dir[0], step1 * goal_dir[1], 0.0)
        clr_ahead_mid = self._footprint_cost(costmap, step2 * goal_dir[0], step2 * goal_dir[1], 0.0)
        clr_ahead_far = self._footprint_cost(costmap, step3 * goal_dir[0], step3 * goal_dir[1], 0.0)
        clr_ahead = min(clr_ahead_near, clr_ahead_mid, clr_ahead_far)
        enter_detour = clr_ahead < self.safety_margin_m + 0.14
        stay_detour = (self._detour_sign != 0) and (clr_ahead < self.safety_margin_m + 0.18)
        ahead_blocked = goal_dist_now > 0.35 and (
            enter_detour
            or stay_detour
            or (safety_cmd.block_forward and goal_dir[0] > 0.4)
            or (safety_cmd.block_backward and goal_dir[0] < -0.4)
        )

        # Evaluate local tangent subgoal if blocked straight ahead
        perp_left = np.array([-goal_dir[1], goal_dir[0]])
        eff_target_dir = goal_dir.copy()
        if ahead_blocked:
            # Probe pure lateral clearance; keep initial _detour_sign commitment unless hard safety-blocked
            left_probe = self._footprint_cost(costmap, 0.40 * perp_left[0], 0.40 * perp_left[1], 0.0)
            right_probe = self._footprint_cost(costmap, -0.40 * perp_left[0], -0.40 * perp_left[1], 0.0)
            left_blocked = safety_cmd.block_left or left_probe < self.safety_margin_m
            right_blocked = safety_cmd.block_right or right_probe < self.safety_margin_m

            pref_lat = float(np.dot(np.array([pvx, pvy]), perp_left))
            need_pick = (
                self._detour_sign == 0
                or (self._detour_sign > 0 and safety_cmd.block_left and not right_blocked)
                or (self._detour_sign < 0 and safety_cmd.block_right and not left_blocked)
            )
            if need_pick:
                if left_blocked and not right_blocked:
                    self._detour_sign = -1
                elif right_blocked and not left_blocked:
                    self._detour_sign = +1
                else:
                    score_l = left_probe + 0.25 * (1.0 if pref_lat > 0.03 else 0.0)
                    score_r = right_probe + 0.25 * (1.0 if pref_lat < -0.03 else 0.0)
                    self._detour_sign = +1 if score_l >= score_r else -1

            # Point tangent subgoal sideways + forward to round obstacle edge cleanly
            tangent = self._detour_sign * perp_left
            eff_target_dir = 0.32 * goal_dir + 0.95 * tangent
            eff_target_dir = eff_target_dir / max(np.linalg.norm(eff_target_dir), 1e-6)
        else:
            self._detour_sign = 0

        # Sample candidate velocities around preferred_cmd + goal-directed + lateral/diagonal bypass maneuvers
        candidates = [
            (0.0, 0.0, 0.0),
            (pvx, pvy, pwz),
            (pvx * 0.6, pvy * 0.6, pwz * 0.6),
            (0.35 * goal_dir[0], 0.35 * goal_dir[1], 0.0),
            (0.35 * eff_target_dir[0], 0.35 * eff_target_dir[1], 0.0),
            (0.32, 0.0, 0.0),
            (-0.32, 0.0, 0.0),
            (0.25, 0.30, 0.0),
            (0.25, -0.30, 0.0),
            (-0.25, 0.30, 0.0),
            (-0.25, -0.30, 0.0),
            (0.10, 0.35, 0.0),
            (0.10, -0.35, 0.0),
            (-0.10, 0.35, 0.0),
            (-0.10, -0.35, 0.0),
            (0.0, 0.38, 0.0),
            (0.0, -0.38, 0.0),
            (0.0, 0.22, 0.0),
            (0.0, -0.22, 0.0),
            (0.12, 0.22, 0.0),
            (0.12, -0.22, 0.0),
            (-0.12, 0.22, 0.0),
            (-0.12, -0.22, 0.0),
            (0.18, 0.12, 0.0),
            (0.18, -0.12, 0.0),
            (0.0, 0.12, 0.0),
            (0.0, -0.12, 0.0),
            (-0.18, 0.12, 0.0),
            (-0.18, -0.12, 0.0),
            (0.0, 0.0, 0.45),
            (0.0, 0.0, -0.45),
        ]

        best_cmd = (0.0, 0.0, 0.0)
        best_score = -1e9

        for vx, vy, wz in candidates:
            vx = float(np.clip(vx, -self.max_reverse_mps, self.max_fwd_mps))
            vy = float(np.clip(vy, -self.max_lat_mps, self.max_lat_mps))
            wz = float(np.clip(wz, -self.max_wz_rads, self.max_wz_rads))
            if is_blocked(vx, vy, wz):
                continue

            reason_txt = safety_cmd.reason or ""
            is_prebrake = ("D_suspect_prebrake" in reason_txt) or ("dropoff_prebrake" in reason_txt)
            if safety_cmd.estop_or_stop:
                # During an active E-stop, only permit low-speed escape strictly away from danger
                svx, svy, swz = vx * 0.45, vy * 0.45, wz * 0.45
            elif is_prebrake:
                # Coupled Frame-1 strong pre-brake (<0.20m suspect): throttle ALL axes literally!
                sc = float(safety_cmd.slowdown_scale)
                svx, svy, swz = vx * sc, vy * sc, wz * sc
            elif safety_cmd.slowdown_scale < 0.99:
                # Forward patrol deceleration band (0.8-1.2m): cap approach speed +X toward obstacle
                # WITHOUT stifling clean lateral bypass maneuvers!
                sc = float(safety_cmd.slowdown_scale)
                svx = vx * sc if vx > 0.02 else vx
                svy, swz = vy, wz
            else:
                svx, svy, swz = vx, vy, wz
            if (vx, vy, wz) == (0.0, 0.0, 0.0):
                svx = svy = swz = 0.0

            # Predict 2 intermediate rollout steps over horizon_s
            clr_mid = self._footprint_cost(costmap, svx * 0.5 * self.horizon_s, svy * 0.5 * self.horizon_s, swz * 0.5 * self.horizon_s)
            clr_end = self._footprint_cost(costmap, svx * self.horizon_s, svy * self.horizon_s, swz * self.horizon_s)
            min_clr = min(clr_mid, clr_end)

            if svx != 0.0 or svy != 0.0 or swz != 0.0:
                pinch_escape_ok = (
                    (not safety_cmd.block_forward)
                    and (not safety_cmd.block_backward)
                    and (not is_prebrake)
                    and (clr_end >= clr_now)
                    and (min_clr >= self.safety_margin_m)
                )
                if safety_cmd.estop_or_stop and (not pinch_escape_ok) and clr_end <= clr_now + 0.02:
                    continue
                if min_clr < self.safety_margin_m:
                    if not (clr_now < self.safety_margin_m and clr_end > clr_now + 0.03 and min_clr >= clr_now - 0.01):
                        continue

            v_vec = np.array([svx, svy])
            target_align = float(np.dot(v_vec, eff_target_dir))
            goal_prog = goal_dist_now - float(np.linalg.norm(goal_rel_base_xy - v_vec * self.horizon_s))
            progress = 0.70 * target_align + 0.40 * goal_prog / max(self.horizon_s, 1e-3)
            clr_bonus = min(0.6, min_clr)
            cmd_dev = np.hypot(svx - pvx, svy - pvy) + 0.3 * abs(swz - pwz)
            inertia = float(np.dot(v_vec, np.array([self._last_cmd[0], self._last_cmd[1]])))
            stagnation_pen = 0.75 if (svx == 0.0 and svy == 0.0 and goal_dist_now > 0.35) else 0.0
            score = 2.8 * progress + 0.7 * clr_bonus + 0.5 * inertia - 0.15 * cmd_dev - stagnation_pen
            if score > best_score:
                best_score = score
                best_cmd = (float(svx), float(svy), float(swz))

        self._last_cmd = best_cmd
        return best_cmd
