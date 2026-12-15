"""Task 5: Ultrasonic distance filtering & collision protection algorithms (A, B, C, D).

STRICT INFORMATION ISOLATION:
  All algorithms consume ONLY `UltrasonicObservation` (sensor_id, timestamp_s,
  range_m, min_range_m, max_range_m, valid, status) — NEVER simulation hit coordinates!
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from sensors.datatypes import SafetyCommand, UltrasonicObservation, UltrasonicStatus


class FilterAlgorithm(str, Enum):
    ALGO_A_NO_FILTER = "ALGO_A_NO_FILTER"
    ALGO_B_DISCARD_NEAR_RISK_CONTROL = "ALGO_B_DISCARD_NEAR_RISK_CONTROL"  # Risk baseline ONLY!
    ALGO_C_SUSPECT_NO_CLEAR = "ALGO_C_SUSPECT_NO_CLEAR"
    ALGO_D_FULL_GUARD = "ALGO_D_FULL_GUARD"


@dataclass
class SensorSafetyConfig:
    sensor_id: str
    direction_tags: Tuple[str, ...] = ("LEFT",)  # LEFT | RIGHT | REAR | FORWARD | YAW_LEFT | YAW_RIGHT
    suspect_self_max_m: float = 0.20    # Research hypothesis, configurable per sensor
    stop_threshold_m: float = 0.30      # Research hypothesis, configurable per sensor
    slowdown_threshold_m: float = 0.70
    recovery_threshold_m: float = 0.45  # Hysteresis release threshold (> stop_threshold_m)
    timeout_s: float = 0.35
    recovery_clear_count: int = 3
    sudden_jump_prev_window_m: float = 0.55
    max_effective_guard_range_m: Optional[float] = None  # Ignore finite echoes >= threshold (e.g. 0.48m E-stop gate)
    enable_slowdown: bool = True  # Allow isolated E-stop channel without slowdown scaling
    muted: bool = False  # Dynamic state-machine mute (e.g. non-walking global ultrasonic mute)
    post_stop_blindzone_latch: bool = False  # Hold latched_stop if close stop transitions straight to OUT_OF_RANGE
    confirm_suspect_frames: int = 3  # Set to 2 for M3/M4 coupled pre-brake + 2nd-frame latch
    suspect_pre_brake_scale: float = 0.30  # Set to 0.15 for M3/M4 strong 1st-frame pre-braking


@dataclass
class _PerSensorState:
    initialized: bool = False
    last_rx_time_s: float = -1.0
    last_trusted_range_m: float = np.inf
    last_trusted_time_s: float = -1.0
    latched_stop: bool = False
    clear_streak: int = 0
    invalid_streak: int = 0
    suspect_streak: int = 0
    has_ever_seen_trusted_clear: bool = False


class UltrasonicSafetyFilter:
    """Implements Algorithms A, B (risk control only), C, and D with per-sensor thresholds."""

    def __init__(
        self,
        algorithm: FilterAlgorithm,
        sensor_configs: Sequence[SensorSafetyConfig],
    ):
        self.algorithm = algorithm
        self.configs: Dict[str, SensorSafetyConfig] = {c.sensor_id: c for c in sensor_configs}
        self.states: Dict[str, _PerSensorState] = {c.sensor_id: _PerSensorState() for c in sensor_configs}

    def reset(self) -> None:
        for sid in self.states:
            self.states[sid] = _PerSensorState()

    def update(
        self,
        now_s: float,
        observations: Sequence[UltrasonicObservation],
        complementary_min_ranges_m: Optional[Dict[str, float]] = None,
    ) -> SafetyCommand:
        """Process strictly isolated UltrasonicObservation list and emit SafetyCommand."""
        obs_map = {o.sensor_id: o for o in observations}
        comp_map = complementary_min_ranges_m or {}

        any_stop = False
        any_latch = False
        min_scale = 1.0
        blocks = {
            "FORWARD": False,
            "BACKWARD": False,
            "LEFT": False,
            "RIGHT": False,
            "YAW_LEFT": False,
            "YAW_RIGHT": False,
        }
        active_ids: list[str] = []
        reasons: list[str] = []

        for sid, cfg in self.configs.items():
            if cfg.muted:
                self.states[sid] = _PerSensorState()
                continue
            st = self.states[sid]
            obs = obs_map.get(sid)
            comp_d = float(comp_map.get(sid, np.inf))

            if obs is not None:
                st.initialized = True
                st.last_rx_time_s = obs.timestamp_s

            timed_out = (not st.initialized) or ((now_s - st.last_rx_time_s) > cfg.timeout_s)

            # Classify current observation strictly from scalar range & valid/status.
            # NOTE: OUT_OF_RANGE is a healthy packet reporting clear space (> max_range_m),
            # distinct from TIMEOUT/DROPOUT/INVALID communication or transducer faults!
            is_healthy_oor = obs is not None and obs.status == UltrasonicStatus.OUT_OF_RANGE
            is_valid_finite = (
                obs is not None
                and obs.valid
                and np.isfinite(obs.range_m)
                and obs.status not in (UltrasonicStatus.TIMEOUT, UltrasonicStatus.INVALID, UltrasonicStatus.DROPOUT)
            )
            is_healthy_reading = is_valid_finite or is_healthy_oor
            r = float(obs.range_m) if is_valid_finite else (float(obs.max_range_m) if is_healthy_oor else np.inf)
            is_suspect_near = is_valid_finite and (
                r < cfg.suspect_self_max_m or obs.status == UltrasonicStatus.SUSPECT_SELF_ECHO
            )

            sensor_stop = False
            sensor_scale = 1.0
            sensor_reason = ""

            if self.algorithm == FilterAlgorithm.ALGO_A_NO_FILTER:
                # Algorithm A: No distance filter; any valid echo <= stop_threshold triggers stop
                if is_valid_finite and r <= cfg.stop_threshold_m:
                    sensor_stop = True
                    sensor_scale = 0.0
                    sensor_reason = f"{sid}:A_stop({r:.2f}m)"

            elif self.algorithm == FilterAlgorithm.ALGO_B_DISCARD_NEAR_RISK_CONTROL:
                # Algorithm B (RISK CONTROL BASELINE ONLY): Discards < suspect_self_max_m as safe!
                if is_valid_finite and (cfg.suspect_self_max_m <= r <= cfg.stop_threshold_m):
                    sensor_stop = True
                    sensor_scale = 0.0
                    sensor_reason = f"{sid}:B_stop({r:.2f}m)"
                # Explicitly ignores r < suspect_self_max_m -> demonstrates collision risk!

            elif self.algorithm == FilterAlgorithm.ALGO_C_SUSPECT_NO_CLEAR:
                # Algorithm C: Mark < suspect_self_max_m as UNTRUSTED; NEVER clear stop/obstacle on suspect or invalid
                if timed_out or not is_healthy_reading:
                    st.invalid_streak += 1
                    st.clear_streak = 0
                    # Do NOT clear existing latched_stop!
                    if st.latched_stop:
                        sensor_stop = True
                        sensor_scale = 0.0
                        sensor_reason = f"{sid}:C_hold_stop_on_invalid"
                elif is_suspect_near:
                    st.suspect_streak += 1
                    st.clear_streak = 0
                    # Trigger/hold stop if already stopped, never verified clear since startup,
                    # or previous trusted reading was approaching within sudden_jump_prev_window_m (e.g. 35cm -> 18cm)
                    if (
                        st.latched_stop
                        or (not st.has_ever_seen_trusted_clear)
                        or (st.last_trusted_range_m <= cfg.sudden_jump_prev_window_m)
                        or (st.suspect_streak >= 3)
                    ):
                        st.latched_stop = True
                        sensor_stop = True
                        sensor_scale = 0.0
                        sensor_reason = f"{sid}:C_suspect_no_clear({r:.2f}m)"
                else:
                    # Trusted valid reading >= suspect_self_max_m
                    st.invalid_streak = 0
                    st.suspect_streak = 0
                    st.last_trusted_range_m = r
                    st.last_trusted_time_s = now_s
                    if r <= cfg.stop_threshold_m:
                        st.latched_stop = True
                        st.clear_streak = 0
                        sensor_stop = True
                        sensor_scale = 0.0
                        sensor_reason = f"{sid}:C_stop({r:.2f}m)"
                    elif r >= cfg.recovery_threshold_m:
                        st.has_ever_seen_trusted_clear = True
                        st.clear_streak += 1
                        if st.latched_stop and st.clear_streak >= 1:
                            st.latched_stop = False
                    else:
                        # In hysteresis band (stop < r < recovery)
                        st.clear_streak = 0
                        if st.latched_stop:
                            sensor_stop = True
                            sensor_scale = 0.0
                            sensor_reason = f"{sid}:C_hysteresis_hold({r:.2f}m)"

            elif self.algorithm == FilterAlgorithm.ALGO_D_FULL_GUARD:
                # Algorithm D: Advance slowdown + stop latch + recovery hysteresis + timeout + complementary fusion
                if comp_d <= cfg.stop_threshold_m:
                    st.latched_stop = True
                    st.clear_streak = 0
                    sensor_stop = True
                    sensor_scale = 0.0
                    sensor_reason = f"{sid}:D_comp_stop({comp_d:.2f}m)"
                elif timed_out or not is_healthy_reading:
                    st.invalid_streak += 1
                    st.clear_streak = 0
                    if st.latched_stop or timed_out or st.invalid_streak >= 2:
                        st.latched_stop = True
                        sensor_stop = True
                        sensor_scale = 0.0
                        sensor_reason = f"{sid}:D_timeout_or_invalid"
                    else:
                        sensor_scale = min(sensor_scale, 0.35)
                        sensor_reason = f"{sid}:D_dropout_slowdown"
                elif is_suspect_near:
                    st.suspect_streak += 1
                    st.invalid_streak = 0
                    st.clear_streak = 0
                    # Conservative latch if stopped, startup-close, sudden drop (35->18cm),
                    # or sustained suspect echo (>=2 frames without complementary clear)
                    if (
                        st.latched_stop
                        or (not st.has_ever_seen_trusted_clear)
                        or (st.last_trusted_range_m <= cfg.sudden_jump_prev_window_m)
                        or (st.suspect_streak >= 2 and comp_d < cfg.slowdown_threshold_m)
                        or (st.suspect_streak >= cfg.confirm_suspect_frames)
                    ):
                        st.latched_stop = True
                        sensor_stop = True
                        sensor_scale = 0.0
                        sensor_reason = f"{sid}:D_suspect_latch({r:.2f}m)"
                    else:
                        # Single transient suspect spike while far from obstacle: strong pre-brake, NEVER clear
                        sensor_scale = min(sensor_scale, cfg.suspect_pre_brake_scale)
                        sensor_reason = f"{sid}:D_suspect_prebrake({r:.2f}m,scale={cfg.suspect_pre_brake_scale:.2f})"
                else:
                    # Trusted valid reading >= suspect_self_max_m OR healthy OUT_OF_RANGE
                    st.invalid_streak = 0
                    st.suspect_streak = 0
                    was_close_before_oor = (
                        not np.isfinite(st.last_trusted_range_m)
                        or st.last_trusted_range_m <= cfg.stop_threshold_m
                    )
                    oor_blindzone_risk = (
                        cfg.post_stop_blindzone_latch
                        and is_healthy_oor
                        and st.latched_stop
                        and was_close_before_oor
                    )
                    if not oor_blindzone_risk:
                        st.last_trusted_range_m = r
                        st.last_trusted_time_s = now_s

                    r_guard = (
                        np.inf
                        if (is_valid_finite and cfg.max_effective_guard_range_m is not None and r >= cfg.max_effective_guard_range_m)
                        else r
                    )
                    eff_r = min(r_guard, comp_d)
                    raw_eff_r = min(r, comp_d)
                    if oor_blindzone_risk:
                        st.clear_streak = 0
                        sensor_stop = True
                        sensor_scale = 0.0
                        sensor_reason = f"{sid}:D_blindzone_oor_hold"
                    elif eff_r <= cfg.stop_threshold_m:
                        st.latched_stop = True
                        st.clear_streak = 0
                        sensor_stop = True
                        sensor_scale = 0.0
                        sensor_reason = f"{sid}:D_stop({eff_r:.2f}m)"
                    elif st.latched_stop:
                        if raw_eff_r >= cfg.recovery_threshold_m:
                            st.has_ever_seen_trusted_clear = True
                            st.clear_streak += 1
                            if st.clear_streak >= cfg.recovery_clear_count:
                                st.latched_stop = False
                                sensor_scale = 0.5  # gentle resume after latch release
                            else:
                                sensor_stop = True
                                sensor_scale = 0.0
                                sensor_reason = f"{sid}:D_latch_recovering({st.clear_streak}/{cfg.recovery_clear_count})"
                        else:
                            st.clear_streak = 0
                            sensor_stop = True
                            sensor_scale = 0.0
                            sensor_reason = f"{sid}:D_latch_hold({raw_eff_r:.2f}m)"
                    else:
                        if raw_eff_r >= cfg.recovery_threshold_m:
                            st.has_ever_seen_trusted_clear = True
                        if cfg.enable_slowdown and eff_r < cfg.slowdown_threshold_m:
                            span = max(1e-3, cfg.slowdown_threshold_m - cfg.stop_threshold_m)
                            sensor_scale = float(np.clip((eff_r - cfg.stop_threshold_m) / span, 0.0, 1.0))
                            sensor_reason = f"{sid}:D_slowdown({eff_r:.2f}m,scale={sensor_scale:.2f})"

            if sensor_stop or sensor_scale < 1.0:
                active_ids.append(sid)
                if sensor_reason:
                    reasons.append(sensor_reason)
            if sensor_stop:
                any_stop = True
                for tag in cfg.direction_tags:
                    t_norm = "BACKWARD" if tag == "REAR" else tag
                    if t_norm in blocks:
                        blocks[t_norm] = True
            if st.latched_stop:
                any_latch = True
            min_scale = min(min_scale, sensor_scale)

        return SafetyCommand(
            timestamp_s=float(now_s),
            estop_or_stop=any_stop,
            latched_stop=any_latch,
            slowdown_scale=0.0 if any_stop else float(min_scale),
            block_forward=blocks["FORWARD"],
            block_backward=blocks["BACKWARD"],
            block_left=blocks["LEFT"],
            block_right=blocks["RIGHT"],
            block_yaw_left=blocks["YAW_LEFT"],
            block_yaw_right=blocks["YAW_RIGHT"],
            reason="; ".join(reasons),
            active_sensor_ids=active_ids,
        )
