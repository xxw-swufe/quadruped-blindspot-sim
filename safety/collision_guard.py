"""Task 6: Perception latency, multi-sensor trigger scheduling, rotational corner speed & braking distance."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np


@dataclass
class BrakingModelAssumptions:
    """Explicitly tagged braking deceleration model (ASSUMED until real hardware braking measured)."""

    model_tag: str = "ASSUMED_BRAKING_MODEL"
    decel_mps2: float = 2.5           # Assumed effective deceleration (sensitivity: 1.5 / 2.5 / 4.0)
    actuator_deadtime_s: float = 0.04 # Control interface -> torque response delay
    safety_margin_m: float = 0.10     # Extra physical safety margin


def compute_corner_and_leg_approach_speed(
    vx_base: float,
    vy_base: float,
    wz_base: float,
    envelope_corners_xy: np.ndarray,  # (K, 2) corners of planning/leg swept envelope in base_link
    guard_normal_xy: np.ndarray,      # (2,) unit outward normal toward obstacle
) -> float:
    """Compute true maximum approach velocity of robot body/leg outer corners toward an obstacle.

    CRITICAL (Section 16): For in-place yaw rotation (vx=vy=0, wz!=0), base center speed is 0,
    yet corners and legs sweep toward obstacles at v = |wz| * r_corner!
    """
    n = np.asarray(guard_normal_xy, dtype=np.float64)
    n = n / max(1e-9, float(np.linalg.norm(n)))
    corners = np.asarray(envelope_corners_xy, dtype=np.float64)
    # v_corner = [vx - wz * y, vy + wz * x]
    vx_c = vx_base - wz_base * corners[:, 1]
    vy_c = vy_base + wz_base * corners[:, 0]
    proj = vx_c * n[0] + vy_c * n[1]
    return float(max(0.0, float(np.max(proj))))


def required_stop_threshold_m(
    v_approach_mps: float,
    total_latency_s: float,
    sensor_to_envelope_offset_m: float,
    braking: BrakingModelAssumptions,
) -> Dict[str, float]:
    """Compute required stop threshold per Section 16 equation:
      d_stop = sensor_to_envelope_offset + v * total_latency + d_brake(v) + safety_margin
    """
    v = max(0.0, float(v_approach_mps))
    d_latency = v * float(total_latency_s)
    d_brake = v * braking.actuator_deadtime_s + (v * v) / max(0.1, 2.0 * braking.decel_mps2)
    d_total = float(sensor_to_envelope_offset_m) + d_latency + d_brake + braking.safety_margin_m
    return {
        "sensor_to_envelope_offset_m": round(float(sensor_to_envelope_offset_m), 4),
        "latency_travel_m": round(d_latency, 4),
        "braking_distance_m": round(d_brake, 4),
        "safety_margin_m": round(braking.safety_margin_m, 4),
        "required_stop_threshold_m": round(d_total, 4),
    }


def trigger_schedule_latency_ms(
    schedule_mode: str,
    num_sensors: int = 6,
    single_measure_ms: float = 50.0,
    bus_and_nav_overhead_ms: float = 25.0,
    num_groups: Optional[int] = None,
) -> Dict[str, float]:
    """Compute effective per-sensor refresh period & worst-case total latency under 5 trigger schedules."""
    resolved_groups = int(num_groups) if num_groups is not None else max(2, int(np.ceil(num_sensors / 2.0)))
    if schedule_mode == "strict_sequential_polling":
        cycle_ms = num_sensors * single_measure_ms
        dropout_factor = 1.0
    elif schedule_mode == "two_group_alternating":
        cycle_ms = 2.0 * single_measure_ms
        dropout_factor = 1.0
    elif schedule_mode == "multi_group_anticrosstalk":
        n_groups = resolved_groups
        cycle_ms = n_groups * single_measure_ms
        dropout_factor = 1.0
    elif schedule_mode == "ideal_simultaneous":
        cycle_ms = single_measure_ms
        dropout_factor = 1.0
    elif schedule_mode == "crosstalk_and_timeout_degraded":
        # Simulates 1 lost/crosstalk-corrupted cycle before valid recovery
        n_groups = resolved_groups
        cycle_ms = 2.0 * n_groups * single_measure_ms
        dropout_factor = 2.0
    else:
        raise ValueError(f"Unknown schedule_mode: {schedule_mode}")

    return {
        "schedule_mode": schedule_mode,
        "refresh_period_ms": round(cycle_ms, 1),
        "worst_case_total_latency_ms": round(cycle_ms + bus_and_nav_overhead_ms, 1),
        "dropout_factor": dropout_factor,
    }


def simulate_approach_braking(
    initial_clearance_m: float,
    v_approach_mps: float,
    total_latency_s: float,
    stop_threshold_m: float,
    sensor_to_envelope_offset_m: float,
    braking: BrakingModelAssumptions,
    dt_s: float = 0.002,
) -> Dict[str, float | bool]:
    """Simulate a robot outer envelope approaching an obstacle at v_approach_mps with delayed sensor stop."""
    clearance = float(initial_clearance_m)  # distance from robot outer envelope to obstacle
    v = float(v_approach_mps)
    t = 0.0
    trigger_time_s = None
    brake_start_time_s = None
    min_clearance = clearance

    while t <= 15.0:
        # Sensor reads distance from sensor face = clearance + sensor_to_envelope_offset_m
        d_sensor_now = clearance + sensor_to_envelope_offset_m
        if trigger_time_s is None and d_sensor_now <= stop_threshold_m:
            trigger_time_s = t
            brake_start_time_s = t + total_latency_s + braking.actuator_deadtime_s

        if brake_start_time_s is not None and t >= brake_start_time_s:
            v = max(0.0, v - braking.decel_mps2 * dt_s)

        clearance -= v * dt_s
        min_clearance = min(min_clearance, clearance)
        t += dt_s

        if v <= 1e-6 and brake_start_time_s is not None:
            break
        if clearance <= -0.20:
            break

    collided = min_clearance <= 0.0
    return {
        "collided": bool(collided),
        "min_remaining_clearance_m": round(float(min_clearance), 4),
        "trigger_time_s": round(float(trigger_time_s), 4) if trigger_time_s is not None else None,
        "stop_time_s": round(float(t), 4),
    }


def simulate_coupled_sudden_intruder(
    initial_envelope_clearance_m: float,
    v_approach_mps: float,
    total_latency_s: float,
    cycle_period_s: float,
    braking: BrakingModelAssumptions,
    pre_brake_scale: float = 0.15,
    extra_confirm_frames: int = 1,
    dt_s: float = 0.001,
) -> Dict[str, float | bool]:
    """Simulate Task 5 + Task 6 coupled deceleration against an unheralded sudden (<0.20m) intruder.

    - Frame 0 detects intruder at t=0 -> pre-brake target v*pre_brake_scale arrives at t=latency+deadtime.
    - Frame `extra_confirm_frames` confirms latch -> hard stop (0.0 m/s) arrives at t=extra_confirm_frames*cycle + latency + deadtime.
    Compare `pre_brake_scale=0.15, extra_confirm_frames=1` (coupled M4) vs `pre_brake_scale=1.0` (naive bare wait).
    """
    clearance = float(initial_envelope_clearance_m)
    v = float(v_approach_mps)
    t_prebrake = float(total_latency_s) + braking.actuator_deadtime_s
    t_latch = float(extra_confirm_frames) * float(cycle_period_s) + t_prebrake
    v_cap_pre = max(0.0, v * float(pre_brake_scale))
    t = 0.0
    min_clearance = clearance

    while t <= 10.0:
        if t >= t_latch:
            v = max(0.0, v - braking.decel_mps2 * dt_s)
        elif t >= t_prebrake and v > v_cap_pre:
            v = max(v_cap_pre, v - braking.decel_mps2 * dt_s)

        clearance -= v * dt_s
        min_clearance = min(min_clearance, clearance)
        t += dt_s

        if t >= t_latch and v <= 1e-6:
            break
        if clearance <= -0.25:
            break

    return {
        "collided": bool(min_clearance <= 0.0),
        "min_remaining_clearance_m": round(float(min_clearance), 4),
        "stopping_travel_m": round(float(initial_envelope_clearance_m - min_clearance), 4),
        "stop_time_s": round(float(t), 4),
    }
