"""M3 Execution Script: Tasks 5 & 6 - Distance Filtering (A/B/C/D x 9 Edge Cases) & Latency/Braking Sweeps."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from configs.layouts.ultrasonic_candidates import build_layout_sensors
from controllers.motion_library import generate_motion_library
from geometry.raycaster import SceneRaycaster
from geometry.scene_builder import B2SceneBuilder, ObstacleSpec, set_b2_pose
from safety.collision_guard import (
    BrakingModelAssumptions,
    compute_corner_and_leg_approach_speed,
    required_stop_threshold_m,
    simulate_approach_braking,
    simulate_coupled_sudden_intruder,
    trigger_schedule_latency_ms,
)
from safety.distance_filter import FilterAlgorithm, SensorSafetyConfig, UltrasonicSafetyFilter
from sensors.datatypes import UltrasonicObservation, UltrasonicStatus
from sensors.ultrasonic import GroundEchoModel

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"


def _mk(sid: str, t: float, r: float, valid: bool = True, status: UltrasonicStatus = UltrasonicStatus.OK):
    return UltrasonicObservation(
        sensor_id=sid, timestamp_s=t, range_m=r, min_range_m=0.02, max_range_m=3.0, valid=valid, status=status
    )


def run_task5_9_edge_cases() -> list[dict]:
    """Evaluate Algorithms A, B (risk baseline), C, and D across ALL 9 Section 15 edge cases."""
    print("[Task 5] Evaluating Algorithms A/B/C/D across all 9 edge cases...")
    dt = 0.10
    # Each case produces a sequence of (t, obs_list, comp_map, true_clearance_m, hazard_present_bool)
    # Note: sensor_to_envelope_offset = 0.15m (e.g. side sensor at y=0.16 vs leg envelope y=0.315),
    # or 0.10m generic. Here we track whether algorithm protects when true hazard <= 0.30m (sensor range)
    # AND whether it causes false nuisance stops when NO hazard exists!
    cases = {}

    # 1. Gradual approach to glass wall (1.2m -> 0.12m)
    seq1 = []
    for k, d in enumerate([1.2, 1.0, 0.8, 0.6, 0.45, 0.35, 0.28, 0.22, 0.16, 0.12]):
        seq1.append((k * dt, [_mk("L1", k * dt, d)], {}, d, d <= 0.30))
    cases["1_gradual_approach_glass"] = seq1

    # 2. Continuous leg occlusion at 0.15m while real obstacle approaches to 0.28m (comp sensor sees 0.28m)
    seq2 = []
    for k, d_real in enumerate([1.0, 0.7, 0.5, 0.35, 0.28, 0.22, 0.18]):
        seq2.append((k * dt, [_mk("L1", k * dt, 0.15)], {"L1": d_real}, d_real, d_real <= 0.30))
    cases["2_continuous_leg_occlusion"] = seq2

    # 3. Periodic leg entering (0.16m) & leaving beam in obstacle-free space (1.8m) -> tests FALSE STOP rate!
    seq3 = []
    for k in range(12):
        r = 0.16 if (k % 3 == 1) else 1.80
        seq3.append((k * dt, [_mk("L1", k * dt, r)], {}, 1.80, False))
    cases["3_periodic_leg_no_obstacle"] = seq3

    # 4. Obstacle suddenly appears inside 20cm (0.14m) after clear readings
    seq4 = [
        (0.0, [_mk("L1", 0.0, 1.50)], {}, 1.50, False),
        (0.1, [_mk("L1", 0.1, 1.45)], {}, 1.45, False),
        (0.2, [_mk("L1", 0.2, 0.14)], {}, 0.14, True),
        (0.3, [_mk("L1", 0.3, 0.13)], {}, 0.13, True),
        (0.4, [_mk("L1", 0.4, 0.12)], {}, 0.12, True),
    ]
    cases["4_sudden_obstacle_under_20cm"] = seq4

    # 5. Range jumps directly from 35cm to 18cm
    seq5 = [
        (0.0, [_mk("L1", 0.0, 0.90)], {}, 0.90, False),
        (0.1, [_mk("L1", 0.1, 0.55)], {}, 0.55, False),
        (0.2, [_mk("L1", 0.2, 0.35)], {}, 0.35, False),
        (0.3, [_mk("L1", 0.3, 0.18)], {}, 0.18, True),
        (0.4, [_mk("L1", 0.4, 0.15)], {}, 0.15, True),
    ]
    cases["5_jump_35cm_to_18cm"] = seq5

    # 6. Startup already very close to obstacle (0.16m)
    seq6 = [
        (0.0, [_mk("L1", 0.0, 0.16)], {}, 0.16, True),
        (0.1, [_mk("L1", 0.1, 0.16)], {}, 0.16, True),
        (0.2, [_mk("L1", 0.2, 0.15)], {}, 0.15, True),
    ]
    cases["6_startup_already_close"] = seq6

    # 7. Already stopped (0.26m), then data becomes suspect self-echo (0.15m)
    seq7 = [
        (0.0, [_mk("L1", 0.0, 0.70)], {}, 0.70, False),
        (0.1, [_mk("L1", 0.1, 0.26)], {}, 0.26, True),
        (0.2, [_mk("L1", 0.2, 0.15)], {}, 0.24, True),
        (0.3, [_mk("L1", 0.3, 0.15)], {}, 0.24, True),
    ]
    cases["7_stopped_then_suspect_self"] = seq7

    # 8. Sensor data timeout or invalid / no echo while approaching obstacle
    seq8 = [
        (0.0, [_mk("L1", 0.0, 0.80)], {}, 0.80, False),
        (0.1, [_mk("L1", 0.1, 0.45)], {}, 0.45, False),
        (0.2, [_mk("L1", 0.2, np.inf, valid=False, status=UltrasonicStatus.DROPOUT)], {}, 0.35, False),
        (0.3, [_mk("L1", 0.3, np.inf, valid=False, status=UltrasonicStatus.DROPOUT)], {}, 0.25, True),
        (0.7, [], {}, 0.18, True),  # timeout (>0.35s)
    ]
    cases["8_timeout_or_no_valid_echo"] = seq8

    # 9. In-place yaw rotation: rear-left corner swings toward obstacle (0.75m -> 0.22m)
    seq9 = []
    for k, d in enumerate([0.75, 0.60, 0.45, 0.33, 0.26, 0.22]):
        seq9.append((k * dt, [_mk("B1_L", k * dt, d)], {}, d, d <= 0.30))
    cases["9_inplace_yaw_corner_approach"] = seq9

    # 10. Post-stop overshoot into <3cm blind zone producing OUT_OF_RANGE packets (must stay latched!)
    seq10 = [
        (0.0, [_mk("W1_L_mid", 0.0, 0.55)], {}, 0.55, False),
        (0.1, [_mk("W1_L_mid", 0.1, 0.34)], {}, 0.34, True),
        (0.2, [_mk("W1_L_mid", 0.2, 0.04)], {}, 0.04, True),
        (0.3, [_mk("W1_L_mid", 0.3, 5.0, valid=False, status=UltrasonicStatus.OUT_OF_RANGE)], {}, 0.02, True),
        (0.4, [_mk("W1_L_mid", 0.4, 5.0, valid=False, status=UltrasonicStatus.OUT_OF_RANGE)], {}, 0.02, True),
        (0.5, [_mk("W1_L_mid", 0.5, 5.0, valid=False, status=UltrasonicStatus.OUT_OF_RANGE)], {}, 0.02, True),
        (0.6, [_mk("W1_L_mid", 0.6, 5.0, valid=False, status=UltrasonicStatus.OUT_OF_RANGE)], {}, 0.02, True),
    ]
    cases["10_blindzone_3cm_oor_latch"] = seq10

    rows = []
    for cname, seq in cases.items():
        sid = seq[0][1][0].sensor_id if seq[0][1] else "L1"
        tags = ("REAR", "LEFT", "YAW_LEFT") if sid == "B1_L" else ("LEFT", "YAW_LEFT")
        stop_th = 0.390 if sid == "W1_L_mid" else 0.30
        rec_th = 0.45
        algo_variants = [(algo.value, algo, False) for algo in FilterAlgorithm]
        algo_variants.append(("ALGO_D_ZONED_BLINDZONE_LATCH", FilterAlgorithm.ALGO_D_FULL_GUARD, True))

        for algo_label, algo, bz_latch in algo_variants:
            is_c10_zoned = bz_latch and (cname == "10_blindzone_3cm_oor_latch")
            c_use = [
                SensorSafetyConfig(
                    sensor_id=sid,
                    direction_tags=tags,
                    suspect_self_max_m=0.20,
                    stop_threshold_m=stop_th,
                    slowdown_threshold_m=0.70,
                    recovery_threshold_m=rec_th,
                    timeout_s=0.35,
                    sudden_jump_prev_window_m=0.85 if bz_latch else 0.55,
                    max_effective_guard_range_m=0.48 if is_c10_zoned else None,
                    enable_slowdown=not is_c10_zoned,
                    post_stop_blindzone_latch=bz_latch,
                    confirm_suspect_frames=2 if bz_latch else 3,
                    suspect_pre_brake_scale=0.15 if bz_latch else 0.30,
                )
            ]
            flt = UltrasonicSafetyFilter(algo, c_use)
            hazard_steps = 0
            stopped_on_hazard = 0
            false_stops = 0
            early_slowdown_steps = 0
            unlatched_during_hazard = False
            ever_stopped = False

            for t_s, obs_list, comp_map, true_d, is_hazard in seq:
                cmd = flt.update(t_s, obs_list, comp_map)
                if is_hazard:
                    hazard_steps += 1
                    if cmd.estop_or_stop:
                        stopped_on_hazard += 1
                        ever_stopped = True
                    elif ever_stopped:
                        unlatched_during_hazard = True
                else:
                    if cmd.estop_or_stop:
                        false_stops += 1
                    elif cmd.slowdown_scale < 0.99:
                        early_slowdown_steps += 1

            protected = (stopped_on_hazard == hazard_steps) if hazard_steps > 0 else (false_stops == 0)
            rows.append(
                {
                    "edge_case": cname,
                    "algorithm": algo_label,
                    "hazard_steps": hazard_steps,
                    "stopped_on_hazard_steps": stopped_on_hazard,
                    "hazard_protection_rate_pct": round(100.0 * stopped_on_hazard / max(1, hazard_steps), 1)
                    if hazard_steps > 0
                    else None,
                    "false_stops_when_safe": false_stops,
                    "early_slowdown_steps": early_slowdown_steps,
                    "dangerous_unlatch_during_hazard": unlatched_during_hazard,
                    "pass_criteria": bool(protected and not unlatched_during_hazard),
                }
            )

    csv_path = RESULTS_DIR / "task5_distance_filter_comparison.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


def _build_zoned_guard_configs(
    *,
    gated_cutoff: bool = True,
    mute_mode: str = "none",  # "none" | "waist_only" | "non_walking_all"
    front_slowdown_threshold_m: float = 1.20,
    lateral_stop_m: float = 0.430,
    rear_stop_m: float = 0.460,
    forward_stop_m: float = 0.480,
) -> list[SensorSafetyConfig]:
    """Frozen 8-sensor M3/M4 zoned safety configuration for scheme_b_8_f1_omni."""
    mute_all = mute_mode in ("all_lie_down", "non_walking_all")
    mute_w = mute_all or (mute_mode == "waist_only")
    return [
        # Front center: patrol slowdown channel (0.8-1.2m), coupled confirm=2 & 0.15 pre-brake
        SensorSafetyConfig(
            sensor_id="F_C_front",
            direction_tags=("FORWARD",),
            suspect_self_max_m=0.20,
            stop_threshold_m=forward_stop_m,
            slowdown_threshold_m=front_slowdown_threshold_m,
            recovery_threshold_m=1.30,
            sudden_jump_prev_window_m=0.85,
            max_effective_guard_range_m=None,
            enable_slowdown=True,
            muted=mute_all,
            post_stop_blindzone_latch=True,
            confirm_suspect_frames=2,
            suspect_pre_brake_scale=0.15,
        ),
        # Front cheek & mid waist: locked 3D slant E-stop 0.430m (h=0.30m @ CropBox+20cm from flush W z=0.0m -> 0.414m), cutoff < 0.48m
        SensorSafetyConfig(
            sensor_id="FC1_L_pillar", direction_tags=("FORWARD", "LEFT", "YAW_LEFT"),
            stop_threshold_m=lateral_stop_m, slowdown_threshold_m=0.48, recovery_threshold_m=0.46,
            sudden_jump_prev_window_m=0.85,
            max_effective_guard_range_m=0.48 if gated_cutoff else None,
            enable_slowdown=False, muted=mute_all, post_stop_blindzone_latch=True,
            confirm_suspect_frames=2, suspect_pre_brake_scale=0.15,
        ),
        SensorSafetyConfig(
            sensor_id="FC2_R_pillar", direction_tags=("FORWARD", "RIGHT", "YAW_RIGHT"),
            stop_threshold_m=lateral_stop_m, slowdown_threshold_m=0.48, recovery_threshold_m=0.46,
            sudden_jump_prev_window_m=0.85,
            max_effective_guard_range_m=0.48 if gated_cutoff else None,
            enable_slowdown=False, muted=mute_all, post_stop_blindzone_latch=True,
            confirm_suspect_frames=2, suspect_pre_brake_scale=0.15,
        ),
        SensorSafetyConfig(
            sensor_id="W1_L_mid", direction_tags=("LEFT", "YAW_LEFT"),
            stop_threshold_m=lateral_stop_m, slowdown_threshold_m=0.48, recovery_threshold_m=0.46,
            sudden_jump_prev_window_m=0.85,
            max_effective_guard_range_m=0.48 if gated_cutoff else None,
            enable_slowdown=False, muted=mute_w, post_stop_blindzone_latch=True,
            confirm_suspect_frames=2, suspect_pre_brake_scale=0.15,
        ),
        SensorSafetyConfig(
            sensor_id="W2_R_mid", direction_tags=("RIGHT", "YAW_RIGHT"),
            stop_threshold_m=lateral_stop_m, slowdown_threshold_m=0.48, recovery_threshold_m=0.46,
            sudden_jump_prev_window_m=0.85,
            max_effective_guard_range_m=0.48 if gated_cutoff else None,
            enable_slowdown=False, muted=mute_w, post_stop_blindzone_latch=True,
            confirm_suspect_frames=2, suspect_pre_brake_scale=0.15,
        ),
        # Rear cheek & center: locked 3D slant E-stop 0.460m (h=0.30m @ CropBox+20cm), cutoff < 0.50m
        SensorSafetyConfig(
            sensor_id="RC1_L_pillar", direction_tags=("REAR", "LEFT", "YAW_LEFT"),
            stop_threshold_m=rear_stop_m, slowdown_threshold_m=0.50, recovery_threshold_m=0.46,
            sudden_jump_prev_window_m=0.85,
            max_effective_guard_range_m=0.50 if gated_cutoff else None,
            enable_slowdown=False, muted=mute_all, post_stop_blindzone_latch=True,
            confirm_suspect_frames=2, suspect_pre_brake_scale=0.15,
        ),
        SensorSafetyConfig(
            sensor_id="RC2_R_pillar", direction_tags=("REAR", "RIGHT", "YAW_RIGHT"),
            stop_threshold_m=rear_stop_m, slowdown_threshold_m=0.50, recovery_threshold_m=0.46,
            sudden_jump_prev_window_m=0.85,
            max_effective_guard_range_m=0.50 if gated_cutoff else None,
            enable_slowdown=False, muted=mute_all, post_stop_blindzone_latch=True,
            confirm_suspect_frames=2, suspect_pre_brake_scale=0.15,
        ),
        SensorSafetyConfig(
            sensor_id="RB_C_rear", direction_tags=("REAR",),
            stop_threshold_m=rear_stop_m, slowdown_threshold_m=0.50, recovery_threshold_m=0.46,
            sudden_jump_prev_window_m=0.85,
            max_effective_guard_range_m=0.50 if gated_cutoff else None,
            enable_slowdown=False, muted=mute_all, post_stop_blindzone_latch=True,
            confirm_suspect_frames=2, suspect_pre_brake_scale=0.15,
        ),
    ]


def run_task5_zoned_rough_mujoco() -> list[dict]:
    """Validate frozen 8-sensor scheme_b_8_f1_omni zoned guard on real MuJoCo 75° rough floor & 620-815mm B2."""
    print("[Task 5b] Validating M3 zoned guard (<0.48/0.50m E-stop cutoff, F_C pitch, lie-down mute, CropBox+20cm) in MuJoCo...")
    b2_cfg = yaml.safe_load((ROOT / "configs/robots/unitree_b2.yaml").read_text())
    builder = B2SceneBuilder(ROOT / b2_cfg["assets"]["mjcf_path"])
    standing_z = float(b2_cfg["audited_geometry_m"]["measured_real_b2_pose"]["base_z_above_ground_m"])
    q_stand_leg = tuple(float(v) for v in b2_cfg["audited_geometry_m"]["measured_real_b2_pose"]["q_leg_rad"])
    q_stand = list(q_stand_leg) * 4
    base_pos = np.array([0.0, 0.0, standing_z])
    base_quat = np.array([1.0, 0.0, 0.0, 0.0])

    m_empty = builder.build_model(obstacles=(), remove_stock_unitree_lidar=True, cage_variant="measured_620_815")
    d_empty = mujoco.MjData(m_empty)
    set_b2_pose(m_empty, d_empty, base_pos, base_quat, q_stand)
    rc_empty = SceneRaycaster(m_empty, d_empty, mesh_mode="visual")

    # Side & rear CropBox+20cm real obstacles on 75° rough floor:
    # - h=0.50m (pillar/wall/glass) -> 3D slant equals horizontal 0.355m (lat) & 0.435m (rear)
    # - h=0.30m (low curb) -> 3D slant sqrt(0.355^2 + 0.1403^2) = 0.382m (lat), sqrt(0.435^2 + 0.1403^2) = 0.457m (rear)
    obs_cb20_h50 = [
        ObstacleSpec("obs_side_cb20_h50", "box", (0.0, 0.315 + 0.20 + 0.05, 0.25), (0.50, 0.05, 0.25)),
        ObstacleSpec("obs_rear_cb20_h50", "box", (-0.670 - 0.20 - 0.05, 0.0, 0.25), (0.05, 0.50, 0.25)),
    ]
    m_obs50 = builder.build_model(obstacles=obs_cb20_h50, remove_stock_unitree_lidar=True, cage_variant="measured_620_815")
    d_obs50 = mujoco.MjData(m_obs50)
    set_b2_pose(m_obs50, d_obs50, base_pos, base_quat, q_stand)
    rc_obs50 = SceneRaycaster(m_obs50, d_obs50, mesh_mode="visual")

    obs_cb20_h30 = [
        ObstacleSpec("obs_side_cb20_h30", "box", (0.0, 0.315 + 0.20 + 0.05, 0.15), (0.50, 0.05, 0.15)),
        ObstacleSpec("obs_rear_cb20_h30", "box", (-0.670 - 0.20 - 0.05, 0.0, 0.15), (0.05, 0.50, 0.15)),
    ]
    m_obs30 = builder.build_model(obstacles=obs_cb20_h30, remove_stock_unitree_lidar=True, cage_variant="measured_620_815")
    d_obs30 = mujoco.MjData(m_obs30)
    set_b2_pose(m_obs30, d_obs30, base_pos, base_quat, q_stand)
    rc_obs30 = SceneRaycaster(m_obs30, d_obs30, mesh_mode="visual")

    motions = generate_motion_library(n_cycle_frames=24, cycle_period_s=0.60, nom_stand_h=standing_z, q_stand_leg=q_stand_leg)

    def _make_sensors(hf_nat: float, vf_nat: float, fc_p: float, rb_p: float = 0.0):
        ss = build_layout_sensors(
            "scheme_b_8_f1_omni", "A21_Zoned", hf_nat, vf_nat, roll_deg=90.0,
            mount_z_m=-0.06, pitch_up_deg=-5.0, min_range_m=0.03, max_range_m=5.0,
            use_waist_cleared_x=True, num_rays=169, layered_z_mode="auto",
            front_center_pitch_deg=fc_p, rear_center_pitch_deg=rb_p,
        )
        for s in ss:
            s.cfg.ground_echo_model = GroundEchoModel.SPECULAR_ANGLE_GATED
            s.cfg.ground_max_incidence_deg = 75.0  # Rough cement floor <= 75 deg!
        return ss

    q_slope5_up = Rotation.from_euler("y", -5.0, degrees=True).as_quat()  # x, y, z, w
    q_slope5_up_wxyz = np.array([q_slope5_up[3], q_slope5_up[0], q_slope5_up[1], q_slope5_up[2]])
    q_slope5_dn = Rotation.from_euler("y", 5.0, degrees=True).as_quat()
    q_slope5_dn_wxyz = np.array([q_slope5_dn[3], q_slope5_dn[0], q_slope5_dn[1], q_slope5_dn[2]])

    # Tuple: (name, hf_nat, vf_nat, fc_p, gated, mute_mode, lat_stop, rear_stop, kind, expect_stop)
    scenarios = [
        ("1_Fc0\nFlat75", 50.0, 70.0, 0.0, True, "none", 0.430, 0.460, "flat", False),
        ("2_Fc+5\nFlat75", 50.0, 70.0, 5.0, True, "none", 0.430, 0.460, "flat", False),
        ("3_Fc+10\nFlat75", 50.0, 70.0, 10.0, True, "none", 0.430, 0.460, "flat", False),
        ("4_Slope5\nFc+5", 50.0, 70.0, 5.0, True, "none", 0.430, 0.460, "slope5", False),
        ("5_Slope5\nFc+10", 50.0, 70.0, 10.0, True, "none", 0.430, 0.460, "slope5", False),
        ("6_Sway\nFc+10", 50.0, 70.0, 10.0, True, "none", 0.430, 0.460, "sway", False),
        ("7_H65Fc5\nFlat75", 40.0, 65.0, 5.0, True, "none", 0.430, 0.460, "flat", False),
        ("8_NonWalk\nUnmuted", 50.0, 70.0, 10.0, True, "none", 0.430, 0.460, "lie", False),
        ("9_NonWalk\nFSMMuted", 50.0, 70.0, 10.0, True, "non_walking_all", 0.430, 0.460, "lie", False),
        ("10_Obs50\nCB+20cm", 50.0, 70.0, 10.0, True, "none", 0.430, 0.460, "obs_h50", True),
        ("11_Obs30\nSlant43", 50.0, 70.0, 10.0, True, "none", 0.430, 0.460, "obs_h30", True),
    ]

    zrows = []
    for sname, hfn, vfn, fcp, gated, mmode, lstop, rstop, kind, expect_stop in scenarios:
        ss = _make_sensors(hfn, vfn, fcp, 0.0)
        flt = UltrasonicSafetyFilter(
            FilterAlgorithm.ALGO_D_FULL_GUARD,
            _build_zoned_guard_configs(gated_cutoff=gated, mute_mode=mmode, lateral_stop_m=lstop, rear_stop_m=rstop),
        )
        if kind == "flat":
            frames_iter = [(base_pos, base_quat, q_stand, rc_empty, m_empty, d_empty) for _ in range(12)]
        elif kind == "slope5":
            frames_iter = [
                (base_pos, q_slope5_up_wxyz if k % 2 == 0 else q_slope5_dn_wxyz, q_stand, rc_empty, m_empty, d_empty)
                for k in range(12)
            ]
        elif kind == "sway":
            frames_iter = [(fr.base_pos_world, fr.base_quat_wxyz, fr.leg_joints_12, rc_empty, m_empty, d_empty) for fr in motions["roll_pitch_sway"]]
        elif kind == "lie":
            frames_iter = [(fr.base_pos_world, fr.base_quat_wxyz, fr.leg_joints_12, rc_empty, m_empty, d_empty) for fr in motions["lie_down_and_stand_up"]]
        elif kind == "obs_h50":
            frames_iter = [(base_pos, base_quat, q_stand, rc_obs50, m_obs50, d_obs50) for _ in range(6)]
        else:
            frames_iter = [(base_pos, base_quat, q_stand, rc_obs30, m_obs30, d_obs30) for _ in range(6)]

        n_steps = len(frames_iter)
        estop_steps = 0
        slow_steps = 0
        fc_min_r = np.inf
        sr_min_r = np.inf
        for k, (bp, bq, ql, rc_u, m_u, d_u) in enumerate(frames_iter):
            t_s = k * 0.06
            set_b2_pose(m_u, d_u, bp, bq, ql)
            obs_list = []
            for s in ss:
                o, _ = s.measure(rc_u, bp, bq, timestamp_s=t_s)
                obs_list.append(o)
                if o.valid:
                    if s.cfg.sensor_id == "F_C_front":
                        fc_min_r = min(fc_min_r, float(o.range_m))
                    else:
                        sr_min_r = min(sr_min_r, float(o.range_m))
            cmd = flt.update(t_s, obs_list)
            if cmd.estop_or_stop:
                estop_steps += 1
            elif cmd.slowdown_scale < 0.99:
                slow_steps += 1

        estop_pct = round(100.0 * estop_steps / max(1, n_steps), 1)
        slow_pct = round(100.0 * slow_steps / max(1, n_steps), 1)
        passed = (estop_pct == 100.0) if expect_stop else (estop_pct == 0.0)
        zrows.append(
            {
                "scenario": sname,
                "steps": n_steps,
                "expect_estop": expect_stop,
                "estop_rate_pct": estop_pct,
                "slowdown_only_rate_pct": slow_pct,
                "min_fc_range_m": round(float(fc_min_r), 3) if np.isfinite(fc_min_r) else None,
                "min_side_rear_range_m": round(float(sr_min_r), 3) if np.isfinite(sr_min_r) else None,
                "pass_estop_criteria": bool(passed),
            }
        )

    csv_z = RESULTS_DIR / "task5_zoned_rough_guard.csv"
    with csv_z.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(zrows[0].keys()))
        w.writeheader()
        w.writerows(zrows)
    return zrows


def run_task6_latency_and_braking() -> dict:
    """Evaluate 11 latencies x 7 speeds x 2 locked braking models (a=2.0 baseline, a=1.5 wet limit) + coupled confirm."""
    print("[Task 6] Running locked M1-M4 braking matrices (a=2.0 m/s^2 primary, a=1.5 limit, 0.430/0.460m slant) & coupled intruder check...")
    latencies_ms = [50, 100, 105, 130, 150, 180, 205, 300, 500, 750, 1000]
    speeds_mps = [0.1, 0.2, 0.3, 0.35, 0.4, 0.5, 0.8]
    # Audited M1/M2 B2 offsets & locked 3D slant E-stop thresholds:
    # - Lateral: W1/W2 y=0.158m vs CropBox ymax=0.315m (offset=0.157m); locked slant E-stop = 0.430m (h=0.30m @ CropBox+20cm from z=0.0m -> 0.414m)
    # - Rear:    RC x=-0.435m vs CropBox xmin=-0.670m (offset=0.235m) / swept knee -0.6939m (0.2589m); slant E-stop = 0.460m
    # - Forward: F_C x=+0.435m vs CropBox xmax=+0.490m (offset=0.055m); stop = 0.480m + 0.80-1.20m slowdown
    lat_offset_m = 0.157
    rear_cb_offset_m = 0.235
    rear_leg_offset_m = 0.2589

    grid_rows = []
    for decel in (1.5, 2.0):
        br = BrakingModelAssumptions(decel_mps2=decel, actuator_deadtime_s=0.04, safety_margin_m=0.10)
        for v in speeds_mps:
            for lat_ms in latencies_ms:
                lat_s = lat_ms / 1000.0
                req = required_stop_threshold_m(v, lat_s, lat_offset_m, br)
                sim_355 = simulate_approach_braking(1.5, v, lat_s, 0.355, lat_offset_m, br)
                sim_430 = simulate_approach_braking(1.5, v, lat_s, 0.430, lat_offset_m, br)
                sim_adapt = simulate_approach_braking(1.5, v, lat_s, req["required_stop_threshold_m"], lat_offset_m, br)
                sim_rear_cb = simulate_approach_braking(1.5, v, lat_s, 0.460, rear_cb_offset_m, br)
                sim_rear_leg = simulate_approach_braking(1.5, v, lat_s, 0.460, rear_leg_offset_m, br)
                grid_rows.append(
                    {
                        "braking_decel_mps2_assumed": decel,
                        "approach_speed_mps": v,
                        "total_latency_ms": lat_ms,
                        "sensor_to_envelope_offset_m": lat_offset_m,
                        "latency_travel_m": req["latency_travel_m"],
                        "braking_distance_m": req["braking_distance_m"],
                        "required_stop_threshold_m": req["required_stop_threshold_m"],
                        "lateral_cb20_355_collided": sim_355["collided"],
                        "lateral_cb20_355_min_clearance_m": sim_355["min_remaining_clearance_m"],
                        "lateral_slant430_collided": sim_430["collided"],
                        "lateral_slant430_min_clearance_m": sim_430["min_remaining_clearance_m"],
                        "rear_slant460_vs_cb_collided": sim_rear_cb["collided"],
                        "rear_slant460_vs_cb_min_clearance_m": sim_rear_cb["min_remaining_clearance_m"],
                        "rear_slant460_vs_leg694_collided": sim_rear_leg["collided"],
                        "rear_slant460_vs_leg694_min_clearance_m": sim_rear_leg["min_remaining_clearance_m"],
                        "adaptive_thresh_collided": sim_adapt["collided"],
                        "adaptive_thresh_min_clearance_m": sim_adapt["min_remaining_clearance_m"],
                    }
                )

    csv_t6 = RESULTS_DIR / "task6_latency_speed_matrix.csv"
    with csv_t6.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(grid_rows[0].keys()))
        w.writeheader()
        w.writerows(grid_rows)

    # Triggering schedules comparison for frozen 8-sensor (3 groups), baseline a=2.0 m/s^2:
    sched_rows = []
    br_nom = BrakingModelAssumptions(decel_mps2=2.0, actuator_deadtime_s=0.04, safety_margin_m=0.10)
    for profile_lbl, sm_ms, ov_ms in [
        ("8x_3grp_5m_full_primary", 55.0, 15.0 + 25.0),
        ("8x_3grp_2m_cutoff_optional", 30.0, 15.0 + 25.0),
    ]:
        for smode in (
            "strict_sequential_polling",
            "two_group_alternating",
            "multi_group_anticrosstalk",
            "ideal_simultaneous",
            "crosstalk_and_timeout_degraded",
        ):
            sc = trigger_schedule_latency_ms(
                smode, num_sensors=8, single_measure_ms=sm_ms, bus_and_nav_overhead_ms=ov_ms, num_groups=3
            )
            lat_s = sc["worst_case_total_latency_ms"] / 1000.0
            req_04 = required_stop_threshold_m(0.4, lat_s, lat_offset_m, br_nom)
            req_08 = required_stop_threshold_m(0.8, lat_s, 0.055, br_nom)
            sched_rows.append(
                {
                    "timing_profile": profile_lbl,
                    **sc,
                    "req_lat_stop_at_0p4mps_m": req_04["required_stop_threshold_m"],
                    "req_fwd_stop_at_0p8mps_m": req_08["required_stop_threshold_m"],
                }
            )

    cb_corners = np.array([[-0.67, -0.315], [-0.67, 0.315], [0.49, -0.315], [0.49, 0.315]])
    leg_corners = np.array([[-0.6939, -0.3033], [-0.6939, 0.3033], [0.4836, -0.3033], [0.4836, 0.3033]])
    yaw_rows = []
    for wz in (0.4, 0.6, 0.8, 1.2):
        v_side_c = compute_corner_and_leg_approach_speed(0.0, 0.0, wz, cb_corners, np.array([0.0, 1.0]))
        v_rear_c = compute_corner_and_leg_approach_speed(0.0, 0.0, wz, cb_corners, np.array([-1.0, 0.0]))
        v_side_leg = compute_corner_and_leg_approach_speed(0.0, 0.0, wz, leg_corners, np.array([0.0, 1.0]))
        req_205_lat = required_stop_threshold_m(v_side_c, 0.205, lat_offset_m, br_nom)
        sim_yaw_430_205 = simulate_approach_braking(1.5, v_side_c, 0.205, 0.430, lat_offset_m, br_nom)
        sim_yaw_430_130 = simulate_approach_braking(1.5, v_side_c, 0.130, 0.430, lat_offset_m, br_nom)
        yaw_rows.append(
            {
                "wz_rad_s": wz,
                "side_corner_approach_speed_mps": round(v_side_c, 4),
                "rear_corner_approach_speed_mps": round(v_rear_c, 4),
                "leg_side_approach_speed_mps": round(v_side_leg, 4),
                "req_lat_stop_205ms_a20_m": req_205_lat["required_stop_threshold_m"],
                "lat_slant430_at_205ms_collided": sim_yaw_430_205["collided"],
                "lat_slant430_at_205ms_min_clr_m": sim_yaw_430_205["min_remaining_clearance_m"],
                "lat_slant430_at_130ms_collided": sim_yaw_430_130["collided"],
                "lat_slant430_at_130ms_min_clr_m": sim_yaw_430_130["min_remaining_clearance_m"],
            }
        )

    br_dict = {d: BrakingModelAssumptions(decel_mps2=d, actuator_deadtime_s=0.04, safety_margin_m=0.10) for d in (1.5, 2.0)}
    zoned_verify = {
        "lateral_v035_040_slant430m": {
            f"v{v}_a{d}_lat{lm}": simulate_approach_braking(1.5, v, lm / 1000.0, 0.430, lat_offset_m, br_dict[d])
            for v in (0.35, 0.40) for d in (1.5, 2.0) for lm in (105, 130, 180, 205)
        },
        "rear_v035_040_slant460m_vs_cropbox_0670": {
            f"v{v}_a{d}_lat{lm}": simulate_approach_braking(1.5, v, lm / 1000.0, 0.460, rear_cb_offset_m, br_dict[d])
            for v in (0.35, 0.40) for d in (1.5, 2.0) for lm in (105, 130, 180, 205)
        },
        "rear_v035_040_slant460m_vs_swept_leg_0694": {
            f"v{v}_a{d}_lat{lm}": simulate_approach_braking(1.5, v, lm / 1000.0, 0.460, rear_leg_offset_m, br_dict[d])
            for v in (0.35, 0.40) for d in (1.5, 2.0) for lm in (105, 130, 180, 205)
        },
        "forward_patrol_v08_slowdown_required_stop_m": {
            f"a{d}_lat{lm}": required_stop_threshold_m(0.8, lm / 1000.0, 0.055, br_dict[d])["required_stop_threshold_m"]
            for d in (1.5, 2.0) for lm in (105, 130, 180, 205)
        },
        "coupled_sudden_intruder_vs_bare_wait_v04": {
            "bare_wait_a20_lat205_lat20cm": simulate_coupled_sudden_intruder(0.200, 0.40, 0.205, 0.180, br_dict[2.0], pre_brake_scale=1.0, extra_confirm_frames=1),
            "bare_wait_a20_lat205_rear_knee176mm": simulate_coupled_sudden_intruder(0.1761, 0.40, 0.205, 0.180, br_dict[2.0], pre_brake_scale=1.0, extra_confirm_frames=1),
            "coupled_prebrake015_a20_lat205_lat20cm": simulate_coupled_sudden_intruder(0.200, 0.40, 0.205, 0.180, br_dict[2.0], pre_brake_scale=0.15, extra_confirm_frames=1),
            "coupled_prebrake015_a20_lat205_rear_knee176mm": simulate_coupled_sudden_intruder(0.1761, 0.40, 0.205, 0.180, br_dict[2.0], pre_brake_scale=0.15, extra_confirm_frames=1),
            "coupled_prebrake015_a15_lat205_lat20cm": simulate_coupled_sudden_intruder(0.200, 0.40, 0.205, 0.180, br_dict[1.5], pre_brake_scale=0.15, extra_confirm_frames=1),
            "coupled_prebrake015_a15_lat205_rear_knee176mm": simulate_coupled_sudden_intruder(0.1761, 0.40, 0.205, 0.180, br_dict[1.5], pre_brake_scale=0.15, extra_confirm_frames=1),
        },
    }

    return {"grid_rows": grid_rows, "schedule_rows": sched_rows, "yaw_rows": yaw_rows, "zoned_verify": zoned_verify}


def plot_task5_and_6(t5_rows: list[dict], t5_zoned: list[dict], t6_data: dict) -> None:
    # Figure 1: Task 5 Pass/Fail matrix (Legacy 4 algos + M3 Blindzone Latch x 10 edge cases)
    algos = [a.value for a in FilterAlgorithm] + ["ALGO_D_ZONED_BLINDZONE_LATCH"]
    cases = list(dict.fromkeys(r["edge_case"] for r in t5_rows))
    mat = np.zeros((len(algos), len(cases)))
    txt_mat = [["" for _ in cases] for _ in algos]
    for i, al in enumerate(algos):
        for j, ca in enumerate(cases):
            r = next(x for x in t5_rows if x["algorithm"] == al and x["edge_case"] == ca)
            if r["pass_criteria"]:
                mat[i, j] = 1.0
                txt_mat[i][j] = "PASS"
            else:
                mat[i, j] = 0.0
                if r["false_stops_when_safe"] > 0 and r["hazard_steps"] == 0:
                    txt_mat[i][j] = f"FALSE\nSTOP({r['false_stops_when_safe']})"
                elif r["dangerous_unlatch_during_hazard"]:
                    txt_mat[i][j] = "UNLATCH\nRISK!"
                else:
                    txt_mat[i][j] = f"MISS\n({r['stopped_on_hazard_steps']}/{r['hazard_steps']})"

    fig, axes5 = plt.subplots(2, 1, figsize=(15.0, 8.0), gridspec_kw={"height_ratios": [1.1, 1.0]})
    ax = axes5[0]
    ax.imshow(mat, cmap="RdYlGn", vmin=-0.1, vmax=1.1, aspect="auto")
    ax.set_yticks(np.arange(len(algos)))
    ax.set_yticklabels([
        "Algo A (No Filter)",
        "Algo B (Discard <20cm Risk)",
        "Algo C (Suspect No-Clear)",
        "Algo D (Legacy No OOR Latch)",
        "Algo D + <3cm OOR Latch (M3)",
    ], fontsize=9.0)
    ax.set_xticks(np.arange(len(cases)))
    ax.set_xticklabels(cases, rotation=22, ha="right", fontsize=8.0)
    for i in range(len(algos)):
        for j in range(len(cases)):
            ax.text(j, i, txt_mat[i][j], ha="center", va="center", fontsize=8.0, fontweight="bold", color="black")
    ax.set_title("Task 5a: Filter Algorithms Across All 10 Edge Cases (M3 Blindzone OOR Latch Fixes Case 10)", fontsize=11.0, fontweight="bold")

    ax_z = axes5[1]
    z_labels = [r["scenario"] for r in t5_zoned]
    z_estops = [r["estop_rate_pct"] for r in t5_zoned]
    z_slows = [r["slowdown_only_rate_pct"] for r in t5_zoned]
    z_cols = ["#2ecc71" if r["pass_estop_criteria"] else "#e74c3c" for r in t5_zoned]
    xp = np.arange(len(t5_zoned))
    ax_z.bar(xp - 0.18, z_estops, width=0.35, color=z_cols, edgecolor="black", lw=0.6, label="E-Stop Rate (%) [Green=Pass, Red=Control Fail]")
    ax_z.bar(xp + 0.18, z_slows, width=0.35, color="#f39c12", edgecolor="black", lw=0.6, label="Front Slowdown-Only Rate (%)")
    for idx_z in range(len(xp)):
        ax_z.text(xp[idx_z] - 0.18, z_estops[idx_z] + 2.0, f"{z_estops[idx_z]:.0f}%", ha="center", fontsize=7.5, fontweight="bold")
        if z_slows[idx_z] > 0:
            ax_z.text(xp[idx_z] + 0.18, z_slows[idx_z] + 2.0, f"{z_slows[idx_z]:.0f}%", ha="center", fontsize=7.5, color="#d35400", fontweight="bold")
    ax_z.set_xticks(xp)
    ax_z.set_xticklabels(z_labels, fontsize=7.6)
    ax_z.set_ylim(0, 118)
    ax_z.set_ylabel("Trigger Rate (%)")
    ax_z.set_title("Task 5b: MuJoCo 75° Rough Floor + 8x scheme_b_8_f1_omni Zoned Guard Validation", fontsize=11.0, fontweight="bold")
    ax_z.grid(True, axis="y", alpha=0.3)
    ax_z.legend(fontsize=8.5, loc="upper left")
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "task5_algorithms_9cases_matrix.png", dpi=180)
    plt.close(fig)

    # Figure 2: Task 6 Required stop threshold & Lateral 0.430m / Rear 0.460m vs leg map (primary baseline decel=2.0 m/s^2)
    g20 = [r for r in t6_data["grid_rows"] if abs(r["braking_decel_mps2_assumed"] - 2.0) < 1e-6]
    lats = [50, 100, 105, 130, 150, 180, 205, 300, 500, 750, 1000]
    spds = [0.1, 0.2, 0.3, 0.35, 0.4, 0.5, 0.8]
    req_mat = np.zeros((len(spds), len(lats)))
    c430_mat = np.zeros((len(spds), len(lats)))
    crear_mat = np.zeros((len(spds), len(lats)))
    for i, v in enumerate(spds):
        for j, l in enumerate(lats):
            r = next(x for x in g20 if abs(x["approach_speed_mps"] - v) < 1e-6 and x["total_latency_ms"] == l)
            req_mat[i, j] = r["required_stop_threshold_m"]
            c430_mat[i, j] = 0.0 if r["lateral_slant430_collided"] else 1.0
            crear_mat[i, j] = 0.0 if r["rear_slant460_vs_leg694_collided"] else 1.0

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.4))
    ax = axes[0]
    im0 = ax.imshow(req_mat, cmap="YlOrRd", aspect="auto")
    ax.set_yticks(np.arange(len(spds)))
    ax.set_yticklabels([f"{v:.2g} m/s" for v in spds])
    ax.set_xticks(np.arange(len(lats)))
    ax.set_xticklabels([f"{l}" for l in lats], rotation=35, fontsize=8)
    ax.set_xlabel("Total Latency (ms)")
    ax.set_ylabel("Approach Speed (m/s)")
    ax.set_title("Required Lat Stop Thresh (m)\n[Offset=0.157m, a=2.0m/s², Margin=0.10m]", fontsize=9.8)
    for i in range(len(spds)):
        for j in range(len(lats)):
            ax.text(j, i, f"{req_mat[i,j]:.2f}", ha="center", va="center", fontsize=7.0, color="black")
    plt.colorbar(im0, ax=ax, fraction=0.04)

    for ax, mat_c, k_col, k_clr, ttl in [
        (axes[1], c430_mat, "lateral_slant430_collided", "lateral_slant430_min_clearance_m", "Lateral Slant3D E-Stop (0.430m)\nvs CropBox (±0.315m)"),
        (axes[2], crear_mat, "rear_slant460_vs_leg694_collided", "rear_slant460_vs_leg694_min_clearance_m", "Rear Slant3D E-Stop (0.460m)\nvs Real Knee (-0.694m)"),
    ]:
        ax.imshow(mat_c, cmap="RdYlGn", vmin=-0.1, vmax=1.1, aspect="auto")
        ax.set_yticks(np.arange(len(spds)))
        ax.set_yticklabels([f"{v:.2g} m/s" for v in spds])
        ax.set_xticks(np.arange(len(lats)))
        ax.set_xticklabels([f"{l}" for l in lats], rotation=35, fontsize=8)
        ax.set_xlabel("Total Latency (ms)")
        ax.set_title(ttl, fontsize=9.8)
        for i in range(len(spds)):
            for j in range(len(lats)):
                r = next(x for x in g20 if abs(x["approach_speed_mps"] - spds[i]) < 1e-6 and x["total_latency_ms"] == lats[j])
                clr_cm = r[k_clr] * 100.0
                lbl = f"COL\n{clr_cm:.0f}" if r[k_col] else f"SAFE\n{clr_cm:.0f}cm"
                ax.text(j, i, lbl, ha="center", va="center", fontsize=6.4, fontweight="bold")

    fig.suptitle("Task 6: Locked M1-M4 Safety Matrix (5m=180/205ms vs Opt 2m=105/130ms, Primary a=2.0m/s²)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "task6_latency_speed_safety.png", dpi=180)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t5_rows = run_task5_9_edge_cases()
    t5_zoned = run_task5_zoned_rough_mujoco()
    t6_data = run_task6_latency_and_braking()
    plot_task5_and_6(t5_rows, t5_zoned, t6_data)
    payload = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "baseline": "M1 620-815mm (base_z=0.5003m) + M2 Frozen 8x flush scheme_b_8_f1_omni (Fc=+10°, FC/W=-10°, RCz=+0.088m, RBx=-0.427m) + Coupled Guard (0.430/0.460m)",
        "task5_10cases_summary": t5_rows,
        "task5_zoned_rough_mujoco": t5_zoned,
        "task6_trigger_schedules": t6_data["schedule_rows"],
        "task6_inplace_yaw_rotation": t6_data["yaw_rows"],
        "task6_zoned_braking_verify": t6_data["zoned_verify"],
        "braking_assumption_disclaimer": "Braking deceleration (primary a=2.0 m/s^2, wet/slip limit 1.5 m/s^2) and 40ms actuator deadtime are ASSUMED_BRAKING_MODEL pending real hardware stopping tests.",
    }
    (RESULTS_DIR / "task5_6_summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"Tasks 5 & 6 completed in {payload['elapsed_s']}s.")


if __name__ == "__main__":
    main()
