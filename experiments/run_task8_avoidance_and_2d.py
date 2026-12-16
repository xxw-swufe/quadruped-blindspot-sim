"""M4 Execution Script: Task 8 - Active Obstacle Avoidance & 2D LiDAR Comparison (Locked M1-M4 Baseline).

Aligned with:
  - M1 Calibrated B2: `measured_620_815`, `base_z = 0.5003 m`, Helios 5515 optical center `0.7058 m`, `mj_ray`
  - M2 Frozen 8x A21 flush (`scheme_b_8_f1_omni`): `H70xV50`, `F_C +10°`, `FC [0.400,±0.081,+0.078]/±52°/-10°`, `W [-0.030,±0.158,0.0]/-10°`, `RC z=+0.088 m/-5°`, `RB_C x=-0.427 m/0°`
  - M3 Coupled Guard: `0.430 / 0.460 / 0.480 m` E-stop + `<0.48/0.50 m` rough-ground gate + `0.15` pre-brake + `confirm=2`
  - Finite Braking Dynamics: `dt = 0.05 s`, `200 ms` sensor delay (`180/205 ms` envelope), `a = 2.0 m/s²` (`1.5 m/s²` wet limit)
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import time
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from configs.layouts.ultrasonic_candidates import build_layout_sensors
from controllers.motion_library import generate_motion_library
from geometry.envelope import AxisAlignedBox, cropbox_self_filter
from geometry.raycaster import SceneRaycaster
from geometry.scene_builder import B2SceneBuilder, ObstacleSpec, set_b2_pose
from navigation.local_costmap import LayeredLocalCostmap, UltrasonicLayerMeta
from navigation.local_planner import SimplifiedLocalPlanner
from safety.distance_filter import FilterAlgorithm, SensorSafetyConfig, UltrasonicSafetyFilter
from sensors.datatypes import HitEntityType, SafetyCommand, UltrasonicObservation, UltrasonicStatus
from sensors.helios_5515 import Helios5515Config, Helios5515Sensor
from sensors.lidar_2d import Lidar2DConfig, Lidar2DSensor, LidarGlassMode
from sensors.ultrasonic import EchoMode, GroundEchoModel

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"


def _compute_suite_bom(suite_name: str, costs_cfg: dict) -> Tuple[int, float]:
    """Compute extra sensor count and hardware BOM cost from external costs.yaml (A21 actual ¥93)."""
    us_unit = float(costs_cfg["sensors"]["dyp_a21_dual_angle"]["unit_price_rmb"])
    d6_unit = float(costs_cfg["sensors"]["coin_d6"]["unit_price_rmb"])
    stl_unit = float(costs_cfg["sensors"]["ld_stl19p"]["unit_price_rmb"])
    harness = float(costs_cfg["accessories"]["waterproof_harness_and_bracket_per_sensor"]["unit_price_rmb"])
    rs485_eth = float(costs_cfg["accessories"]["rs485_to_eth_module"]["unit_price_rmb"])
    uart_bus = float(costs_cfg["accessories"]["uart_to_industrial_bus_adapter"]["unit_price_rmb"])

    if suite_name == "S0_5515_only":
        return 0, 0.0
    if "8xA21" in suite_name and "1xD6" not in suite_name and "2xD6" not in suite_name:
        return 8, round(8 * (us_unit + harness) + rs485_eth, 2)
    if suite_name == "S2_5515_1xD6":
        return 1, round(1 * (d6_unit + harness) + uart_bus, 2)
    if suite_name == "S2_5515_1xSTL19P":
        return 1, round(1 * (stl_unit + harness) + uart_bus, 2)
    if suite_name == "S3_5515_2xD6":
        return 2, round(2 * (d6_unit + harness) + uart_bus, 2)
    if suite_name == "S3_5515_2xSTL19P":
        return 2, round(2 * (stl_unit + harness) + uart_bus, 2)
    if suite_name == "S4_5515_8xA21_1xD6":
        return 9, round(8 * (us_unit + harness) + rs485_eth + 1 * (d6_unit + harness) + uart_bus, 2)
    if suite_name == "S5_5515_8xA21_2xD6":
        return 10, round(8 * (us_unit + harness) + rs485_eth + 2 * (d6_unit + harness) + uart_bus, 2)
    raise ValueError(suite_name)


def build_sensor_suite(suite_name: str, helios_cfg: dict, lidar2d_cfg: dict):
    """Instantiate M1/M2-aligned sensor suites for S0-S5 comparison."""
    s5515 = Helios5515Sensor(
        Helios5515Config.from_yaml_dict(helios_cfg, "measured_b2_real_cage", azimuth_step_deg=4.0)
    )
    us_sensors = []
    if "8xA21" in suite_name:
        is_narrow = "H65V40" in suite_name
        hf_nat, vf_nat = (40.0, 65.0) if is_narrow else (50.0, 70.0)
        fc_p = 5.0 if is_narrow else 10.0
        us_sensors = build_layout_sensors(
            "scheme_b_8_f1_omni", "A21_Frozen_8x", hf_nat, vf_nat, roll_deg=90.0,
            mount_z_m=-0.06, pitch_up_deg=-5.0, min_range_m=0.03, max_range_m=5.0,
            echo_mode=EchoMode.NEAREST_VALID, ground_echo_model=GroundEchoModel.SPECULAR_ANGLE_GATED,
            use_waist_cleared_x=True, num_rays=25, layered_z_mode="auto",
            front_center_pitch_deg=fc_p, rear_center_pitch_deg=0.0,
        )
        for s in us_sensors:
            # Rough diffuse cement floor <= 75 deg active across ALL episodes!
            s.cfg.ground_max_incidence_deg = 75.0

    l2d_sensors = []
    if "1xD6" in suite_name or "1xSTL19P" in suite_name:
        is_stl = "STL19P" in suite_name
        spec = lidar2d_cfg["sensors"]["ld_stl19p" if is_stl else "coin_d6"]
        mnt = lidar2d_cfg["candidate_mounts_base_link"]["single_rear"][0]
        l2d_sensors.append(
            Lidar2DSensor(
                Lidar2DConfig(
                    mnt["sensor_id"], spec["model"], np.array(mnt["mount_xyz_m"]), np.array(mnt["mount_rpy_deg"]),
                    angle_increment_deg=2.0,
                    min_range_m=float(spec["min_range_m"]),
                    max_range_m=float(spec["max_range_m"]),
                    supports_glass_hypothesis=is_stl,
                    glass_angle_limit_deg=5.0 if is_stl else 0.0,
                    glass_mode=LidarGlassMode.STL19P_NORMAL_5DEG if is_stl else LidarGlassMode.GLASS_MISS_PENETRATE,
                )
            )
        )
    elif "2xD6" in suite_name or "2xSTL19P" in suite_name:
        is_stl = "STL19P" in suite_name
        spec = lidar2d_cfg["sensors"]["ld_stl19p" if is_stl else "coin_d6"]
        for mnt in lidar2d_cfg["candidate_mounts_base_link"]["dual_side_rear"]:
            l2d_sensors.append(
                Lidar2DSensor(
                    Lidar2DConfig(
                        mnt["sensor_id"], spec["model"], np.array(mnt["mount_xyz_m"]), np.array(mnt["mount_rpy_deg"]),
                        angle_increment_deg=2.0,
                        min_range_m=float(spec["min_range_m"]),
                        max_range_m=float(spec["max_range_m"]),
                        supports_glass_hypothesis=is_stl,
                        glass_angle_limit_deg=5.0 if is_stl else 0.0,
                        glass_mode=LidarGlassMode.STL19P_NORMAL_5DEG if is_stl else LidarGlassMode.GLASS_MISS_PENETRATE,
                    )
                )
            )
    return s5515, us_sensors, l2d_sensors


def get_scenarios_A_to_L() -> Dict[str, dict]:
    """Define 12 repeatable industrial scenarios A-L on M1/M2/M3 locked baseline."""
    return {
        "A_front_box_left_glass": {
            "obstacles": [
                ObstacleSpec("obs_front_box", "box", (1.35, 0.0, 0.40), (0.22, 0.28, 0.40)),
                ObstacleSpec("glass_left_wall", "box", (0.50, 0.56, 0.80), (1.60, 0.008, 0.80), is_glass=True),
                ObstacleSpec("obs_far_wall", "box", (0.70, 2.60, 0.90), (3.00, 0.05, 0.90)),
            ],
            "goal_world": np.array([2.50, 0.0]),
            "pref_cmd": (0.38, 0.14, 0.0),
            "allow_bypass": True,
            "is_avoidance_task": True,
            "expect_no_obstacle": False,
        },
        "B_front_box_right_pillar": {
            "obstacles": [
                ObstacleSpec("obs_front_box", "box", (1.35, 0.0, 0.40), (0.22, 0.28, 0.40)),
                ObstacleSpec("obs_left_block_pillar", "cylinder", (0.95, 0.72, 0.40), (0.08, 0.40)),
                ObstacleSpec("obs_right_pillar", "cylinder", (1.05, -1.60, 0.40), (0.06, 0.40)),
            ],
            "goal_world": np.array([2.50, 0.0]),
            "pref_cmd": (0.38, -0.05, 0.0),
            "allow_bypass": True,
            "is_avoidance_task": True,
            "expect_no_obstacle": False,
        },
        "C_reverse_rear_low_obs": {
            "obstacles": [
                # h=0.22m rear obstacle inside 5515 rear downward blind shadow at base_z=0.5003m
                ObstacleSpec("obs_rear_low", "box", (-1.30, 0.0, 0.11), (0.14, 0.34, 0.11)),
            ],
            "goal_world": np.array([-2.2, 0.0]),
            "pref_cmd": (-0.35, 0.0, 0.0),
            "allow_bypass": False,
            "is_avoidance_task": False,
            "expect_no_obstacle": False,
        },
        "D_narrow_corridor_strafe": {
            "obstacles": [
                ObstacleSpec("glass_corridor_L", "box", (0.0, 0.62, 0.80), (1.60, 0.008, 0.80), is_glass=True),
                ObstacleSpec("obs_corridor_R", "box", (0.0, -1.25, 0.50), (1.60, 0.05, 0.50)),
            ],
            "goal_world": np.array([0.0, 1.50]),
            "pref_cmd": (0.0, 0.35, 0.0),
            "allow_bypass": False,
            "is_avoidance_task": False,
            "expect_no_obstacle": False,
        },
        "E_inplace_yaw_glass_corner": {
            "obstacles": [
                ObstacleSpec("glass_corner_panel", "box", (-0.10, 0.66, 0.80), (1.40, 0.008, 0.80), is_glass=True),
                ObstacleSpec("obs_far_bg", "box", (-0.10, 2.50, 0.80), (2.50, 0.05, 0.80)),
            ],
            "goal_world": np.array([0.0, 0.0]),
            "pref_cmd": (0.0, 0.0, 0.60),  # Locked wz <= 0.60 rad/s
            "allow_bypass": False,
            "is_avoidance_task": False,
            "expect_no_obstacle": False,
        },
        "F_side_low_obstacle": {
            "obstacles": [
                # Rear-quarter low h=0.22m obstacle inside 5515 rear-side blind shadow
                ObstacleSpec("obs_rear_quarter_low", "box", (-1.35, -0.22, 0.11), (0.14, 0.24, 0.11)),
            ],
            "goal_world": np.array([-2.3, -0.6]),
            "pref_cmd": (-0.32, -0.05, 0.0),
            "allow_bypass": True,
            "is_avoidance_task": True,
            "expect_no_obstacle": False,
        },
        "G_obstacle_free_leg_motion": {
            "obstacles": [],
            "goal_world": np.array([1.8, 0.0]),
            "pref_cmd": (0.40, 0.0, 0.0),
            "allow_bypass": True,
            "is_avoidance_task": False,
            "expect_no_obstacle": True,
            "use_walk_gait": True,
        },
        "H_slope_and_roll_pitch": {
            "obstacles": [],
            "goal_world": np.array([1.8, 0.0]),
            "pref_cmd": (0.40, 0.0, 0.0),
            "allow_bypass": True,
            "is_avoidance_task": False,
            "expect_no_obstacle": True,
            "floor_slope_deg": (5.0, 0.0),
            "body_tilt_deg": (4.0, 3.0),
        },
        "I_dynamic_sudden_nearfield": {
            "obstacles": [
                ObstacleSpec("obs_dynamic_intruder", "box", (0.35, 0.72, 0.25), (0.12, 0.12, 0.25)),
            ],
            "goal_world": np.array([1.8, 0.0]),
            "pref_cmd": (0.35, 0.06, 0.0),
            "allow_bypass": True,
            "is_avoidance_task": True,
            "expect_no_obstacle": False,
            "dynamic_intruder_vy": -0.35,  # Sweeps inward across front-left path!
        },
        "J_sensor_fault_delay_degraded": {
            "obstacles": [
                ObstacleSpec("obs_rear_fault_case", "box", (-1.38, 0.0, 0.11), (0.12, 0.35, 0.11)),
            ],
            "goal_world": np.array([-2.2, 0.0]),
            "pref_cmd": (-0.35, 0.0, 0.0),
            "allow_bypass": False,
            "is_avoidance_task": False,
            "expect_no_obstacle": False,
            "fault_dropout_id": "RB_C_rear",
            "fault_dropout_2d": True,
            "extra_delay_steps": 7,  # Degraded 350ms delay
        },
        "K_low_duck_under_085m_memory": {
            "obstacles": [
                # Low acrylic/glass speed-bump h=0.24m starting at dx=1.075m ahead (seen by F_C +10° at t=0..0.7s,
                # then ducks below F_C bottom ray -14.5° when dx<0.77m -> protected by <0.95m costmap memory!).
                ObstacleSpec("glass_low_curb", "box", (1.65, 0.0, 0.12), (0.14, 0.50, 0.12), is_glass=True),
            ],
            "goal_world": np.array([2.80, 0.0]),
            "pref_cmd": (0.40, 0.0, 0.0),
            "allow_bypass": True,
            "is_avoidance_task": True,
            "expect_no_obstacle": False,
        },
        "L_patrol_08mps_45deg_glass": {
            "obstacles": [
                # 1.0m wide frameless glass door angled 45 deg along 0.80 m/s patrol corridor (gives realistic ~1.65m detection runway)
                ObstacleSpec("glass_45deg_door", "box", (2.15, 0.0, 0.80), (0.008, 0.50, 0.80), rpy_deg=(0, 0, 45.0), is_glass=True),
                ObstacleSpec("obs_far_bg_fwd", "box", (4.65, 0.0, 0.90), (0.05, 3.00, 0.90)),
            ],
            "goal_world": np.array([3.40, 0.0]),
            "pref_cmd": (0.80, 0.0, 0.0),  # Full locked patrol speed 0.80 m/s!
            "allow_bypass": True,
            "is_avoidance_task": True,
            "expect_no_obstacle": False,
        },
    }


def _min_clearance_to_obstacles_2d(
    robot_xy: np.ndarray,
    robot_yaw: float,
    footprint_xy: Tuple[float, float, float, float],
    obstacles: List[ObstacleSpec],
    dyn_shift_y: float = 0.0,
) -> float:
    """Exact 2D minimum clearance between rotated robot footprint and obstacle AABBs/cylinders/OBBs."""
    if not obstacles:
        return 9.99
    fx0, fx1, fy0, fy1 = footprint_xy
    xs = np.concatenate([np.linspace(fx0, fx1, 9), np.full(7, fx1), np.linspace(fx1, fx0, 9), np.full(7, fx0)])
    ys = np.concatenate([np.full(9, fy0), np.linspace(fy0, fy1, 7), np.full(9, fy1), np.linspace(fy1, fy0, 7)])
    c, s = np.cos(robot_yaw), np.sin(robot_yaw)
    wx = robot_xy[0] + c * xs - s * ys
    wy = robot_xy[1] + s * xs + c * ys

    min_d = 9.99
    for ob in obstacles:
        if ob.name in ("obs_far_wall", "obs_far_bg", "obs_corridor_R", "obs_far_bg_fwd"):
            continue
        ox = ob.pos_world[0]
        oy = ob.pos_world[1] + (dyn_shift_y if ob.name == "obs_dynamic_intruder" else 0.0)
        if ob.shape == "cylinder":
            r = ob.size[0]
            d = float(np.min(np.hypot(wx - ox, wy - oy) - r))
        else:
            yaw_o = np.deg2rad(ob.rpy_deg[2])
            co, so = np.cos(-yaw_o), np.sin(-yaw_o)
            lx = co * (wx - ox) - so * (wy - oy)
            ly = so * (wx - ox) + co * (wy - oy)
            hx, hy = ob.size[0], ob.size[1]
            dx = np.maximum(0.0, np.abs(lx) - hx)
            dy = np.maximum(0.0, np.abs(ly) - hy)
            d = float(np.min(np.hypot(dx, dy)))
        min_d = min(min_d, d)
    return min_d


def _step_velocity_with_decel(v_act: np.ndarray, v_cmd: np.ndarray, max_decel_mps2: float, dt: float) -> np.ndarray:
    """Apply finite braking deceleration & realistic acceleration limits on each axis."""
    out = np.zeros(3, dtype=np.float64)
    limits_lin = max_decel_mps2 * dt
    limits_acc = 2.5 * dt
    for idx in range(2):
        dv = v_cmd[idx] - v_act[idx]
        # Decelerating toward 0 or reversing uses max_decel_mps2; speeding up uses max_accel
        is_braking = (abs(v_cmd[idx]) < abs(v_act[idx])) or (v_cmd[idx] * v_act[idx] < -1e-6)
        step_lim = limits_lin if is_braking else limits_acc
        out[idx] = v_act[idx] + float(np.clip(dv, -step_lim, step_lim))
    # Angular decel 3.0 rad/s^2
    dw = v_cmd[2] - v_act[2]
    out[2] = v_act[2] + float(np.clip(dw, -3.0 * dt, 3.0 * dt))
    return out


def run_single_trial(
    suite_name: str,
    scen_name: str,
    scen: dict,
    m: mujoco.MjModel,
    d: mujoco.MjData,
    rc: SceneRaycaster,
    dyn_gid: int,
    dyn_init_y: float,
    b2_cfg: dict,
    helios_cfg: dict,
    lidar2d_cfg: dict,
    costs_cfg: dict,
    walk_frames: list,
    braking_decel_mps2: float = 2.0,
) -> dict:
    """Run one closed-loop episode of (sensor suite x scenario) in MuJoCo with finite braking & sensor delay."""
    s5515, us_sensors, l2d_sensors = build_sensor_suite(suite_name, helios_cfg, lidar2d_cfg)
    if dyn_gid >= 0:
        m.geom_pos[dyn_gid, 1] = dyn_init_y

    env_cfg = b2_cfg["envelopes_base_link"]
    box_cons = AxisAlignedBox("cons", **env_cfg["self_filter_box_conservative_legs"])
    fp_d = env_cfg["planning_collision_footprint"]
    fp_xy = (fp_d["xmin"], fp_d["xmax"], fp_d["ymin"], fp_d["ymax"])
    # True dynamic swept leg envelope including -0.6939m knee protrusion!
    fp_swept = (-0.6939, 0.4836, -0.3033, 0.3033)

    s_cfgs = []
    us_meta = {}
    for us in us_sensors:
        sid = us.cfg.sensor_id
        eff_h_deg = us.effective_hv_fov_deg[0]
        if sid == "F_C_front":
            tags = ("FORWARD",)
            stop_th = 0.480
            slow_th = 1.20
            rec_th = 1.30
            max_guard = None
            en_slow = True
            clutter_floor = None
            ingest_max = 1.25  # Keeps F_C clear of >=1.32m 5° slope rough floor while mapping all nearfield <=1.25m
        elif sid.startswith("FC"):
            tags = ("FORWARD", "LEFT", "YAW_LEFT") if "L" in sid else ("FORWARD", "RIGHT", "YAW_RIGHT")
            stop_th = 0.430
            slow_th = 0.48
            rec_th = 0.46
            max_guard = 0.48
            en_slow = False
            clutter_floor = 0.50
        elif sid.startswith("W"):
            tags = ("LEFT", "YAW_LEFT") if "L" in sid else ("RIGHT", "YAW_RIGHT")
            stop_th = 0.430
            slow_th = 0.48
            rec_th = 0.46
            max_guard = 0.48
            en_slow = False
            clutter_floor = 0.50
        elif sid.startswith("RC"):
            tags = ("REAR", "LEFT", "YAW_LEFT") if "L" in sid else ("REAR", "RIGHT", "YAW_RIGHT")
            stop_th = 0.460
            slow_th = 0.50
            rec_th = 0.46
            max_guard = 0.50
            en_slow = False
            clutter_floor = 0.50
        else:  # RB_C_rear
            tags = ("REAR",)
            stop_th = 0.460
            slow_th = 0.50
            rec_th = 0.46
            max_guard = 0.50
            en_slow = False
            clutter_floor = 0.80  # RB_C p=0° sees rough 75° ground only >=0.812m on slope / 1.062m flat!
            ingest_max = 1.50
        if sid != "F_C_front" and sid != "RB_C_rear":
            ingest_max = 1.50

        s_cfgs.append(
            SensorSafetyConfig(
                sensor_id=sid,
                direction_tags=tags,
                suspect_self_max_m=0.20,
                stop_threshold_m=stop_th,
                slowdown_threshold_m=slow_th,
                recovery_threshold_m=rec_th,
                timeout_s=0.60,
                sudden_jump_prev_window_m=0.85,
                max_effective_guard_range_m=max_guard,
                enable_slowdown=en_slow,
                post_stop_blindzone_latch=True,
                confirm_suspect_frames=2,
                suspect_pre_brake_scale=0.15,
            )
        )
        us_meta[sid] = UltrasonicLayerMeta(
            sensor_id=sid,
            mount_xy_base=(float(us.cfg.mount_xyz_m[0]), float(us.cfg.mount_xyz_m[1])),
            yaw_rad=float(np.deg2rad(us.cfg.yaw_deg)),
            h_fov_rad=float(np.deg2rad(eff_h_deg)),
            max_range_m=float(us.cfg.max_range_m),
            min_ground_clutter_range_m=clutter_floor,
            costmap_ingest_max_range_m=ingest_max,
        )

    safety_filter = UltrasonicSafetyFilter(FilterAlgorithm.ALGO_D_FULL_GUARD, s_cfgs)
    costmap = LayeredLocalCostmap(size_m=7.0, resolution_m=0.05, memory_protect_radius_m=1.15)
    planner = SimplifiedLocalPlanner(
        footprint_xy=fp_xy, safety_margin_m=0.11, horizon_s=0.85,
        max_fwd_mps=0.80, max_reverse_mps=0.40, max_lat_mps=0.40, max_wz_rads=0.60,
    )

    real_pose = b2_cfg["audited_geometry_m"]["measured_real_b2_pose"]
    standing_z = float(real_pose["base_z_above_ground_m"])
    q_stand = np.array(real_pose["q_leg_rad"] * 4, dtype=np.float64)
    tilt_roll, tilt_pitch = scen.get("body_tilt_deg", (0.0, 0.0))
    slope_roll, slope_pitch = scen.get("floor_slope_deg", (0.0, 0.0))
    tan_sr = float(np.tan(np.deg2rad(slope_roll)))
    tan_sp = float(np.tan(np.deg2rad(slope_pitch)))

    robot_xy = np.array([0.0, 0.0], dtype=np.float64)
    robot_yaw = 0.0
    dt = 0.05  # 20 Hz closed loop
    max_steps = 360  # 18.0 s max so wide detours aren't truncated at 15.0s
    path_len = 0.0
    min_clr = 9.99
    min_clr_swept = 9.99
    collided = False
    false_stops = 0
    safety_stops = 0
    reached_goal = False
    still_steps = 0

    # Base delay: 2mFast = 2 steps (100ms, representing 105-130ms); standard = 4 steps (200ms, representing 180-205ms)
    base_delay_steps = 2 if "2mFast" in suite_name else 4
    eff_delay_steps = int(scen.get("extra_delay_steps", base_delay_steps))
    obs_delay_queue: List[List[UltrasonicObservation]] = []
    fault_sid = scen.get("fault_dropout_id", "")
    fault_2d = bool(scen.get("fault_dropout_2d", False))

    # Steady-state approach initial speed + 1-tick (50ms ~ 40ms) actuator deadtime queue
    v_actual = np.array(scen["pref_cmd"], dtype=np.float64)
    cmd_pending = np.array(scen["pref_cmd"], dtype=np.float64)

    for step in range(max_steps):
        t_s = step * dt
        dyn_shift_y = 0.0
        if dyn_gid >= 0:
            dyn_shift_y = max(-0.42, scen.get("dynamic_intruder_vy", 0.0) * t_s)
            m.geom_pos[dyn_gid, 1] = dyn_init_y + dyn_shift_y

        q_leg = walk_frames[step % len(walk_frames)].leg_joints_12 if scen.get("use_walk_gait") else q_stand
        rot_b = Rotation.from_euler("xyz", [tilt_roll, tilt_pitch, np.rad2deg(robot_yaw)], degrees=True)
        q_xyzw = rot_b.as_quat()
        base_quat = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]])
        base_pos = np.array([robot_xy[0], robot_xy[1], standing_z])
        set_b2_pose(m, d, base_pos, base_quat, q_leg)

        # 1. Helios 5515 scan at 10 Hz (matches real 10 Hz spec) + slope-aware ground filtering
        if step % 2 == 0 and (still_steps < 6 or dyn_gid >= 0):
            rc.include_glass = False
            pcd_5515, _ = s5515.scan(rc, base_pos, base_quat, timestamp_s=t_s, cutoff_m=5.0)
            rc.include_glass = True
            pts_5515 = cropbox_self_filter(pcd_5515.points_xyz, box_cons)["filtered_points"]
            if len(pts_5515) > 0:
                pts_w = rot_b.apply(pts_5515) + base_pos
                z_ground_w = pts_w[:, 0] * (-tan_sp) + pts_w[:, 1] * tan_sr
                obs_5515_xy = pts_5515[(pts_w[:, 2] - z_ground_w) > 0.06, :2]
            else:
                obs_5515_xy = np.empty((0, 2), dtype=np.float64)

            # 2. Optional 2D LiDAR scans
            l2d_xy_list = []
            for s2d in l2d_sensors:
                if fault_2d and step >= 2 and "rear" in s2d.cfg.sensor_id:
                    continue
                scan_2d, _ = s2d.scan(rc, base_pos, base_quat, timestamp_s=t_s)
                if scan_2d.points_xyz_base is not None and len(scan_2d.points_xyz_base) > 0:
                    pts_2d = cropbox_self_filter(scan_2d.points_xyz_base, box_cons)["filtered_points"]
                    if len(pts_2d) > 0:
                        l2d_xy_list.append(pts_2d[:, :2])

            all_lidar_xy = np.vstack([obs_5515_xy] + l2d_xy_list) if l2d_xy_list else obs_5515_xy
            costmap.update_lidar_layer((0.34, 0.0), all_lidar_xy, clear_raytrace=True)

        # 3. Ultrasonic scans (skip re-raycast when parked in steady standstill without dynamic objects)
        if still_steps >= 6 and dyn_gid < 0:
            us_obs_now = list(obs_delay_queue[-1])
        else:
            us_obs_now = []
            for us in us_sensors:
                o_u, _ = us.measure(rc, base_pos, base_quat, timestamp_s=t_s)
                if us.cfg.sensor_id == fault_sid and step >= 2:
                    o_u = UltrasonicObservation(
                        o_u.sensor_id, t_s, np.inf, o_u.min_range_m, o_u.max_range_m, False, UltrasonicStatus.DROPOUT
                    )
                us_obs_now.append(o_u)

        if step == 0:
            # Pre-fill polling pipeline with initial steady-state readings to isolate true delay without fake boot dropout
            for _ in range(eff_delay_steps):
                obs_delay_queue.append(list(us_obs_now))
            us_obs_eff = us_obs_now
        else:
            obs_delay_queue.append(us_obs_now)
            us_obs_eff = obs_delay_queue.pop(0)

        if us_sensors:
            costmap.update_ultrasonic_layer(us_obs_eff, us_meta)
            scmd = safety_filter.update(t_s, us_obs_eff)
        else:
            scmd = SafetyCommand(timestamp_s=t_s, estop_or_stop=False, latched_stop=False, slowdown_scale=1.0)

        goal_rel_w = scen["goal_world"] - robot_xy
        c, s = np.cos(-robot_yaw), np.sin(-robot_yaw)
        goal_rel_b = np.array([c * goal_rel_w[0] - s * goal_rel_w[1], s * goal_rel_w[0] + c * goal_rel_w[1]])

        vx_cmd, vy_cmd, wz_cmd = planner.compute_velocity(
            goal_rel_b, scen["pref_cmd"], costmap, scmd, allow_active_bypass=scen["allow_bypass"]
        )

        # Apply 40-50ms actuator deadtime (execute previous cycle's pending cmd bounded by finite decel)
        v_actual = _step_velocity_with_decel(v_actual, cmd_pending, braking_decel_mps2, dt)
        cmd_pending = np.array([vx_cmd, vy_cmd, wz_cmd], dtype=np.float64)

        if scmd.estop_or_stop or (abs(vx_cmd) < 1e-3 and abs(vy_cmd) < 1e-3 and abs(wz_cmd) < 1e-3):
            if scen["expect_no_obstacle"]:
                false_stops += 1
            else:
                safety_stops += 1

        vx, vy, wz = float(v_actual[0]), float(v_actual[1]), float(v_actual[2])
        if abs(vx) < 1e-3 and abs(vy) < 1e-3 and abs(wz) < 1e-3 and abs(vx_cmd) < 1e-3 and abs(vy_cmd) < 1e-3:
            still_steps += 1
        else:
            still_steps = 0
        cw, sw = np.cos(robot_yaw), np.sin(robot_yaw)
        dxy = np.array([cw * vx - sw * vy, sw * vx + cw * vy]) * dt
        robot_xy += dxy
        robot_yaw += wz * dt
        path_len += float(np.linalg.norm(dxy))
        costmap.shift_robot_motion(vx * dt, vy * dt, wz * dt)

        clr = _min_clearance_to_obstacles_2d(robot_xy, robot_yaw, fp_xy, scen["obstacles"], dyn_shift_y)
        clr_sw = _min_clearance_to_obstacles_2d(robot_xy, robot_yaw, fp_swept, scen["obstacles"], dyn_shift_y)
        min_clr = min(min_clr, clr)
        min_clr_swept = min(min_clr_swept, clr_sw)
        if clr <= 0.0 or clr_sw <= 0.0:
            collided = True
            break

        if scen["is_avoidance_task"] and float(np.linalg.norm(scen["goal_world"] - robot_xy)) < 0.35:
            reached_goal = True
            break
        if scen["expect_no_obstacle"] and float(np.linalg.norm(scen["goal_world"] - robot_xy)) < 0.35:
            reached_goal = True
            break
        if still_steps >= 30 and dyn_gid < 0:
            break
        # Stop task completes once stopped cleanly
        if (not scen["is_avoidance_task"]) and (not scen["expect_no_obstacle"]) and safety_stops >= 5 and np.linalg.norm(v_actual) < 0.02:
            break

    n_sens, bom = _compute_suite_bom(suite_name, costs_cfg)
    return {
        "suite": suite_name,
        "decel_mps2": braking_decel_mps2,
        "scenario": scen_name,
        "extra_sensors": n_sens,
        "bom_cost_rmb": bom,
        "collided": bool(collided),
        "collision_protected": bool(not collided),
        "min_clearance_m": round(float(min_clr), 3),
        "min_clearance_swept_leg_m": round(float(min_clr_swept), 3),
        "false_stops": int(false_stops),
        "safety_stops": int(safety_stops),
        "active_avoidance_success": bool((not collided) and reached_goal) if scen["is_avoidance_task"] else None,
        "elapsed_sim_s": round((step + 1) * dt, 2),
        "path_length_m": round(path_len, 3),
    }


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    b2_cfg = yaml.safe_load((ROOT / "configs/robots/unitree_b2.yaml").read_text())
    helios_cfg = yaml.safe_load((ROOT / "configs/sensors/helios_5515.yaml").read_text())
    lidar2d_cfg = yaml.safe_load((ROOT / "configs/sensors/lidar_2d.yaml").read_text())
    costs_cfg = yaml.safe_load((ROOT / "configs/sensors/costs.yaml").read_text())
    builder = B2SceneBuilder(ROOT / b2_cfg["assets"]["mjcf_path"])

    real_pose = b2_cfg["audited_geometry_m"]["measured_real_b2_pose"]
    standing_z = float(real_pose["base_z_above_ground_m"])
    q_stand_leg = tuple(float(v) for v in real_pose["q_leg_rad"])
    walk_frames = generate_motion_library(n_cycle_frames=24, cycle_period_s=0.60, nom_stand_h=standing_z, q_stand_leg=q_stand_leg)["walk_forward"]

    suites = [
        "S0_5515_only",
        "S1_5515_8xA21_B8F1",
        "S1n_5515_8xA21_H65V40",
        "S1f_5515_8xA21_2mFast",
        "S2_5515_1xD6",
        "S2_5515_1xSTL19P",
        "S3_5515_2xD6",
        "S3_5515_2xSTL19P",
        "S4_5515_8xA21_1xD6",
        "S5_5515_8xA21_2xD6",
    ]
    scenarios = get_scenarios_A_to_L()

    scen_cache = {}
    for sc_name, sc in scenarios.items():
        slope = sc.get("floor_slope_deg", (0.0, 0.0))
        m = builder.build_model(
            obstacles=sc["obstacles"], remove_stock_unitree_lidar=True,
            cage_variant="measured_620_815", floor_slope_deg=slope,
        )
        d = mujoco.MjData(m)
        rc = SceneRaycaster(m, d, mesh_mode="visual", include_glass=True)
        dyn_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "obs_dynamic_intruder")
        dyn_init_y = float(m.geom_pos[dyn_gid, 1]) if dyn_gid >= 0 else 0.0
        scen_cache[sc_name] = (m, d, rc, dyn_gid, dyn_init_y)

    rows = []
    print(f"[Task 8] Running {len(suites)} suites x {len(scenarios)} scenarios = {len(suites)*len(scenarios)} closed-loop episodes (a=2.0 m/s^2, base_z=0.5003m, 75° rough floor)...")
    for sname in suites:
        for sc_name, sc in scenarios.items():
            m, d, rc, dyn_gid, dyn_init_y = scen_cache[sc_name]
            rows.append(
                run_single_trial(
                    sname, sc_name, sc, m, d, rc, dyn_gid, dyn_init_y,
                    b2_cfg, helios_cfg, lidar2d_cfg, costs_cfg, walk_frames, braking_decel_mps2=2.0,
                )
            )

    # Wet/slip limit sensitivity check (a=1.5 m/s^2) on Frozen 8x primary suite across all 12 scenarios
    wet_rows = []
    for sc_name, sc in scenarios.items():
        m, d, rc, dyn_gid, dyn_init_y = scen_cache[sc_name]
        wet_rows.append(
            run_single_trial(
                "S1_5515_8xA21_B8F1", sc_name, sc, m, d, rc, dyn_gid, dyn_init_y,
                b2_cfg, helios_cfg, lidar2d_cfg, costs_cfg, walk_frames, braking_decel_mps2=1.5,
            )
        )

    csv_path = RESULTS_DIR / "task8_s0_s5_scenarios_AJ.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    suite_summary = []
    n_avoid = sum(1 for s in scenarios.values() if s["is_avoidance_task"])
    for sname in suites:
        sub = [r for r in rows if r["suite"] == sname]
        avoid_sub = [r for r in sub if r["active_avoidance_success"] is not None]
        clr_vals = [r["min_clearance_swept_leg_m"] for r in sub if r["min_clearance_swept_leg_m"] < 9.0]
        suite_summary.append(
            {
                "suite": sname,
                "extra_sensors": sub[0]["extra_sensors"],
                "bom_cost_rmb": sub[0]["bom_cost_rmb"],
                "collisions_out_of_12": int(sum(1 for r in sub if r["collided"])),
                "collision_protection_success_out_of_12": int(sum(1 for r in sub if r["collision_protected"])),
                f"active_avoidance_success_out_of_{n_avoid}": int(sum(1 for r in avoid_sub if r["active_avoidance_success"])),
                "false_stops_in_G_H": int(sum(r["false_stops"] for r in sub if r["scenario"].startswith(("G_", "H_")))),
                "min_clearance_swept_worst_m": round(min(clr_vals), 3) if clr_vals else 9.99,
                "mean_avoidance_path_m": round(float(np.mean([r["path_length_m"] for r in avoid_sub])), 2),
                "mean_avoidance_time_s": round(float(np.mean([r["elapsed_sim_s"] for r in avoid_sub])), 2),
            }
        )

    scen_names = list(scenarios.keys())
    mat = np.zeros((len(suites), len(scen_names)))
    lbl_mat = [["" for _ in scen_names] for _ in suites]
    for i, sn in enumerate(suites):
        for j, scn in enumerate(scen_names):
            r = next(x for x in rows if x["suite"] == sn and x["scenario"] == scn)
            if r["collided"]:
                mat[i, j] = 0.0
                lbl_mat[i][j] = "COLLIDE"
            elif r["false_stops"] > 0 and scn.startswith(("G_", "H_")):
                mat[i, j] = 0.4
                lbl_mat[i][j] = f"F_STOP({r['false_stops']})"
            elif r["active_avoidance_success"] is True:
                mat[i, j] = 1.0
                lbl_mat[i][j] = f"BYPASS\n{r['min_clearance_swept_leg_m']*100:.0f}cm"
            elif r["active_avoidance_success"] is False:
                mat[i, j] = 0.7
                lbl_mat[i][j] = f"STOP_OK\n{r['min_clearance_swept_leg_m']*100:.0f}cm"
            else:
                mat[i, j] = 1.0
                lbl_mat[i][j] = f"SAFE\n{r['min_clearance_swept_leg_m']*100:.0f}cm" if r["min_clearance_swept_leg_m"] < 9.0 else "PASS"

    fig, ax = plt.subplots(figsize=(17.5, 6.8))
    ax.imshow(mat, cmap="RdYlGn", vmin=-0.1, vmax=1.1, aspect="auto")
    ax.set_yticks(np.arange(len(suites)))
    ax.set_yticklabels(suites, fontsize=9.0)
    ax.set_xticks(np.arange(len(scen_names)))
    ax.set_xticklabels(scen_names, rotation=24, ha="right", fontsize=8.2)
    for i in range(len(suites)):
        for j in range(len(scen_names)):
            ax.text(j, i, lbl_mat[i][j], ha="center", va="center", fontsize=7.2, fontweight="bold", color="black")
    ax.set_title("Task 8 (M1-M4 Aligned): Sensor Suites Across 12 Scenarios A-L (75° Rough Floor, a=2.0 m/s², 205ms Delay)", fontsize=11.5, fontweight="bold")
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "task8_s0_s5_scenarios_matrix.png", dpi=180)
    plt.close(fig)

    payload = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "baseline": "measured_620_815 (base_z=0.5003m) + Frozen 8x flush scheme_b_8_f1_omni (Fc=+10°, FC/W=-10°, RB_C=-0.427) + a=2.0 m/s^2 + 200ms polling delay",
        "note": "Simplified standalone local planner; does NOT claim equivalence to company's production nav software.",
        "suite_summary": suite_summary,
        "wet_limit_a15_s1_results": [
            {
                "scenario": r["scenario"],
                "collided": r["collided"],
                "min_clearance_swept_leg_m": r["min_clearance_swept_leg_m"],
                "false_stops": r["false_stops"],
                "active_avoidance_success": r["active_avoidance_success"],
            }
            for r in wet_rows
        ],
    }
    (RESULTS_DIR / "task8_summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"Task 8 completed in {payload['elapsed_s']}s.")


if __name__ == "__main__":
    main()
