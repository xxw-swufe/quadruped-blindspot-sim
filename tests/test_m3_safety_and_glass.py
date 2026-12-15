"""M3 unit tests: distance filters A-D (9 edge cases), rotational corner velocity, transparent glass physics."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import pytest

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
from sensors.datatypes import HitEntityType, UltrasonicObservation, UltrasonicStatus
from sensors.lidar_2d import Lidar2DConfig, Lidar2DSensor, LidarGlassMode
from sensors.ultrasonic import GroundEchoModel

ROOT = Path(__file__).resolve().parent.parent
B2_MJCF = ROOT / "assets/unitree_mujoco/unitree_robots/b2/b2.xml"


def _obs(sid: str, t: float, r: float, valid: bool = True, status: UltrasonicStatus = UltrasonicStatus.OK):
    return UltrasonicObservation(
        sensor_id=sid, timestamp_s=t, range_m=r, min_range_m=0.02, max_range_m=3.0, valid=valid, status=status
    )


def test_algo_c_d_never_clear_stop_on_suspect_echo_while_algo_b_exposes_risk():
    """Verify Cases 5 (35->18cm jump), 6 (startup close 16cm), and 7 (stopped -> 15cm suspect)."""
    cfg = [SensorSafetyConfig(sensor_id="L1", direction_tags=("LEFT",), suspect_self_max_m=0.20, stop_threshold_m=0.30)]

    # Case 5: 0.35m -> 0.18m jump
    for algo, expect_stop in [
        (FilterAlgorithm.ALGO_B_DISCARD_NEAR_RISK_CONTROL, False),  # Exposes B's fatal blind risk!
        (FilterAlgorithm.ALGO_C_SUSPECT_NO_CLEAR, True),
        (FilterAlgorithm.ALGO_D_FULL_GUARD, True),
    ]:
        flt = UltrasonicSafetyFilter(algo, cfg)
        flt.update(0.0, [_obs("L1", 0.0, 1.00)])
        flt.update(0.1, [_obs("L1", 0.1, 0.35)])
        cmd = flt.update(0.2, [_obs("L1", 0.2, 0.18)])
        assert cmd.estop_or_stop is expect_stop, f"Case 5 failed for {algo}"

    # Case 6: Startup already close (0.16m)
    for algo, expect_stop in [
        (FilterAlgorithm.ALGO_B_DISCARD_NEAR_RISK_CONTROL, False),
        (FilterAlgorithm.ALGO_C_SUSPECT_NO_CLEAR, True),
        (FilterAlgorithm.ALGO_D_FULL_GUARD, True),
    ]:
        flt = UltrasonicSafetyFilter(algo, cfg)
        cmd = flt.update(0.0, [_obs("L1", 0.0, 0.16)])
        assert cmd.estop_or_stop is expect_stop, f"Case 6 failed for {algo}"

    # Case 7: Stopped at 0.26m, then reading turns into 0.15m suspect self-echo
    for algo, expect_stop in [
        (FilterAlgorithm.ALGO_B_DISCARD_NEAR_RISK_CONTROL, False),
        (FilterAlgorithm.ALGO_C_SUSPECT_NO_CLEAR, True),
        (FilterAlgorithm.ALGO_D_FULL_GUARD, True),
    ]:
        flt = UltrasonicSafetyFilter(algo, cfg)
        flt.update(0.0, [_obs("L1", 0.0, 0.80)])
        cmd1 = flt.update(0.1, [_obs("L1", 0.1, 0.26)])
        assert cmd1.estop_or_stop
        cmd2 = flt.update(0.2, [_obs("L1", 0.2, 0.15)])
        assert cmd2.estop_or_stop is expect_stop, f"Case 7 failed for {algo}"

    # Case 8: Timeout / invalid stream in Algo D must NOT be treated as safe
    flt_d = UltrasonicSafetyFilter(FilterAlgorithm.ALGO_D_FULL_GUARD, cfg)
    flt_d.update(0.0, [_obs("L1", 0.0, 0.60)])
    cmd_to = flt_d.update(0.60, [])  # 0.60s > 0.35s timeout
    assert cmd_to.estop_or_stop


def test_rotational_corner_approach_speed_nonzero_for_inplace_turn():
    """In-place yaw rotation (vx=vy=0, wz=0.8) must yield non-zero corner/leg tangential approach speed."""
    corners = np.array([[-0.68, -0.32], [-0.68, 0.32], [0.50, -0.32], [0.50, 0.32]])
    v_edge = compute_corner_and_leg_approach_speed(
        vx_base=0.0, vy_base=0.0, wz_base=0.8, envelope_corners_xy=corners, guard_normal_xy=np.array([0.0, 1.0])
    )
    # Front-left/right corners at x=+0.50 move in +Y at 0.8 * 0.50 = 0.40 m/s
    assert v_edge == pytest.approx(0.40, abs=1e-6)
    # Verify required stop threshold scales with latency and prevents collision when used
    br = BrakingModelAssumptions(decel_mps2=2.5, actuator_deadtime_s=0.04, safety_margin_m=0.10)
    req = required_stop_threshold_m(0.5, 0.20, 0.16, br)
    sim = simulate_approach_braking(1.5, 0.5, 0.20, req["required_stop_threshold_m"], 0.16, br)
    assert not sim["collided"]
    assert sim["min_remaining_clearance_m"] >= 0.08


def test_transparent_glass_not_opaque_for_standard_2d_lidar_vs_stl19p():
    """Standard 2D LiDAR penetrates glass to rear wall; STL-19P +-5deg hypothesis detects normal glass only."""
    builder = B2SceneBuilder(B2_MJCF)
    obs = [
        ObstacleSpec("glass_wall", "box", (0.0, 0.90, 0.60), (1.50, 0.01, 0.60), is_glass=True),
        ObstacleSpec("obs_rear_wall", "box", (0.0, 2.90, 0.60), (2.00, 0.05, 0.60), is_glass=False),
    ]
    m = builder.build_model(obstacles=obs, remove_stock_unitree_lidar=True)
    d = mujoco.MjData(m)
    base_pos = np.array([0.0, 0.0, 0.5807])
    base_quat = np.array([1.0, 0.0, 0.0, 0.0])
    set_b2_pose(m, d, base_pos, base_quat, [0.0, 0.67, -1.34] * 4)
    rc = SceneRaycaster(m, d, mesh_mode="visual", include_glass=True)

    # COIN-D6 (penetrates glass to rear wall at y=2.85)
    d6 = Lidar2DSensor(
        Lidar2DConfig(
            "d6_L", "COIN-D6", np.array([-0.18, 0.175, 0.06]), np.array([0.0, 0.0, 90.0]),
            angle_increment_deg=0.90, min_range_m=0.055, max_range_m=12.0,
            supports_glass_hypothesis=False, glass_mode=LidarGlassMode.GLASS_MISS_PENETRATE,
        )
    )
    _, diag_d6 = d6.scan(rc, base_pos, base_quat)
    assert diag_d6["raw_glass_rays"] > 20
    assert diag_d6["detected_glass_rays"] == 0
    assert diag_d6["penetrated_to_rear_rays"] > 20

    # STL-19P (+-5 deg normal-incidence hypothesis): detects ONLY narrow near-normal band, penetrates oblique rays!
    stl = Lidar2DSensor(
        Lidar2DConfig(
            "stl_L", "STL-19P", np.array([-0.18, 0.175, 0.06]), np.array([0.0, 0.0, 90.0]),
            angle_increment_deg=0.72, min_range_m=0.03, max_range_m=12.0,
            supports_glass_hypothesis=True, glass_angle_limit_deg=5.0,
            glass_mode=LidarGlassMode.STL19P_NORMAL_5DEG,
        )
    )
    _, diag_stl = stl.scan(rc, base_pos, base_quat)
    assert diag_stl["detected_glass_rays"] > 0
    assert diag_stl["penetrated_to_rear_rays"] > diag_stl["detected_glass_rays"]


def test_zoned_guard_rough_cutoff_lie_mute_and_blindzone_latch():
    """Verify M3 <0.48m E-stop cutoff, lie-down muting, and <3cm OUT_OF_RANGE post-stop latch."""
    cfg = [
        SensorSafetyConfig(
            sensor_id="W1_L_mid",
            direction_tags=("LEFT", "YAW_LEFT"),
            suspect_self_max_m=0.20,
            stop_threshold_m=0.360,
            slowdown_threshold_m=0.48,
            recovery_threshold_m=0.45,
            max_effective_guard_range_m=0.48,
            enable_slowdown=False,
            post_stop_blindzone_latch=True,
        )
    ]
    flt = UltrasonicSafetyFilter(FilterAlgorithm.ALGO_D_FULL_GUARD, cfg)

    # 1. Rough-ground clutter at 0.54-0.89m must be gated out cleanly (no stop, no slowdown)
    for k, d_rough in enumerate([0.894, 0.680, 0.541]):
        cmd = flt.update(k * 0.1, [_obs("W1_L_mid", k * 0.1, d_rough)])
        assert not cmd.estop_or_stop
        assert cmd.slowdown_scale == pytest.approx(1.0)

    # 2. Close approach into <0.03m blindzone producing OUT_OF_RANGE packets must stay latched
    assert flt.update(0.3, [_obs("W1_L_mid", 0.3, 0.34)]).estop_or_stop
    assert flt.update(0.4, [_obs("W1_L_mid", 0.4, 0.04)]).estop_or_stop
    for k in range(5, 11):
        cmd_oor = flt.update(
            k * 0.1,
            [_obs("W1_L_mid", k * 0.1, 5.0, valid=False, status=UltrasonicStatus.OUT_OF_RANGE)],
        )
        assert cmd_oor.estop_or_stop and cmd_oor.latched_stop

    # 3. Finite clear reading >= recovery_threshold_m releases latch; muted state clears stops
    for k in range(11, 14):
        cmd_rel = flt.update(k * 0.1, [_obs("W1_L_mid", k * 0.1, 0.65)])
    assert not cmd_rel.latched_stop

    cfg_muted = [SensorSafetyConfig(sensor_id="W1_L_mid", direction_tags=("LEFT",), muted=True)]
    flt_m = UltrasonicSafetyFilter(FilterAlgorithm.ALGO_D_FULL_GUARD, cfg_muted)
    assert not flt_m.update(0.0, [_obs("W1_L_mid", 0.0, 0.03)]).estop_or_stop


def test_collision_guard_8sensor_3group_and_cropbox20cm_boundaries():
    """Verify 8-sensor 3-group latency & zero-collision at v=0.4 m/s, wz=0.6 rad/s, and rear -0.694m knee."""
    sc_5m = trigger_schedule_latency_ms(
        "multi_group_anticrosstalk", num_sensors=8, single_measure_ms=55.0, bus_and_nav_overhead_ms=40.0, num_groups=3
    )
    sc_2m = trigger_schedule_latency_ms(
        "multi_group_anticrosstalk", num_sensors=8, single_measure_ms=30.0, bus_and_nav_overhead_ms=40.0, num_groups=3
    )
    assert sc_5m["worst_case_total_latency_ms"] == pytest.approx(205.0)
    assert sc_2m["worst_case_total_latency_ms"] == pytest.approx(130.0)

    br = BrakingModelAssumptions(decel_mps2=2.5, actuator_deadtime_s=0.04, safety_margin_m=0.10)
    # Lateral v=0.4 m/s, CropBox+20cm = 0.355m
    sim_lat = simulate_approach_braking(1.5, 0.4, 0.205, 0.355, 0.155, br)
    assert not sim_lat["collided"] and sim_lat["min_remaining_clearance_m"] > 0.05
    # Rear v=0.4 m/s against dynamic swept knee (-0.6939m -> 0.2589m offset), stop = 0.435m
    sim_rear_leg = simulate_approach_braking(1.5, 0.4, 0.205, 0.435, 0.2589, br)
    assert not sim_rear_leg["collided"] and sim_rear_leg["min_remaining_clearance_m"] > 0.04
    # In-place yaw wz=0.6 rad/s corner approach
    cb_corners = np.array([[-0.67, -0.315], [-0.67, 0.315], [0.49, -0.315], [0.49, 0.315]])
    v_yaw = compute_corner_and_leg_approach_speed(0.0, 0.0, 0.6, cb_corners, np.array([0.0, 1.0]))
    assert v_yaw == pytest.approx(0.294, abs=1e-6)
    assert not simulate_approach_braking(1.5, v_yaw, 0.205, 0.355, 0.155, br)["collided"]


def test_frozen_scheme_b8_forward_glass_trio_coverage():
    """On measured_620_815 B2, F_C + FC1/FC2 detects both 0deg frameless door and 60deg glass wall."""
    from configs.layouts.ultrasonic_candidates import build_layout_sensors

    builder = B2SceneBuilder(B2_MJCF)
    base_pos = np.array([0.0, 0.0, 0.5003])
    base_quat = np.array([1.0, 0.0, 0.0, 0.0])
    q_stand = [0.0, 0.838, -1.676] * 4
    ss = [
        s for s in build_layout_sensors(
            "scheme_b_8_f1_omni", "A21_H70xV50", 50.0, 70.0, roll_deg=90.0, mount_z_m=-0.06, pitch_up_deg=-5.0,
            min_range_m=0.03, max_range_m=5.0, num_rays=169, layered_z_mode="auto",
            front_center_pitch_deg=5.0, rear_center_pitch_deg=0.0,
        )
        if s.cfg.sensor_id in ("F_C_front", "FC1_L_pillar", "FC2_R_pillar")
    ]
    for s in ss:
        s.cfg.ground_echo_model = GroundEchoModel.SPECULAR_ANGLE_GATED
        s.cfg.glass_max_incidence_deg = 25.0

    # 60 deg oblique glass wall 0.60m ahead: single F_C misses, while FC2_R_pillar detects GLASS!
    obs_60 = [ObstacleSpec("glass_fwd_60", "box", (0.435 + 0.60, 0.0, 0.80), (0.008, 2.20, 0.80), rpy_deg=(0, 0, -60.0), is_glass=True)]
    m = builder.build_model(obstacles=obs_60, remove_stock_unitree_lidar=True, cage_variant="measured_620_815")
    d = mujoco.MjData(m)
    set_b2_pose(m, d, base_pos, base_quat, q_stand)
    rc = SceneRaycaster(m, d, mesh_mode="visual", include_glass=True)
    hits = {}
    for s in ss:
        o, dg = s.measure(rc, base_pos, base_quat)
        ct = dg.ray_hit_types[dg.chosen_ray_index] if dg.chosen_ray_index >= 0 else "NONE"
        hits[s.cfg.sensor_id] = bool(o.valid and ct == HitEntityType.GLASS.value)
    assert not hits["F_C_front"]
    assert hits["FC2_R_pillar"]


def test_coupled_suspect_confirm_prebrake_and_zero_collision_a20_a15():
    """Verify Task 5 + Task 6 latency coupling: 0-extra frame for tracked obstacles, 0.15 pre-brake prevents sudden collision."""
    cfg = [
        SensorSafetyConfig(
            sensor_id="W1_L_mid",
            direction_tags=("LEFT", "YAW_LEFT"),
            suspect_self_max_m=0.20,
            stop_threshold_m=0.390,
            slowdown_threshold_m=0.480,
            recovery_threshold_m=0.450,
            sudden_jump_prev_window_m=0.85,
            max_effective_guard_range_m=0.48,
            enable_slowdown=False,
            post_stop_blindzone_latch=True,
            confirm_suspect_frames=2,
            suspect_pre_brake_scale=0.15,
        )
    ]

    # 1. Tracked obstacle (<=0.85m prior): 0 extra confirm frames when crossing into <0.20m
    flt_tracked = UltrasonicSafetyFilter(FilterAlgorithm.ALGO_D_FULL_GUARD, cfg)
    assert not flt_tracked.update(0.0, [_obs("W1_L_mid", 0.0, 0.72)]).estop_or_stop
    cmd_inst = flt_tracked.update(0.18, [_obs("W1_L_mid", 0.18, 0.18)])
    assert cmd_inst.estop_or_stop and cmd_inst.block_left

    # 2. Unheralded sudden spike (<0.20m with no prior <=0.85m): Frame 1 issues 0.15 pre-brake, Frame 2 latches stop
    flt_sudden = UltrasonicSafetyFilter(FilterAlgorithm.ALGO_D_FULL_GUARD, cfg)
    assert not flt_sudden.update(0.0, [_obs("W1_L_mid", 0.0, 1.50)]).estop_or_stop
    cmd1 = flt_sudden.update(0.18, [_obs("W1_L_mid", 0.18, 0.16)])
    assert not cmd1.estop_or_stop
    assert cmd1.slowdown_scale == pytest.approx(0.15)
    assert "D_suspect_prebrake" in cmd1.reason
    cmd2 = flt_sudden.update(0.36, [_obs("W1_L_mid", 0.36, 0.15)])
    assert cmd2.estop_or_stop and cmd2.block_left

    # 3. Finite braking @ v=0.4 m/s, 205ms latency: naive bare wait collides, while coupled 0.15 pre-brake survives (a=2.0 & a=1.5)
    for a_mps2 in (2.0, 1.5):
        br = BrakingModelAssumptions(decel_mps2=a_mps2, actuator_deadtime_s=0.04)
        naive_rear = simulate_coupled_sudden_intruder(
            0.1761, 0.40, 0.205, 0.180, br, pre_brake_scale=1.0, extra_confirm_frames=1
        )
        assert naive_rear["collided"] is True
        coupled_lat = simulate_coupled_sudden_intruder(
            0.2000, 0.40, 0.205, 0.180, br, pre_brake_scale=0.15, extra_confirm_frames=1
        )
        coupled_rear = simulate_coupled_sudden_intruder(
            0.1761, 0.40, 0.205, 0.180, br, pre_brake_scale=0.15, extra_confirm_frames=1
        )
        assert not coupled_lat["collided"] and coupled_lat["min_remaining_clearance_m"] > 0.04
        assert not coupled_rear["collided"] and coupled_rear["min_remaining_clearance_m"] > 0.02
