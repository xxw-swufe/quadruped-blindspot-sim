"""M4 unit tests: layered costmap glass protection (LiDAR NEVER clears ultrasonic glass) & local planner."""

from __future__ import annotations

import numpy as np

from navigation.local_costmap import LayeredLocalCostmap, UltrasonicLayerMeta
from navigation.local_planner import SimplifiedLocalPlanner
from sensors.datatypes import SafetyCommand, UltrasonicObservation, UltrasonicStatus


def test_costmap_lidar_never_clears_ultrasonic_glass():
    """CRITICAL INVARIANT (Section 18): LiDAR penetrating glass to 2.6m rear wall MUST NOT erase 0.6m ultrasonic glass."""
    cm = LayeredLocalCostmap(size_m=6.0, resolution_m=0.05)
    meta = {
        "L1": UltrasonicLayerMeta(
            sensor_id="L1",
            mount_xy_base=(0.0, 0.16),
            yaw_rad=np.pi / 2.0,  # +Y Left
            h_fov_rad=np.deg2rad(50.0),
            max_range_m=3.0,
        )
    }
    # Step 1: Ultrasonic detects glass wall at 0.55m from sensor (y = 0.16 + 0.55 = 0.71m)
    obs_glass = [
        UltrasonicObservation("L1", 0.1, 0.55, 0.03, 5.0, True, UltrasonicStatus.OK)
    ]
    cm.update_ultrasonic_layer(obs_glass, meta)
    ix_g = int(np.floor((0.0 + cm.half) / cm.res))
    iy_g = int(np.floor((0.71 + cm.half) / cm.res))
    assert cm.ultrasonic_layer[ix_g, iy_g] >= 0.85
    assert cm.get_fused_costmap()[ix_g, iy_g] >= 0.85

    # Step 2: Helios 5515 shoots straight through glass and hits rear wall at y = 2.60m (multiple frames!)
    lidar_pts = np.array([[x, 2.60] for x in np.linspace(-0.5, 0.5, 25)])
    for _ in range(5):
        cm.update_lidar_layer((0.34, 0.0), lidar_pts, clear_raytrace=True)

    # Ultrasonic glass occupancy at y=0.71m MUST remain completely intact!
    assert cm.ultrasonic_layer[ix_g, iy_g] >= 0.85
    assert cm.get_fused_costmap()[ix_g, iy_g] >= 0.85

    # Step 3: Single no-echo / dropout reading from ultrasonic MUST NOT clear the glass cone!
    obs_drop = [
        UltrasonicObservation("L1", 0.2, np.inf, 0.03, 5.0, False, UltrasonicStatus.DROPOUT)
    ]
    cm.update_ultrasonic_layer(obs_drop, meta)
    assert cm.ultrasonic_layer[ix_g, iy_g] >= 0.85


def test_simplified_local_planner_avoids_left_glass_and_bypasses_right():
    """With front box AND left glass wall on costmap, planner chooses rightward (-Y) bypass!"""
    cm = LayeredLocalCostmap(size_m=6.0, resolution_m=0.05)
    meta = {
        "L1": UltrasonicLayerMeta("L1", (0.0, 0.16), np.pi / 2.0, np.deg2rad(50.0), 3.0),
    }
    # Front box in lidar layer at x = 0.72m (0.22m ahead of xmax=0.50m, forcing bypass inside horizon)
    front_pts = np.array([[0.72, y] for y in np.linspace(-0.35, 0.35, 15)])
    cm.update_lidar_layer((0.34, 0.0), front_pts, clear_raytrace=False)
    # Left glass wall in ultrasonic layer at 0.35m from sensor (y = 0.51m)
    cm.update_ultrasonic_layer([UltrasonicObservation("L1", 0.1, 0.35, 0.03, 5.0, True, UltrasonicStatus.OK)], meta)

    planner = SimplifiedLocalPlanner(footprint_xy=(-0.68, 0.50, -0.32, 0.32), safety_margin_m=0.15)
    scmd = SafetyCommand(timestamp_s=0.1, estop_or_stop=False, latched_stop=False, slowdown_scale=0.8, block_left=True)
    vx, vy, wz = planner.compute_velocity(np.array([2.5, 0.0]), (0.35, 0.0, 0.0), cm, scmd, allow_active_bypass=True)
    # Must NOT move left (+Y), should move right (-Y) to bypass safely!
    assert vy < -0.05


def test_costmap_subcell_shift_no_sticking():
    """Repeated small (<0.5*res) steps accumulate cleanly without quantization sticking."""
    cm = LayeredLocalCostmap(size_m=4.0, resolution_m=0.05)
    cm.update_lidar_layer((0.0, 0.0), np.array([[1.20, 0.0]]), clear_raytrace=False)
    for _ in range(10):
        cm.shift_robot_motion(0.015, 0.0, 0.0)  # total +0.15m forward -> target shifts to x=1.05m
    occ_x = cm.grid_x[cm.lidar_layer >= 0.50]
    assert len(occ_x) >= 1
    assert abs(float(occ_x.mean()) - 1.05) <= 0.05


def test_costmap_rough_floor_anti_pollution_and_under_115m_curb_memory():
    """Rough-floor readings >=0.50m never pollute map; <1.15m low curb persists across early OOR clear frames."""
    cm = LayeredLocalCostmap(size_m=6.0, resolution_m=0.05, memory_protect_radius_m=1.15)
    meta = {
        "F_C": UltrasonicLayerMeta(
            "F_C", (0.435, 0.0), 0.0, np.deg2rad(68.6), 5.0,
            min_ground_clutter_range_m=None, costmap_ingest_max_range_m=1.25,
        ),
        "W1": UltrasonicLayerMeta(
            "W1", (-0.03, 0.16), np.pi / 2.0, np.deg2rad(68.6), 5.0,
            min_ground_clutter_range_m=0.50, costmap_ingest_max_range_m=1.50,
        ),
    }
    # Paint real curb at dx = 0.70m from F_C (x = 1.135m < 1.15m radius from F_C)
    cm.update_ultrasonic_layer([UltrasonicObservation("F_C", 0.0, 0.70, 0.03, 5.0, True, UltrasonicStatus.OK)], meta)
    ix_curb = int(np.floor((1.135 + cm.half) / cm.res))
    iy_c = int(np.floor((0.0 + cm.half) / cm.res))
    assert cm.ultrasonic_layer[ix_curb, iy_c] >= 0.85

    # Rough-floor echoes on W1 (0.76m / 0.89m >= 0.50m) must NOT paint phantom cells
    for k in range(1, 8):
        cm.update_ultrasonic_layer([UltrasonicObservation("W1", k * 0.05, 0.89, 0.03, 5.0, True, UltrasonicStatus.OK)], meta)
    assert float(cm.ultrasonic_layer[:, iy_c + 15 :].max()) == 0.0

    # 10 consecutive open-air F_C scans (1.6m >= 1.25-0.05) preserve <1.15m low curb completely
    for k in range(1, 11):
        cm.update_ultrasonic_layer([UltrasonicObservation("F_C", k * 0.05, 1.60, 0.03, 5.0, True, UltrasonicStatus.OK)], meta)
    assert cm.ultrasonic_layer[ix_curb, iy_c] >= 0.85


def test_planner_distinguishes_coupled_prebrake_from_patrol_slowdown():
    """Pre-brake throttles all axes (0.15x); forward patrol slowdown preserves unthrottled lateral bypass."""
    cm = LayeredLocalCostmap(size_m=6.0, resolution_m=0.05)
    cm.update_lidar_layer((0.34, 0.0), np.array([[0.85, y] for y in np.linspace(-0.25, 0.25, 11)]), clear_raytrace=False)
    planner = SimplifiedLocalPlanner(footprint_xy=(-0.68, 0.50, -0.32, 0.32), safety_margin_m=0.11, max_fwd_mps=0.80)

    scmd_pre = SafetyCommand(
        timestamp_s=0.1, estop_or_stop=False, latched_stop=False, slowdown_scale=0.15, reason="D_suspect_prebrake(W1=0.16)"
    )
    vx_p, vy_p, wz_p = planner.compute_velocity(np.array([2.5, 0.0]), (0.40, 0.0, 0.0), cm, scmd_pre, allow_active_bypass=True)
    assert abs(vx_p) <= 0.15 * 0.80 + 1e-6 and abs(vy_p) <= 0.15 * 0.40 + 1e-6 and abs(wz_p) <= 0.15 * 0.60 + 1e-6

    scmd_slow = SafetyCommand(
        timestamp_s=0.2, estop_or_stop=False, latched_stop=False, slowdown_scale=0.55, reason="D_slowdown(F_C=0.90)"
    )
    vx_s, vy_s, _ = planner.compute_velocity(np.array([2.5, 0.0]), (0.80, 0.0, 0.0), cm, scmd_slow, allow_active_bypass=True)
    assert abs(vy_s) >= 0.20  # Lateral bypass remains unthrottled under patrol slowdown!
    assert vx_s <= 0.55 * 0.80 + 1e-6
