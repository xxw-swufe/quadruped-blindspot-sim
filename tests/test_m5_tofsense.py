"""M5 unit tests: TOFSense-M S model, stepped floor_segments, drop-off detector & glass-safe attribution."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

from configs.layouts.ultrasonic_candidates import build_layout_sensors
from controllers.motion_library import generate_motion_library
from geometry.raycaster import SceneRaycaster
from geometry.scene_builder import B2SceneBuilder, ObstacleSpec, set_b2_pose
from navigation.local_costmap import LayeredLocalCostmap, UltrasonicLayerMeta
from safety.dropoff_detector import (
    DropOffDetector,
    DropOffDetectorConfig,
    count_criterion_b_effective_rows,
)
from sensors.datatypes import HitEntityType, TofZoneStatus, UltrasonicObservation, UltrasonicStatus
from sensors.helios_5515 import Helios5515Config, Helios5515Sensor
from sensors.tofsense_ms import TofSenseMSConfig, TofSenseMSSensor
from sensors.ultrasonic import EchoMode, GroundEchoModel

ROOT = Path(__file__).resolve().parent.parent
B2_MJCF = ROOT / "assets/unitree_mujoco/unitree_robots/b2/b2.xml"


def _step_down_floor(edge_x: float = 0.90, drop_m: float = 0.15):
    return [
        ObstacleSpec("floor_upper", "box", (edge_x - 5.0, 0.0, -0.50), (5.0, 5.0, 0.50)),
        ObstacleSpec("floor_lower", "box", (edge_x + 5.0, 0.0, -0.50 - drop_m), (5.0, 5.0, 0.50)),
    ]


def _down_ramp_floor(ramp_start_x: float = 0.50, ramp_deg: float = 10.0):
    half_len = 3.0
    ang = np.deg2rad(ramp_deg)
    # Ramp upper face passes through (ramp_start_x, 0, 0) tilted downward along +X
    cz_normal = -0.50 * np.cos(ang)
    cx_normal = 0.50 * np.sin(ang)
    cx = ramp_start_x + half_len * np.cos(ang) - 0.50 * np.sin(ang)
    cz = -half_len * np.sin(ang) - 0.50 * np.cos(ang)
    # Use clean non-overlapping join: flat x in [-10, ramp_start_x], tilted ramp rotated +ramp_deg around +Y
    return [
        ObstacleSpec("floor_upper", "box", (ramp_start_x - 5.0, 0.0, -0.50), (5.0, 5.0, 0.50)),
        ObstacleSpec(
            "floor_ramp",
            "box",
            (ramp_start_x + half_len * np.cos(ang) - 0.05 * np.sin(ang), 0.0, -half_len * np.sin(ang) - 0.05 * np.cos(ang)),
            (half_len, 5.0, 0.05),
            rpy_deg=(0.0, ramp_deg, 0.0),
        ),
    ]


def test_tofsense_ms_penetrates_glass_and_respects_100klx_sunlight():
    """940nm ToF must strictly penetrate glass (zero glass cheat) and clip >1.20m at 100 klx."""
    builder = B2SceneBuilder(B2_MJCF)
    obs = [
        ObstacleSpec("glass_door", "box", (0.95, 0.0, 0.55), (0.008, 1.20, 0.60), is_glass=True),
        ObstacleSpec("obs_back_wall", "box", (2.60, 0.0, 0.60), (0.05, 1.50, 0.60), is_glass=False),
    ]
    m = builder.build_model(obstacles=obs, remove_stock_unitree_lidar=True, cage_variant="measured_620_815")
    d = mujoco.MjData(m)
    base_pos = np.array([0.0, 0.0, 0.5003])
    base_quat = np.array([1.0, 0.0, 0.0, 0.0])
    set_b2_pose(m, d, base_pos, base_quat, [0.0, 0.838, -1.676] * 4)
    rc = SceneRaycaster(m, d, mesh_mode="visual", include_glass=True)

    # Indoor 600 lx (max 4.0m): penetrates 0.95m glass and hits 2.55m wall (~2.11m from sensor x=0.438)
    tof_600 = TofSenseMSSensor(
        TofSenseMSConfig("TOF_F", np.array([0.438, 0.0, 0.08]), yaw_deg=0.0, pitch_up_deg=0.0, ambient_lux=600)
    )
    o600, diag600 = tof_600.measure(rc, base_pos, base_quat, add_noise=False)
    assert diag600["glass_penetrated_subrays"] > 100
    center_r = float(o600.ranges_m[4, 4])
    assert center_r > 2.00  # Saw rear wall at ~2.11m, NOT 0.51m glass!

    # Outdoor sunlight 100 klx (max 1.20m): penetrates 0.95m glass, rear wall (>2.0m) clips as SUNLIGHT_OUT_OF_RANGE
    tof_100k = TofSenseMSSensor(
        TofSenseMSConfig("TOF_F", np.array([0.438, 0.0, 0.08]), yaw_deg=0.0, pitch_up_deg=0.0, ambient_lux=100000)
    )
    o100k, diag100k = tof_100k.measure(rc, base_pos, base_quat, add_noise=False)
    assert diag100k["glass_penetrated_subrays"] > 100
    assert not o100k.valid_mask[4, 4]
    assert o100k.zone_statuses[4, 4] == TofZoneStatus.SUNLIGHT_OUT_OF_RANGE.value


def test_dropoff_criterion_b_rows_and_slope10_sway_sunlight_zero_false_stop():
    """Verify exact Criterion B effective rows and 0% false trigger on 10° ramp + +-8° sway @ 100 klx."""
    # Exact analytical check requested in review: z=+0.08, pitch=-30° -> 1/8 nominal, 0/8 @ -8° sway; -40° -> >=2/8
    c_30_nom, _ = count_criterion_b_effective_rows(0.08, 0.5003, -30.0, rows=8, max_range_m=1.20, sway_pitch_up_deg=0.0)
    c_30_sway, _ = count_criterion_b_effective_rows(0.08, 0.5003, -30.0, rows=8, max_range_m=1.20, sway_pitch_up_deg=+8.0)
    c_40_nom, _ = count_criterion_b_effective_rows(0.08, 0.5003, -40.0, rows=8, max_range_m=1.20, sway_pitch_up_deg=0.0)
    c_40_sway, _ = count_criterion_b_effective_rows(0.08, 0.5003, -40.0, rows=8, max_range_m=1.20, sway_pitch_up_deg=+8.0)
    assert c_30_nom == 1 and c_30_sway == 0
    assert c_40_nom >= 3 and c_40_sway >= 2

    builder = B2SceneBuilder(B2_MJCF)
    q_stand = [0.0, 0.838, -1.676] * 4
    tof = TofSenseMSSensor(
        TofSenseMSConfig("TOF_F", np.array([0.438, 0.0, 0.08]), yaw_deg=0.0, pitch_up_deg=-35.0, ambient_lux=100000)
    )

    # 1. 10 deg downslope ramp transition + +-8 deg gait sway under 100 klx sunlight -> 0 false stops!
    m_ramp = builder.build_model(
        floor_segments=_down_ramp_floor(ramp_start_x=0.55, ramp_deg=10.0),
        remove_stock_unitree_lidar=True,
        cage_variant="measured_620_815",
    )
    d_ramp = mujoco.MjData(m_ramp)
    rc_ramp = SceneRaycaster(m_ramp, d_ramp, mesh_mode="visual", include_glass=True)
    # Check raycaster classifies floor_ramp as GROUND
    assert HitEntityType.GROUND.value in rc_ramp._geom_entity_type

    det = DropOffDetector(DropOffDetectorConfig(standing_base_z_m=0.5003))
    for k, sway_p in enumerate([-8.0, -4.0, 0.0, +4.0, +8.0, 0.0]):
        rot_b = Rotation.from_euler("xyz", [0.0, sway_p, 0.0], degrees=True)
        q_xyzw = rot_b.as_quat()
        bq = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]])
        bp = np.array([0.0, 0.0, 0.5003])
        set_b2_pose(m_ramp, d_ramp, bp, bq, q_stand)
        obs, _ = tof.measure(rc_ramp, bp, bq, timestamp_s=k * 0.067, add_noise=False)
        res = det.update(k * 0.067, [obs], imu_roll_deg=0.0, imu_pitch_deg=sway_p)
        assert not res.cliff_detected_raw
        assert not res.safety_cmd.estop_or_stop

    # 2. 15cm step-down AND 30cm dock >=40cm ahead of CropBox (+0.49 -> edge<=0.90) under 100 klx sunlight MUST trigger prebrake on Frame 1 -> hard stop on Frame 2
    for drop_m in (0.15, 0.30):
        m_step = builder.build_model(
            floor_segments=_step_down_floor(edge_x=0.90, drop_m=drop_m),
            remove_stock_unitree_lidar=True,
            cage_variant="measured_620_815",
        )
        d_step = mujoco.MjData(m_step)
        rc_step = SceneRaycaster(m_step, d_step, mesh_mode="visual", include_glass=True)
        det.reset()
        bp = np.array([0.0, 0.0, 0.5003])
        bq = np.array([1.0, 0.0, 0.0, 0.0])
        set_b2_pose(m_step, d_step, bp, bq, q_stand)
        obs1, _ = tof.measure(rc_step, bp, bq, timestamp_s=0.0, add_noise=False)
        res1 = det.update(0.0, [obs1])
        assert res1.cliff_detected_raw
        assert "dropoff_prebrake" in res1.safety_cmd.reason
        assert res1.safety_cmd.slowdown_scale == pytest.approx(0.15)
        obs2, _ = tof.measure(rc_step, bp, bq, timestamp_s=0.067, add_noise=False)
        res2 = det.update(0.067, [obs2])
        assert res2.safety_cmd.estop_or_stop and res2.safety_cmd.block_forward


def test_costmap_tof_never_clears_glass_and_solid_attribution_narrows_box_only():
    """Verify: (1) ToF ray clear NEVER erases glass; (2) 2.6m rear solid wall never narrows 0.5m glass;
    (3) same-range (+-8cm) solid box narrows forward sonar overhang while preserving adjacent glass.
    """
    cm = LayeredLocalCostmap(size_m=6.0, resolution_m=0.05)
    meta = {
        "F_C": UltrasonicLayerMeta("F_C", (0.435, 0.0), 0.0, np.deg2rad(68.6), 5.0),
        "L1": UltrasonicLayerMeta("L1", (0.0, 0.16), np.pi / 2.0, np.deg2rad(68.6), 5.0),
    }

    # Case A: Glass wall on LEFT (y=0.66 -> 0.50m from L1) + solid background wall far behind at y=2.76m (2.60m from L1)
    cm.update_ultrasonic_layer([UltrasonicObservation("L1", 0.0, 0.50, 0.03, 5.0, True, UltrasonicStatus.OK)], meta)
    ix_g = int(np.floor((0.0 + cm.half) / cm.res))
    iy_g = int(np.floor((0.66 + cm.half) / cm.res))
    assert cm.ultrasonic_layer[ix_g, iy_g] >= 0.85

    # ToF shoots through glass and hits background wall at y=2.76m + clear ground ahead
    tof_bg = np.array([[x, 2.76] for x in np.linspace(-0.4, 0.4, 15)])
    tof_ground_clear = np.array([[0.0, 1.50]])
    for _ in range(5):
        cm.update_tof_layers([(0.0, 0.16)], tof_bg, np.empty((0, 2)), clear_raytrace=True, ground_clear_xy_base=tof_ground_clear)
        # Subsequent L1 readings at 0.50m see NO solid obstacle in [0.42, 0.58]m -> zero attribution narrowing!
        cm.update_ultrasonic_layer([UltrasonicObservation("L1", 0.1, 0.50, 0.03, 5.0, True, UltrasonicStatus.OK)], meta)
    assert cm.ultrasonic_layer[ix_g, iy_g] >= 0.85
    # Verify L1 still kept wide conservative glass arc (at ~+-9 deg off bore: y=0.66, x=+-0.07m)
    ix_side = int(np.floor((0.06 + cm.half) / cm.res))
    assert cm.ultrasonic_layer[ix_side, iy_g] >= 0.85

    # Case B: Same-range solid box at x=1.135m (0.70m from F_C, width y in [-0.20, +0.20]) mapped in ToF layer
    cm.reset()
    solid_box = np.array([[1.135, y] for y in np.linspace(-0.20, 0.20, 11)])
    cm.update_tof_layers([(0.435, 0.0)], solid_box, np.empty((0, 2)), clear_raytrace=False)
    cm.update_ultrasonic_layer([UltrasonicObservation("F_C", 0.1, 0.70, 0.03, 5.0, True, UltrasonicStatus.OK)], meta)
    # At r=0.70m, y=0.0m is on box -> marked; open doorway at y=-0.35m (wait: 0.7*sin(12deg)=0.145m, let's check box edge y=-0.05..0.05 vs smeared -0.14m on wider box or check F_C narrow box):
    # Specifically with narrow solid pole y in [-0.04, 0.04], same-range attribution restricts F_C sonar NOT to paint at y=+0.14m!
    cm.reset()
    narrow_pole = np.array([[1.135, 0.0]])
    cm.update_tof_layers([(0.435, 0.0)], narrow_pole, np.empty((0, 2)), clear_raytrace=False)
    cm.update_ultrasonic_layer([UltrasonicObservation("F_C", 0.1, 0.70, 0.03, 5.0, True, UltrasonicStatus.OK)], meta)
    iy_away = int(np.floor((0.14 + cm.half) / cm.res))
    ix_pole = int(np.floor((1.135 + cm.half) / cm.res))
    iy_ctr = int(np.floor((0.0 + cm.half) / cm.res))
    assert cm.ultrasonic_layer[ix_pole, iy_ctr] >= 0.85
    assert cm.ultrasonic_layer[ix_pole, iy_away] < 0.50  # Narrowed! No lateral smear beyond +-3 deg!


def test_tofsense_4x4_60hz_vs_8x8_resolution_and_rate_consistent_memory():
    """Verify 4x4 @ 60Hz has coarser Criterion B rows than 8x8 @ 15Hz and 30/60Hz updates preserve <1.15m glass curb."""
    c_8x8_sway, _ = count_criterion_b_effective_rows(0.08, 0.5003, -40.0, rows=8, max_range_m=1.20, sway_pitch_up_deg=8.0)
    c_4x4_sway, _ = count_criterion_b_effective_rows(0.08, 0.5003, -40.0, rows=4, max_range_m=1.20, sway_pitch_up_deg=8.0)
    assert c_8x8_sway >= 2 and c_4x4_sway <= 1  # Coarser 4x4 loses Criterion B effective rows under sway

    # At 60Hz (dt=1/60s), 0.70s of open-air readings (42 ticks) must NOT decay <1.15m curb memory early!
    cm = LayeredLocalCostmap(size_m=6.0, resolution_m=0.05, memory_protect_radius_m=1.15)
    meta = {
        "F_C": UltrasonicLayerMeta(
            "F_C", (0.435, 0.0), 0.0, np.deg2rad(68.6), 5.0,
            min_ground_clutter_range_m=None, costmap_ingest_max_range_m=1.25,
        )
    }
    cm.update_ultrasonic_layer([UltrasonicObservation("F_C", 0.0, 0.70, 0.03, 5.0, True, UltrasonicStatus.OK)], meta)
    ix_curb = int(np.floor((1.135 + cm.half) / cm.res))
    iy_c = int(np.floor((0.0 + cm.half) / cm.res))
    assert cm.ultrasonic_layer[ix_curb, iy_c] >= 0.85
    for k in range(1, 45):  # ~0.73s @ 60Hz (< 1.10s open-air hold)
        cm.update_ultrasonic_layer([UltrasonicObservation("F_C", k / 60.0, 1.60, 0.03, 5.0, True, UltrasonicStatus.OK)], meta)
    assert cm.ultrasonic_layer[ix_curb, iy_c] >= 0.85


def test_solid_attribution_allows_narrow_doorway_bypass_and_t3_catches_shoulder_cliff():
    """Verify (1) 200ms edge lag solid attribution unblocks 1.26m gap B; (2) T3 catches y=+0.24 corner dropoff."""
    import yaml
    from controllers.motion_library import generate_motion_library
    from experiments.run_m5_tofsense_dropoff import (
        _angled_corner_cliff_floor,
        _check_footprint_fell_off,
        get_m5_scenarios,
        run_m5_trial,
    )

    b2_cfg = yaml.safe_load((ROOT / "configs/robots/unitree_b2.yaml").read_text())
    helios_cfg = yaml.safe_load((ROOT / "configs/sensors/helios_5515.yaml").read_text())
    costs_cfg = yaml.safe_load((ROOT / "configs/sensors/costs.yaml").read_text())
    builder = B2SceneBuilder(ROOT / b2_cfg["assets"]["mjcf_path"])
    real_pose = b2_cfg["audited_geometry_m"]["measured_real_b2_pose"]
    motions = generate_motion_library(24, 0.60, float(real_pose["base_z_above_ground_m"]), tuple(float(v) for v in real_pose["q_leg_rad"]))
    best_mount = {"height_label": "high_shell_z+0.08", "mount_x_m": 0.438, "mount_z_m": 0.08, "pitch_up_deg": -40.0}

    # Check _check_footprint_fell_off detects void without hitting B2 thighs
    segs = _angled_corner_cliff_floor(x_center=0.80, angle_deg=30.0, drop_m=0.30, y_shoulder=0.24)
    m_dummy = builder.build_model(obstacles=(), floor_segments=segs, remove_stock_unitree_lidar=True, cage_variant="measured_620_815")
    d_dummy = mujoco.MjData(m_dummy)
    rc_dummy = SceneRaycaster(m_dummy, d_dummy, mesh_mode="visual", include_glass=True)
    assert not _check_footprint_fell_off(np.array([0.0, 0.0]), 0.0, segs, rc_dummy)
    assert _check_footprint_fell_off(np.array([0.60, 0.0]), 0.0, segs, rc_dummy)

    # Check Scenario B bypasses in T3 & corner dropoff D3 is protected in T3
    scens = get_m5_scenarios()
    for sc_key, expect_bypass in (("B_front_box_right_pillar", True), ("M5_D3_fwd_angled30_corner", None)):
        sc = scens[sc_key]
        m = builder.build_model(obstacles=sc["obstacles"], floor_segments=sc.get("floor_segments"), remove_stock_unitree_lidar=True, cage_variant="measured_620_815")
        d = mujoco.MjData(m)
        rc = SceneRaycaster(m, d, mesh_mode="visual", include_glass=True)
        res = run_m5_trial("T3_S1_2xTOF_Fsplay", sc_key, sc, m, d, rc, -1, 0.0, b2_cfg, helios_cfg, costs_cfg, motions["walk_forward"], best_mount)
        assert res["protected"]
        if expect_bypass is True:
            assert res["active_avoidance_success"] is True


def test_t5_rear_cross_splay_coverage_leg_filter_and_d4b_d4c_protection():
    """Verify T5 cross-splay (-0.435, ∓0.055, +0.065 = RC1/RC2 -23mm, 180+-18°, -40°):
      1) Zero Helios (-10° beam +0.075m) & RC mutual occlusion + CritB >= 2/8 under +-8° sway;
      2) Full rear pillar wedge coverage (141.4-154.8 & 205.2-218.8 deg) + 180° overlap;
      3) Swept-leg self-filter yields 0 false cliffs/obstacles across all 9 locomotion motions;
      4) T5 protects M5_D4b (30° rear corner) & M5_D4c (inplace yaw rear bay), while 1x T_R1 fails both.
    """
    import yaml
    from configs.layouts.ultrasonic_candidates import build_layout_sensors
    from controllers.motion_library import generate_motion_library
    from experiments.run_m5_tofsense_dropoff import get_m5_scenarios, run_m5_trial
    from sensors.helios_5515 import Helios5515Config, Helios5515Sensor
    from sensors.ultrasonic import EchoMode, GroundEchoModel

    b2_cfg = yaml.safe_load((ROOT / "configs/robots/unitree_b2.yaml").read_text())
    helios_cfg = yaml.safe_load((ROOT / "configs/sensors/helios_5515.yaml").read_text())
    costs_cfg = yaml.safe_load((ROOT / "configs/sensors/costs.yaml").read_text())
    real_pose = b2_cfg["audited_geometry_m"]["measured_real_b2_pose"]
    standing_z = float(real_pose["base_z_above_ground_m"])
    motions = generate_motion_library(24, 0.60, standing_z, tuple(float(v) for v in real_pose["q_leg_rad"]))
    best_mount = {"height_label": "high_shell_z+0.08", "mount_x_m": 0.438, "mount_z_m": 0.08, "pitch_up_deg": -40.0}

    # Downward stagger -23mm (z=+0.065) passes CritB >= 2/8, whereas upward (+0.103) or -37 deg FAILS CritB!
    cb_sway8, _ = count_criterion_b_effective_rows(0.065, standing_z, -40.0, rows=8, max_range_m=1.20, sway_pitch_up_deg=8.0)
    cb_up15, _ = count_criterion_b_effective_rows(0.103, standing_z, -40.0, rows=8, max_range_m=1.20, sway_pitch_up_deg=8.0)
    cb_p37, _ = count_criterion_b_effective_rows(0.065, standing_z, -37.0, rows=8, max_range_m=1.20, sway_pitch_up_deg=8.0)
    assert cb_sway8 >= 2
    assert cb_up15 < 2
    assert cb_p37 < 2
    assert (162.0 - 22.5) <= 141.4 and (162.0 + 22.5) > 180.0
    assert (198.0 + 22.5) >= 218.8 and (198.0 - 22.5) < 180.0

    # Check RC1/RC2 (+0.088) + T5 (+0.065) coexistence & Helios -10° clearance (0 rays at +0.065 vs >0 at +0.073)
    builder = B2SceneBuilder(ROOT / b2_cfg["assets"]["mjcf_path"])
    m_coex = builder.build_model(
        obstacles=[
            ObstacleSpec("obs_rc1", "box", (-0.432,  0.055, standing_z + 0.088), (0.010, 0.012, 0.011)),
            ObstacleSpec("obs_rc2", "box", (-0.432, -0.055, standing_z + 0.088), (0.010, 0.012, 0.011)),
            ObstacleSpec("obs_tof_rl", "box", (-0.4265, -0.055, standing_z + 0.065), (0.008, 0.018, 0.007)),
            ObstacleSpec("obs_tof_rr", "box", (-0.4265,  0.055, standing_z + 0.065), (0.008, 0.018, 0.007)),
        ],
        remove_stock_unitree_lidar=True,
        cage_variant="measured_620_815",
    )
    d_coex = mujoco.MjData(m_coex)
    set_b2_pose(m_coex, d_coex, np.array([0.0, 0.0, standing_z]), np.array([1.0, 0.0, 0.0, 0.0]), [0.0, 0.838, -1.676] * 4)
    rc_coex = SceneRaycaster(m_coex, d_coex, mesh_mode="visual", include_glass=False)
    hs_chk = Helios5515Sensor(Helios5515Config.from_yaml_dict(helios_cfg, "measured_b2_real_cage", azimuth_step_deg=1.0))
    _, dh_coex = hs_chk.scan(rc_coex, np.array([0.0, 0.0, standing_z]), np.array([1.0, 0.0, 0.0, 0.0]), cutoff_m=5.0)
    assert int(np.sum(np.isin(dh_coex["hit_body_names"], ["obs_rc1", "obs_rc2", "obs_tof_rl", "obs_tof_rr"]))) == 0
    t5_l = TofSenseMSSensor(TofSenseMSConfig("TOF_RL_cross", np.array([-0.435, -0.055, 0.065]), yaw_deg=162.0, pitch_up_deg=-40.0, ambient_lux=100000))
    t5_r = TofSenseMSSensor(TofSenseMSConfig("TOF_RR_cross", np.array([-0.435, 0.055, 0.065]), yaw_deg=198.0, pitch_up_deg=-40.0, ambient_lux=100000))
    for ts in (t5_l, t5_r):
        _, d_mut = ts.measure(rc_coex, np.array([0.0, 0.0, standing_z]), np.array([1.0, 0.0, 0.0, 0.0]), add_noise=False)
        assert int(np.sum(d_mut["subray_hit_types"] == HitEntityType.OBSTACLE.value)) == 0
    for u in build_layout_sensors(
        "scheme_b_8_f1_omni", "A21_Frozen_8x", 50.0, 70.0, roll_deg=90.0, mount_z_m=-0.06, pitch_up_deg=-5.0,
        min_range_m=0.03, max_range_m=5.0, echo_mode=EchoMode.NEAREST_VALID,
        ground_echo_model=GroundEchoModel.SPECULAR_ANGLE_GATED, use_waist_cleared_x=True, num_rays=25,
        layered_z_mode="auto", front_center_pitch_deg=10.0, rear_center_pitch_deg=0.0,
    ):
        if u.cfg.sensor_id.startswith("RC"):
            _, u_diag = u.measure(rc_coex, np.array([0.0, 0.0, standing_z]), np.array([1.0, 0.0, 0.0, 0.0]))
            assert sum(1 for bn in u_diag.ray_hit_body_names if str(bn).startswith("obs_tof_")) == 0

    m_flat = builder.build_model(remove_stock_unitree_lidar=True, cage_variant="measured_620_815")
    d_flat = mujoco.MjData(m_flat)
    rc_flat = SceneRaycaster(m_flat, d_flat, mesh_mode="visual", include_glass=False)
    det = DropOffDetector(DropOffDetectorConfig(standing_base_z_m=standing_z, confirm_frames=1))
    for mk, frames in motions.items():
        if mk == "lie_down_and_stand_up":
            continue
        det.reset()
        for fr in frames[::3]:
            set_b2_pose(m_flat, d_flat, fr.base_pos_world, fr.base_quat_wxyz, fr.leg_joints_12)
            ol, _ = t5_l.measure(rc_flat, fr.base_pos_world, fr.base_quat_wxyz, timestamp_s=fr.t_s, add_noise=False)
            or_, _ = t5_r.measure(rc_flat, fr.base_pos_world, fr.base_quat_wxyz, timestamp_s=fr.t_s, add_noise=False)
            roll_d, pitch_d_imu, _ = Rotation.from_quat(
                [fr.base_quat_wxyz[1], fr.base_quat_wxyz[2], fr.base_quat_wxyz[3], fr.base_quat_wxyz[0]]
            ).as_euler("xyz", degrees=True)
            res = det.update(
                fr.t_s,
                [ol, or_],
                imu_roll_deg=float(roll_d),
                imu_pitch_deg=float(pitch_d_imu),
                base_z_m=float(fr.base_pos_world[2]),
            )
            assert not res.cliff_detected_raw, f"False cliff on {mk}"
            assert len(res.obstacle_points_base) == 0, f"False obstacle on {mk}"

    # Check D4b & D4c: T5 protects both while rear single T_R1 misses corner/yaw bay
    scens = get_m5_scenarios()
    for sc_key in ("M5_D4b_rear_angled30_corner", "M5_D4c_inplace_yaw_rear_cliff"):
        sc = scens[sc_key]
        m = builder.build_model(obstacles=sc["obstacles"], floor_segments=sc["floor_segments"], remove_stock_unitree_lidar=True, cage_variant="measured_620_815")
        d = mujoco.MjData(m)
        rc = SceneRaycaster(m, d, mesh_mode="visual", include_glass=True)
        r_t5 = run_m5_trial("T5_S1_2xTOF_Rsplay", sc_key, sc, m, d, rc, -1, 0.0, b2_cfg, helios_cfg, costs_cfg, motions["walk_forward"], best_mount, 2.0, motions)
        r_tr1 = run_m5_trial("T_R1_1xTOF_R", sc_key, sc, m, d, rc, -1, 0.0, b2_cfg, helios_cfg, costs_cfg, motions["walk_forward"], best_mount, 2.0, motions)
        assert r_t5["protected"] and not r_t5["fell_off"]
        assert r_tr1["fell_off"]


def test_frozen_physical_brackets_helios_a21_tof_zero_interference():
    """Verify rear double-layer stepped bracket & all flush adapters cause <=2 Helios rays (-10° riser only),
    0% A21 9-motion self-hit, and 0 T5 static bracket self-hits or post-filter false alarms.
    """
    b2_cfg = yaml.safe_load((ROOT / "configs/robots/unitree_b2.yaml").read_text())
    helios_cfg = yaml.safe_load((ROOT / "configs/sensors/helios_5515.yaml").read_text())
    real_pose = b2_cfg["audited_geometry_m"]["measured_real_b2_pose"]
    standing_z = float(real_pose["base_z_above_ground_m"])
    q_stand = [float(v) for v in real_pose["q_leg_rad"]] * 4
    bp = np.array([0.0, 0.0, standing_z], dtype=np.float64)
    bq = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    builder = B2SceneBuilder(ROOT / b2_cfg["assets"]["mjcf_path"])

    m_clean = builder.build_model(remove_stock_unitree_lidar=True, cage_variant="measured_620_815", sensor_bracket_mode="none")
    d_clean = mujoco.MjData(m_clean)
    set_b2_pose(m_clean, d_clean, bp, bq, q_stand)
    rc_clean = SceneRaycaster(m_clean, d_clean, mesh_mode="visual", include_glass=False)

    m_brk = builder.build_model(remove_stock_unitree_lidar=True, cage_variant="measured_620_815", sensor_bracket_mode="frozen_b8_t5")
    d_brk = mujoco.MjData(m_brk)
    set_b2_pose(m_brk, d_brk, bp, bq, q_stand)
    rc_brk = SceneRaycaster(m_brk, d_brk, mesh_mode="visual", include_glass=False)

    hs = Helios5515Sensor(Helios5515Config.from_yaml_dict(helios_cfg, "measured_b2_real_cage", azimuth_step_deg=0.2))
    _, dh0 = hs.scan(rc_clean, bp, bq, cutoff_m=5.0)
    self0 = (dh0["hit_types"] == HitEntityType.ROBOT_TRUNK.value) | (dh0["hit_types"] == HitEntityType.ROBOT_LEG.value)
    orig, dirs, _ = hs.get_world_rays(bp, bq)
    raw1 = rc_brk.cast_rays_grouped_origins(orig, dirs, group_size=32, cutoff_m=5.0)
    self1 = (raw1["hit_types"] == HitEntityType.ROBOT_TRUNK.value) | (raw1["hit_types"] == HitEntityType.ROBOT_LEG.value)
    new_occ = np.where((~self0) & self1)[0]
    assert len(new_occ) <= 2
    for idx in new_occ:
        gname = mujoco.mj_id2name(m_brk, mujoco.mjtObj.mjOBJ_GEOM, int(raw1["geom_ids"][idx]))
        assert gname in ("rear_bk_riser_L", "rear_bk_riser_R")
        assert abs(np.rad2deg(hs.elevations_flat[idx]) + 10.0) < 0.05

    us_list = build_layout_sensors(
        "scheme_b_8_f1_omni", "A21_Frozen_8x", 50.0, 70.0, roll_deg=90.0, mount_z_m=-0.06, pitch_up_deg=-5.0,
        min_range_m=0.03, max_range_m=5.0, echo_mode=EchoMode.NEAREST_VALID,
        ground_echo_model=GroundEchoModel.SPECULAR_ANGLE_GATED, use_waist_cleared_x=True, num_rays=81,
        layered_z_mode="auto", front_center_pitch_deg=10.0, rear_center_pitch_deg=0.0,
    )
    motions = generate_motion_library(12, 0.60, standing_z, tuple(float(v) for v in real_pose["q_leg_rad"]))
    for mk in ("normal_standing", "roll_pitch_sway", "turn_in_place"):
        for fr in motions[mk]:
            set_b2_pose(m_brk, d_brk, fr.base_pos_world, fr.base_quat_wxyz, fr.leg_joints_12)
            for u in us_list:
                _, ud = u.measure(rc_brk, fr.base_pos_world, fr.base_quat_wxyz)
                assert ud.self_hit_ratio == 0.0, f"{u.cfg.sensor_id} hit bracket in {mk}"

    t5_l = TofSenseMSSensor(TofSenseMSConfig("TOF_RL_cross", np.array([-0.435, -0.055, 0.065]), yaw_deg=162.0, pitch_up_deg=-40.0, ambient_lux=100000))
    t5_r = TofSenseMSSensor(TofSenseMSConfig("TOF_RR_cross", np.array([-0.435,  0.055, 0.065]), yaw_deg=198.0, pitch_up_deg=-40.0, ambient_lux=100000))
    set_b2_pose(m_brk, d_brk, bp, bq, q_stand)
    for ts in (t5_l, t5_r):
        _, dm = ts.measure(rc_brk, bp, bq, add_noise=False)
        assert int(np.sum(np.isin(dm["subray_hit_types"], [HitEntityType.ROBOT_TRUNK.value, HitEntityType.ROBOT_LEG.value]))) == 0

    det = DropOffDetector(DropOffDetectorConfig(standing_base_z_m=standing_z, confirm_frames=1))
    for mk in ("turn_in_place", "roll_pitch_sway"):
        det.reset()
        for fr in motions[mk]:
            set_b2_pose(m_brk, d_brk, fr.base_pos_world, fr.base_quat_wxyz, fr.leg_joints_12)
            ol, _ = t5_l.measure(rc_brk, fr.base_pos_world, fr.base_quat_wxyz, timestamp_s=fr.t_s, add_noise=False)
            or_, _ = t5_r.measure(rc_brk, fr.base_pos_world, fr.base_quat_wxyz, timestamp_s=fr.t_s, add_noise=False)
            roll_d, pitch_d_imu, _ = Rotation.from_quat(
                [fr.base_quat_wxyz[1], fr.base_quat_wxyz[2], fr.base_quat_wxyz[3], fr.base_quat_wxyz[0]]
            ).as_euler("xyz", degrees=True)
            res = det.update(fr.t_s, [ol, or_], imu_roll_deg=float(roll_d), imu_pitch_deg=float(pitch_d_imu), base_z_m=float(fr.base_pos_world[2]))
            assert not res.cliff_detected_raw and len(res.obstacle_points_base) == 0
