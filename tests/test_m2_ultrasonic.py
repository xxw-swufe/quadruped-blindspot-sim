"""M2 unit tests: ultrasonic cone geometry, 90-deg rotation, 3 echo modes, info isolation, 10 motions."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import mujoco
import numpy as np
import pytest

from controllers.motion_library import generate_motion_library
from geometry.raycaster import SceneRaycaster
from geometry.scene_builder import B2SceneBuilder, ObstacleSpec, set_b2_pose
from geometry.ultrasonic_coverage import compute_min_crosstalk_groups
from sensors.datatypes import UltrasonicObservation, UltrasonicStatus
from sensors.ultrasonic import EchoMode, GroundEchoModel, UltrasonicConfig, UltrasonicSensor

ROOT = Path(__file__).resolve().parent.parent
B2_MJCF = ROOT / "assets/unitree_mujoco/unitree_robots/b2/b2.xml"


def test_ultrasonic_information_isolation():
    """Verify UltrasonicObservation exposes ONLY scalar distance, timing, and validity."""
    obs_fields = {f.name for f in fields(UltrasonicObservation)}
    assert obs_fields == {
        "sensor_id",
        "timestamp_s",
        "range_m",
        "min_range_m",
        "max_range_m",
        "valid",
        "status",
    }
    for forbidden in ("hit_xyz", "surface_normal", "hit_entity", "ray_distances_m", "hit_body"):
        assert forbidden not in obs_fields


def test_a21_elliptical_90deg_rotation_swaps_hv():
    """Rotating dual-angle 70x50 probe by 90 deg around bore axis must swap H and V spans."""
    c0 = UltrasonicConfig(
        sensor_id="test_0",
        model_name="DYP-A21",
        mount_xyz_m=np.array([0.0, 0.15, 0.0]),
        yaw_deg=90.0,
        pitch_up_deg=0.0,
        roll_deg=0.0,
        h_fov_deg=70.0,
        v_fov_deg=50.0,
        min_range_m=0.03,
        max_range_m=5.0,
    )
    c90 = UltrasonicConfig(**{**c0.__dict__, "sensor_id": "test_90", "roll_deg": 90.0})
    s0 = UltrasonicSensor(c0)
    s90 = UltrasonicSensor(c90)
    h0, v0 = s0.effective_hv_fov_deg
    h90, v90 = s90.effective_hv_fov_deg
    assert h0 > v0 + 15.0
    assert v90 > h90 + 15.0
    assert h0 == pytest.approx(v90, abs=1.0)
    assert v0 == pytest.approx(h90, abs=1.0)


def test_ultrasonic_three_echo_modes_and_self_occlusion():
    """Test NEAREST_VALID, STRONGEST_ECHO, and CONSERVATIVE_FAULT in real MuJoCo scenes."""
    builder = B2SceneBuilder(B2_MJCF)
    # Place a near oblique box (at 0.4m, tilted 60 deg) AND a perpendicular wall behind at 1.2m
    obs_list = [
        ObstacleSpec("obs_wall_left", "box", (0.0, 1.35, 0.50), (0.50, 0.05, 0.50)),
    ]
    m = builder.build_model(obstacles=obs_list, remove_stock_unitree_lidar=True)
    d = mujoco.MjData(m)
    base_pos = np.array([0.0, 0.0, 0.5807])
    base_quat = np.array([1.0, 0.0, 0.0, 0.0])
    set_b2_pose(m, d, base_pos, base_quat, [0.0, 0.67, -1.34] * 4)
    rc = SceneRaycaster(m, d, mesh_mode="visual")

    # Sensor on clean mid-waist facing left (+Y): wall at y=1.30m -> distance ~ 1.30 - 0.160 = 1.14m
    for mode in (EchoMode.NEAREST_VALID, EchoMode.STRONGEST_ECHO, EchoMode.CONSERVATIVE_FAULT):
        cfg = UltrasonicConfig(
            sensor_id="L_mid",
            model_name="DYP-A22",
            mount_xyz_m=np.array([-0.05, 0.160, 0.03]),
            yaw_deg=90.0,
            pitch_up_deg=5.0,
            roll_deg=0.0,
            h_fov_deg=50.0,
            v_fov_deg=50.0,
            min_range_m=0.02,
            max_range_m=3.0,
            echo_mode=mode,
            ground_echo_model=GroundEchoModel.SPECULAR_ANGLE_GATED,
        )
        s = UltrasonicSensor(cfg)
        obs, diag = s.measure(rc, base_pos, base_quat, timestamp_s=1.0)
        assert isinstance(obs, UltrasonicObservation)
        assert obs.valid
        assert 1.09 <= obs.range_m <= 1.22

    # Sensor placed on side-front pointing slightly down into FL_thigh (x=+0.22, y=0.160, z=-0.04, pitch=-20) -> must hit thigh!
    cfg_blocked = UltrasonicConfig(
        sensor_id="L_blocked",
        model_name="DYP-A22",
        mount_xyz_m=np.array([0.22, 0.160, -0.04]),
        yaw_deg=90.0,
        pitch_up_deg=-20.0,
        roll_deg=0.0,
        h_fov_deg=60.0,
        v_fov_deg=60.0,
        min_range_m=0.02,
        max_range_m=3.0,
        echo_mode=EchoMode.CONSERVATIVE_FAULT,
    )
    obs_b, diag_b = UltrasonicSensor(cfg_blocked).measure(rc, base_pos, base_quat)
    assert diag_b.leg_hit_ratio > 0.25
    assert obs_b.status in (UltrasonicStatus.SUSPECT_SELF_ECHO, UltrasonicStatus.DROPOUT)


def test_crosstalk_grouping_and_10_motions_source_tags():
    """Verify crosstalk groups >=2 for 6-sensor layout and all 10 motions stay within joint limits."""
    motions = generate_motion_library()
    assert len(motions) == 10
    for name, frames in motions.items():
        assert len(frames) >= 1
        for fr in frames:
            assert fr.source_tag == "GEOMETRIC_APPROX"
            assert np.all(fr.leg_joints_12[0::3] >= -0.87 - 1e-6) and np.all(fr.leg_joints_12[0::3] <= 0.87 + 1e-6)
            assert np.all(fr.leg_joints_12[1::3] >= -0.94 - 1e-6) and np.all(fr.leg_joints_12[1::3] <= 4.69 + 1e-6)
            assert np.all(fr.leg_joints_12[2::3] >= -2.82 - 1e-6) and np.all(fr.leg_joints_12[2::3] <= -0.43 + 1e-6)

    from configs.layouts.ultrasonic_candidates import build_layout_sensors
    s6 = build_layout_sensors("6_2L2R2B", "DYP-A22", 50.0, 50.0)
    groups = compute_min_crosstalk_groups(s6)
    assert groups >= 2


def test_measured_620_815_ultrasonic_motions_and_clearance():
    """Verify 10 motions at measured 0.5003m stance stay within limits & 6_2L2R2B A21 r90 clears legs."""
    motions = generate_motion_library(nom_stand_h=0.5003, q_stand_leg=(0.0, 0.838, -1.676))
    assert len(motions) == 10
    for _, frames in motions.items():
        for fr in frames:
            assert np.all(fr.leg_joints_12[0::3] >= -0.87 - 1e-6) and np.all(fr.leg_joints_12[0::3] <= 0.87 + 1e-6)
            assert np.all(fr.leg_joints_12[1::3] >= -0.94 - 1e-6) and np.all(fr.leg_joints_12[1::3] <= 4.69 + 1e-6)
            assert np.all(fr.leg_joints_12[2::3] >= -2.82 - 1e-6) and np.all(fr.leg_joints_12[2::3] <= -0.43 + 1e-6)

    from configs.layouts.ultrasonic_candidates import build_layout_sensors
    builder = B2SceneBuilder(B2_MJCF)
    obs = [ObstacleSpec("obs_low_010", "box", (-0.05, 0.160 + 0.80 + 0.075, 0.05), (0.45, 0.075, 0.05))]
    m = builder.build_model(obstacles=obs, remove_stock_unitree_lidar=True, cage_variant="measured_620_815")
    d = mujoco.MjData(m)
    base_pos = np.array([0.0, 0.0, 0.5003])
    base_quat = np.array([1.0, 0.0, 0.0, 0.0])
    set_b2_pose(m, d, base_pos, base_quat, [0.0, 0.838, -1.676] * 4)
    rc = SceneRaycaster(m, d, mesh_mode="visual")

    sensors = build_layout_sensors(
        "6_2L2R2B", "A21_70x50_r90", 70.0, 50.0, roll_deg=90.0, mount_z_m=0.03, pitch_up_deg=5.0,
        min_range_m=0.03, max_range_m=5.0, use_waist_cleared_x=True,
    )
    for s in sensors:
        _, diag = s.measure(rc, base_pos, base_quat)
        assert diag.leg_hit_ratio == pytest.approx(0.0, abs=1e-6)
    l_obs, l_diag = sensors[0].measure(rc, base_pos, base_quat)
    assert l_obs.valid and l_diag.chosen_ray_index >= 0
    assert l_diag.ray_hit_types[l_diag.chosen_ray_index] == "OBSTACLE"


def test_a21_horizontal_rotated90_min_range_003_and_omni_dynamic_clearance():
    """Verify A21BYY4W rotated90 horizontal mount (H=70xV=50 / H=65xV=40), 0.03m blind zone, and Scheme A/B/C leg clearance."""
    from configs.layouts.ultrasonic_candidates import build_layout_sensors

    # 1. Rotated 90 horizontal-wide effective angles & crosstalk grouping
    s_nom = UltrasonicSensor(
        UltrasonicConfig("nom", "DYP-A21BYY4W-V1.0", np.array([0.435, 0.0, 0.0]), 0.0, -5.0, 90.0, 50.0, 70.0, 0.03, 5.0)
    )
    h_nom, v_nom = s_nom.effective_hv_fov_deg
    assert h_nom == pytest.approx(70.0, abs=1.5)
    assert v_nom == pytest.approx(50.0, abs=1.5)

    s_nar = UltrasonicSensor(
        UltrasonicConfig("nar", "DYP-A21-E08", np.array([0.435, 0.0, 0.0]), 0.0, -10.0, 90.0, 40.0, 65.0, 0.03, 5.0)
    )
    h_nar, v_nar = s_nar.effective_hv_fov_deg
    assert h_nar == pytest.approx(65.0, abs=1.5)
    assert v_nar == pytest.approx(40.0, abs=1.5)

    # 2. 0.03 m blind-zone rejection vs >= 0.03 m detection in MuJoCo
    builder = B2SceneBuilder(B2_MJCF)
    obs_near = [
        ObstacleSpec("obs_in_blind_02cm", "box", (0.435 + 0.02 + 0.05, 0.0, 0.44), (0.05, 0.15, 0.15)),
    ]
    m_blind = builder.build_model(obstacles=obs_near, remove_stock_unitree_lidar=True, cage_variant="measured_620_815")
    d_blind = mujoco.MjData(m_blind)
    base_pos = np.array([0.0, 0.0, 0.5003])
    base_quat = np.array([1.0, 0.0, 0.0, 0.0])
    set_b2_pose(m_blind, d_blind, base_pos, base_quat, [0.0, 0.838, -1.676] * 4)
    rc_blind = SceneRaycaster(m_blind, d_blind, mesh_mode="visual")
    o_b, _ = UltrasonicSensor(
        UltrasonicConfig("f0", "DYP-A21", np.array([0.435, 0.0, -0.06]), 0.0, 0.0, 90.0, 50.0, 70.0, 0.03, 5.0)
    ).measure(rc_blind, base_pos, base_quat)
    assert not o_b.valid

    obs_det = [
        ObstacleSpec("obs_at_05cm", "box", (0.435 + 0.05 + 0.05, 0.0, 0.44), (0.05, 0.15, 0.15)),
    ]
    m_det = builder.build_model(obstacles=obs_det, remove_stock_unitree_lidar=True, cage_variant="measured_620_815")
    d_det = mujoco.MjData(m_det)
    set_b2_pose(m_det, d_det, base_pos, base_quat, [0.0, 0.838, -1.676] * 4)
    rc_det = SceneRaycaster(m_det, d_det, mesh_mode="visual")
    o_d, _ = UltrasonicSensor(
        UltrasonicConfig("f0", "DYP-A21", np.array([0.435, 0.0, -0.06]), 0.0, 0.0, 90.0, 50.0, 70.0, 0.03, 5.0)
    ).measure(rc_det, base_pos, base_quat)
    assert o_d.valid and o_d.range_m == pytest.approx(0.05, abs=0.01)

    # 3. Scheme A/B/C layered-Z zero self-hit verification across walk_forward & roll_pitch_sway
    m_empty = builder.build_model(obstacles=(), remove_stock_unitree_lidar=True, cage_variant="measured_620_815")
    d_empty = mujoco.MjData(m_empty)
    rc_empty = SceneRaycaster(m_empty, d_empty, mesh_mode="visual")
    motions = generate_motion_library(n_cycle_frames=12, cycle_period_s=0.60, nom_stand_h=0.5003, q_stand_leg=(0.0, 0.838, -1.676))
    for ltype in ("scheme_a_8_omni", "scheme_b_9_omni", "scheme_c_10_omni"):
        sensors = build_layout_sensors(
            ltype, "A21_H70xV50", 50.0, 70.0, roll_deg=90.0, mount_z_m=-0.06, pitch_up_deg=-5.0,
            min_range_m=0.03, max_range_m=5.0, num_rays=81, layered_z_mode="auto",
        )
        assert compute_min_crosstalk_groups(sensors) >= 3
        for mname in ("normal_standing", "walk_forward", "roll_pitch_sway"):
            for fr in motions[mname]:
                set_b2_pose(m_empty, d_empty, fr.base_pos_world, fr.base_quat_wxyz, fr.leg_joints_12)
                for s in sensors:
                    _, dg = s.measure(rc_empty, fr.base_pos_world, fr.base_quat_wxyz)
                    assert dg.self_hit_ratio == pytest.approx(0.0, abs=1e-6)


def test_frozen_scheme_b8_f1_omni_groups_and_clearance():
    """Verify frozen 8-sensor scheme_b_8_f1_omni has 3 crosstalk groups, layered RC Z, and 0% locomotion self-hits."""
    from configs.layouts.ultrasonic_candidates import build_layout_sensors

    sensors = build_layout_sensors(
        "scheme_b_8_f1_omni", "A21_H70xV50", 50.0, 70.0, roll_deg=90.0, mount_z_m=-0.06, pitch_up_deg=-5.0,
        min_range_m=0.03, max_range_m=5.0, num_rays=169, layered_z_mode="auto",
        front_center_pitch_deg=10.0, rear_center_pitch_deg=0.0,
    )
    assert len(sensors) == 8
    assert compute_min_crosstalk_groups(sensors) == 3

    by_id = {s.cfg.sensor_id: s for s in sensors}
    assert by_id["F_C_front"].cfg.pitch_up_deg == pytest.approx(10.0)
    assert by_id["RB_C_rear"].cfg.pitch_up_deg == pytest.approx(0.0)
    assert float(by_id["RB_C_rear"].cfg.mount_xyz_m[0]) == pytest.approx(-0.427)
    assert list(by_id["FC1_L_pillar"].cfg.mount_xyz_m) == pytest.approx([0.400, 0.081, 0.078])
    assert by_id["FC1_L_pillar"].cfg.yaw_deg == pytest.approx(52.0)
    assert by_id["FC1_L_pillar"].cfg.pitch_up_deg == pytest.approx(-10.0)
    assert list(by_id["W1_L_mid"].cfg.mount_xyz_m) == pytest.approx([-0.030, 0.158, 0.000])
    assert by_id["W1_L_mid"].cfg.pitch_up_deg == pytest.approx(-10.0)
    assert float(by_id["RC1_L_pillar"].cfg.mount_xyz_m[2]) >= 0.088 - 1e-6

    builder = B2SceneBuilder(B2_MJCF)
    m_empty = builder.build_model(obstacles=(), remove_stock_unitree_lidar=True, cage_variant="measured_620_815")
    d_empty = mujoco.MjData(m_empty)
    rc_empty = SceneRaycaster(m_empty, d_empty, mesh_mode="visual")
    motions = generate_motion_library(n_cycle_frames=12, cycle_period_s=0.60, nom_stand_h=0.5003, q_stand_leg=(0.0, 0.838, -1.676))
    for mname in ("normal_standing", "walk_forward", "roll_pitch_sway"):
        for fr in motions[mname]:
            set_b2_pose(m_empty, d_empty, fr.base_pos_world, fr.base_quat_wxyz, fr.leg_joints_12)
            for s in sensors:
                _, dg = s.measure(rc_empty, fr.base_pos_world, fr.base_quat_wxyz)
                assert dg.self_hit_ratio == pytest.approx(0.0, abs=1e-6), f"{mname}:{s.cfg.sensor_id} hit={dg.self_hit_ratio}"
