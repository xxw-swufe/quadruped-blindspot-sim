"""M1 unit tests: 3D robot collision, radial emission RX=0.03498m, MuJoCo match, CropBox & miss attribution."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import pytest
import yaml

from geometry.coverage import (
    CELL_DELETED_BY_CROPBOX,
    CELL_DETECTED_POST_FILTER,
    CELL_HORIZONTAL_AZIMUTH_GAP,
    Robot3DCollisionChecker,
    evaluate_obstacle_grid_coverage,
    ray_aabb_first_hit,
)
from geometry.envelope import AxisAlignedBox
from geometry.raycaster import SceneRaycaster
from geometry.scene_builder import B2SceneBuilder, ObstacleSpec, set_b2_pose
from sensors.datatypes import HitEntityType
from sensors.helios_5515 import Helios5515Config, Helios5515Sensor

ROOT = Path(__file__).resolve().parent.parent
B2_MJCF = ROOT / "assets/unitree_mujoco/unitree_robots/b2/b2.xml"
HELIOS_YAML = ROOT / "configs/sensors/helios_5515.yaml"
B2_YAML = ROOT / "configs/robots/unitree_b2.yaml"


def _make_standing_b2():
    builder = B2SceneBuilder(B2_MJCF)
    m = builder.build_model(obstacles=(), remove_stock_unitree_lidar=True)
    d = mujoco.MjData(m)
    base_pos = np.array([0.0, 0.0, 0.5807])
    base_quat = np.array([1.0, 0.0, 0.0, 0.0])
    set_b2_pose(m, d, base_pos, base_quat, [0.0, 0.67, -1.34] * 4)
    return builder, m, d, base_pos, base_quat


def test_helios_5515_nonuniform_32_channels_and_radial_offset():
    cfg_dict = yaml.safe_load(HELIOS_YAML.read_text())
    cfg = Helios5515Config.from_yaml_dict(cfg_dict, "assumed_b2_top_of_front_mount", azimuth_step_deg=1.0)
    assert len(cfg.vertical_angles_deg) == 32
    assert cfg.min_range_m == pytest.approx(0.20)
    assert cfg.radial_emission_offset_m == pytest.approx(0.03498)
    diffs = np.diff(np.sort(cfg.vertical_angles_deg))
    assert not np.allclose(diffs, diffs[0], atol=1e-3)
    assert cfg.vertical_angles_deg[17] == pytest.approx(-16.0)
    assert cfg.vertical_angles_deg[18] == pytest.approx(-13.0)
    assert cfg.vertical_angles_deg[21] == pytest.approx(-28.0)
    assert cfg.vertical_angles_deg[22] == pytest.approx(-25.0)

    sensor = Helios5515Sensor(cfg)
    assert sensor.origins_base_flat[0, 0] == pytest.approx(sensor.optical_origin_base[0] + 0.03498, abs=1e-6)
    assert sensor.origins_base_flat[0, 1] == pytest.approx(sensor.optical_origin_base[1], abs=1e-6)
    idx_90 = 90 * 32
    assert sensor.origins_base_flat[idx_90, 0] == pytest.approx(sensor.optical_origin_base[0], abs=1e-6)
    assert sensor.origins_base_flat[idx_90, 1] == pytest.approx(sensor.optical_origin_base[1] + 0.03498, abs=1e-6)


def test_no_self_penetration_trunk_and_leg():
    """Obstacles placed directly behind the trunk must be occluded by robot self-geoms."""
    builder = B2SceneBuilder(B2_MJCF)
    obs = [
        ObstacleSpec(name="obs_rear_close", shape="box", pos_world=(-0.65, 0.0, 0.15), size=(0.05, 0.05, 0.15)),
    ]
    model = builder.build_model(obstacles=obs, remove_stock_unitree_lidar=True)
    data = mujoco.MjData(model)
    base_pos = np.array([0.0, 0.0, 0.5807])
    base_quat = np.array([1.0, 0.0, 0.0, 0.0])
    set_b2_pose(model, data, base_pos, base_quat, [0.0, 0.67, -1.34] * 4)

    rc = SceneRaycaster(model, data, mesh_mode="visual", include_glass=True)
    cfg_dict = yaml.safe_load(HELIOS_YAML.read_text())
    cfg = Helios5515Config.from_yaml_dict(cfg_dict, "assumed_b2_top_of_front_mount", azimuth_step_deg=0.5)
    sensor = Helios5515Sensor(cfg)

    pcd, raw_diag = sensor.scan(rc, base_pos, base_quat, cutoff_m=10.0)
    assert np.sum(raw_diag["hit_types"] == HitEntityType.ROBOT_TRUNK.value) > 0
    assert np.sum(raw_diag["hit_types"] == HitEntityType.ROBOT_LEG.value) > 0
    assert np.sum(raw_diag["hit_types"] == HitEntityType.OBSTACLE.value) == 0


def test_fast_aabb_matches_direct_mujoco_raycast():
    """Verify per-origin ray-AABB + first-hit env occlusion matches MuJoCo box geom with RX=0.03498m."""
    builder, m_empty, d_empty, base_pos, base_quat = _make_standing_b2()
    q_leg = [0.0, 0.67, -1.34] * 4
    rc_empty = SceneRaycaster(m_empty, d_empty, mesh_mode="visual")

    cfg_dict = yaml.safe_load(HELIOS_YAML.read_text())
    sensor = Helios5515Sensor(Helios5515Config.from_yaml_dict(cfg_dict, "assumed_b2_top_of_front_mount", 0.5))
    origins, dirs, _ = sensor.get_world_rays(base_pos, base_quat)
    env_res = rc_empty.cast_rays_grouped_origins(origins, dirs, group_size=32, cutoff_m=10.0)
    env_dists = np.where(env_res["distances_m"] >= 0.0, env_res["distances_m"], np.inf)

    half_w = 0.075
    for name, bx, by, bh in [
        ("obs_rear_low_occluded", -0.70, 0.0, 0.25),
        ("obs_rear_far_visible", -2.20, 0.0, 0.30),
        ("obs_left_near_visible", 0.0, 0.70, 0.20),
        ("obs_front_near_visible", 1.10, 0.0, 0.20),
    ]:
        obs = [ObstacleSpec(name=name, shape="box", pos_world=(bx, by, bh / 2.0), size=(half_w, half_w, bh / 2.0))]
        m_box = builder.build_model(obstacles=obs, remove_stock_unitree_lidar=True)
        d_box = mujoco.MjData(m_box)
        set_b2_pose(m_box, d_box, base_pos, base_quat, q_leg)
        rc_box = SceneRaycaster(m_box, d_box, mesh_mode="visual")
        direct_res = rc_box.cast_rays_grouped_origins(origins, dirs, group_size=32, cutoff_m=10.0)
        direct_hits = int(np.sum(direct_res["hit_types"] == HitEntityType.OBSTACLE.value))

        hit_mask, t_enter = ray_aabb_first_hit(
            origins, dirs, np.array([bx - half_w, by - half_w, 0.0]), np.array([bx + half_w, by + half_w, bh])
        )
        fast_hits = int(np.sum(hit_mask & (t_enter < env_dists)))
        assert fast_hits == direct_hits, f"Mismatch on {name}: fast={fast_hits} vs direct_mujoco={direct_hits}"


def test_3d_height_dependent_collision_and_counterexample_rear_left():
    """Regression test #1: (-0.60, +0.30) m box (0.15x0.15x0.20m) does NOT touch B2 in 3D and returns 14 hits."""
    b2_cfg = yaml.safe_load(B2_YAML.read_text())
    helios_cfg = yaml.safe_load(HELIOS_YAML.read_text())
    _, m, d, base_pos, base_quat = _make_standing_b2()

    checker = Robot3DCollisionChecker(m, d, mesh_mode="visual")
    # Counterexample box at (-0.60, +0.30), 15x15x20cm: must NOT collide in 3D!
    assert not checker.intersects_box(np.array([-0.675, 0.225, 0.0]), np.array([-0.525, 0.375, 0.20]))
    # Foot at FL_foot (0.33, 0.19, z=0..0.05) MUST collide in 3D!
    assert checker.intersects_box(np.array([0.30, 0.16, 0.0]), np.array([0.36, 0.22, 0.05]))
    # Trunk center (0.0, 0.0, z=0..0.20) is UNDER belly (z_trunk_min=0.476m), does NOT collide at h=0.20, DOES at h=0.60!
    assert not checker.intersects_box(np.array([-0.03, -0.03, 0.0]), np.array([0.03, 0.03, 0.20]))
    assert checker.intersects_box(np.array([-0.03, -0.03, 0.0]), np.array([0.03, 0.03, 0.60]))

    rc = SceneRaycaster(m, d, mesh_mode="visual")
    sensor = Helios5515Sensor(Helios5515Config.from_yaml_dict(helios_cfg, "assumed_b2_top_of_front_mount", 0.2))
    box_cons = AxisAlignedBox("cons", **b2_cfg["envelopes_base_link"]["self_filter_box_conservative_legs"])

    res = evaluate_obstacle_grid_coverage(
        sensor,
        rc,
        base_pos,
        base_quat,
        checker,
        (-0.4234, 0.4310, -0.2291, 0.2291),
        box_cons,
        [0.20],
        np.array([-0.60]),
        np.array([0.30]),
        probe_width_xy=0.15,
    )
    assert res["grids_by_height"][0.20][0, 0] == CELL_DETECTED_POST_FILTER
    assert res["post_hits_by_height"][0.20][0, 0] == 14

    # Waist indentation pole (0.0, 0.22, 6cm x 85cm) must be classified as DELETED_BY_CROPBOX
    res_w = evaluate_obstacle_grid_coverage(
        sensor,
        rc,
        base_pos,
        base_quat,
        checker,
        (-0.4234, 0.4310, -0.2291, 0.2291),
        box_cons,
        [0.85],
        np.array([0.0]),
        np.array([0.22]),
        probe_width_xy=0.06,
    )
    assert res_w["grids_by_height"][0.85][0, 0] == CELL_DELETED_BY_CROPBOX
    assert res_w["pre_hits_by_height"][0.85][0, 0] > 0
    assert res_w["post_hits_by_height"][0.85][0, 0] == 0


def test_counterexample_horizontal_azimuth_gap_attribution():
    """Regression test #2: (-2.60, -2.00) m, h=0.05m (15x15cm) missed by 0.2 deg az must be HORIZONTAL_AZIMUTH_GAP."""
    b2_cfg = yaml.safe_load(B2_YAML.read_text())
    helios_cfg = yaml.safe_load(HELIOS_YAML.read_text())
    _, m, d, base_pos, base_quat = _make_standing_b2()

    checker = Robot3DCollisionChecker(m, d, mesh_mode="visual")
    rc = SceneRaycaster(m, d, mesh_mode="visual")
    sensor = Helios5515Sensor(Helios5515Config.from_yaml_dict(helios_cfg, "assumed_b2_top_of_front_mount", 0.2))
    box_cons = AxisAlignedBox("cons", **b2_cfg["envelopes_base_link"]["self_filter_box_conservative_legs"])

    res = evaluate_obstacle_grid_coverage(
        sensor,
        rc,
        base_pos,
        base_quat,
        checker,
        (-0.4234, 0.4310, -0.2291, 0.2291),
        box_cons,
        [0.05],
        np.array([-2.60]),
        np.array([-2.00]),
        probe_width_xy=0.15,
    )
    assert res["pre_hits_by_height"][0.05][0, 0] == 0
    assert res["grids_by_height"][0.05][0, 0] == CELL_HORIZONTAL_AZIMUTH_GAP


def test_measured_620_815_b2_real_cage_clearance():
    """Verify user-measured 620-815mm B2 + Helios 5515 hardware model clears +15 deg FOV without roof collision."""
    b2_cfg = yaml.safe_load(B2_YAML.read_text())
    helios_cfg = yaml.safe_load(HELIOS_YAML.read_text())
    pose = b2_cfg["audited_geometry_m"]["measured_real_b2_pose"]
    base_pos = np.array([0.0, 0.0, float(pose["base_z_above_ground_m"])])
    base_quat = np.array([1.0, 0.0, 0.0, 0.0])

    builder = B2SceneBuilder(B2_MJCF)
    model = builder.build_model(obstacles=(), remove_stock_unitree_lidar=True, cage_variant="measured_620_815")
    data = mujoco.MjData(model)
    set_b2_pose(model, data, base_pos, base_quat, pose["q_leg_rad"] * 4)

    sensor = Helios5515Sensor(Helios5515Config.from_yaml_dict(helios_cfg, "measured_b2_real_cage", 1.0))
    opt_world = base_pos + sensor.optical_origin_base
    assert opt_world[2] == pytest.approx(0.7058, abs=1e-3)

    rc = SceneRaycaster(model, data, mesh_mode="visual", include_glass=False)
    _, diag = sensor.scan(rc, base_pos, base_quat, cutoff_m=10.0)
    dists = diag["distances_m"].reshape(360, 32)
    # Every upper channel (+15 deg down to 0 deg) must clear upper guard lid (only 48-52 deg pillar hits)
    for ci, el in enumerate(sensor.cfg.vertical_angles_deg):
        if el >= 0.0:
            cage_hits = int(np.sum((dists[:, ci] > 0.0) & (dists[:, ci] < 0.15)))
            assert 44 <= cage_hits <= 56, f"Channel {el} deg unexpectedly occluded: {cage_hits}"


def test_raycaster_left_right_symmetry_mj_ray():
    """Guard against mj_multiRay 4.1.0 thigh-miss asymmetry: left vs right thigh hits must match symmetrically."""
    b2_cfg = yaml.safe_load(B2_YAML.read_text())
    helios_cfg = yaml.safe_load(HELIOS_YAML.read_text())
    pose = b2_cfg["audited_geometry_m"]["measured_real_b2_pose"]
    base_pos = np.array([0.0, 0.0, float(pose["base_z_above_ground_m"])])
    base_quat = np.array([1.0, 0.0, 0.0, 0.0])

    builder = B2SceneBuilder(B2_MJCF)
    model = builder.build_model(obstacles=(), remove_stock_unitree_lidar=True, cage_variant="measured_620_815")
    data = mujoco.MjData(model)
    set_b2_pose(model, data, base_pos, base_quat, pose["q_leg_rad"] * 4)

    rc = SceneRaycaster(model, data, mesh_mode="visual", include_glass=False)
    sensor = Helios5515Sensor(Helios5515Config.from_yaml_dict(helios_cfg, "measured_b2_real_cage", 1.0))
    _, diag = sensor.scan(rc, base_pos, base_quat, cutoff_m=10.0)
    dists = diag["distances_m"].reshape(360, 32)
    types = diag["hit_types"].reshape(360, 32)

    ci_m40 = int(np.argmin(np.abs(sensor.cfg.vertical_angles_deg + 40.0)))
    assert types[95, ci_m40] == HitEntityType.ROBOT_LEG.value
    assert types[265, ci_m40] == HitEntityType.ROBOT_LEG.value
    assert dists[95, ci_m40] == pytest.approx(dists[265, ci_m40], abs=1e-3)

    # Full Left (1..179 deg) vs Right (181..359 deg) ROBOT_LEG hit counts must match
    left_legs = int(np.sum(types[1:180, :] == HitEntityType.ROBOT_LEG.value))
    right_legs = int(np.sum(types[181:360, :] == HitEntityType.ROBOT_LEG.value))
    assert left_legs == right_legs
