"""M3 Execution Script: Research Task 7 - Transparent Glass Wall, Frameless Door & Partition Experiments.

IMPORTANT DISCLAIMER (Section 17):
  These simplified optical/acoustic glass models are strictly for algorithm stress-testing under
  varying miss/penetration conditions. They DO NOT predict physical hardware glass detection rates;
  real bench testing with actual A22/A21/STL-19P sensors on industrial glass remains mandatory.
"""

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
import yaml

from configs.layouts.ultrasonic_candidates import build_layout_sensors
from geometry.raycaster import SceneRaycaster
from geometry.scene_builder import B2SceneBuilder, ObstacleSpec, set_b2_pose
from sensors.datatypes import HitEntityType
from sensors.lidar_2d import Lidar2DConfig, Lidar2DSensor, LidarGlassMode
from sensors.ultrasonic import EchoMode, GroundEchoModel, UltrasonicConfig, UltrasonicSensor

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"


def build_glass_obstacles(structure: str, dist_m: float, inc_deg: float, sensor_origin_y: float = 0.160) -> list[ObstacleSpec]:
    """Place a glass panel at distance `dist_m` from sensor face (y=sensor_origin_y) tilted by `inc_deg`."""
    cy = sensor_origin_y + dist_m
    cz = 0.65
    # Panel normal initially along -Y (yaw=0); rotate around Z by inc_deg so ray along +Y hits at incidence `inc_deg`
    obs = []
    if structure == "glass_wall":
        obs.append(ObstacleSpec("glass_wall_main", "box", (0.0, cy, cz), (2.20, 0.008, 0.65), rpy_deg=(0, 0, inc_deg), is_glass=True))
    elif structure == "frameless_glass_door":
        obs.append(ObstacleSpec("glass_frameless_door", "box", (0.0, cy, cz), (0.60, 0.008, 0.65), rpy_deg=(0, 0, inc_deg), is_glass=True))
    elif structure == "framed_glass_partition":
        obs.append(ObstacleSpec("glass_partition_pane", "box", (0.0, cy, cz), (0.50, 0.008, 0.65), rpy_deg=(0, 0, inc_deg), is_glass=True))
        # Metallic vertical frame posts at +-0.52m along panel local X
        th = np.deg2rad(inc_deg)
        for sign in (-1.0, 1.0):
            fx = sign * 0.52 * np.cos(th)
            fy = cy + sign * 0.52 * np.sin(th)
            obs.append(ObstacleSpec(f"glassframe_post_{int(sign+1)}", "box", (fx, fy, cz), (0.03, 0.03, 0.65), rpy_deg=(0, 0, inc_deg), is_glass_frame=True))
    else:
        raise ValueError(structure)

    # Opaque factory rear wall 2.0m behind the glass (exposes laser penetration!)
    obs.append(ObstacleSpec("obs_factory_rear_wall", "box", (0.0, cy + 2.0, 0.90), (4.0, 0.05, 0.90)))
    return obs


def build_forward_glass_obstacles(structure: str, dist_m: float, inc_deg: float, front_face_x: float = 0.435) -> list[ObstacleSpec]:
    """Place a full-height glass panel ahead (+X) of `front_face_x` tilted by `inc_deg`."""
    cx = front_face_x + dist_m
    cz = 0.80  # Floor-to-1.60m full-height glass wall / frameless door
    obs = []
    if structure == "fwd_glass_wall":
        obs.append(ObstacleSpec("glass_fwd_wall", "box", (cx, 0.0, cz), (0.008, 2.20, 0.80), rpy_deg=(0, 0, inc_deg), is_glass=True))
    elif structure == "fwd_frameless_door":
        # 1.0 m wide frameless glass door (half-width = 0.50 m)
        obs.append(ObstacleSpec("glass_fwd_door", "box", (cx, 0.0, cz), (0.008, 0.50, 0.80), rpy_deg=(0, 0, inc_deg), is_glass=True))
    else:
        raise ValueError(structure)
    obs.append(ObstacleSpec("obs_fwd_rear_wall", "box", (cx + 2.0, 0.0, 0.90), (0.05, 4.0, 0.90)))
    return obs


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    b2_cfg = yaml.safe_load((ROOT / "configs/robots/unitree_b2.yaml").read_text())
    builder = B2SceneBuilder(ROOT / b2_cfg["assets"]["mjcf_path"])

    # Aligned with M1 calibrated 620-815mm baseline (base_z = 0.5003 m)
    standing_z = float(b2_cfg["audited_geometry_m"]["measured_real_b2_pose"]["base_z_above_ground_m"])
    q_stand = list(b2_cfg["audited_geometry_m"]["measured_real_b2_pose"]["q_leg_rad"]) * 4
    q_leg_intrude = [0.45, 0.85, -1.65, 0.0, 0.838, -1.676, 0.45, 0.85, -1.65, 0.0, 0.838, -1.676]
    base_pos = np.array([0.0, 0.0, standing_z])
    base_quat = np.array([1.0, 0.0, 0.0, 0.0])

    distances_m = [0.1, 0.2, 0.3, 0.5, 1.0, 2.0]
    inc_angles_deg = [0.0, 5.0, 15.0, 30.0, 45.0, 60.0]
    structures = ["glass_wall", "frameless_glass_door", "framed_glass_partition"]

    rows = []
    print("[Task 7a] Sweeping M1-aligned 3 glass structures x 6 distances x 6 incidence angles across LiDAR & A21 Horizontal...")
    for struct in structures:
        for dist_m in distances_m:
            for inc_deg in inc_angles_deg:
                obs_specs = build_glass_obstacles(struct, dist_m, inc_deg, sensor_origin_y=0.160)
                m = builder.build_model(obstacles=obs_specs, remove_stock_unitree_lidar=True, cage_variant="measured_620_815")
                d = mujoco.MjData(m)
                set_b2_pose(m, d, base_pos, base_quat, q_stand)
                rc = SceneRaycaster(m, d, mesh_mode="visual", include_glass=True)

                # --- 1. Standard LiDAR (COIN-D6 / equivalent 5515 glass behavior): 3 modes ---
                for lmode in (
                    LidarGlassMode.GLASS_MISS_PENETRATE,
                    LidarGlassMode.GLASS_NO_RETURN,
                    LidarGlassMode.GLASS_SPARSE_PARTIAL,
                ):
                    s_d6 = Lidar2DSensor(
                        Lidar2DConfig(
                            "d6_L", "COIN-D6", np.array([0.0, 0.160, 0.03]), np.array([0.0, 0.0, 90.0]),
                            angle_increment_deg=0.90, min_range_m=0.055, max_range_m=12.0,
                            supports_glass_hypothesis=False, glass_mode=lmode,
                        ),
                        rng_seed=42,
                    )
                    scan_msg, diag = s_d6.scan(rc, base_pos, base_quat)
                    # Check forward sector (+-25 deg around bore axis) for glass/frame detection
                    fwd_idx = np.where((scan_msg.ranges_m < np.inf) & (np.cos(s_d6.angles_rad) > np.cos(np.deg2rad(25.0))))[0]
                    min_fwd_r = float(np.min(scan_msg.ranges_m[fwd_idx])) if len(fwd_idx) else np.inf
                    glass_det = diag["detected_glass_rays"] > 0 or (
                        np.isfinite(min_fwd_r) and abs(min_fwd_r - dist_m) <= 0.12
                    )
                    rows.append(
                        {
                            "glass_structure": struct,
                            "distance_m": dist_m,
                            "incidence_deg": inc_deg,
                            "sensor_model": f"StandardLiDAR_{lmode.value}",
                            "detected_glass_or_frame": bool(glass_det),
                            "detected_glass_rays": int(diag["detected_glass_rays"]),
                            "penetrated_to_rear_wall": bool(diag["penetrated_to_rear_rays"] > 0),
                            "min_reported_range_m": round(min_fwd_r, 3) if np.isfinite(min_fwd_r) else None,
                            "missed_glass_danger": bool(not glass_det),
                        }
                    )

                # --- 2. STL-19P (+-5 deg conditional hypothesis + degraded inside +-5 deg) ---
                for lmode in (LidarGlassMode.STL19P_NORMAL_5DEG, LidarGlassMode.STL19P_DEGRADED_5DEG):
                    s_stl = Lidar2DSensor(
                        Lidar2DConfig(
                            "stl_L", "STL-19P", np.array([0.0, 0.160, 0.03]), np.array([0.0, 0.0, 90.0]),
                            angle_increment_deg=0.72, min_range_m=0.03, max_range_m=12.0,
                            supports_glass_hypothesis=True, glass_angle_limit_deg=5.0, glass_mode=lmode,
                        ),
                        rng_seed=42,
                    )
                    scan_msg, diag = s_stl.scan(rc, base_pos, base_quat)
                    fwd_idx = np.where((scan_msg.ranges_m < np.inf) & (np.cos(s_stl.angles_rad) > np.cos(np.deg2rad(25.0))))[0]
                    min_fwd_r = float(np.min(scan_msg.ranges_m[fwd_idx])) if len(fwd_idx) else np.inf
                    # Note: for STL-19P, even if wall is angled at 15-30 deg, some fan ray at +-15..30 deg hits perpendicular!
                    # To test TRUE incidence angle `inc_deg` against the center ray (or glass surface facing sensor),
                    # check specifically rays within +-2 deg of bore axis AND overall fan detection!
                    bore_idx = np.where(np.cos(s_stl.angles_rad) > np.cos(np.deg2rad(2.0)))[0]
                    bore_glass_hits = int(
                        np.sum(
                            (diag["final_hit_types"][bore_idx] == HitEntityType.GLASS.value)
                            & (diag["final_distances_m"][bore_idx] >= 0.03)
                        )
                    )
                    glass_det_any = diag["detected_glass_rays"] > 0
                    rows.append(
                        {
                            "glass_structure": struct,
                            "distance_m": dist_m,
                            "incidence_deg": inc_deg,
                            "sensor_model": f"STL19P_{lmode.value}",
                            "detected_glass_or_frame": bool(bore_glass_hits > 0 or (np.isfinite(min_fwd_r) and abs(min_fwd_r - dist_m) <= 0.12)),
                            "detected_glass_rays": int(diag["detected_glass_rays"]),
                            "penetrated_to_rear_wall": bool(diag["penetrated_to_rear_rays"] > 0),
                            "min_reported_range_m": round(min_fwd_r, 3) if np.isfinite(min_fwd_r) else None,
                            "missed_glass_danger": bool(not glass_det_any and not (np.isfinite(min_fwd_r) and abs(min_fwd_r - dist_m) <= 0.12)),
                        }
                    )

                # --- 3. Ultrasonic (5 simplified acoustic reflection scenarios) ---
                us_scenarios = [
                    ("US_ideal_glass", 70.0, EchoMode.NEAREST_VALID, 0.0, False),
                    ("US_angle_attenuated_25deg", 25.0, EchoMode.NEAREST_VALID, 0.0, False),
                    ("US_frame_edge_only_20deg", 20.0, EchoMode.STRONGEST_ECHO, 0.0, False),
                    ("US_leg_occluding_glass", 35.0, EchoMode.NEAREST_VALID, 0.0, True),
                    ("US_crosstalk_anomaly", 35.0, EchoMode.CONSERVATIVE_FAULT, 0.25, False),
                ]
                for uname, max_g_inc, emode, drop_p, use_leg_intrude in us_scenarios:
                    if use_leg_intrude:
                        set_b2_pose(m, d, base_pos, base_quat, q_leg_intrude)
                    else:
                        set_b2_pose(m, d, base_pos, base_quat, q_stand)
                    us_cfg = UltrasonicConfig(
                        sensor_id="W1_L_mid",
                        model_name=uname,
                        mount_xyz_m=np.array([-0.030, 0.158, 0.000]),
                        yaw_deg=90.0,
                        pitch_up_deg=-10.0,
                        roll_deg=90.0,
                        h_fov_deg=50.0,   # Effective H=70 deg, V=50 deg after roll=90 deg rotation!
                        v_fov_deg=70.0,
                        min_range_m=0.03,
                        max_range_m=5.0,
                        dropout_prob=drop_p,
                        echo_mode=emode,
                        ground_echo_model=GroundEchoModel.SPECULAR_ANGLE_GATED,
                        glass_max_incidence_deg=max_g_inc,
                    )
                    obs_u, diag_u = UltrasonicSensor(us_cfg, rng_seed=42).measure(rc, base_pos, base_quat)
                    chosen_type = (
                        diag_u.ray_hit_types[diag_u.chosen_ray_index] if diag_u.chosen_ray_index >= 0 else "NONE"
                    )
                    hit_glass_or_frame = obs_u.valid and chosen_type in (
                        HitEntityType.GLASS.value,
                        HitEntityType.GLASS_FRAME.value,
                    )
                    rows.append(
                        {
                            "glass_structure": struct,
                            "distance_m": dist_m,
                            "incidence_deg": inc_deg,
                            "sensor_model": uname,
                            "detected_glass_or_frame": bool(hit_glass_or_frame),
                            "detected_glass_rays": int(round(diag_u.glass_hit_ratio * us_cfg.num_rays)),
                            "penetrated_to_rear_wall": bool(obs_u.valid and chosen_type == HitEntityType.OBSTACLE.value),
                            "min_reported_range_m": round(obs_u.range_m, 3) if obs_u.valid else None,
                            "missed_glass_danger": bool(not hit_glass_or_frame),
                        }
                    )

    csv_path = RESULTS_DIR / "task7_glass_detection_matrix.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Aggregate detection rates by sensor model & incidence angle (frameless door vs framed partition)
    models = list(dict.fromkeys(r["sensor_model"] for r in rows))
    summary_by_model = {}
    for mod in models:
        sub = [r for r in rows if r["sensor_model"] == mod]
        summary_by_model[mod] = {
            "overall_glass_or_frame_det_pct": round(100.0 * float(np.mean([r["detected_glass_or_frame"] for r in sub])), 1),
            "frameless_door_det_pct": round(
                100.0 * float(np.mean([r["detected_glass_or_frame"] for r in sub if r["glass_structure"] == "frameless_glass_door"])), 1
            ),
            "framed_partition_det_pct": round(
                100.0 * float(np.mean([r["detected_glass_or_frame"] for r in sub if r["glass_structure"] == "framed_glass_partition"])), 1
            ),
            "rear_wall_penetration_pct": round(100.0 * float(np.mean([r["penetrated_to_rear_wall"] for r in sub])), 1),
        }

    # Plot Task 7 incidence-angle vs detection heatmap for frameless_glass_door
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    for ax, st_name, st_title in [
        (axes[0], "frameless_glass_door", "Frameless Glass Door (Zero Frame)"),
        (axes[1], "framed_glass_partition", "Framed Glass Partition (With Mullions)"),
    ]:
        mat = np.zeros((len(models), len(inc_angles_deg)))
        for i, mod in enumerate(models):
            for j, ang in enumerate(inc_angles_deg):
                sub = [
                    r for r in rows
                    if r["glass_structure"] == st_name and r["sensor_model"] == mod and abs(r["incidence_deg"] - ang) < 1e-6
                ]
                mat[i, j] = 100.0 * float(np.mean([r["detected_glass_or_frame"] for r in sub]))
        im = ax.imshow(mat, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
        ax.set_yticks(np.arange(len(models)))
        ax.set_yticklabels(models, fontsize=8)
        ax.set_xticks(np.arange(len(inc_angles_deg)))
        ax.set_xticklabels([f"{a:.0f}°" for a in inc_angles_deg])
        ax.set_xlabel("Incidence Angle Relative to Glass Normal (deg)")
        ax.set_title(st_title)
        for i in range(len(models)):
            for j in range(len(inc_angles_deg)):
                ax.text(j, i, f"{mat[i,j]:.0f}%", ha="center", va="center", fontsize=8, color="black")
        plt.colorbar(im, ax=ax, fraction=0.04)

    fig.suptitle(
        "Task 7: Transparent Glass Detection Under Assumed Stress-Test Models (NOT Physical Guarantee)",
        fontsize=11.5,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "task7_glass_detection_heatmap.png", dpi=180)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Task 7b: Frozen 8-sensor scheme_b_8_f1_omni Forward/Angled Glass Array Stress Sweep (F_C + FC1/FC2)
    # ------------------------------------------------------------------
    print("[Task 7b] Sweeping Frozen 8-sensor scheme_b_8_f1_omni (F_C + FC1/FC2) against forward/oblique glass wall & frameless door...")
    fwd_dists = [0.20, 0.40, 0.60, 0.80, 1.00, 1.20]
    fwd_angles = [0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 60.0]
    fwd_structs = ["fwd_glass_wall", "fwd_frameless_door"]
    array_configs = [
        ("B8_F1_H70xV50_Fc5_Spec25", 50.0, 70.0, 5.0, 25.0, False),
        ("B8_F1_H70xV50_Fc0_Spec25", 50.0, 70.0, 0.0, 25.0, False),
        ("B8_F1_H70xV50_Fc5_Spec15", 50.0, 70.0, 5.0, 15.0, False),
        ("B8_F1_H65xV40_Fc5_Spec25", 40.0, 65.0, 5.0, 25.0, False),
        ("F_C_SingleOnly_Fc5_Spec25", 50.0, 70.0, 5.0, 25.0, True),
    ]
    fwd_rows = []
    for fstruct in fwd_structs:
        for dist_m in fwd_dists:
            for ang_deg in fwd_angles:
                obs_f = build_forward_glass_obstacles(fstruct, dist_m, ang_deg, front_face_x=0.435)
                mf = builder.build_model(obstacles=obs_f, remove_stock_unitree_lidar=True, cage_variant="measured_620_815")
                df = mujoco.MjData(mf)
                set_b2_pose(mf, df, base_pos, base_quat, q_stand)
                rcf = SceneRaycaster(mf, df, mesh_mode="visual", include_glass=True)
                for cname, hfn, vfn, fcp, max_inc, fc_only in array_configs:
                    ss_all = build_layout_sensors(
                        "scheme_b_8_f1_omni", cname, hfn, vfn, roll_deg=90.0,
                        mount_z_m=-0.06, pitch_up_deg=-5.0, min_range_m=0.03, max_range_m=5.0,
                        use_waist_cleared_x=True, num_rays=169, layered_z_mode="auto",
                        front_center_pitch_deg=fcp, rear_center_pitch_deg=0.0,
                    )
                    target_ids = ("F_C_front",) if fc_only else ("F_C_front", "FC1_L_pillar", "FC2_R_pillar")
                    sub_ss = [s for s in ss_all if s.cfg.sensor_id in target_ids]
                    hit_any = False
                    fc_hit = False
                    cheek_hit = False
                    min_r = np.inf
                    det_ids = []
                    for s in sub_ss:
                        s.cfg.ground_echo_model = GroundEchoModel.SPECULAR_ANGLE_GATED
                        s.cfg.ground_max_incidence_deg = 55.0
                        s.cfg.glass_max_incidence_deg = max_inc
                        obs_s, diag_s = s.measure(rcf, base_pos, base_quat)
                        ct = diag_s.ray_hit_types[diag_s.chosen_ray_index] if diag_s.chosen_ray_index >= 0 else "NONE"
                        if obs_s.valid and ct in (HitEntityType.GLASS.value, HitEntityType.GLASS_FRAME.value):
                            hit_any = True
                            det_ids.append(s.cfg.sensor_id)
                            min_r = min(min_r, float(obs_s.range_m))
                            if s.cfg.sensor_id == "F_C_front":
                                fc_hit = True
                            else:
                                cheek_hit = True
                    fwd_rows.append(
                        {
                            "glass_structure": fstruct,
                            "distance_m": dist_m,
                            "incidence_deg": ang_deg,
                            "config": cname,
                            "detected_glass": bool(hit_any),
                            "fc_detected": bool(fc_hit),
                            "cheek_detected": bool(cheek_hit),
                            "detecting_sensors": "+".join(det_ids),
                            "min_range_m": round(float(min_r), 3) if np.isfinite(min_r) else None,
                        }
                    )

    csv_fwd = RESULTS_DIR / "task7_scheme_b8_forward_glass.csv"
    with csv_fwd.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fwd_rows[0].keys()))
        w.writeheader()
        w.writerows(fwd_rows)

    fwd_summary = {}
    for cname, _, _, _, _, _ in array_configs:
        sub = [r for r in fwd_rows if r["config"] == cname]
        by_ang_door = {
            f"{int(a)}deg": round(100.0 * float(np.mean([r["detected_glass"] for r in sub if r["glass_structure"] == "fwd_frameless_door" and abs(r["incidence_deg"] - a) < 1e-6])), 1)
            for a in fwd_angles
        }
        fwd_summary[cname] = {
            "overall_fwd_glass_det_pct": round(100.0 * float(np.mean([r["detected_glass"] for r in sub])), 1),
            "fwd_glass_wall_det_pct": round(100.0 * float(np.mean([r["detected_glass"] for r in sub if r["glass_structure"] == "fwd_glass_wall"])), 1),
            "fwd_frameless_door_det_pct": round(100.0 * float(np.mean([r["detected_glass"] for r in sub if r["glass_structure"] == "fwd_frameless_door"])), 1),
            "frameless_door_by_angle_pct": by_ang_door,
        }

    # Plot Task 7b multi-sensor array heatmap
    fig2, axes2 = plt.subplots(1, 2, figsize=(15.5, 4.8))
    cfg_names = [c[0] for c in array_configs]
    for ax, fst, sttl in [
        (axes2[0], "fwd_frameless_door", "Forward 1.0m Frameless Glass Door (+X)"),
        (axes2[1], "fwd_glass_wall", "Forward 4.4m Glass Wall (+X)"),
    ]:
        mat2 = np.zeros((len(cfg_names), len(fwd_angles)))
        for i, cn in enumerate(cfg_names):
            for j, ang in enumerate(fwd_angles):
                sub = [r for r in fwd_rows if r["glass_structure"] == fst and r["config"] == cn and abs(r["incidence_deg"] - ang) < 1e-6]
                mat2[i, j] = 100.0 * float(np.mean([r["detected_glass"] for r in sub]))
        im2 = ax.imshow(mat2, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
        ax.set_yticks(np.arange(len(cfg_names)))
        ax.set_yticklabels(cfg_names, fontsize=8.5)
        ax.set_xticks(np.arange(len(fwd_angles)))
        ax.set_xticklabels([f"{a:.0f}°" for a in fwd_angles], fontsize=8.0)
        ax.set_xlabel("Glass Panel Oblique Yaw / Incidence Angle (deg)")
        ax.set_title(sttl)
        for i in range(len(cfg_names)):
            for j in range(len(fwd_angles)):
                ax.text(j, i, f"{mat2[i,j]:.0f}%", ha="center", va="center", fontsize=7.2, color="black")
        plt.colorbar(im2, ax=ax, fraction=0.04)
    fig2.suptitle("Task 7b: Frozen 8-Sensor (F_C + FC1/FC2) Forward Anti-Glass Incidence Coverage (0.2-1.2m)", fontsize=11.5, fontweight="bold")
    plt.tight_layout()
    fig2.savefig(RESULTS_DIR / "task7_scheme_b8_forward_glass.png", dpi=180)
    plt.close(fig2)

    payload = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "baseline": "M1 620-815mm (base_z=0.5003m) + M2 Frozen 8x flush scheme_b_8_f1_omni (FC=[0.400,±0.081,+0.078]/±52°/-10°, W=[-0.030,±0.158,0.0]/-10°, RB_C=-0.427)",
        "total_trials": len(rows),
        "total_forward_array_trials": len(fwd_rows),
        "summary_by_sensor_model": summary_by_model,
        "summary_forward_b8_array": fwd_summary,
        "disclaimer": "Algorithm stress-test models only (Section 17). Does NOT predict physical hardware glass detection rate; real bench tests required.",
    }
    (RESULTS_DIR / "task7_summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"Task 7 completed ({len(rows)} lateral + {len(fwd_rows)} forward trials) in {payload['elapsed_s']}s.")


if __name__ == "__main__":
    main()
