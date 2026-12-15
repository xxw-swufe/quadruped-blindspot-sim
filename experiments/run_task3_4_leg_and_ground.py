"""M2 Execution Script: Research Tasks 3 & 4 - Leg Self-Occlusion across 10 Motions & Ground Interference."""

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
from controllers.motion_library import generate_motion_library
from geometry.raycaster import SceneRaycaster
from geometry.scene_builder import B2SceneBuilder, ObstacleSpec, set_b2_pose
from sensors.datatypes import HitEntityType
from sensors.ultrasonic import EchoMode, GroundEchoModel, UltrasonicConfig, UltrasonicSensor

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"


def _compute_max_contiguous_true_duration(flags: list[bool], dt_s: float) -> float:
    max_run = 0
    cur = 0
    for f in flags:
        if f:
            cur += 1
            if cur > max_run:
                max_run = cur
        else:
            cur = 0
    return round(max_run * dt_s, 4)


def run_task3_leg_interference(b2_mjcf: Path, pose_cfg: dict | None = None) -> dict:
    """Task 3: 10-motion leg self-occlusion, external target occlusion, and swept leg envelope."""
    if pose_cfg is None:
        b2_cfg = yaml.safe_load((ROOT / "configs/robots/unitree_b2.yaml").read_text())
        pose_cfg = b2_cfg["audited_geometry_m"]["measured_real_b2_pose"]
    standing_z = float(pose_cfg["base_z_above_ground_m"])
    q_stand_leg = tuple(float(v) for v in pose_cfg["q_leg_rad"])
    print(f"[Task 3] Generating 10-motion library (standing_z={standing_z:.4f}m, source_tag=GEOMETRIC_APPROX)...")
    motions = generate_motion_library(
        n_cycle_frames=24, cycle_period_s=0.60, nom_stand_h=standing_z, q_stand_leg=q_stand_leg
    )

    builder = B2SceneBuilder(b2_mjcf)
    # 1) Empty-space model for pure self-occlusion + swept leg envelope
    m_empty = builder.build_model(obstacles=(), remove_stock_unitree_lidar=True, cage_variant="measured_620_815")
    d_empty = mujoco.MjData(m_empty)
    rc_empty = SceneRaycaster(m_empty, d_empty, mesh_mode="visual")

    # 2) External-target model: surrounding 4-wall industrial perimeter ~0.85m from base_link center
    #    (so EVERY side and rear ultrasonic sensor has a real 0.80m tall wall directly in its FOV!)
    probe_obs = [
        ObstacleSpec("obs_wall_left", "box", (0.0, 0.90, 0.40), (1.40, 0.05, 0.40)),
        ObstacleSpec("obs_wall_right", "box", (0.0, -0.90, 0.40), (1.40, 0.05, 0.40)),
        ObstacleSpec("obs_wall_rear", "box", (-1.15, 0.0, 0.40), (0.05, 1.00, 0.40)),
        ObstacleSpec("obs_wall_front", "box", (1.20, 0.0, 0.40), (0.05, 1.00, 0.40)),
    ]
    m_probe = builder.build_model(obstacles=probe_obs, remove_stock_unitree_lidar=True, cage_variant="measured_620_815")
    d_probe = mujoco.MjData(m_probe)
    rc_probe = SceneRaycaster(m_probe, d_probe, mesh_mode="visual")

    # Candidate layouts to compare in Task 3:
    # - waist_cleared 6-sensor A22_50x50 (pitch +5)
    # - wide_panel 6-sensor A22_50x50 (shows thigh interference!)
    # - corner_hybrid 6-sensor A21_70x50 r0 vs r90 (pitch +5)
    # - waist_cleared 6-sensor A22_50x50 pitched +10 deg (mitigation strategy!)
    layout_variants = {
        "6_waist_A22_50_p5": build_layout_sensors("6_2L2R2B", "A22_50", 50, 50, roll_deg=0, mount_z_m=0.03, pitch_up_deg=5, use_waist_cleared_x=True, num_rays=121),
        "6_wideX_A22_50_p5": build_layout_sensors("6_2L2R2B", "A22_50", 50, 50, roll_deg=0, mount_z_m=0.03, pitch_up_deg=5, use_waist_cleared_x=False, num_rays=121),
        "6_corner_A21_70x50_r0_p5": build_layout_sensors("6_corner_hybrid", "A21_r0", 70, 50, roll_deg=0, mount_z_m=0.03, pitch_up_deg=5, use_waist_cleared_x=True, num_rays=121),
        "6_corner_A21_70x50_r90_p5": build_layout_sensors("6_corner_hybrid", "A21_r90", 70, 50, roll_deg=90, mount_z_m=0.03, pitch_up_deg=5, use_waist_cleared_x=True, num_rays=121),
        "6_waist_A22_50_p10": build_layout_sensors("6_2L2R2B", "A22_50", 50, 50, roll_deg=0, mount_z_m=0.03, pitch_up_deg=10, use_waist_cleared_x=True, num_rays=121),
    }

    # Pre-collect leg visual mesh geom ids for swept envelope extraction
    leg_geom_ids = []
    for g_id in range(m_empty.ngeom):
        if m_empty.geom_group[g_id] == 1 and m_empty.geom_type[g_id] == mujoco.mjtGeom.mjGEOM_MESH:
            bname = mujoco.mj_id2name(m_empty, mujoco.mjtObj.mjOBJ_BODY, m_empty.geom_bodyid[g_id]) or ""
            if any(bname.startswith(p) for p in ("FL_", "FR_", "RL_", "RR_")):
                leg_geom_ids.append(g_id)

    loco_min = np.array([np.inf, np.inf, np.inf])
    loco_max = np.array([-np.inf, -np.inf, -np.inf])
    all_min = np.array([np.inf, np.inf, np.inf])
    all_max = np.array([-np.inf, -np.inf, -np.inf])

    # Extract leg swept envelope across all 10 motions
    for mname, frames in motions.items():
        for fr in frames:
            # Evaluate in base_link frame (set base at origin, identity rot)
            set_b2_pose(m_empty, d_empty, np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]), fr.leg_joints_12)
            for g_id in leg_geom_ids:
                mesh_id = int(m_empty.geom_dataid[g_id])
                v0 = int(m_empty.mesh_vertadr[mesh_id])
                vn = int(m_empty.mesh_vertnum[mesh_id])
                verts = m_empty.mesh_vert[v0 : v0 + vn]
                verts_base = (d_empty.geom_xmat[g_id].reshape(3, 3) @ verts.T).T + d_empty.geom_xpos[g_id]
                bmin = verts_base.min(axis=0)
                bmax = verts_base.max(axis=0)
                all_min = np.minimum(all_min, bmin)
                all_max = np.maximum(all_max, bmax)
                if mname not in ("low_standing", "lie_down_and_stand_up"):
                    loco_min = np.minimum(loco_min, bmin)
                    loco_max = np.maximum(loco_max, bmax)

    task3_rows = []
    for lname, sensors in layout_variants.items():
        for mname, frames in motions.items():
            dt_s = (frames[1].t_s - frames[0].t_s) if len(frames) > 1 else 0.025
            for s in sensors:
                self_ratios = []
                leg_ratios = []
                self_dists = []
                self_echo_frames = []
                ext_occluded_frames = []
                thigh_hits_total = 0
                calf_hits_total = 0
                hip_hits_total = 0

                for fr in frames:
                    set_b2_pose(m_empty, d_empty, fr.base_pos_world, fr.base_quat_wxyz, fr.leg_joints_12)
                    obs_e, diag_e = s.measure(rc_empty, fr.base_pos_world, fr.base_quat_wxyz, timestamp_s=fr.t_s)
                    self_ratios.append(diag_e.self_hit_ratio)
                    leg_ratios.append(diag_e.leg_hit_ratio)

                    is_self = (diag_e.ray_hit_types == HitEntityType.ROBOT_TRUNK.value) | (
                        diag_e.ray_hit_types == HitEntityType.ROBOT_LEG.value
                    )
                    if np.any(is_self):
                        sd = diag_e.ray_distances_m[is_self]
                        self_dists.extend(sd.tolist())
                        self_echo_frames.append(bool(np.min(sd) < 0.50))
                        bnames = diag_e.ray_hit_body_names[is_self]
                        for bn in bnames:
                            if "thigh" in bn:
                                thigh_hits_total += 1
                            elif "calf" in bn:
                                calf_hits_total += 1
                            elif "hip" in bn:
                                hip_hits_total += 1
                    else:
                        self_echo_frames.append(False)

                    # Probe visibility check (is external probe at ~0.65m occluded or out-echoed by legs?)
                    set_b2_pose(m_probe, d_probe, fr.base_pos_world, fr.base_quat_wxyz, fr.leg_joints_12)
                    obs_p, diag_p = s.measure(rc_probe, fr.base_pos_world, fr.base_quat_wxyz, timestamp_s=fr.t_s)
                    # Check if external obstacle rays were occluded/stolen by a closer leg hit
                    obs_seen = obs_p.valid and (diag_p.chosen_ray_index >= 0) and (
                        diag_p.ray_hit_types[diag_p.chosen_ray_index] == HitEntityType.OBSTACLE.value
                    )
                    ext_occluded_frames.append(not obs_seen)

                self_duty_pct = 100.0 * float(np.mean(self_echo_frames))
                ext_occ_pct = 100.0 * float(np.mean(ext_occluded_frames))
                max_invis_s = _compute_max_contiguous_true_duration(ext_occluded_frames, dt_s)
                min_sd = float(np.min(self_dists)) if self_dists else np.nan
                max_sd = float(np.max(self_dists)) if self_dists else np.nan

                task3_rows.append(
                    {
                        "layout_variant": lname,
                        "motion": mname,
                        "source_tag": frames[0].source_tag,
                        "sensor_id": s.cfg.sensor_id,
                        "mean_self_overlap_pct": round(100.0 * float(np.mean(self_ratios)), 2),
                        "mean_leg_hit_pct": round(100.0 * float(np.mean(leg_ratios)), 2),
                        "max_leg_hit_pct": round(100.0 * float(np.max(leg_ratios)), 2),
                        "self_echo_min_dist_m": round(min_sd, 4) if not np.isnan(min_sd) else None,
                        "self_echo_max_dist_m": round(max_sd, 4) if not np.isnan(max_sd) else None,
                        "self_echo_duty_pct": round(self_duty_pct, 2),
                        "ext_target_occluded_pct": round(ext_occ_pct, 2),
                        "max_continuous_invisible_s": max_invis_s,
                        "hip_rays": hip_hits_total,
                        "thigh_rays": thigh_hits_total,
                        "calf_rays": calf_hits_total,
                    }
                )

    csv_t3 = RESULTS_DIR / "task3_leg_interference.csv"
    with csv_t3.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(task3_rows[0].keys()))
        w.writeheader()
        w.writerows(task3_rows)

    envelope_payload = {
        "source_tag": "GEOMETRIC_APPROX",
        "locomotion_gaits_leg_swept_aabb_base_link_m": {
            "xmin": round(float(loco_min[0]), 4),
            "xmax": round(float(loco_max[0]), 4),
            "ymin": round(float(loco_min[1]), 4),
            "ymax": round(float(loco_max[1]), 4),
            "zmin": round(float(loco_min[2]), 4),
            "zmax": round(float(loco_max[2]), 4),
        },
        "all_10_motions_incl_lie_down_aabb_base_link_m": {
            "xmin": round(float(all_min[0]), 4),
            "xmax": round(float(all_max[0]), 4),
            "ymin": round(float(all_min[1]), 4),
            "ymax": round(float(all_max[1]), 4),
            "zmin": round(float(all_min[2]), 4),
            "zmax": round(float(all_max[2]), 4),
        },
        "notes": "Extracted from B2 visual leg meshes across all 10 motions; use to calibrate conservative CropBox & planning footprint.",
    }
    (RESULTS_DIR / "task3_leg_swept_envelope.json").write_text(json.dumps(envelope_payload, indent=2))
    return {"rows": task3_rows, "envelope": envelope_payload}


def run_task4_ground_interference(b2_mjcf: Path, pose_cfg: dict | None = None) -> list[dict]:
    """Task 4: Ground reflection (ideal vs specular-gated), slope & attitude, low-obstacle detectability."""
    if pose_cfg is None:
        b2_cfg = yaml.safe_load((ROOT / "configs/robots/unitree_b2.yaml").read_text())
        pose_cfg = b2_cfg["audited_geometry_m"]["measured_real_b2_pose"]
    standing_z = float(pose_cfg["base_z_above_ground_m"])
    q_stand = list(pose_cfg["q_leg_rad"]) * 4
    print(f"[Task 4] Analyzing ground interference (standing_z={standing_z:.4f}m, cage=measured_620_815)...")
    builder = B2SceneBuilder(b2_mjcf)
    rows = []

    slopes = [(0.0, 0.0, "flat_0deg"), (0.0, 5.0, "pitch_slope_5deg"), (5.0, 0.0, "roll_slope_5deg")]
    attitudes = [(0.0, 0.0, "upright"), (0.0, 6.0, "body_pitch_6deg"), (6.0, 0.0, "body_roll_6deg")]
    beam_configs = [
        ("A22_30x30", 30.0, 30.0, 0.0, 0.02, 3.0),
        ("A22_50x50", 50.0, 50.0, 0.0, 0.02, 3.0),
        ("A22_60x60", 60.0, 60.0, 0.0, 0.02, 3.0),
        ("A21_70x50_r0", 70.0, 50.0, 0.0, 0.03, 5.0),
        ("A21_70x50_r90", 70.0, 50.0, 90.0, 0.03, 5.0),
    ]
    base_pos = np.array([0.0, 0.0, standing_z])

    # 1. Empty ground clutter sweep across slopes & attitudes
    for s_roll, s_pitch, s_label in slopes:
        m_g = builder.build_model(
            obstacles=(), remove_stock_unitree_lidar=True, floor_slope_deg=(s_roll, s_pitch), cage_variant="measured_620_815"
        )
        d_g = mujoco.MjData(m_g)
        rc_g = SceneRaycaster(m_g, d_g, mesh_mode="visual")

        for b_roll, b_pitch, a_label in attitudes:
            if s_label != "flat_0deg" and a_label != "upright":
                continue  # avoid redundant cross-product
            from scipy.spatial.transform import Rotation
            q_xyzw = Rotation.from_euler("xy", [b_roll, b_pitch], degrees=True).as_quat()
            q_wxyz = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]])
            set_b2_pose(m_g, d_g, base_pos, q_wxyz, q_stand)

            for blabel, hf, vf, roll_s, rmin, rmax in beam_configs:
                for z_m in (-0.03, 0.03, 0.07):
                    for pitch_up in (-5.0, 0.0, 5.0, 10.0):
                        if (s_label != "flat_0deg" or a_label != "upright") and z_m != 0.03:
                            continue
                        # Side sensor at mid-waist facing +Y
                        cfg_ideal = UltrasonicConfig(
                            sensor_id="L_mid", model_name=blabel,
                            mount_xyz_m=np.array([-0.05, 0.160, z_m]),
                            yaw_deg=90.0, pitch_up_deg=pitch_up, roll_deg=roll_s,
                            h_fov_deg=hf, v_fov_deg=vf, min_range_m=rmin, max_range_m=rmax,
                            echo_mode=EchoMode.NEAREST_VALID,
                            ground_echo_model=GroundEchoModel.IDEAL_GEOMETRIC,
                            num_rays=169,
                        )
                        obs_id, diag_id = UltrasonicSensor(cfg_ideal).measure(rc_g, base_pos, q_wxyz)
                        cfg_spec = UltrasonicConfig(**{**cfg_ideal.__dict__, "ground_echo_model": GroundEchoModel.SPECULAR_ANGLE_GATED})
                        obs_sp, diag_sp = UltrasonicSensor(cfg_spec).measure(rc_g, base_pos, q_wxyz)

                        is_g = diag_id.ray_hit_types == HitEntityType.GROUND.value
                        first_g_geo = float(np.min(diag_id.ray_distances_m[is_g])) if np.any(is_g) else np.nan
                        min_g_inc_deg = float(np.rad2deg(np.min(diag_id.ray_incidence_rad[is_g]))) if np.any(is_g) else np.nan

                        # Also check low-obstacle detection at 0.80m on flat upright
                        low_det = {}
                        if s_label == "flat_0deg" and a_label == "upright" and z_m == 0.03:
                            for h_low in (0.05, 0.10, 0.15, 0.20, 0.30):
                                m_lo = builder.build_model(
                                    obstacles=[ObstacleSpec("obs_low", "box", (-0.05, 0.160 + 0.80 + 0.075, h_low / 2), (0.15, 0.075, h_low / 2))],
                                    remove_stock_unitree_lidar=True,
                                    cage_variant="measured_620_815",
                                )
                                d_lo = mujoco.MjData(m_lo)
                                set_b2_pose(m_lo, d_lo, base_pos, q_wxyz, q_stand)
                                rc_lo = SceneRaycaster(m_lo, d_lo, mesh_mode="visual")
                                o_lo, dg_lo = UltrasonicSensor(cfg_spec).measure(rc_lo, base_pos, q_wxyz)
                                hit_lo = o_lo.valid and dg_lo.chosen_ray_index >= 0 and (
                                    dg_lo.ray_hit_types[dg_lo.chosen_ray_index] == HitEntityType.OBSTACLE.value
                                )
                                low_det[f"det_h{int(h_low*100):03d}_at_0p8m"] = bool(hit_lo)
                                low_det[f"range_h{int(h_low*100):03d}_m"] = round(o_lo.range_m, 3) if o_lo.valid else None

                        rows.append(
                            {
                                "slope": s_label,
                                "attitude": a_label,
                                "beam": blabel,
                                "mount_z_m": z_m,
                                "sensor_height_above_ground_m": round(float(base_pos[2] + z_m), 4),
                                "pitch_up_deg": pitch_up,
                                "ground_ray_hit_pct": round(100.0 * diag_id.ground_hit_ratio, 2),
                                "first_ground_enter_dist_m": round(first_g_geo, 3) if not np.isnan(first_g_geo) else None,
                                "min_ground_incidence_deg": round(min_g_inc_deg, 1) if not np.isnan(min_g_inc_deg) else None,
                                "ideal_geo_ground_echo_m": round(obs_id.range_m, 3) if obs_id.valid else None,
                                "specular_gated_ground_echo_m": round(obs_sp.range_m, 3) if obs_sp.valid else None,
                                **low_det,
                            }
                        )

    csv_t4 = RESULTS_DIR / "task4_ground_interference.csv"
    all_keys = list({k: None for r in rows for k in r.keys()}.keys())
    with csv_t4.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=all_keys)
        w.writeheader()
        w.writerows(rows)
    return rows


def plot_task3_and_4(t3_rows: list[dict], t4_rows: list[dict]) -> None:
    """Plot Task 3 motion-by-layout leg interference & Task 4 ground vs low-obstacle trade-off."""
    # Figure 1: Task 3 heatmap of max_leg_hit_pct and ext_target_occluded_pct across 10 motions
    layouts = sorted({r["layout_variant"] for r in t3_rows})
    motions = [
        "normal_standing", "low_standing", "walk_forward", "walk_backward",
        "strafe_left", "strafe_right", "turn_in_place", "turn_arc_left_right",
        "lie_down_and_stand_up", "roll_pitch_sway",
    ]
    mat_leg = np.zeros((len(layouts), len(motions)))
    mat_occ = np.zeros((len(layouts), len(motions)))
    for i, l in enumerate(layouts):
        for j, m in enumerate(motions):
            sub = [r for r in t3_rows if r["layout_variant"] == l and r["motion"] == m]
            mat_leg[i, j] = np.mean([r["mean_leg_hit_pct"] for r in sub])
            mat_occ[i, j] = np.mean([r["ext_target_occluded_pct"] for r in sub])

    fig, axes = plt.subplots(2, 1, figsize=(13, 8))
    for ax, mat, ttl, cmap_name in [
        (axes[0], mat_leg, "Task 3: Mean Leg Self-Hit Beam Ratio (%) Across 10 Motions", "YlOrRd"),
        (axes[1], mat_occ, "Task 3: Mean Perimeter Wall Occluded/Masked Time (%) Across 10 Motions", "PuRd"),
    ]:
        im = ax.imshow(mat, cmap=cmap_name, aspect="auto", vmin=0, vmax=max(25.0, float(mat.max())))
        ax.set_yticks(np.arange(len(layouts)))
        ax.set_yticklabels(layouts, fontsize=9)
        ax.set_xticks(np.arange(len(motions)))
        ax.set_xticklabels(motions, rotation=28, ha="right", fontsize=8.5)
        ax.set_title(ttl, fontsize=11)
        for i in range(len(layouts)):
            for j in range(len(motions)):
                ax.text(j, i, f"{mat[i,j]:.1f}%", ha="center", va="center", fontsize=8, color="black")
        plt.colorbar(im, ax=ax, fraction=0.025)
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "task3_10motions_leg_interference.png", dpi=180)
    plt.close(fig)

    # Figure 2: Task 4 Ground clutter vs low obstacle detection (flat upright, z=0.03)
    sub4 = [r for r in t4_rows if r["slope"] == "flat_0deg" and r["attitude"] == "upright" and abs(r["mount_z_m"] - 0.03) < 1e-4]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    for bl in ("A22_30x30", "A22_50x50", "A22_60x60", "A21_70x50_r0", "A21_70x50_r90"):
        ss = sorted([r for r in sub4 if r["beam"] == bl], key=lambda r: r["pitch_up_deg"])
        ax.plot([r["pitch_up_deg"] for r in ss], [r["ground_ray_hit_pct"] for r in ss], marker="o", label=f"{bl} (Geo)")
    ax.set_xlabel("Pitch Up Angle (deg)")
    ax.set_ylabel("Ground Ray Hit Ratio (%)")
    ax.set_title("Ideal Geometric Ground Hit Ratio vs Pitch & Beam")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    pitches = [-5.0, 0.0, 5.0, 10.0]
    beams = ["A22_30x30", "A22_50x50", "A22_60x60", "A21_70x50_r0", "A21_70x50_r90"]
    min_h_mat = np.full((len(beams), len(pitches)), np.nan)
    for i, bl in enumerate(beams):
        for j, p in enumerate(pitches):
            r = next((x for x in sub4 if x["beam"] == bl and abs(x["pitch_up_deg"] - p) < 1e-4), None)
            if r:
                # Find lowest detectable obstacle height among [0.05, 0.10, 0.15, 0.20, 0.30]
                for h_cm in (5, 10, 15, 20, 30):
                    if r.get(f"det_h{h_cm:03d}_at_0p8m"):
                        min_h_mat[i, j] = h_cm
                        break
    im = ax.imshow(min_h_mat, cmap="viridis_r", vmin=5, vmax=30, aspect="auto")
    ax.set_yticks(np.arange(len(beams)))
    ax.set_yticklabels(beams, fontsize=9)
    ax.set_xticks(np.arange(len(pitches)))
    ax.set_xticklabels([f"{p:+.0f}°" for p in pitches])
    ax.set_xlabel("Pitch Up Angle (deg)")
    ax.set_title("Min Detectable Obstacle Height (cm) at 0.8m (Specular-Gated)")
    for i in range(len(beams)):
        for j in range(len(pitches)):
            val = min_h_mat[i, j]
            txt = f"{val:.0f}cm" if not np.isnan(val) else ">30cm"
            ax.text(j, i, txt, ha="center", va="center", color="white" if (np.isnan(val) or val < 15) else "black", fontsize=9)
    plt.colorbar(im, ax=ax, fraction=0.04)
    fig.suptitle("Task 4: Ground Interference vs Low-Obstacle Detection Trade-off", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "task4_ground_vs_low_obstacle.png", dpi=180)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    b2_cfg = yaml.safe_load((ROOT / "configs/robots/unitree_b2.yaml").read_text())
    b2_mjcf = ROOT / b2_cfg["assets"]["mjcf_path"]
    pose_cfg = b2_cfg["audited_geometry_m"]["measured_real_b2_pose"]

    t3_res = run_task3_leg_interference(b2_mjcf, pose_cfg=pose_cfg)
    t4_rows = run_task4_ground_interference(b2_mjcf, pose_cfg=pose_cfg)
    plot_task3_and_4(t3_res["rows"], t4_rows)

    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "standing_base_height_m": float(pose_cfg["base_z_above_ground_m"]),
        "cage_variant": "measured_620_815",
        "task3_num_rows": len(t3_res["rows"]),
        "task4_num_rows": len(t4_rows),
        "leg_swept_envelope": t3_res["envelope"],
    }
    (RESULTS_DIR / "task3_4_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Tasks 3 & 4 completed in {summary['elapsed_s']}s.")


if __name__ == "__main__":
    main()
