"""M2 Execution Script: Research Task 2 - Ultrasonic Installation Layout Grid Search & Optimization."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import ListedColormap, BoundaryNorm
import mujoco
import numpy as np
import yaml

from configs.layouts.ultrasonic_candidates import build_layout_sensors
from geometry.coverage import (
    CELL_DETECTED_POST_FILTER,
    CELL_ROBOT_OCCUPIED,
    Robot3DCollisionChecker,
    evaluate_obstacle_grid_coverage,
)
from geometry.envelope import AxisAlignedBox
from geometry.raycaster import SceneRaycaster
from geometry.scene_builder import B2SceneBuilder, set_b2_pose
from geometry.ultrasonic_coverage import evaluate_ultrasonic_layout
from sensors.helios_5515 import Helios5515Config, Helios5515Sensor
from sensors.ultrasonic import EchoMode, GroundEchoModel

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"


def compute_layout_bom_cost(num_sensors: int, model_key: str, costs_cfg: dict) -> float:
    """Compute placeholder hardware BOM cost from external costs.yaml (never hardcoded)."""
    s_price = float(costs_cfg["sensors"][model_key]["unit_price_rmb"])
    harness = float(costs_cfg["accessories"]["waterproof_harness_and_bracket_per_sensor"]["unit_price_rmb"])
    rs485_eth = float(costs_cfg["accessories"]["rs485_to_eth_module"]["unit_price_rmb"])
    return round(num_sensors * (s_price + harness) + rs485_eth, 2)


def plot_layered_combined_heatmaps(
    lidar_res: dict,
    us_layouts_results: dict,  # label -> (layout_res, subtitle)
    height_m: float,
    trunk_xy: tuple[float, float, float, float],
    cons_xy: tuple[float, float, float, float],
    out_path: Path,
    title: str,
) -> None:
    """Plot layered coverage heatmaps distinguishing 5515, Ultrasonic, Overlap, and Blind Spots (Section 23)."""
    gx = lidar_res["grid_x"]
    gy = lidar_res["grid_y"]
    l_grid = lidar_res["grids_by_height"][float(height_m)]
    l_det = l_grid == CELL_DETECTED_POST_FILTER
    foot = l_grid == CELL_ROBOT_OCCUPIED

    n = len(us_layouts_results)
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 4.8 * rows), squeeze=False)

    # Categories:
    # 0: Footprint (#2c3e50)
    # 1: Uncovered blind spot (#e74c3c red)
    # 2: 5515 LiDAR only (#3498db blue)
    # 3: Ultrasonic added (1 sensor) (#2ecc71 green)
    # 4: Ultrasonic multi-sensor overlap (>=2) + new (#1abc9c teal)
    # 5: Both 5515 & Ultrasonic overlap (#9b59b6 purple)
    colors = ["#2c3e50", "#e74c3c", "#3498db", "#2ecc71", "#16a085", "#9b59b6"]
    labels = [
        "Robot Footprint",
        "Remaining Blind Spot",
        "5515 LiDAR Only",
        "Ultrasonic Added (1x)",
        "Ultrasonic Added (Multi >=2x)",
        "5515 + Ultrasonic Overlap",
    ]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5], cmap.N)

    dx, dy = float(gx[1] - gx[0]), float(gy[1] - gy[0])
    extent = [float(gx[0] - dx / 2), float(gx[-1] + dx / 2), float(gy[0] - dy / 2), float(gy[-1] + dy / 2)]

    for idx, (lbl, (u_res, sub)) in enumerate(us_layouts_results.items()):
        ax = axes[idx // cols, idx % cols]
        u_cnt = u_res["us_count_by_height"][float(height_m)]
        u_eff = u_res["us_eff_by_height"][float(height_m)]

        cat = np.ones_like(l_grid, dtype=np.int32)  # default 1 = Remaining Blind Spot
        cat[l_det & (~u_eff)] = 2
        cat[(~l_det) & u_eff & (u_cnt == 1)] = 3
        cat[(~l_det) & u_eff & (u_cnt >= 2)] = 4
        cat[l_det & u_eff] = 5
        cat[foot] = 0

        ax.imshow(cat.T, origin="lower", extent=extent, cmap=cmap, norm=norm, interpolation="nearest")
        tx0, tx1, ty0, ty1 = trunk_xy
        cx0, cx1, cy0, cy1 = cons_xy
        ax.add_patch(patches.Rectangle((tx0, ty0), tx1 - tx0, ty1 - ty0, fill=False, edgecolor="white", lw=1.2))
        ax.add_patch(
            patches.Rectangle((cx0 - 1.0, cy0 - 1.0), (cx1 - cx0) + 2.0, (cy1 - cy0) + 2.0, fill=False, edgecolor="white", lw=0.9, ls=":")
        )
        ax.set_title(f"{lbl}\n{sub}", fontsize=9.5)
        ax.set_xlabel("X base_link (m)")
        ax.set_ylabel("Y base_link (m)")

    for idx in range(n, rows * cols):
        axes[idx // cols, idx % cols].axis("off")

    handles = [patches.Patch(facecolor=colors[i], edgecolor="black", lw=0.4, label=labels[i]) for i in range(len(colors))]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8.5, frameon=True)
    fig.suptitle(title, fontsize=12, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0.0, 0.08, 1.0, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_pareto_and_ablation(rows: list[dict], out_path: Path) -> None:
    """Plot candidate trade-offs: 4/6/8/10 layouts, A22 vs A21 (0 vs 90 deg), pitch & height."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # Panel 1: Coverage vs Self-Hit & Latency across sensor count (4, 6, 8, 10)
    ax = axes[0]
    for ltype, color, marker in [
        ("4_1L1R2B", "#e74c3c", "o"),
        ("6_2L2R2B", "#3498db", "s"),
        ("6_corner_hybrid", "#1abc9c", "P"),
        ("8_3L3R2B", "#2ecc71", "^"),
        ("10_4L4R2B", "#9b59b6", "D"),
    ]:
        sub = [r for r in rows if r["layout_type"] == ltype]
        ax.scatter(
            [r["worst_case_grouped_latency_ms"] for r in sub],
            [r["h015_rlr_0_1m_blindspot_filled_eff_pct"] for r in sub],
            c=color,
            marker=marker,
            alpha=0.65,
            s=45,
            label=ltype,
        )
    ax.set_xlabel("Worst-Case Grouped Cycle Latency (ms)")
    ax.set_ylabel("5515 Near-Field (0-1m, h=0.15m) Blind-Spot Filled (%)")
    ax.set_title("Blind-Spot Fill vs Latency by Layout Count")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 2: A22 vs A21 (0 deg vs 90 deg roll) for 6_2L2R2B at z=0.03, pitch=+5
    ax = axes[1]
    sub_b = [
        r for r in rows
        if r["layout_type"] == "6_2L2R2B" and abs(r["mount_z_m"] - 0.03) < 1e-4 and abs(r["pitch_up_deg"] - 5.0) < 1e-4 and r["waist_cleared"]
    ]
    sub_b.sort(key=lambda r: (r["model_key"], r["h_fov_deg"], r["roll_deg"]))
    x_pos = np.arange(len(sub_b))
    ax.bar(x_pos - 0.18, [r["h015_rlr_0_1m_blindspot_filled_eff_pct"] for r in sub_b], width=0.36, label="Blind-Spot Fill (%)", color="#2ecc71")
    ax.bar(x_pos + 0.18, [r["mean_ground_eff_ratio_pct"] + r["mean_self_hit_ratio_pct"] for r in sub_b], width=0.36, label="Self + Ground Clutter (%)", color="#e67e22")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([r["beam_label"] for r in sub_b], rotation=38, ha="right", fontsize=7.5)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("6-Sensor (z=0.03, pitch=+5): A22 vs A21 (0° vs 90°)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 3: Pitch angle vs Ground Clutter & Low-Obstacle Fill (6_2L2R2B, A22 50x50)
    ax = axes[2]
    for z_val, ls in [(-0.03, "--"), (0.03, "-"), (0.07, ":")]:
        sub_p = sorted(
            [
                r for r in rows
                if r["layout_type"] == "6_2L2R2B" and r["beam_label"] == "A22_50x50" and abs(r["mount_z_m"] - z_val) < 1e-4 and r["waist_cleared"]
            ],
            key=lambda r: r["pitch_up_deg"],
        )
        if sub_p:
            ax.plot(
                [r["pitch_up_deg"] for r in sub_p],
                [r["h005_rlr_0_1m_blindspot_filled_eff_pct"] for r in sub_p],
                marker="o",
                linestyle=ls,
                label=f"Fill h=0.05m (z={z_val:+.2f})",
            )
            ax.plot(
                [r["pitch_up_deg"] for r in sub_p],
                [r["mean_ground_eff_ratio_pct"] for r in sub_p],
                marker="x",
                linestyle=ls,
                alpha=0.7,
                label=f"Ground Clutter (z={z_val:+.2f})",
            )
    ax.set_xlabel("Pitch Up Angle (deg) [+Up / -Down]")
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Pitch & Height vs Ground Clutter & Low-Object Fill")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, ncol=2)

    fig.suptitle("Task 2: Ultrasonic Layout Grid Search & Sensor Sensitivity Summary", fontsize=12, fontweight="bold")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    b2_cfg = yaml.safe_load((ROOT / "configs/robots/unitree_b2.yaml").read_text())
    helios_cfg = yaml.safe_load((ROOT / "configs/sensors/helios_5515.yaml").read_text())
    costs_cfg = yaml.safe_load((ROOT / "configs/sensors/costs.yaml").read_text())

    builder = B2SceneBuilder(ROOT / b2_cfg["assets"]["mjcf_path"])
    model = builder.build_model(obstacles=(), remove_stock_unitree_lidar=True, cage_variant="measured_620_815")
    data = mujoco.MjData(model)

    pose_cfg = b2_cfg["audited_geometry_m"]["measured_real_b2_pose"]
    standing_z = float(pose_cfg["base_z_above_ground_m"])
    q_leg = pose_cfg["q_leg_rad"] * 4
    base_pos = np.array([0.0, 0.0, standing_z])
    base_quat = np.array([1.0, 0.0, 0.0, 0.0])
    set_b2_pose(model, data, base_pos, base_quat, q_leg)
    rc = SceneRaycaster(model, data, mesh_mode="visual")

    env_cfg = b2_cfg["envelopes_base_link"]
    box_body = AxisAlignedBox("body_only", **env_cfg["self_filter_box_body_only"])
    box_cons = AxisAlignedBox("cons", **env_cfg["self_filter_box_conservative_legs"])
    trunk_xy = (box_body.xmin, box_body.xmax, box_body.ymin, box_body.ymax)
    cons_xy = (box_cons.xmin, box_cons.xmax, box_cons.ymin, box_cons.ymax)
    sector_ref_xy = (-0.4234, 0.4310, -0.2291, 0.2291)
    checker = Robot3DCollisionChecker(model, data, mesh_mode="visual")

    # Search grid (0.15m step covering 0-3m for fast evaluation of 133 candidates)
    search_heights = [0.05, 0.15, 0.30]
    gx_s = np.round(np.arange(-3.60, 3.50 + 1e-9, 0.15), 2)
    gy_s = np.round(np.arange(-3.30, 3.30 + 1e-9, 0.15), 2)

    print("[1/4] Computing Helios 5515 measured_620_815 baseline on search grid (3D collision + RX=34.98mm)...")
    s_5515 = Helios5515Sensor(
        Helios5515Config.from_yaml_dict(helios_cfg, "measured_b2_real_cage", azimuth_step_deg=0.2)
    )
    lidar_search = evaluate_obstacle_grid_coverage(
        s_5515, rc, base_pos, base_quat, checker, sector_ref_xy, box_cons, search_heights, gx_s, gy_s, probe_width_xy=0.15
    )

    # Define candidate parameter grid
    # 1. Sensor beam sweep specs: (model_key, label, h_fov, v_fov, roll, min_r, max_r, period_s, delay_s)
    beam_specs = [
        ("dyp_a02", "A02_60x60", 60.0, 60.0, 0.0, 0.03, 4.5, 0.060, 0.015),
        ("dyp_a22", "A22_30x30", 30.0, 30.0, 0.0, 0.02, 3.0, 0.050, 0.012),
        ("dyp_a22", "A22_40x40", 40.0, 40.0, 0.0, 0.02, 3.0, 0.050, 0.012),
        ("dyp_a22", "A22_50x50", 50.0, 50.0, 0.0, 0.02, 3.0, 0.050, 0.012),
        ("dyp_a22", "A22_60x60", 60.0, 60.0, 0.0, 0.02, 3.0, 0.050, 0.012),
        ("dyp_a21_dual_angle", "A21_60x40_r0", 60.0, 40.0, 0.0, 0.03, 5.0, 0.055, 0.015),
        ("dyp_a21_dual_angle", "A21_60x40_r90", 60.0, 40.0, 90.0, 0.03, 5.0, 0.055, 0.015),
        ("dyp_a21_dual_angle", "A21_70x50_r0", 70.0, 50.0, 0.0, 0.03, 5.0, 0.055, 0.015),
        ("dyp_a21_dual_angle", "A21_70x50_r90", 70.0, 50.0, 90.0, 0.03, 5.0, 0.055, 0.015),
        ("dyp_a21_dual_angle", "A21_80x60_r0", 80.0, 60.0, 0.0, 0.03, 5.0, 0.055, 0.015),
        ("dyp_a21_dual_angle", "A21_80x60_r90", 80.0, 60.0, 90.0, 0.03, 5.0, 0.055, 0.015),
    ]

    configs_to_eval = []
    # A. All 5 layouts x nominal pose (z=0.03, pitch=+5, waist_cleared=True) x all 11 beam specs (55 runs)
    for ltype in ("4_1L1R2B", "6_2L2R2B", "6_corner_hybrid", "8_3L3R2B", "10_4L4R2B"):
        for bspec in beam_specs:
            configs_to_eval.append((ltype, bspec, 0.03, 5.0, 15.0, 20.0, True))

    # B. Height & pitch sweep on 6_2L2R2B, 6_corner_hybrid, 8_3L3R2B with A22_50x50 & A21_70x50_r0 (48 runs)
    for ltype in ("6_2L2R2B", "6_corner_hybrid", "8_3L3R2B"):
        for bspec in (beam_specs[3], beam_specs[7]):  # A22_50x50, A21_70x50_r0
            for z_m in (-0.03, 0.03, 0.07):
                for pitch_deg in (-5.0, 0.0, 5.0, 10.0):
                    if z_m == 0.03 and pitch_deg == 5.0:
                        continue
                    configs_to_eval.append((ltype, bspec, z_m, pitch_deg, 15.0, 20.0, True))

    # C. Wide-panel X (near front thigh) vs waist-cleared X & yaw spread sensitivity (16 runs)
    for ltype in ("6_2L2R2B", "8_3L3R2B", "10_4L4R2B"):
        for bspec in (beam_specs[3], beam_specs[7]):
            configs_to_eval.append((ltype, bspec, 0.03, 5.0, 15.0, 20.0, False))  # wide_panel X near thigh!
            configs_to_eval.append((ltype, bspec, 0.03, 5.0, 25.0, 25.0, True))   # wider yaw spread

    print(f"[2/4] Evaluating {len(configs_to_eval)} candidate ultrasonic layouts...")
    all_rows = []
    for cid, (ltype, bspec, z_m, pitch_deg, side_spr, rear_spr, waist_cl) in enumerate(configs_to_eval):
        mkey, blabel, hf, vf, roll, rmin, rmax, per_s, dly_s = bspec
        sensors = build_layout_sensors(
            layout_type=ltype,
            model_name=blabel,
            h_fov_deg=hf,
            v_fov_deg=vf,
            roll_deg=roll,
            mount_z_m=z_m,
            pitch_up_deg=pitch_deg,
            side_spread_deg=side_spr,
            rear_spread_deg=rear_spr,
            min_range_m=rmin,
            max_range_m=rmax,
            sample_period_s=per_s,
            output_delay_s=dly_s,
            echo_mode=EchoMode.NEAREST_VALID,
            ground_echo_model=GroundEchoModel.SPECULAR_ANGLE_GATED,
            use_waist_cleared_x=waist_cl,
            num_rays=121,
        )
        res = evaluate_ultrasonic_layout(
            sensors, rc, base_pos, base_quat, lidar_search["occupied_by_height"], sector_ref_xy,
            lidar_search["grids_by_height"], search_heights, gx_s, gy_s
        )
        s005, s015, s030 = res["summary_by_height"]
        bom_cost = compute_layout_bom_cost(len(sensors), mkey, costs_cfg)

        row = {
            "candidate_id": cid,
            "layout_type": ltype,
            "num_sensors": res["num_sensors"],
            "model_key": mkey,
            "beam_label": blabel,
            "h_fov_deg": hf,
            "v_fov_deg": vf,
            "roll_deg": roll,
            "mount_z_m": z_m,
            "pitch_up_deg": pitch_deg,
            "side_spread_deg": side_spr,
            "rear_spread_deg": rear_spr,
            "waist_cleared": waist_cl,
            "bom_cost_rmb_placeholder": bom_cost,
            "min_trigger_groups": res["min_trigger_groups"],
            "grouped_cycle_period_ms": res["grouped_cycle_period_ms"],
            "sequential_cycle_period_ms": res["sequential_cycle_period_ms"],
            "worst_case_grouped_latency_ms": res["worst_case_grouped_latency_ms"],
            "mean_self_hit_ratio_pct": res["mean_self_hit_ratio_pct"],
            "max_self_hit_ratio_pct": res["max_self_hit_ratio_pct"],
            "mean_leg_hit_ratio_pct": res["mean_leg_hit_ratio_pct"],
            "mean_ground_raw_ratio_pct": res["mean_ground_raw_ratio_pct"],
            "mean_ground_eff_ratio_pct": res["mean_ground_eff_ratio_pct"],
            # h=0.05m
            "h005_rlr_0_1m_combined_eff_pct": s005["rear_left_right_0_1m_combined_eff_pct"],
            "h005_rlr_0_1m_blindspot_filled_eff_pct": s005["rear_left_right_0_1m_blindspot_filled_eff_pct"],
            # h=0.15m
            "h015_rlr_0_1m_lidar_only_pct": s015["rear_left_right_0_1m_lidar_only_pct"],
            "h015_rlr_0_1m_combined_geo_pct": s015["rear_left_right_0_1m_combined_geo_pct"],
            "h015_rlr_0_1m_combined_eff_pct": s015["rear_left_right_0_1m_combined_eff_pct"],
            "h015_rlr_0_1m_blindspot_filled_eff_pct": s015["rear_left_right_0_1m_blindspot_filled_eff_pct"],
            "h015_rear_0_1m_combined_eff_pct": s015["rear_0_1m_combined_eff_pct"],
            "h015_left_0_1m_combined_eff_pct": s015["left_flank_0_1m_combined_eff_pct"],
            "h015_rlr_0_1m_multi_overlap_pct": s015["rear_left_right_0_1m_multi_us_overlap_pct"],
            "h015_rlr_0_3m_combined_eff_pct": s015["rear_left_right_0_3m_combined_eff_pct"],
            # h=0.30m
            "h030_rlr_0_1m_combined_eff_pct": s030["rear_left_right_0_1m_combined_eff_pct"],
            "h030_rlr_0_1m_blindspot_filled_eff_pct": s030["rear_left_right_0_1m_blindspot_filled_eff_pct"],
        }
        all_rows.append(row)

    # Save ALL candidates CSV (never hide suboptimal candidates!)
    csv_path = RESULTS_DIR / "task2_grid_all_candidates.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    plot_pareto_and_ablation(all_rows, RESULTS_DIR / "task2_pareto_and_ablation.png")

    # [3/4] High-resolution (0.10m) verification directly reusing exported M1 baseline NPZ
    print("[3/4] Loading M1 exported 0.10m baseline NPZ & rendering layered heatmaps...")
    m1_npz_path = RESULTS_DIR / "task1_per_cell_primary_0.2deg.npz"
    fine_heights = [0.05, 0.15, 0.30, 0.50]
    if m1_npz_path.exists():
        m1_npz = np.load(m1_npz_path)
        gx_f = m1_npz["grid_x"]
        gy_f = m1_npz["grid_y"]
        m1_heights = [float(x) for x in m1_npz["heights_m"]]
        lidar_fine = {
            "grid_x": gx_f,
            "grid_y": gy_f,
            "grids_by_height": {h: m1_npz["cause_grids"][m1_heights.index(h)] for h in fine_heights},
            "occupied_by_height": {h: m1_npz["occupied_by_height"][m1_heights.index(h)] for h in fine_heights},
        }
    else:
        gx_f = np.round(np.arange(-3.60, 3.50 + 1e-9, 0.10), 2)
        gy_f = np.round(np.arange(-3.30, 3.30 + 1e-9, 0.10), 2)
        lidar_fine = evaluate_obstacle_grid_coverage(
            s_5515, rc, base_pos, base_quat, checker, sector_ref_xy, box_cons, fine_heights, gx_f, gy_f, probe_width_xy=0.15
        )

    # Load M1 4-pillar azimuth blind wedges to measure ultrasonic fill inside pillar shadows
    t1_sum_path = RESULTS_DIR / "task1_summary.json"
    pillar_intervals = []
    if t1_sum_path.exists():
        pillar_intervals = json.loads(t1_sum_path.read_text()).get("pillar_shadow_azimuth_intervals_deg", [])
    mount_xy = np.asarray(s_5515.cfg.mount_xyz_m[:2], dtype=np.float64)
    Xf, Yf = np.meshgrid(gx_f, gy_f, indexing="ij")
    dX, dY = Xf - mount_xy[0], Yf - mount_xy[1]
    az_grid_deg = np.mod(np.rad2deg(np.arctan2(dY, dX)), 360.0)
    r_grid_m = np.hypot(dX, dY)
    pillar_wedge_mask_xy = np.zeros_like(az_grid_deg, dtype=bool)
    for iv in pillar_intervals:
        pillar_wedge_mask_xy |= (az_grid_deg >= float(iv["az_min_deg"])) & (az_grid_deg <= float(iv["az_max_deg"]))
    pillar_wedge_mask_xy &= (r_grid_m <= 3.0)

    rep_specs = [
        ("4 Sensors (1L/1R/2B) A22 50x50", "4_1L1R2B", "A22_50x50", 50.0, 50.0, 0.0, 0.02, 3.0),
        ("6 Sensors (2L/2R/2B) A22 50x50", "6_2L2R2B", "A22_50x50", 50.0, 50.0, 0.0, 0.02, 3.0),
        ("6 Sensors (Waist) A21 70x50 r90", "6_2L2R2B", "A21_70x50_r90", 70.0, 50.0, 90.0, 0.03, 5.0),
        ("6 Sensors (Corner Hybrid) A21 70x50 r90", "6_corner_hybrid", "A21_70x50_r90", 70.0, 50.0, 90.0, 0.03, 5.0),
        ("8 Sensors (3L/3R/2B) A21 70x50 r90", "8_3L3R2B", "A21_70x50_r90", 70.0, 50.0, 90.0, 0.03, 5.0),
        ("10 Sensors (4L/4R/2B) A21 70x50 r90", "10_4L4R2B", "A21_70x50_r90", 70.0, 50.0, 90.0, 0.03, 5.0),
    ]
    fine_results = {}
    fine_summary_rows = {}
    for title_lbl, ltype, blabel, hf, vf, roll, rmin, rmax in rep_specs:
        ss = build_layout_sensors(
            ltype, blabel, hf, vf, roll_deg=roll, mount_z_m=0.03, pitch_up_deg=5.0,
            min_range_m=rmin, max_range_m=rmax, use_waist_cleared_x=True, num_rays=169,
        )
        ures = evaluate_ultrasonic_layout(
            ss, rc, base_pos, base_quat, lidar_fine["occupied_by_height"], sector_ref_xy,
            lidar_fine["grids_by_height"], fine_heights, gx_f, gy_f
        )
        pillar_fill = {}
        for h_val in fine_heights:
            l_miss = (lidar_fine["grids_by_height"][h_val] != CELL_DETECTED_POST_FILTER) & (~lidar_fine["occupied_by_height"][h_val])
            pw_miss = pillar_wedge_mask_xy & l_miss
            n_pw_miss = int(np.sum(pw_miss))
            u_eff = ures["us_eff_by_height"][h_val]
            n_pw_filled = int(np.sum(pw_miss & u_eff))
            pillar_fill[f"h{int(round(h_val * 100)):03d}"] = {
                "pillar_wedge_5515_missed_cells": n_pw_miss,
                "ultrasonic_filled_cells": n_pw_filled,
                "pillar_wedge_fill_pct": round(100.0 * n_pw_filled / max(1, n_pw_miss), 2),
            }
        s015 = next(r for r in ures["summary_by_height"] if abs(r["height_m"] - 0.15) < 1e-6)
        sub = (
            f"0-1m Combined={s015['rear_left_right_0_1m_combined_eff_pct']:.1f}% | "
            f"Fill={s015['rear_left_right_0_1m_blindspot_filled_eff_pct']:.1f}% | "
            f"Self={ures['mean_self_hit_ratio_pct']:.1f}% | Lat={ures['worst_case_grouped_latency_ms']:.0f}ms"
        )
        fine_results[title_lbl] = (ures, sub)
        fine_summary_rows[title_lbl] = {
            "num_sensors": ures["num_sensors"],
            "min_trigger_groups": ures["min_trigger_groups"],
            "worst_case_grouped_latency_ms": ures["worst_case_grouped_latency_ms"],
            "mean_self_hit_ratio_pct": ures["mean_self_hit_ratio_pct"],
            "mean_ground_eff_ratio_pct": ures["mean_ground_eff_ratio_pct"],
            "summary_by_height": ures["summary_by_height"],
            "pillar_wedge_blindspot_fill": pillar_fill,
        }

    # [4/4] 0.05m fine near-field cross-check for representative layouts
    print("[4/4] Running 0.05m encrypted near-field cross-check for representative layouts...")
    gx_005 = np.round(np.arange(-1.60, 1.60 + 1e-9, 0.05), 2)
    gy_005 = np.round(np.arange(-1.40, 1.40 + 1e-9, 0.05), 2)
    lidar_005 = evaluate_obstacle_grid_coverage(
        s_5515, rc, base_pos, base_quat, checker, sector_ref_xy, box_cons, [0.05, 0.15], gx_005, gy_005, probe_width_xy=0.15
    )
    fine_005_summary = {}
    for title_lbl, ltype, blabel, hf, vf, roll, rmin, rmax in rep_specs:
        ss = build_layout_sensors(
            ltype, blabel, hf, vf, roll_deg=roll, mount_z_m=0.03, pitch_up_deg=5.0,
            min_range_m=rmin, max_range_m=rmax, use_waist_cleared_x=True, num_rays=169,
        )
        u005 = evaluate_ultrasonic_layout(
            ss, rc, base_pos, base_quat, lidar_005["occupied_by_height"], sector_ref_xy,
            lidar_005["grids_by_height"], [0.05, 0.15], gx_005, gy_005
        )
        fine_005_summary[title_lbl] = u005["summary_by_height"]

    plot_layered_combined_heatmaps(
        lidar_fine,
        fine_results,
        height_m=0.15,
        trunk_xy=trunk_xy,
        cons_xy=cons_xy,
        out_path=RESULTS_DIR / "task2_layered_heatmaps_h015.png",
        title="Task 2: Layered 5515 + Ultrasonic Coverage (h=0.15m, B2 620-815mm + RX=34.98mm)",
    )
    plot_layered_combined_heatmaps(
        lidar_fine,
        fine_results,
        height_m=0.05,
        trunk_xy=trunk_xy,
        cons_xy=cons_xy,
        out_path=RESULTS_DIR / "task2_layered_heatmaps_h005.png",
        title="Task 2: Layered 5515 + Ultrasonic Coverage (h=0.05m, B2 620-815mm + RX=34.98mm)",
    )

    # Summarize best candidates per sensor count
    best_by_count = {}
    for cnt in (4, 6, 8, 10):
        sub = [r for r in all_rows if r["num_sensors"] == cnt]
        best = max(
            sub,
            key=lambda r: r["h015_rlr_0_1m_blindspot_filled_eff_pct"]
            - 0.5 * r["mean_self_hit_ratio_pct"]
            - 0.3 * r["mean_ground_eff_ratio_pct"],
        )
        best_by_count[str(cnt)] = best

    summary = {
        "total_candidates_evaluated": len(all_rows),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "standing_base_height_m": standing_z,
        "cage_variant": "measured_620_815",
        "helios_extrinsic": "measured_b2_real_cage",
        "baseline_source": "M1 measured_620_815 3D collision + RX=0.03498m (task1_per_cell_primary_0.2deg.npz)",
        "best_by_sensor_count": best_by_count,
        "fine_resolution_0.10m_representatives": fine_summary_rows,
        "fine_resolution_0.05m_nearfield_check": fine_005_summary,
    }
    (RESULTS_DIR / "task2_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Task 2 completed ({len(all_rows)} candidates) in {summary['elapsed_s']}s.")


if __name__ == "__main__":
    main()
