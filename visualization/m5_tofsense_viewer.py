"""M5 3D & Multi-View Sensor Overlay Visualization: Helios 5515 + 8x A21 + TOFSense-M S (T1/T3/T4b)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import mujoco
import numpy as np
import yaml

from configs.layouts.ultrasonic_candidates import build_layout_sensors
from geometry.envelope import AxisAlignedBox
from geometry.raycaster import SceneRaycaster
from geometry.scene_builder import B2SceneBuilder, ObstacleSpec, set_b2_pose
from sensors.datatypes import HitEntityType
from sensors.helios_5515 import Helios5515Config, Helios5515Sensor
from sensors.tofsense_ms import TofSenseMSConfig, TofSenseMSSensor
from sensors.ultrasonic import EchoMode, GroundEchoModel

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"


def _draw_box_3d(ax, box: AxisAlignedBox, color: str, lw: float = 1.0, ls: str = "--") -> None:
    xs, ys, zs = [box.xmin, box.xmax], [box.ymin, box.ymax], [box.zmin, box.zmax]
    edges = [
        ((xs[0], ys[0], zs[0]), (xs[1], ys[0], zs[0])), ((xs[1], ys[0], zs[0]), (xs[1], ys[1], zs[0])),
        ((xs[1], ys[1], zs[0]), (xs[0], ys[1], zs[0])), ((xs[0], ys[1], zs[0]), (xs[0], ys[0], zs[0])),
        ((xs[0], ys[0], zs[1]), (xs[1], ys[0], zs[1])), ((xs[1], ys[0], zs[1]), (xs[1], ys[1], zs[1])),
        ((xs[1], ys[1], zs[1]), (xs[0], ys[1], zs[1])), ((xs[0], ys[1], zs[1]), (xs[0], ys[0], zs[1])),
        ((xs[0], ys[0], zs[0]), (xs[0], ys[0], zs[1])), ((xs[1], ys[0], zs[0]), (xs[1], ys[0], zs[1])),
        ((xs[1], ys[1], zs[0]), (xs[1], ys[1], zs[1])), ((xs[0], ys[1], zs[0]), (xs[0], ys[1], zs[1])),
    ]
    for p0, p1 in edges:
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]], color=color, lw=lw, ls=ls, alpha=0.85)


def _draw_tof_frustum_3d(ax, sensor: TofSenseMSSensor, r_vis: float, color: str, alpha: float = 0.14) -> None:
    o = sensor.cfg.mount_xyz_m
    d = sensor.zone_dirs_base
    corners = [o + r_vis * d[0, 0], o + r_vis * d[0, -1], o + r_vis * d[-1, -1], o + r_vis * d[-1, 0]]
    faces = [
        [o, corners[0], corners[1]],
        [o, corners[1], corners[2]],
        [o, corners[2], corners[3]],
        [o, corners[3], corners[0]],
    ]
    ax.add_collection3d(Poly3DCollection(faces, facecolor=color, alpha=alpha, edgecolor=color, lw=0.6))
    for c in corners:
        ax.plot([o[0], c[0]], [o[1], c[1]], [o[2], c[2]], color=color, lw=1.0, alpha=0.85)


def render_m5_sensor_fov_overlay(out_path: Path) -> None:
    """Render 4-panel M5 visualization verifying 0-1m blind-zone fill & 63cm width coverage."""
    b2_cfg = yaml.safe_load((ROOT / "configs/robots/unitree_b2.yaml").read_text())
    helios_cfg = yaml.safe_load((ROOT / "configs/sensors/helios_5515.yaml").read_text())
    real_pose = b2_cfg["audited_geometry_m"]["measured_real_b2_pose"]
    standing_z = float(real_pose["base_z_above_ground_m"])
    q_stand = list(real_pose["q_leg_rad"]) * 4
    base_pos = np.array([0.0, 0.0, standing_z], dtype=np.float64)
    base_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    builder = B2SceneBuilder(ROOT / b2_cfg["assets"]["mjcf_path"])
    m = builder.build_model(
        obstacles=(),
        remove_stock_unitree_lidar=True,
        cage_variant="measured_620_815",
        sensor_bracket_mode="frozen_b8_t5",
    )
    d = mujoco.MjData(m)
    set_b2_pose(m, d, base_pos, base_quat, q_stand)
    rc = SceneRaycaster(m, d, mesh_mode="visual", include_glass=False)

    # Extract B2 visual silhouette points in base_link frame
    b2_pts = []
    for g_id in range(m.ngeom):
        if m.geom_group[g_id] == 1 and m.geom_type[g_id] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = int(m.geom_dataid[g_id])
            v0, vn = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
            vw = (d.geom_xmat[g_id].reshape(3, 3) @ m.mesh_vert[v0 : v0 + vn].T).T + d.geom_xpos[g_id] - base_pos
            b2_pts.append(vw[::5])
    b2_v = np.vstack(b2_pts)

    env_cfg = b2_cfg["envelopes_base_link"]
    box_cons = AxisAlignedBox("CropBox", **env_cfg["self_filter_box_conservative_legs"])
    box_plan = AxisAlignedBox("PlanFootprint", **env_cfg["planning_collision_footprint"])

    # Sensors: Helios 5515 + 8x Frozen A21 + TOFSense-M S (T1 / T3 / T4b)
    s5515 = Helios5515Sensor(Helios5515Config.from_yaml_dict(helios_cfg, "measured_b2_real_cage", azimuth_step_deg=1.0))
    pcd_h, _ = s5515.scan(rc, base_pos, base_quat, cutoff_m=4.0)
    h_pts = pcd_h.points_xyz
    h_gnd = h_pts[pcd_h.sim_hit_types == HitEntityType.GROUND.value]

    us_list = build_layout_sensors(
        "scheme_b_8_f1_omni", "A21_Frozen_8x", 50.0, 70.0, roll_deg=90.0,
        mount_z_m=-0.06, pitch_up_deg=-5.0, min_range_m=0.03, max_range_m=5.0,
        echo_mode=EchoMode.NEAREST_VALID, ground_echo_model=GroundEchoModel.SPECULAR_ANGLE_GATED,
        use_waist_cleared_x=True, num_rays=25, layered_z_mode="auto",
        front_center_pitch_deg=10.0, rear_center_pitch_deg=0.0,
    )

    # Optimal Exp 1 single (z=+0.08, p=-40°) & splayed/omni T4b (p=-40° front/side, p=-35° rear -> 0.0% leg occ)
    tof_t1 = TofSenseMSSensor(TofSenseMSConfig("TOF_F_C", np.array([0.438, 0.0, 0.08]), yaw_deg=0.0, pitch_up_deg=-40.0, ambient_lux=100000))
    tof_fl = TofSenseMSSensor(TofSenseMSConfig("TOF_FL", np.array([0.425, 0.095, 0.08]), yaw_deg=20.0, pitch_up_deg=-40.0, ambient_lux=100000))
    tof_fr = TofSenseMSSensor(TofSenseMSConfig("TOF_FR", np.array([0.425, -0.095, 0.08]), yaw_deg=-20.0, pitch_up_deg=-40.0, ambient_lux=100000))
    tof_rb = TofSenseMSSensor(TofSenseMSConfig("TOF_RB_C", np.array([-0.435, 0.0, 0.08]), yaw_deg=180.0, pitch_up_deg=-35.0, ambient_lux=100000))
    tof_l = TofSenseMSSensor(TofSenseMSConfig("TOF_L", np.array([0.050, 0.160, 0.08]), yaw_deg=90.0, pitch_up_deg=-40.0, ambient_lux=100000))
    tof_r = TofSenseMSSensor(TofSenseMSConfig("TOF_R", np.array([0.050, -0.160, 0.08]), yaw_deg=-90.0, pitch_up_deg=-40.0, ambient_lux=100000))

    def _tof_ground_pts(ts: TofSenseMSSensor, lux: int) -> np.ndarray:
        obs, _ = ts.measure(rc, base_pos, base_quat, add_noise=False, ambient_lux_override=lux)
        pts = ts.cfg.mount_xyz_m[None, None, :] + obs.ranges_m[:, :, None] * ts.zone_dirs_base
        return pts[obs.valid_mask]

    pts_t1_100k = _tof_ground_pts(tof_t1, 100000)
    pts_t1_600 = _tof_ground_pts(tof_t1, 600)
    pts_t3_100k = np.vstack([_tof_ground_pts(tof_fl, 100000), _tof_ground_pts(tof_fr, 100000)])
    pts_omni_100k = np.vstack([pts_t3_100k, _tof_ground_pts(tof_rb, 100000), _tof_ground_pts(tof_l, 100000), _tof_ground_pts(tof_r, 100000)])

    fig = plt.figure(figsize=(18.0, 12.2))
    ax_top = fig.add_subplot(2, 2, 1)
    ax_side = fig.add_subplot(2, 2, 2)
    ax_3d = fig.add_subplot(2, 2, 3, projection="3d")
    ax_omni = fig.add_subplot(2, 2, 4)

    # --- Panel A: Top-Down XY Forward Width Coverage (T1 1x vs T3 2x Splayed @ 100 klx) ---
    ax_top.scatter(b2_v[:, 0], b2_v[:, 1], s=0.6, c="#7f8c8d", alpha=0.25, label="B2 Mesh (620-815mm)")
    ax_top.scatter(h_gnd[:, 0], h_gnd[:, 1], s=2.2, c="#3498db", alpha=0.45, label="Helios 5515 Ground Ring (-55° min)")
    for u in us_list:
        ox, oy = u.cfg.mount_xyz_m[0], u.cfg.mount_xyz_m[1]
        h_half = np.deg2rad(0.5 * u.effective_hv_fov_deg[0])
        yaw = np.deg2rad(u.cfg.yaw_deg)
        ths = np.linspace(yaw - h_half, yaw + h_half, 15)
        poly = np.vstack([[ox, oy], np.column_stack([ox + 1.15 * np.cos(ths), oy + 1.15 * np.sin(ths)])])
        ax_top.add_patch(patches.Polygon(poly, facecolor="#1abc9c", alpha=0.14, edgecolor="#16a085", lw=0.7))
    ax_top.plot([], [], color="#16a085", lw=2, label="8x A21 Frozen S1 (70°H glass layer)")
    ax_top.scatter(pts_t1_600[:, 0], pts_t1_600[:, 1], s=14, c="#f1c40f", marker="s", alpha=0.45, label="T1 Single F_C (600 lx, <=4m)")
    ax_top.scatter(pts_t3_100k[:, 0], pts_t3_100k[:, 1], s=22, c="#e67e22", marker="o", alpha=0.82, label="T3 Dual Splayed +-20° (100 klx, <=1.2m)")
    ax_top.scatter(pts_t1_100k[:, 0], pts_t1_100k[:, 1], s=32, facecolors="none", edgecolors="#c0392b", lw=1.2, label="T1 Single 45° @ 100 klx (narrow corners!)")
    # Highlight M5_D3 corner notch (+0.80, +0.24)
    ax_top.plot([0.80, 0.80, 0.50], [0.24, 0.24, 0.76], color="#e74c3c", lw=2.2, ls="--")
    ax_top.text(0.51, 0.79, "M5_D3 Corner Drop (y>=0.24)", fontsize=7.2, color="#c0392b", fontweight="bold")
    ax_top.axhline(+0.315, color="#e74c3c", lw=0.9, ls=":", alpha=0.7)
    ax_top.axhline(-0.315, color="#e74c3c", lw=0.9, ls=":", alpha=0.7)
    ax_top.add_patch(patches.Rectangle((box_cons.xmin, box_cons.ymin), box_cons.xmax - box_cons.xmin, box_cons.ymax - box_cons.ymin, fill=False, edgecolor="#d35400", lw=1.5, ls="--", label="CropBox 63cm width"))
    ax_top.set_xlim(-0.85, 1.85)
    ax_top.set_ylim(-1.15, 1.15)
    ax_top.set_aspect("equal")
    ax_top.grid(True, alpha=0.28)
    ax_top.set_xlabel("X base_link (m)")
    ax_top.set_ylabel("Y base_link (m)")
    ax_top.set_title("A. Forward Width Coverage: T1 (1x 45°) vs T3 (2x +-20° Splayed @ 100 klx)", fontweight="bold")
    ax_top.legend(loc="upper left", fontsize=7.3, framealpha=0.92)

    # --- Panel B: Side XZ Elevation (Helios -55° Shadow, A21 Cones, TOFSense z=+0.08 vs +0.18 Occlusion) ---
    b2_side = b2_v[np.abs(b2_v[:, 1]) < 0.30]
    ax_side.scatter(b2_side[:, 0], b2_side[:, 2], s=0.8, c="#34495e", alpha=0.30, label="B2 Side Mesh")
    ax_side.axhline(-standing_z, color="black", lw=1.5)
    # Helios 5515 -37° & -55° rays from (0.342, +0.2055)
    hx, hz = 0.34218, 0.2055
    for deg, col, lbl in [(-55.0, "#3498db", "Helios -55° min ray (hits floor @ dx=0.50m)"), (-37.0, "#9b59b6", "Helios -37° clipped by z=+0.18m (12.25% occ!)")]:
        t_g = (hz + standing_z) / max(1e-6, -np.sin(np.deg2rad(deg)))
        ax_side.plot([hx, hx + t_g * np.cos(np.deg2rad(deg))], [hz, -standing_z], color=col, lw=1.5, ls="--", label=lbl)
    # 5515 rear downward shadow (-55° backwards hits ground at x = 0.342 - 0.706/tan(55) = -0.15m -> wait no rear body self-blocks!)
    ax_side.scatter([0.438, 0.438], [0.08, 0.18], s=65, c=["#27ae60", "#e74c3c"], zorder=6)
    ax_side.text(0.49, 0.065, "z=+0.08m\n(0% Helios occ)", fontsize=7.6, color="#1e8449", fontweight="bold", bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.75))
    ax_side.text(0.49, 0.195, "z=+0.18m\n(12.25% occ!)", fontsize=7.6, color="#c0392b", fontweight="bold", bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.75))
    # Forward TOFSense-M S z=+0.08 pitch=-40° rays (8 rows) clipped by 1.20m 100klx arc
    ths_f = np.linspace(np.deg2rad(-40.0 - 22.5), np.deg2rad(-40.0 + 22.5), 9)
    for ang in ths_f:
        r_max = min(1.20, (0.08 + standing_z) / max(1e-6, -np.sin(ang)))
        ax_side.plot([0.438, 0.438 + r_max * np.cos(ang)], [0.08, 0.08 + r_max * np.sin(ang)], color="#e67e22", lw=0.8, alpha=0.65)
    # 1.20 m 100klx sunlight range arc
    arc_t = np.linspace(np.deg2rad(-62.5), np.deg2rad(-17.5), 40)
    ax_side.plot(0.438 + 1.20 * np.cos(arc_t), 0.08 + 1.20 * np.sin(arc_t), color="#d35400", lw=1.8, ls=":", label="TOFSense 100 klx 1.20m cutoff")
    # Rear TOFSense-M S z=+0.08 pitch=-35° rays (0.0% leg clip)
    ths_r = np.linspace(np.deg2rad(-35.0 - 22.5), np.deg2rad(-35.0 + 22.5), 9)
    for ang in ths_r:
        r_max = min(1.20, (0.08 + standing_z) / max(1e-6, -np.sin(ang)))
        ax_side.plot([-0.435, -0.435 - r_max * np.cos(ang)], [0.08, 0.08 + r_max * np.sin(ang)], color="#e84393", lw=0.8, alpha=0.65)
    # F_C +10° A21 glass beam (v=50° -> [-15°, +35°]) & step-down indicator
    fc_cone = np.vstack([[0.435, -0.06], [0.435 + 1.25 * np.cos(np.deg2rad(-15)), -0.06 + 1.25 * np.sin(np.deg2rad(-15))], [0.435 + 1.25 * np.cos(np.deg2rad(35)), -0.06 + 1.25 * np.sin(np.deg2rad(35))]])
    ax_side.add_patch(patches.Polygon(fc_cone, facecolor="#1abc9c", alpha=0.16, edgecolor="#16a085", lw=1.1, label="F_C +10° A21 glass cone (0% clutter)"))
    ax_side.add_patch(patches.Rectangle((1.25, -standing_z - 0.18), 0.45, 0.18, facecolor="#7f8c8d", alpha=0.35, edgecolor="black"))
    ax_side.text(1.30, -standing_z - 0.11, "15-30cm\nStep-Down", fontsize=7.5, fontweight="bold")
    ax_side.set_xlim(-1.60, 1.80)
    ax_side.set_ylim(-0.72, 0.48)
    ax_side.grid(True, alpha=0.28)
    ax_side.set_xlabel("X base_link (m)")
    ax_side.set_ylabel("Z base_link (m)")
    ax_side.set_title("B. Side XZ Profile: Helios 0-1m Blind Shadow vs TOFSense +0.08m & A21 Glass Layer", fontweight="bold")
    ax_side.legend(loc="upper left", fontsize=7.2, framealpha=0.92)

    # --- Panel C: 3D Isometric View (B2 + Helios 5515 + 8x A21 + T4b 5x TOFSense-M S Frustums) ---
    ax_3d.scatter(b2_v[:, 0], b2_v[:, 1], b2_v[:, 2], s=1.0, c="#34495e", alpha=0.35)
    _draw_box_3d(ax_3d, box_cons, "#d35400", lw=1.0, ls="--")
    _draw_box_3d(ax_3d, box_plan, "#c0392b", lw=0.8, ls="-")
    ax_3d.scatter(h_gnd[::4, 0], h_gnd[::4, 1], h_gnd[::4, 2], s=2.0, c="#3498db", alpha=0.35)
    # 8x A21 short directional boresights
    for u in us_list:
        o = u.t_base_sensor
        ep = o + 0.65 * u.bore_dir_base
        ax_3d.plot([o[0], ep[0]], [o[1], ep[1]], [o[2], ep[2]], color="#16a085", lw=1.6)
    for ts, col in [(tof_fl, "#e67e22"), (tof_fr, "#e67e22"), (tof_rb, "#e84393"), (tof_l, "#9b59b6"), (tof_r, "#9b59b6")]:
        _draw_tof_frustum_3d(ax_3d, ts, 0.92, col, alpha=0.14)
    ax_3d.scatter(pts_omni_100k[:, 0], pts_omni_100k[:, 1], pts_omni_100k[:, 2], s=10, c="#e67e22", alpha=0.85)
    ax_3d.set_xlim(-1.4, 1.4)
    ax_3d.set_ylim(-1.3, 1.3)
    ax_3d.set_zlim(-0.55, 0.55)
    ax_3d.set_xlabel("X (m)")
    ax_3d.set_ylabel("Y (m)")
    ax_3d.set_zlabel("Z (m)")
    ax_3d.set_title("C. 3D Isometric: B2 + 5515 + 8x A21 + T4b 5x TOFSense-M S Frustums", fontweight="bold")
    ax_3d.view_init(elev=25, azim=-128)

    # --- Panel D: Top-Down T4b Omni 360° 0-1m Under-Robot Blind-Zone Fill ---
    ax_omni.scatter(b2_v[:, 0], b2_v[:, 1], s=0.6, c="#7f8c8d", alpha=0.25)
    ax_omni.scatter(h_gnd[:, 0], h_gnd[:, 1], s=2.2, c="#3498db", alpha=0.40, label="Helios 5515 Ground Points (near edge ~0.68-1.0m)")
    ax_omni.scatter(pts_t3_100k[:, 0], pts_t3_100k[:, 1], s=22, c="#e67e22", label="T3 Front Splayed FL/FR (2x, gap 28.8cm, 0% leg occ)")
    rb_g = _tof_ground_pts(tof_rb, 100000)
    lr_g = np.vstack([_tof_ground_pts(tof_l, 100000), _tof_ground_pts(tof_r, 100000)])
    ax_omni.scatter(rb_g[:, 0], rb_g[:, 1], s=22, c="#e84393", label="Rear RB_C p=-35° (1x, 0.0% 9-motion leg occ)")
    ax_omni.scatter(lr_g[:, 0], lr_g[:, 1], s=22, c="#9b59b6", label="Side L/R p=-40° (2x, fills strafe step-downs)")
    ax_omni.add_patch(patches.Rectangle((box_cons.xmin, box_cons.ymin), box_cons.xmax - box_cons.xmin, box_cons.ymax - box_cons.ymin, fill=False, edgecolor="#d35400", lw=1.5, ls="--", label="CropBox + Swept Knee (-0.694m)"))
    ax_omni.set_xlim(-1.45, 1.55)
    ax_omni.set_ylim(-1.35, 1.35)
    ax_omni.set_aspect("equal")
    ax_omni.grid(True, alpha=0.28)
    ax_omni.set_xlabel("X base_link (m)")
    ax_omni.set_ylabel("Y base_link (m)")
    ax_omni.set_title("D. 360° Near-Field Floor Matrix (T4b 5x @ 100 klx) Filling Helios 0-1m Blind Ring", fontweight="bold")
    ax_omni.legend(loc="upper left", fontsize=7.2, framealpha=0.92)

    fig.suptitle(
        "M5 Multi-Sensor 3D Fusion Overlay: Helios 5515 (0.706m) + 8x A21 S1 + TOFSense-M S IP66 (100 klx Validated)",
        fontsize=13.5,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0.0, 0.01, 1.0, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def render_m5_t5_rear_fov_overlay(out_path: Path) -> None:
    """Render 4-panel T5 Rear Cross-Splay 3D/Top/Side overlay highlighting rear trapezoid & pillar wedges."""
    b2_cfg = yaml.safe_load((ROOT / "configs/robots/unitree_b2.yaml").read_text())
    helios_cfg = yaml.safe_load((ROOT / "configs/sensors/helios_5515.yaml").read_text())
    real_pose = b2_cfg["audited_geometry_m"]["measured_real_b2_pose"]
    standing_z = float(real_pose["base_z_above_ground_m"])
    q_stand = list(real_pose["q_leg_rad"]) * 4
    base_pos = np.array([0.0, 0.0, standing_z], dtype=np.float64)
    base_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    builder = B2SceneBuilder(ROOT / b2_cfg["assets"]["mjcf_path"])
    m = builder.build_model(
        obstacles=(),
        remove_stock_unitree_lidar=True,
        cage_variant="measured_620_815",
        sensor_bracket_mode="frozen_b8_t5",
    )
    d = mujoco.MjData(m)
    set_b2_pose(m, d, base_pos, base_quat, q_stand)
    rc = SceneRaycaster(m, d, mesh_mode="visual", include_glass=False)

    b2_pts = []
    for g_id in range(m.ngeom):
        if m.geom_group[g_id] == 1 and m.geom_type[g_id] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = int(m.geom_dataid[g_id])
            v0, vn = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
            vw = (d.geom_xmat[g_id].reshape(3, 3) @ m.mesh_vert[v0 : v0 + vn].T).T + d.geom_xpos[g_id] - base_pos
            b2_pts.append(vw[::5])
    b2_v = np.vstack(b2_pts)

    env_cfg = b2_cfg["envelopes_base_link"]
    box_cons = AxisAlignedBox("CropBox", **env_cfg["self_filter_box_conservative_legs"])
    box_plan = AxisAlignedBox("PlanFootprint", **env_cfg["planning_collision_footprint"])

    s5515 = Helios5515Sensor(Helios5515Config.from_yaml_dict(helios_cfg, "measured_b2_real_cage", azimuth_step_deg=1.0))
    pcd_h, _ = s5515.scan(rc, base_pos, base_quat, cutoff_m=5.0)
    h_gnd = pcd_h.points_xyz[pcd_h.sim_hit_types == HitEntityType.GROUND.value]

    us_list = build_layout_sensors(
        "scheme_b_8_f1_omni", "A21_Frozen_8x", 50.0, 70.0, roll_deg=90.0,
        mount_z_m=-0.06, pitch_up_deg=-5.0, min_range_m=0.03, max_range_m=5.0,
        echo_mode=EchoMode.NEAREST_VALID, ground_echo_model=GroundEchoModel.SPECULAR_ANGLE_GATED,
        use_waist_cleared_x=True, num_rays=25, layered_z_mode="auto",
        front_center_pitch_deg=10.0, rear_center_pitch_deg=0.0,
    )

    tr1 = TofSenseMSSensor(TofSenseMSConfig("T_R1_RB_C", np.array([-0.435, 0.0, 0.080]), yaw_deg=180.0, pitch_up_deg=-35.0, ambient_lux=100000))
    t5_l = TofSenseMSSensor(TofSenseMSConfig("TOF_RL_cross", np.array([-0.435, -0.055, 0.065]), yaw_deg=162.0, pitch_up_deg=-40.0, ambient_lux=100000))
    t5_r = TofSenseMSSensor(TofSenseMSConfig("TOF_RR_cross", np.array([-0.435, 0.055, 0.065]), yaw_deg=198.0, pitch_up_deg=-40.0, ambient_lux=100000))

    def _gpts(ts: TofSenseMSSensor, lux: int) -> np.ndarray:
        obs, _ = ts.measure(rc, base_pos, base_quat, add_noise=False, ambient_lux_override=lux)
        pts = ts.cfg.mount_xyz_m[None, None, :] + obs.ranges_m[:, :, None] * ts.zone_dirs_base
        return pts[obs.valid_mask]

    pts_tr1_100k = _gpts(tr1, 100000)
    pts_t5_l_100k = _gpts(t5_l, 100000)
    pts_t5_r_100k = _gpts(t5_r, 100000)
    pts_t5_600 = np.vstack([_gpts(t5_l, 600), _gpts(t5_r, 600)])

    fig = plt.figure(figsize=(18.0, 12.2))
    ax_top = fig.add_subplot(2, 2, 1)
    ax_side = fig.add_subplot(2, 2, 2)
    ax_3d = fig.add_subplot(2, 2, 3, projection="3d")
    ax_wedge = fig.add_subplot(2, 2, 4)

    # Panel A: Rear Top-Down Blind Trapezoid & Pillar Wedges (T_R1 vs T5 Cross-Splay)
    ax_top.scatter(b2_v[:, 0], b2_v[:, 1], s=0.6, c="#7f8c8d", alpha=0.25)
    h_rear = h_gnd[(h_gnd[:, 0] < -0.5) & (np.abs(h_gnd[:, 1]) < 0.25)]
    rear_far_x = abs(float(np.max(h_rear[:, 0]))) if len(h_rear) else 2.26
    ax_top.scatter(h_gnd[:, 0], h_gnd[:, 1], s=2.2, c="#3498db", alpha=0.42, label=f"Helios 5515 Ground Ring (center rear >= {rear_far_x:.2f} m)")
    # Rear pillar blind wedges (141.4-154.8 and 205.2-218.8 deg) from Helios origin (0.342, 0.0)
    for az0, az1, lbl in [(141.4, 154.8, "Rear Pillar Wedges (141.4-154.8 & 205.2-218.8 deg)"), (205.2, 218.8, None)]:
        ths = np.linspace(np.deg2rad(az0), np.deg2rad(az1), 16)
        poly = np.vstack([[0.342, 0.0], np.column_stack([0.342 + 2.5 * np.cos(ths), 2.5 * np.sin(ths)])])
        ax_top.add_patch(patches.Polygon(poly, facecolor="#e74c3c", alpha=0.14, edgecolor="#c0392b", lw=1.0, ls=":", label=lbl))
    # Rear trapezoid fill hint
    trap = np.array([[-0.67, -0.315], [-0.67, 0.315], [-1.85, 0.72], [-1.85, -0.72]])
    ax_top.add_patch(patches.Polygon(trap, facecolor="#e74c3c", alpha=0.07, edgecolor="none"))
    for u in us_list:
        if u.cfg.yaw_deg == 0.0 or abs(u.cfg.yaw_deg) > 100.0:
            ox, oy = u.cfg.mount_xyz_m[0], u.cfg.mount_xyz_m[1]
            hh = np.deg2rad(0.5 * u.effective_hv_fov_deg[0])
            yaw = np.deg2rad(u.cfg.yaw_deg)
            ths = np.linspace(yaw - hh, yaw + hh, 15)
            poly = np.vstack([[ox, oy], np.column_stack([ox + 1.05 * np.cos(ths), oy + 1.05 * np.sin(ths)])])
            ax_top.add_patch(patches.Polygon(poly, facecolor="#1abc9c", alpha=0.12, edgecolor="#16a085", lw=0.7))
    ax_top.scatter(pts_t5_600[:, 0], pts_t5_600[:, 1], s=10, c="#f1c40f", marker="s", alpha=0.32, label="T5 600 lx (<=4m reach)")
    ax_top.scatter(pts_t5_l_100k[:, 0], pts_t5_l_100k[:, 1], s=22, c="#e67e22", alpha=0.85, label="T5 Cross RL [Right y=-0.055->yaw=162°, z=+0.065]")
    ax_top.scatter(pts_t5_r_100k[:, 0], pts_t5_r_100k[:, 1], s=22, c="#9b59b6", alpha=0.85, label="T5 Cross RR [Left y=+0.055->yaw=198°, z=+0.065]")
    ax_top.scatter(pts_tr1_100k[:, 0], pts_tr1_100k[:, 1], s=32, facecolors="none", edgecolors="#2980b9", lw=1.1, label="T_R1 1x Center (180°, p=-35°: misses D4b/D4c!)")
    # Highlight M5_D4b angled rear corner cliff (-0.85, +0.24)
    ax_top.plot([-0.85, -0.52], [0.24, 0.81], color="#c0392b", lw=2.2, ls="--")
    ax_top.text(-1.42, 0.72, "M5_D4b 30°\nRear Corner", fontsize=7.5, color="#c0392b", fontweight="bold")
    ax_top.add_patch(patches.Rectangle((box_cons.xmin, box_cons.ymin), box_cons.xmax - box_cons.xmin, box_cons.ymax - box_cons.ymin, fill=False, edgecolor="#d35400", lw=1.5, ls="--", label="CropBox + Rear Knee (-0.694m)"))
    ax_top.set_xlim(-2.05, 0.72)
    ax_top.set_ylim(-1.25, 1.38)
    ax_top.set_aspect("equal")
    ax_top.grid(True, alpha=0.28)
    ax_top.set_xlabel("X base_link (m)")
    ax_top.set_ylabel("Y base_link (m)")
    ax_top.set_title("A. Rear Trapezoid & Pillar Wedge Fill: T_R1 (1x) vs T5 Cross-Splay (180±18°)", fontweight="bold")
    ax_top.legend(loc="upper right", fontsize=6.6, framealpha=0.92)

    # Panel B: Side XZ Rear Elevation Profile
    b2_side = b2_v[np.abs(b2_v[:, 1]) < 0.30]
    ax_side.scatter(b2_side[:, 0], b2_side[:, 2], s=0.8, c="#34495e", alpha=0.30)
    ax_side.axhline(-standing_z, color="black", lw=1.5)
    hx, hz = 0.34218, 0.2055
    for deg, col, lbl in [(-10.0, "#1abc9c", "Helios -10° ring passes @ z=+0.075m (clears T5 +0.065m!)"), (-14.0, "#3498db", "Helios -14° hits rear deck; >= -10° hits floor"), (-31.0, "#95a5a6", "Helios <-31° blocked by rear deck")]:
        end_x = -1.95 if deg >= -14.0 else 0.05
        end_z = hz + (hx - end_x) * np.tan(np.deg2rad(deg))
        ax_side.plot([hx, end_x], [hz, max(-standing_z, end_z)], color=col, lw=1.3, ls="--", label=lbl)
    ax_side.scatter([-0.435], [0.088], s=65, marker="^", c="#16a085", zorder=6, label="RC1/RC2 A21 (+0.088m)")
    ax_side.scatter([-0.435], [0.065], s=70, c="#e67e22", zorder=7)
    ax_side.text(-0.58, 0.135, "T5 Cross (-0.435, +-0.055, +0.065: -23mm under RC)\n0% Helios/RC Occ | >=2/8 CritB @ +-8°", fontsize=7.1, color="#d35400", fontweight="bold", bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.84))
    ths_r = np.linspace(np.deg2rad(-40.0 - 22.5), np.deg2rad(-40.0 + 22.5), 9)
    for ang in ths_r:
        rmax = min(1.20, (0.065 + standing_z) / max(1e-6, -np.sin(ang)))
        ax_side.plot([-0.435, -0.435 - rmax * np.cos(ang)], [0.065, 0.065 + rmax * np.sin(ang)], color="#e67e22", lw=0.9, alpha=0.7)
    arc_t = np.linspace(np.deg2rad(180.0 + 17.5), np.deg2rad(180.0 + 62.5), 40)
    ax_side.plot(-0.435 + 1.20 * np.cos(arc_t), 0.065 + 1.20 * np.sin(arc_t), color="#d35400", lw=1.8, ls=":", label="100 klx 1.20m range cap")
    ax_side.axvline(-0.6939, color="#c0392b", lw=1.2, ls=":", label="Swept Rear Knee (-0.694m, +7.2cm floor gap)")
    ax_side.add_patch(patches.Rectangle((-1.80, -standing_z - 0.18), 0.40, 0.18, facecolor="#7f8c8d", alpha=0.35, edgecolor="black"))
    ax_side.text(-1.75, -standing_z - 0.11, "30cm Rear\nDock Edge", fontsize=7.4, fontweight="bold")
    ax_side.set_xlim(-2.00, 0.60)
    ax_side.set_ylim(-0.72, 0.45)
    ax_side.grid(True, alpha=0.28)
    ax_side.set_xlabel("X base_link (m)")
    ax_side.set_ylabel("Z base_link (m)")
    ax_side.set_title("B. Side XZ Rear Profile: Helios -10° (+0.075m) vs T5 (-23mm -> +0.065m)", fontweight="bold")
    ax_side.legend(loc="upper left", fontsize=6.6, framealpha=0.92)

    # Panel C: 3D Isometric Rear Frustums
    ax_3d.scatter(b2_v[:, 0], b2_v[:, 1], b2_v[:, 2], s=1.0, c="#34495e", alpha=0.35)
    _draw_box_3d(ax_3d, box_cons, "#d35400", lw=1.0, ls="--")
    _draw_box_3d(ax_3d, box_plan, "#c0392b", lw=0.8, ls="-")
    ax_3d.scatter(h_gnd[::4, 0], h_gnd[::4, 1], h_gnd[::4, 2], s=2.0, c="#3498db", alpha=0.32)
    _draw_tof_frustum_3d(ax_3d, t5_l, 0.96, "#e67e22", alpha=0.16)
    _draw_tof_frustum_3d(ax_3d, t5_r, 0.96, "#9b59b6", alpha=0.16)
    ax_3d.scatter(pts_t5_l_100k[:, 0], pts_t5_l_100k[:, 1], pts_t5_l_100k[:, 2], s=12, c="#e67e22", alpha=0.88)
    ax_3d.scatter(pts_t5_r_100k[:, 0], pts_t5_r_100k[:, 1], pts_t5_r_100k[:, 2], s=12, c="#9b59b6", alpha=0.88)
    ax_3d.set_xlim(-1.45, 0.75)
    ax_3d.set_ylim(-1.15, 1.15)
    ax_3d.set_zlim(-0.55, 0.45)
    ax_3d.set_xlabel("X (m)")
    ax_3d.set_ylabel("Y (m)")
    ax_3d.set_zlabel("Z (m)")
    ax_3d.set_title("C. 3D Isometric: T5 Cross-Splay Frustums Crossing Behind RC1/RC2", fontweight="bold")
    ax_3d.view_init(elev=24, azim=38)

    # Panel D: Cross-Section of Swept-Leg Self-Filter Box vs T5 Floor Returns
    ax_wedge.scatter(b2_v[:, 0], b2_v[:, 1], s=0.6, c="#7f8c8d", alpha=0.25)
    ax_wedge.scatter(pts_t5_l_100k[:, 0], pts_t5_l_100k[:, 1], s=26, c="#e67e22", label="T5 Valid Exterior Points (RC2->RL 162°)")
    ax_wedge.scatter(pts_t5_r_100k[:, 0], pts_t5_r_100k[:, 1], s=26, c="#9b59b6", label="T5 Valid Exterior Points (RC1->RR 198°)")
    # Swept leg self-filter box [-0.72, 0.50, -0.32, 0.32]
    ax_wedge.add_patch(patches.Rectangle((-0.72, -0.32), 1.22, 0.64, facecolor="#e74c3c", alpha=0.10, edgecolor="#c0392b", lw=1.6, ls="-", label="Swept-Leg Filter Box (x>=-0.72, |y|<=0.32 -> 0% turn false-stop)"))
    # Highlight RC1/RC2 vs T5 mounts
    ax_wedge.scatter([-0.435, -0.435], [0.055, -0.055], s=90, marker="^", c="#16a085", zorder=8, label="RC1 (Left +0.055) / RC2 (Right -0.055) @ z=+0.088")
    ax_wedge.scatter([-0.435, -0.435], [-0.055, 0.055], s=95, marker="s", facecolors="none", edgecolors="#d35400", lw=2.0, zorder=9, label="T5 Stagger -23mm (z=+0.065, x_row7=-0.766m)")
    ax_wedge.set_xlim(-1.45, 0.25)
    ax_wedge.set_ylim(-0.95, 0.95)
    ax_wedge.set_aspect("equal")
    ax_wedge.grid(True, alpha=0.28)
    ax_wedge.set_xlabel("X base_link (m)")
    ax_wedge.set_ylabel("Y base_link (m)")
    ax_wedge.set_title("D. Near-Tail Cross-Splay Footprint, 180° Overlap (9.0°) & Swept-Leg Filter", fontweight="bold")
    ax_wedge.legend(loc="upper right", fontsize=7.0, framealpha=0.92)

    fig.suptitle(
        "M5 T5_S1_2xTOF_Rsplay 3D Rear Coverage: Cross-Splay (180±18°, p=-40°) Eliminates Rear Trapezoid & Pillar Blind Wedges",
        fontsize=12.8,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0.0, 0.01, 1.0, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    out = RESULTS_DIR / "m5_sensor_fov_3d_overlay.png"
    render_m5_sensor_fov_overlay(out)
    print(f"Saved {out}")
    out_t5 = RESULTS_DIR / "m5_t5_rear_fov_3d_overlay.png"
    render_m5_t5_rear_fov_overlay(out_t5)
    print(f"Saved {out_t5}")
