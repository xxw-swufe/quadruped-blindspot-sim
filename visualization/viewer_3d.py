"""Section 23 Visualization: 3D, Top-Down & Side-View Full Sensor Overlay (B2 + 5515 + A21 Cones + 2D LiDAR + Boxes)."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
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
from sensors.lidar_2d import Lidar2DConfig, Lidar2DSensor, LidarGlassMode

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"


def _draw_box_3d(ax, box: AxisAlignedBox, color: str, alpha: float = 0.12, lw: float = 1.0, ls: str = "--"):
    xs = [box.xmin, box.xmax]
    ys = [box.ymin, box.ymax]
    zs = [box.zmin, box.zmax]
    edges = [
        ((xs[0], ys[0], zs[0]), (xs[1], ys[0], zs[0])), ((xs[1], ys[0], zs[0]), (xs[1], ys[1], zs[0])),
        ((xs[1], ys[1], zs[0]), (xs[0], ys[1], zs[0])), ((xs[0], ys[1], zs[0]), (xs[0], ys[0], zs[0])),
        ((xs[0], ys[0], zs[1]), (xs[1], ys[0], zs[1])), ((xs[1], ys[0], zs[1]), (xs[1], ys[1], zs[1])),
        ((xs[1], ys[1], zs[1]), (xs[0], ys[1], zs[1])), ((xs[0], ys[1], zs[1]), (xs[0], ys[0], zs[1])),
        ((xs[0], ys[0], zs[0]), (xs[0], ys[0], zs[1])), ((xs[1], ys[0], zs[0]), (xs[1], ys[0], zs[1])),
        ((xs[1], ys[1], zs[0]), (xs[1], ys[1], zs[1])), ((xs[0], ys[1], zs[0]), (xs[0], ys[1], zs[1])),
    ]
    for p0, p1 in edges:
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]], color=color, lw=lw, ls=ls, alpha=0.8)


def render_section23_full_overlay(out_path: Path) -> None:
    """Render Top-Down, Side-View, and 3D Overlay displaying all Section 23 required elements."""
    b2_cfg = yaml.safe_load((ROOT / "configs/robots/unitree_b2.yaml").read_text())
    helios_cfg = yaml.safe_load((ROOT / "configs/sensors/helios_5515.yaml").read_text())
    lidar2d_cfg = yaml.safe_load((ROOT / "configs/sensors/lidar_2d.yaml").read_text())

    obstacles = [
        ObstacleSpec("obs_front_box", "box", (1.20, 0.0, 0.35), (0.20, 0.25, 0.35)),
        ObstacleSpec("glass_left_wall", "box", (0.20, 0.72, 0.60), (1.30, 0.01, 0.60), is_glass=True),
        ObstacleSpec("obs_rear_low", "box", (-1.15, 0.0, 0.09), (0.12, 0.30, 0.09)),
        ObstacleSpec("obs_right_pillar", "cylinder", (-0.05, -0.75, 0.25), (0.06, 0.25)),
    ]
    builder = B2SceneBuilder(ROOT / b2_cfg["assets"]["mjcf_path"])
    m = builder.build_model(obstacles=obstacles, remove_stock_unitree_lidar=True)
    d = mujoco.MjData(m)
    standing_z = float(b2_cfg["audited_geometry_m"]["nominal_standing_pose"]["base_z_above_ground_m"])
    base_pos = np.array([0.0, 0.0, standing_z])
    base_quat = np.array([1.0, 0.0, 0.0, 0.0])
    set_b2_pose(m, d, base_pos, base_quat, b2_cfg["audited_geometry_m"]["nominal_standing_pose"]["q_leg_rad"] * 4)
    rc = SceneRaycaster(m, d, mesh_mode="visual", include_glass=True)

    # Sensors: 5515 + 6x A21 r90 + 1x rear STL-19P
    s5515 = Helios5515Sensor(Helios5515Config.from_yaml_dict(helios_cfg, "assumed_b2_top_of_front_mount", 1.0))
    rc.include_glass = False
    pcd5515, _ = s5515.scan(rc, base_pos, base_quat, cutoff_m=3.5)
    rc.include_glass = True

    us_list = build_layout_sensors("6_2L2R2B", "A21_70x50_r90", 70, 50, roll_deg=90, mount_z_m=0.03, pitch_up_deg=5.0)
    us_obs_diag = [u.measure(rc, base_pos, base_quat) for u in us_list]

    mnt2d = lidar2d_cfg["candidate_mounts_base_link"]["single_rear"][0]
    s2d = Lidar2DSensor(
        Lidar2DConfig(
            "stl19p_rear", "STL-19P", np.array(mnt2d["mount_xyz_m"]), np.array(mnt2d["mount_rpy_deg"]),
            0.72, 0.03, 5.0, True, 5.0, LidarGlassMode.STL19P_NORMAL_5DEG
        )
    )
    scan2d, _ = s2d.scan(rc, base_pos, base_quat)

    env_cfg = b2_cfg["envelopes_base_link"]
    box_filter = AxisAlignedBox("Self-Filter CropBox", **env_cfg["self_filter_box_conservative_legs"])
    box_plan = AxisAlignedBox("Planning Footprint", **env_cfg["planning_collision_footprint"])

    fig = plt.figure(figsize=(17, 6.2))
    ax_top = fig.add_subplot(1, 3, 1)
    ax_side = fig.add_subplot(1, 3, 2)
    ax_3d = fig.add_subplot(1, 3, 3, projection="3d")

    # --- Panel 1: Top-Down XY View ---
    pts = pcd5515.points_xyz
    m_obs = pcd5515.sim_hit_types == HitEntityType.OBSTACLE.value
    m_self = np.isin(pcd5515.sim_hit_types, [HitEntityType.ROBOT_TRUNK.value, HitEntityType.ROBOT_LEG.value])
    ax_top.scatter(pts[m_obs, 0], pts[m_obs, 1], s=4, c="#2ecc71", label="5515 Obstacle PC")
    ax_top.scatter(pts[m_self, 0], pts[m_self, 1], s=3, c="#e74c3c", alpha=0.6, label="5515 Self-Hit")
    if scan2d.points_xyz_base is not None:
        ax_top.scatter(scan2d.points_xyz_base[:, 0], scan2d.points_xyz_base[:, 1], s=6, c="#3498db", marker="^", label="2D LiDAR (Rear STL-19P)")

    # Draw obstacles & glass
    ax_top.add_patch(patches.Rectangle((1.0, -0.25), 0.40, 0.50, facecolor="#7f8c8d", alpha=0.5, edgecolor="black", label="Opaque Obstacles"))
    ax_top.add_patch(patches.Rectangle((-1.27, -0.30), 0.24, 0.60, facecolor="#7f8c8d", alpha=0.5, edgecolor="black"))
    ax_top.add_patch(patches.Circle((-0.05, -0.75), 0.06, facecolor="#7f8c8d", edgecolor="black"))
    ax_top.plot([-1.10, 1.50], [0.72, 0.72], color="#00bcd4", lw=3.0, label="Transparent Glass Wall")

    # Draw CropBox, Planning Footprint, and Stop Threshold band
    ax_top.add_patch(patches.Rectangle((box_filter.xmin, box_filter.ymin), box_filter.xmax - box_filter.xmin, box_filter.ymax - box_filter.ymin, fill=False, edgecolor="orange", lw=1.6, ls="--", label="CropBox"))
    ax_top.add_patch(patches.Rectangle((box_plan.xmin, box_plan.ymin), box_plan.xmax - box_plan.xmin, box_plan.ymax - box_plan.ymin, fill=False, edgecolor="red", lw=1.4, label="Planning Envelope"))

    # Draw ultrasonic cones + live ranges
    for u, (obs_u, _) in zip(us_list, us_obs_diag):
        ox, oy = u.cfg.mount_xyz_m[0], u.cfg.mount_xyz_m[1]
        r_draw = min(1.2, obs_u.range_m) if obs_u.valid else 1.0
        h_half = np.deg2rad(0.5 * (u.cfg.h_fov_deg if u.cfg.roll_deg == 0 else u.cfg.v_fov_deg))
        yaw = np.deg2rad(u.cfg.yaw_deg)
        ths = np.linspace(yaw - h_half, yaw + h_half, 15)
        poly = np.vstack([[ox, oy], np.column_stack([ox + r_draw * np.cos(ths), oy + r_draw * np.sin(ths)])])
        ax_top.add_patch(patches.Polygon(poly, facecolor="#f1c40f", alpha=0.22, edgecolor="#d4ac0d", lw=0.9))
        lbl_txt = f"{u.cfg.sensor_id}:{obs_u.range_m:.2f}m" if obs_u.valid else f"{u.cfg.sensor_id}:OOR"
        x_nudge = -0.18 if "rear" in u.cfg.sensor_id and u.cfg.sensor_id.startswith(("L", "R")) else (0.18 if "fwd" in u.cfg.sensor_id else 0.0)
        ax_top.text(ox + x_nudge + 0.55 * r_draw * np.cos(yaw), oy + 0.55 * r_draw * np.sin(yaw), lbl_txt, fontsize=6.8, ha="center", fontweight="bold")

    ax_top.set_xlim(-2.0, 2.0)
    ax_top.set_ylim(-1.6, 1.6)
    ax_top.set_aspect("equal")
    ax_top.grid(True, alpha=0.3)
    ax_top.set_xlabel("X base_link (m)")
    ax_top.set_ylabel("Y base_link (m)")
    ax_top.set_title("Top-Down View: Envelopes, Glass, 5515 + A21 r90 + 2D LiDAR")
    ax_top.legend(loc="lower left", fontsize=6.5, ncol=2)

    # --- Panel 2: Side XZ View ---
    side_m = np.abs(pts[:, 1]) < 0.35
    ax_side.scatter(pts[side_m & m_obs, 0], pts[side_m & m_obs, 2], s=6, c="#2ecc71", label="5515 Obstacle")
    ax_side.scatter(pts[side_m & m_self, 0], pts[side_m & m_self, 2], s=4, c="#e74c3c", label="5515 Self")
    ax_side.add_patch(patches.Rectangle((box_filter.xmin, box_filter.zmin), box_filter.xmax - box_filter.xmin, box_filter.zmax - box_filter.zmin, fill=False, edgecolor="orange", lw=1.4, ls="--", label="CropBox"))
    ax_side.add_patch(patches.Rectangle((1.0, -standing_z), 0.40, 0.70, facecolor="#7f8c8d", alpha=0.5, edgecolor="black"))
    ax_side.add_patch(patches.Rectangle((-1.27, -standing_z), 0.24, 0.18, facecolor="#7f8c8d", alpha=0.6, edgecolor="black", label="Rear Low Obs (h=0.18m)"))
    # Rear ultrasonic vertical 70 deg cone
    u_rear = us_list[-1]
    rx, rz = u_rear.cfg.mount_xyz_m[0], u_rear.cfg.mount_xyz_m[2]
    v_half = np.deg2rad(0.5 * (u_rear.cfg.v_fov_deg if u_rear.cfg.roll_deg == 0 else u_rear.cfg.h_fov_deg))
    p_up = np.deg2rad(u_rear.cfg.pitch_up_deg)
    ths = np.linspace(p_up - v_half, p_up + v_half, 15)
    r_cone = 1.0
    poly_s = np.vstack([[rx, rz], np.column_stack([rx - r_cone * np.cos(ths), rz + r_cone * np.sin(ths)])])
    ax_side.add_patch(patches.Polygon(poly_s, facecolor="#f1c40f", alpha=0.25, edgecolor="#d4ac0d", label="A21 r90 Rear 70°V Cone"))
    ax_side.axhline(-standing_z, color="black", lw=1.2)
    ax_side.axhline(mnt2d["mount_xyz_m"][2], xmin=0.0, xmax=0.35, color="#3498db", ls="-.", lw=1.2, label="Rear 2D LiDAR Plane")
    ax_side.set_xlim(-2.0, 2.0)
    ax_side.set_ylim(-0.70, 0.90)
    ax_side.grid(True, alpha=0.3)
    ax_side.set_xlabel("X base_link (m)")
    ax_side.set_ylabel("Z base_link (m)")
    ax_side.set_title("Side XZ Profile: Rear Low Obs in 5515 Shadow Caught by A21 r90")
    ax_side.legend(loc="upper right", fontsize=7)

    # --- Panel 3: 3D Isometric View ---
    # Sample B2 visual mesh vertices for 3D silhouette
    b2_pts = []
    for g_id in range(m.ngeom):
        if m.geom_group[g_id] == 1 and m.geom_type[g_id] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = int(m.geom_dataid[g_id])
            v0, vn = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
            vw = (d.geom_xmat[g_id].reshape(3, 3) @ m.mesh_vert[v0 : v0 + vn].T).T + d.geom_xpos[g_id] - base_pos
            b2_pts.append(vw[::6])
    b2_v = np.vstack(b2_pts)
    ax_3d.scatter(b2_v[:, 0], b2_v[:, 1], b2_v[:, 2], s=1.0, c="#34495e", alpha=0.35)
    _draw_box_3d(ax_3d, box_filter, "orange", lw=1.1, ls="--")
    _draw_box_3d(ax_3d, box_plan, "red", lw=0.9, ls="-")
    ax_3d.scatter(pts[m_obs, 0], pts[m_obs, 1], pts[m_obs, 2], s=3, c="#2ecc71", alpha=0.7)
    # 3D ultrasonic beam rays
    for u, (obs_u, _) in zip(us_list, us_obs_diag):
        o = u.t_base_sensor
        r_d = min(1.0, obs_u.range_m) if obs_u.valid else 0.8
        for dr in u.dirs_base[::12]:
            ep = o + r_d * dr
            ax_3d.plot([o[0], ep[0]], [o[1], ep[1]], [o[2], ep[2]], color="#f39c12", lw=0.45, alpha=0.55)
    # Glass wall 3D translucent quad
    g_quad = [[(-1.1, 0.72, -standing_z), (1.5, 0.72, -standing_z), (1.5, 0.72, 1.2 - standing_z), (-1.1, 0.72, 1.2 - standing_z)]]
    ax_3d.add_collection3d(Poly3DCollection(g_quad, facecolor="#00bcd4", alpha=0.22, edgecolor="#0097a7"))
    ax_3d.set_xlim(-1.6, 1.6)
    ax_3d.set_ylim(-1.4, 1.4)
    ax_3d.set_zlim(-0.65, 0.85)
    ax_3d.set_xlabel("X (m)")
    ax_3d.set_ylabel("Y (m)")
    ax_3d.set_zlabel("Z (m)")
    ax_3d.set_title("3D View: B2 + Envelopes + A21 3D Cones + Glass Wall")
    ax_3d.view_init(elev=24, azim=-130)

    fig.suptitle("Section 23 Visualization: B2 Multi-Sensor Near-Field Perception & Safety Overlay", fontsize=13, fontweight="bold")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    render_section23_full_overlay(RESULTS_DIR / "m4_full_3d_sensor_overlay.png")
    print("Saved results/m4_full_3d_sensor_overlay.png")
