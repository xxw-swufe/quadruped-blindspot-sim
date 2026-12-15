"""Task 1: Exact 3D robot collision, radial emission geometry, and separated miss attribution analyzer."""

from __future__ import annotations

from typing import Dict, List, Tuple

import mujoco
import numpy as np
import trimesh

from geometry.envelope import AxisAlignedBox, cropbox_self_filter
from sensors.datatypes import HitEntityType


# Mutually exclusive physical classification codes for each grid cell & obstacle height
CELL_ROBOT_OCCUPIED = -1            # 3D obstacle box physically collides with standing robot visual meshes
CELL_DETECTED_POST_FILTER = 0       # Hit (>= min_range, before self/ground) AND >=1 point survived CropBox
CELL_DELETED_BY_CROPBOX = 1         # Physically hit (>= min_range), yet ALL hits fell inside CropBox
CELL_MIN_RANGE_BLIND = 2            # Unoccluded line-of-sight hit occurred strictly at < min_range_m (0.20m)
CELL_OCCLUDED_BY_TRUNK = 3          # Aimed rays blocked by robot trunk first
CELL_OCCLUDED_BY_LEG = 4            # Aimed rays blocked by robot legs first
CELL_OUTSIDE_FOV = 5                # Outside continuous vertical FOV [-55, +15] deg
CELL_VERTICAL_RING_GAP = 6          # Inside [-55, +15] FOV, yet none of the 32 discrete channels can hit at any azimuth
CELL_HORIZONTAL_AZIMUTH_GAP = 7     # At least one of the 32 channels hits at continuous azimuth, missed by discrete d_az
CELL_GROUND_BLOCKED = 8             # Aimed rays hit ground before reaching obstacle

CELL_CAUSE_NAMES = {
    CELL_ROBOT_OCCUPIED: "ROBOT_OCCUPIED",
    CELL_DETECTED_POST_FILTER: "DETECTED_POST_FILTER",
    CELL_DELETED_BY_CROPBOX: "DELETED_BY_CROPBOX",
    CELL_MIN_RANGE_BLIND: "MIN_RANGE_BLIND",
    CELL_OCCLUDED_BY_TRUNK: "OCCLUDED_BY_TRUNK",
    CELL_OCCLUDED_BY_LEG: "OCCLUDED_BY_LEG",
    CELL_OUTSIDE_FOV: "OUTSIDE_FOV",
    CELL_VERTICAL_RING_GAP: "VERTICAL_RING_GAP",
    CELL_HORIZONTAL_AZIMUTH_GAP: "HORIZONTAL_AZIMUTH_GAP",
    CELL_GROUND_BLOCKED: "GROUND_BLOCKED",
}


def _triangles_intersect_aabb(
    tris: np.ndarray, bmin: np.ndarray, bmax: np.ndarray
) -> bool:
    """Exact 3D Triangle-AABB intersection via Akenine-Moeller 13-axis SAT (vectorized)."""
    if len(tris) == 0:
        return False
    c = 0.5 * (bmin + bmax)
    e = 0.5 * (bmax - bmin)

    v0 = tris[:, 0, :] - c[None, :]
    v1 = tris[:, 1, :] - c[None, :]
    v2 = tris[:, 2, :] - c[None, :]

    # 3 AABB axes
    tmin_x = np.minimum(np.minimum(v0[:, 0], v1[:, 0]), v2[:, 0])
    tmax_x = np.maximum(np.maximum(v0[:, 0], v1[:, 0]), v2[:, 0])
    tmin_y = np.minimum(np.minimum(v0[:, 1], v1[:, 1]), v2[:, 1])
    tmax_y = np.maximum(np.maximum(v0[:, 1], v1[:, 1]), v2[:, 1])
    tmin_z = np.minimum(np.minimum(v0[:, 2], v1[:, 2]), v2[:, 2])
    tmax_z = np.maximum(np.maximum(v0[:, 2], v1[:, 2]), v2[:, 2])

    active = (
        (tmin_x <= e[0]) & (tmax_x >= -e[0])
        & (tmin_y <= e[1]) & (tmax_y >= -e[1])
        & (tmin_z <= e[2]) & (tmax_z >= -e[2])
    )
    if not np.any(active):
        return False

    v0, v1, v2 = v0[active], v1[active], v2[active]
    f0 = v1 - v0
    f1 = v2 - v1
    f2 = v0 - v2

    # Triangle normal axis
    n = np.cross(f0, f1)
    r_n = np.abs(n[:, 0]) * e[0] + np.abs(n[:, 1]) * e[1] + np.abs(n[:, 2]) * e[2]
    d_n = np.sum(n * v0, axis=1)
    keep = np.abs(d_n) <= r_n
    if not np.any(keep):
        return False

    v0, v1, v2 = v0[keep], v1[keep], v2[keep]
    f0, f1, f2 = f0[keep], f1[keep], f2[keep]

    # 9 edge-cross-axis tests
    axes_e = (
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
    )
    edges = [f0, f1, f2]
    for e_idx in range(3):
        for ax in axes_e:
            a = np.cross(ax[None, :], edges[e_idx])
            p0 = np.sum(v0 * a, axis=1)
            p1 = np.sum(v1 * a, axis=1)
            p2 = np.sum(v2 * a, axis=1)
            pmin = np.minimum(np.minimum(p0, p1), p2)
            pmax = np.maximum(np.maximum(p0, p1), p2)
            rad = np.abs(a[:, 0]) * e[0] + np.abs(a[:, 1]) * e[1] + np.abs(a[:, 2]) * e[2]
            ok = (pmin <= rad) & (pmax >= -rad)
            if not np.any(ok):
                return False
            v0, v1, v2 = v0[ok], v1[ok], v2[ok]
            edges = [ed[ok] for ed in edges]

    return len(v0) > 0


class Robot3DCollisionChecker:
    """Exact height-dependent 3D mesh-vs-AABB collision checker for standing/posed B2 visual meshes."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, mesh_mode: str = "visual"):
        self.links: List[dict] = []
        all_mins = []
        all_maxs = []
        target_group = 1 if mesh_mode == "visual" else 3

        for g_id in range(model.ngeom):
            if model.geom_group[g_id] != target_group:
                continue
            b_id = int(model.geom_bodyid[g_id])
            bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b_id) or ""
            if bname != "base_link" and not any(bname.startswith(p) for p in ("FL_", "FR_", "RL_", "RR_")):
                continue
            gtype = int(model.geom_type[g_id])
            pos = data.geom_xpos[g_id].copy()
            mat = data.geom_xmat[g_id].reshape(3, 3).copy()

            mesh_tm = None
            if gtype == mujoco.mjtGeom.mjGEOM_MESH:
                mesh_id = int(model.geom_dataid[g_id])
                v0 = int(model.mesh_vertadr[mesh_id])
                vn = int(model.mesh_vertnum[mesh_id])
                f0 = int(model.mesh_faceadr[mesh_id])
                fn = int(model.mesh_facenum[mesh_id])
                verts_w = (mat @ model.mesh_vert[v0 : v0 + vn].T).T + pos
                faces = model.mesh_face[f0 : f0 + fn]
                tris = verts_w[faces]
                mesh_tm = trimesh.Trimesh(vertices=verts_w, faces=faces, process=False)
            elif gtype == mujoco.mjtGeom.mjGEOM_BOX:
                hs = model.geom_size[g_id]
                tm_loc = trimesh.creation.box(extents=2.0 * hs)
                verts_w = (mat @ tm_loc.vertices.T).T + pos
                tris = verts_w[tm_loc.faces]
                mesh_tm = trimesh.Trimesh(vertices=verts_w, faces=tm_loc.faces, process=False)
            elif gtype == mujoco.mjtGeom.mjGEOM_CYLINDER:
                r, hl = float(model.geom_size[g_id, 0]), float(model.geom_size[g_id, 1])
                tm_loc = trimesh.creation.cylinder(radius=r, height=2.0 * hl, sections=16)
                verts_w = (mat @ tm_loc.vertices.T).T + pos
                tris = verts_w[tm_loc.faces]
                mesh_tm = trimesh.Trimesh(vertices=verts_w, faces=tm_loc.faces, process=False)
            elif gtype == mujoco.mjtGeom.mjGEOM_SPHERE:
                r = float(model.geom_size[g_id, 0])
                tm_loc = trimesh.creation.icosphere(subdivisions=2, radius=r)
                verts_w = tm_loc.vertices + pos
                tris = verts_w[tm_loc.faces]
                mesh_tm = trimesh.Trimesh(vertices=verts_w, faces=tm_loc.faces, process=False)
            else:
                continue

            lmin = verts_w.min(axis=0)
            lmax = verts_w.max(axis=0)
            tri_mins = tris.min(axis=1)
            tri_maxs = tris.max(axis=1)
            all_mins.append(lmin)
            all_maxs.append(lmax)
            self.links.append(
                {
                    "body": bname,
                    "aabb_min": lmin,
                    "aabb_max": lmax,
                    "tris": tris,
                    "tri_mins": tri_mins,
                    "tri_maxs": tri_maxs,
                    "trimesh": mesh_tm,
                }
            )

        self.global_min = np.min(np.vstack(all_mins), axis=0)
        self.global_max = np.max(np.vstack(all_maxs), axis=0)

    def intersects_box(self, bmin: np.ndarray, bmax: np.ndarray) -> bool:
        """Return True iff 3D AABB [bmin, bmax] physically intersects or sits inside any robot link."""
        if np.any(bmax < self.global_min) or np.any(bmin > self.global_max):
            return False
        center = 0.5 * (bmin + bmax)
        for lk in self.links:
            if np.any(bmax < lk["aabb_min"]) or np.any(bmin > lk["aabb_max"]):
                continue
            cand = np.all(lk["tri_maxs"] >= bmin[None, :], axis=1) & np.all(
                lk["tri_mins"] <= bmax[None, :], axis=1
            )
            if np.any(cand) and _triangles_intersect_aabb(lk["tris"][cand], bmin, bmax):
                return True
            # Handle case where box is completely enclosed inside a closed link mesh
            if np.all(center >= lk["aabb_min"]) and np.all(center <= lk["aabb_max"]):
                if lk["trimesh"].is_watertight and bool(lk["trimesh"].contains(center[None, :])[0]):
                    return True
        return False


def ray_aabb_first_hit(
    origins: np.ndarray,
    dirs: np.ndarray,
    box_min: np.ndarray,
    box_max: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized ray-AABB intersection supporting shared origin (3,) or per-ray origins (N, 3)."""
    orig = origins[None, :] if origins.ndim == 1 else origins
    safe_dirs = np.where(np.abs(dirs) > 1e-12, dirs, 1.0)
    inv_d = np.where(np.abs(dirs) > 1e-12, 1.0 / safe_dirs, np.inf)
    t1 = (box_min[None, :] - orig) * inv_d
    t2 = (box_max[None, :] - orig) * inv_d

    parallel = np.abs(dirs) <= 1e-12
    outside_parallel = parallel & ((orig < box_min[None, :]) | (orig > box_max[None, :]))
    t_low = np.where(parallel, -np.inf, np.minimum(t1, t2))
    t_high = np.where(parallel, np.inf, np.maximum(t1, t2))

    tmin = np.max(t_low, axis=1)
    tmax = np.min(t_high, axis=1)

    hit = (~np.any(outside_parallel, axis=1)) & (tmax >= np.maximum(0.0, tmin)) & (tmax > 0.0)
    t_enter = np.where(hit, np.maximum(0.0, tmin), np.inf)
    return hit, t_enter


def _classify_missed_no_discrete_hit(
    nom_origin_world: np.ndarray,
    R_world_sensor: np.ndarray,
    r_off: float,
    v_angles_rad: np.ndarray,
    bmin: np.ndarray,
    bmax: np.ndarray,
    raycaster,
    min_range_m: float,
) -> int:
    """Distinguish HORIZONTAL_AZIMUTH_GAP vs VERTICAL_RING_GAP vs OUTSIDE_FOV vs OCCLUDED for a missed box.

    Samples continuous azimuths across the box's exact horizontal angular span (in sensor frame)
    on all 32 discrete channels, and tests true 3D elevation bounds across all 8 box corners.
    """
    # Transform all 8 corners into sensor frame (origin at nom_origin_world)
    corners_w = np.array(
        [[x, y, z] for x in (bmin[0], bmax[0]) for y in (bmin[1], bmax[1]) for z in (bmin[2], bmax[2])],
        dtype=np.float64,
    )
    corners_s = (R_world_sensor.T @ (corners_w - nom_origin_world[None, :]).T).T

    # Check azimuth span of box corners in sensor XY
    c_az = np.arctan2(corners_s[:, 1], corners_s[:, 0])
    # Unwrap around center azimuth to handle +-pi wrap cleanly
    center_s = 0.5 * (corners_s.min(axis=0) + corners_s.max(axis=0))
    az_c = float(np.arctan2(center_s[1], center_s[0]))
    d_az = (c_az - az_c + np.pi) % (2.0 * np.pi) - np.pi
    az_min = az_c + float(d_az.min())
    az_max = az_c + float(d_az.max())

    # If sensor spin axis is horizontally inside box XY, sweep full 360; else dense 33 samples across span
    if bmin[0] <= nom_origin_world[0] <= bmax[0] and bmin[1] <= nom_origin_world[1] <= bmax[1]:
        fine_az = np.linspace(0.0, 2.0 * np.pi, 72, endpoint=False)
    else:
        fine_az = np.linspace(az_min, az_max, 33)

    az_g, el_g = np.meshgrid(fine_az, v_angles_rad, indexing="ij")
    cos_el = np.cos(el_g)
    dirs_s = np.stack([cos_el * np.cos(az_g), cos_el * np.sin(az_g), np.sin(el_g)], axis=-1).reshape(-1, 3)
    orig_s = np.stack([r_off * np.cos(az_g), r_off * np.sin(az_g), np.zeros_like(az_g)], axis=-1).reshape(-1, 3)

    dirs_w = (R_world_sensor @ dirs_s.T).T
    orig_w = nom_origin_world[None, :] + (R_world_sensor @ orig_s.T).T

    hit_mask, t_enter = ray_aabb_first_hit(orig_w, dirs_w, bmin, bmax)
    if np.any(hit_mask):
        # At least one of the 32 channels WOULD geometrically intersect the box at an intermediate azimuth!
        # Check whether those continuous-azimuth rays are actually unoccluded by robot/ground or occluded!
        h_idx = np.flatnonzero(hit_mask)
        # Cast only the hitting subset in MuJoCo (typically 1..40 rays) to verify occlusion vs true azimuth gap
        # Group by exact origin? Small count -> cast individually via cast_rays_grouped_origins(group_size=1)
        env_sub = raycaster.cast_rays_grouped_origins(orig_w[h_idx], dirs_w[h_idx], group_size=1, cutoff_m=15.0)
        d_env = np.where(env_sub["distances_m"] >= 0.0, env_sub["distances_m"], np.inf)
        t_box = t_enter[h_idx]
        phys = t_box < d_env
        if np.any(phys):
            if np.any(t_box[phys] >= min_range_m):
                return CELL_HORIZONTAL_AZIMUTH_GAP
            return CELL_MIN_RANGE_BLIND
        t_env = env_sub["hit_types"]
        n_trunk = int(np.sum(t_env == HitEntityType.ROBOT_TRUNK.value))
        n_leg = int(np.sum(t_env == HitEntityType.ROBOT_LEG.value))
        if n_trunk > 0 or n_leg > 0:
            return CELL_OCCLUDED_BY_LEG if n_leg >= n_trunk else CELL_OCCLUDED_BY_TRUNK
        return CELL_GROUND_BLOCKED

    # No discrete channel intersects the box at ANY continuous azimuth.
    # Compute exact continuous elevation interval across all 8 corners from radial-offset emission points:
    # For each corner, emission point at that corner's azimuth is at radial distance r_emit = max(1e-4, r_xy - r_off)
    r_xy_corners = np.hypot(corners_s[:, 0], corners_s[:, 1])
    # Also include closest XY point on box boundary to sensor spin center for steepest downward elevation
    cl_x = float(np.clip(0.0, corners_s[:, 0].min(), corners_s[:, 0].max()))
    cl_y = float(np.clip(0.0, corners_s[:, 1].min(), corners_s[:, 1].max()))
    r_xy_closest = float(np.hypot(cl_x, cl_y))
    r_emit_all = np.maximum(1e-4, np.append(r_xy_corners, [r_xy_closest, r_xy_closest]) - r_off)
    z_all = np.append(corners_s[:, 2], [corners_s[:, 2].min(), corners_s[:, 2].max()])
    els = np.arctan2(z_all, r_emit_all)
    el_min_box, el_max_box = float(els.min()), float(els.max())

    fov_min, fov_max = float(v_angles_rad.min()), float(v_angles_rad.max())
    if el_max_box < fov_min or el_min_box > fov_max:
        return CELL_OUTSIDE_FOV
    return CELL_VERTICAL_RING_GAP


def build_common_sector_masks(
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    base_pos_world: np.ndarray,
    in_robot_occupied_h: np.ndarray,
    sector_ref_xy: Tuple[float, float, float, float],
) -> Dict[str, np.ndarray]:
    """Unified directional sector masks shared across M1 and M2."""
    gx_grid, gy_grid = np.meshgrid(grid_x, grid_y, indexing="ij")
    rel_x = gx_grid - base_pos_world[0]
    rel_y = gy_grid - base_pos_world[1]
    fxmin, fxmax, fymin, fymax = sector_ref_xy
    dx_rect = np.maximum(0.0, np.maximum(fxmin - rel_x, rel_x - fxmax))
    dy_rect = np.maximum(0.0, np.maximum(fymin - rel_y, rel_y - fymax))
    edge_dist = np.hypot(dx_rect, dy_rect)

    ext = ~in_robot_occupied_h
    return {
        "left_flank_0_1m": ext & (rel_y > 0.15) & (rel_x >= -0.45) & (rel_x <= 0.45) & (edge_dist <= 1.0),
        "right_flank_0_1m": ext & (rel_y < -0.15) & (rel_x >= -0.45) & (rel_x <= 0.45) & (edge_dist <= 1.0),
        "rear_0_1m": ext & (rel_x < -0.42) & (edge_dist <= 1.0),
        "front_0_1m": ext & (rel_x > 0.43) & (edge_dist <= 1.0),
        "rear_left_right_0_1m": ext & ((rel_x < -0.42) | (rel_y > 0.15) | (rel_y < -0.15)) & (edge_dist <= 1.0),
        "all_0_1m": ext & (edge_dist <= 1.0),
        "left_flank_0_3m": ext & (rel_y > 0.15) & (rel_x >= -0.45) & (rel_x <= 0.45) & (edge_dist <= 3.0),
        "right_flank_0_3m": ext & (rel_y < -0.15) & (rel_x >= -0.45) & (rel_x <= 0.45) & (edge_dist <= 3.0),
        "rear_0_3m": ext & (rel_x < -0.42) & (edge_dist <= 3.0),
        "front_0_3m": ext & (rel_x > 0.43) & (edge_dist <= 3.0),
        "rear_left_right_0_3m": ext & ((rel_x < -0.42) | (rel_y > 0.15) | (rel_y < -0.15)) & (edge_dist <= 3.0),
        "all_0_3m": ext & (edge_dist <= 3.0),
    }


def evaluate_obstacle_grid_coverage(
    sensor,
    raycaster,
    base_pos_world: np.ndarray,
    base_quat_wxyz: np.ndarray,
    collision_checker: Robot3DCollisionChecker,
    sector_ref_xy: Tuple[float, float, float, float],
    cropbox: AxisAlignedBox,
    heights_m: List[float],
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    probe_width_xy: float = 0.15,
    cutoff_m: float = 15.0,
) -> Dict[str, object]:
    """Evaluate 2D finite-size obstacle coverage using exact 3D height-dependent robot collision,
    radial emission geometry, CropBox false-deletion tracking, and exact separated miss attribution.
    """
    origins_world, dirs_world, R_world_base = sensor.get_world_rays(base_pos_world, base_quat_wxyz)
    nom_origin_world = base_pos_world + R_world_base @ sensor.optical_origin_base
    R_world_sensor = R_world_base @ sensor.R_base_sensor
    r_off = float(sensor.cfg.radial_emission_offset_m)
    v_angles_rad = np.deg2rad(np.sort(sensor.cfg.vertical_angles_deg))

    # Step 1 & 2: Physical raycast INCLUDING robot self + ground (NO body excluded!)
    if abs(r_off) > 1e-9:
        env_res = raycaster.cast_rays_grouped_origins(origins_world, dirs_world, group_size=32, cutoff_m=cutoff_m)
    else:
        env_res = raycaster.cast_rays(origins_world[0], dirs_world, cutoff_m=cutoff_m)
    env_dists = np.where(env_res["distances_m"] >= 0.0, env_res["distances_m"], np.inf)
    env_types = env_res["hit_types"]

    pcd_empty, raw_diag = sensor.scan(raycaster, base_pos_world, base_quat_wxyz, cutoff_m=cutoff_m)
    empty_filter_res = cropbox_self_filter(pcd_empty.points_xyz, cropbox, pcd_empty.sim_hit_types)

    nx, ny = len(grid_x), len(grid_y)
    half_w = 0.5 * probe_width_xy

    ray_az = np.arctan2(dirs_world[:, 1], dirs_world[:, 0])
    bucket_deg = 1.0
    n_buckets = 360
    ray_bucket = np.floor((np.rad2deg(ray_az) % 360.0) / bucket_deg).astype(int) % n_buckets
    bucket_indices = [np.flatnonzero(ray_bucket == b) for b in range(n_buckets)]

    in_cropbox_xy = np.zeros((nx, ny), dtype=bool)
    for ix in range(nx):
        cx = float(grid_x[ix])
        for iy in range(ny):
            cy = float(grid_y[iy])
            in_cropbox_xy[ix, iy] = (
                (cx - base_pos_world[0] >= cropbox.xmin - half_w)
                and (cx - base_pos_world[0] <= cropbox.xmax + half_w)
                and (cy - base_pos_world[1] >= cropbox.ymin - half_w)
                and (cy - base_pos_world[1] <= cropbox.ymax + half_w)
            )

    grids_by_height: Dict[float, np.ndarray] = {}
    occupied_by_height: Dict[float, np.ndarray] = {}
    pre_hits_by_height: Dict[float, np.ndarray] = {}
    post_hits_by_height: Dict[float, np.ndarray] = {}
    summary_by_height: List[dict] = []

    for h in heights_m:
        cls_grid = np.full((nx, ny), CELL_OUTSIDE_FOV, dtype=np.int32)
        occ_h = np.zeros((nx, ny), dtype=bool)
        pre_cnt_grid = np.zeros((nx, ny), dtype=np.int32)
        post_cnt_grid = np.zeros((nx, ny), dtype=np.int32)

        for ix in range(nx):
            cx = float(grid_x[ix])
            for iy in range(ny):
                cy = float(grid_y[iy])
                bmin = np.array([cx - half_w, cy - half_w, 0.0], dtype=np.float64)
                bmax = np.array([cx + half_w, cy + half_w, float(h)], dtype=np.float64)

                # Height-dependent exact 3D collision check against standing B2 meshes!
                if collision_checker.intersects_box(bmin, bmax):
                    occ_h[ix, iy] = True
                    cls_grid[ix, iy] = CELL_ROBOT_OCCUPIED
                    continue

                dx_c = cx - nom_origin_world[0]
                dy_c = cy - nom_origin_world[1]
                r_xy = float(np.hypot(dx_c, dy_c))
                az_center = float(np.rad2deg(np.arctan2(dy_c, dx_c))) % 360.0

                if r_xy <= half_w * 1.6 + r_off + 0.08:
                    cand_idx = np.arange(len(dirs_world))
                else:
                    half_ang_deg = float(
                        np.rad2deg(np.arcsin(min(1.0, (half_w * 1.45 + r_off) / r_xy)))
                    ) + 2.0
                    b0 = int(np.floor((az_center - half_ang_deg) / bucket_deg))
                    b1 = int(np.floor((az_center + half_ang_deg) / bucket_deg))
                    bs = [b % n_buckets for b in range(b0, b1 + 1)]
                    cand_idx = np.concatenate([bucket_indices[b] for b in bs])

                hit_mask, t_enter = ray_aabb_first_hit(
                    origins_world[cand_idx], dirs_world[cand_idx], bmin, bmax
                )

                if not np.any(hit_mask):
                    cls_grid[ix, iy] = _classify_missed_no_discrete_hit(
                        nom_origin_world,
                        R_world_sensor,
                        r_off,
                        v_angles_rad,
                        bmin,
                        bmax,
                        raycaster,
                        sensor.cfg.min_range_m,
                    )
                    continue

                c_idx = cand_idx[hit_mask]
                t_box = t_enter[hit_mask]
                d_env = env_dists[c_idx]
                t_env_type = env_types[c_idx]

                phys_hit = t_box < d_env
                if np.any(phys_hit):
                    t_phys = t_box[phys_hit]
                    idx_phys = c_idx[phys_hit]
                    valid_range = t_phys >= sensor.cfg.min_range_m
                    if not np.any(valid_range):
                        cls_grid[ix, iy] = CELL_MIN_RANGE_BLIND
                        continue

                    t_ret = t_phys[valid_range]
                    idx_ret = idx_phys[valid_range]
                    n_pre = int(len(t_ret))
                    pre_cnt_grid[ix, iy] = n_pre

                    pts_world = origins_world[idx_ret] + t_ret[:, None] * dirs_world[idx_ret]
                    pts_base = (R_world_base.T @ (pts_world - base_pos_world[None, :]).T).T
                    survived = ~cropbox.contains(pts_base)
                    n_post = int(np.sum(survived))
                    post_cnt_grid[ix, iy] = n_post

                    if n_post > 0:
                        cls_grid[ix, iy] = CELL_DETECTED_POST_FILTER
                    else:
                        cls_grid[ix, iy] = CELL_DELETED_BY_CROPBOX
                else:
                    n_trunk = int(np.sum(t_env_type == HitEntityType.ROBOT_TRUNK.value))
                    n_leg = int(np.sum(t_env_type == HitEntityType.ROBOT_LEG.value))
                    if n_trunk > 0 or n_leg > 0:
                        cls_grid[ix, iy] = CELL_OCCLUDED_BY_LEG if n_leg >= n_trunk else CELL_OCCLUDED_BY_TRUNK
                    else:
                        cls_grid[ix, iy] = CELL_GROUND_BLOCKED

        grids_by_height[float(h)] = cls_grid
        occupied_by_height[float(h)] = occ_h
        pre_hits_by_height[float(h)] = pre_cnt_grid
        post_hits_by_height[float(h)] = post_cnt_grid

        sector_masks = build_common_sector_masks(grid_x, grid_y, base_pos_world, occ_h, sector_ref_xy)
        row = {"height_m": float(h)}
        for sname, smask in sector_masks.items():
            total = int(np.sum(smask))
            if total == 0:
                continue
            vals = cls_grid[smask]
            det = int(np.sum(vals == CELL_DETECTED_POST_FILTER))
            crop_del = int(np.sum(vals == CELL_DELETED_BY_CROPBOX))
            raw_vis = det + crop_del
            occ_trunk = int(np.sum(vals == CELL_OCCLUDED_BY_TRUNK))
            occ_leg = int(np.sum(vals == CELL_OCCLUDED_BY_LEG))
            min_rng = int(np.sum(vals == CELL_MIN_RANGE_BLIND))
            out_fov = int(np.sum(vals == CELL_OUTSIDE_FOV))
            v_gap = int(np.sum(vals == CELL_VERTICAL_RING_GAP))
            h_gap = int(np.sum(vals == CELL_HORIZONTAL_AZIMUTH_GAP))
            g_blk = int(np.sum(vals == CELL_GROUND_BLOCKED))

            row[f"{sname}_cells"] = total
            row[f"{sname}_raw_visible_pct"] = round(100.0 * raw_vis / total, 2)
            row[f"{sname}_post_filter_pct"] = round(100.0 * det / total, 2)
            row[f"{sname}_cropbox_deleted_pct"] = round(100.0 * crop_del / total, 2)
            row[f"{sname}_trunk_occ_pct"] = round(100.0 * occ_trunk / total, 2)
            row[f"{sname}_leg_occ_pct"] = round(100.0 * occ_leg / total, 2)
            row[f"{sname}_min_range_pct"] = round(100.0 * min_rng / total, 2)
            row[f"{sname}_outside_fov_pct"] = round(100.0 * out_fov / total, 2)
            row[f"{sname}_vertical_gap_pct"] = round(100.0 * v_gap / total, 2)
            row[f"{sname}_horiz_gap_pct"] = round(100.0 * h_gap / total, 2)
            row[f"{sname}_ground_blocked_pct"] = round(100.0 * g_blk / total, 2)
        summary_by_height.append(row)

    return {
        "grid_x": grid_x,
        "grid_y": grid_y,
        "occupied_by_height": occupied_by_height,
        "in_cropbox_xy": in_cropbox_xy,
        "grids_by_height": grids_by_height,
        "pre_hits_by_height": pre_hits_by_height,
        "post_hits_by_height": post_hits_by_height,
        "summary_by_height": summary_by_height,
        "empty_floor_cropbox_stats": empty_filter_res["stats"],
        "raw_ray_hit_counts": {
            "total_rays": int(len(env_dists)),
            "trunk": int(np.sum(env_types == HitEntityType.ROBOT_TRUNK.value)),
            "leg": int(np.sum(env_types == HitEntityType.ROBOT_LEG.value)),
            "ground": int(np.sum(env_types == HitEntityType.GROUND.value)),
            "sky_none": int(np.sum(env_types == HitEntityType.NONE.value)),
            "in_min_range_blindzone": int(np.sum(raw_diag["in_min_range_blindzone"])),
        },
    }
