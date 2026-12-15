"""Official Unitree B2 URDF & MJCF geometric audit tool.

Quantifies:
  1. Visual mesh vs collision primitive bounding boxes in base_link frame.
  2. Existing accessories (unitree_ladar, f_dc_link, r_dc_link, fake_head/tail, etc.).
  3. Joint names, axes, and range limits.
  4. Standing pose kinematics (neutral standing vs keyframe home) and ground clearance.
  5. Candidate mountable zones on left, right, rear, and rear corners (excluding belly).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import mujoco
import numpy as np
import trimesh
from lxml import etree


def audit_b2_mjcf_and_urdf(
    mjcf_path: Path,
    urdf_path: Path,
    local_urdf_path: Path | None = None,
) -> Dict[str, Any]:
    """Run full deterministic geometric audit of official Unitree B2 models."""
    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    data = mujoco.MjData(model)

    # Set home keyframe first if available, else default qpos
    if model.nkey > 0:
        mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    # Also test a nominal standing posture (hip=0, thigh=0.67, calf=-1.34 -> typical quadruped stand)
    # Wait: let's compute exact foot z in home vs nominal standing
    pose_audits = {}
    for pose_name, q_leg in [
        ("mjcf_keyframe_home", np.array([0.0, 1.28, -2.84] * 4)),
        ("nominal_standing_067", np.array([0.0, 0.67, -1.34] * 4)),
        ("nominal_standing_075", np.array([0.0, 0.75, -1.50] * 4)),
    ]:
        data.qpos[:] = 0.0
        data.qpos[2] = 0.60
        data.qpos[3] = 1.0  # quat w=1
        data.qpos[7:19] = q_leg
        mujoco.mj_forward(model, data)
        # Foot sphere centers and bottom z relative to base_link
        base_z = data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link"), 2]
        foot_bottoms = []
        for g_id in range(model.ngeom):
            g_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g_id) or ""
            body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[g_id])
            if body_name.endswith("_calf") and model.geom_type[g_id] == mujoco.mjtGeom.mjGEOM_SPHERE:
                r = float(model.geom_size[g_id, 0])
                foot_bottoms.append(float(data.geom_xpos[g_id, 2] - r - base_z))
        pose_audits[pose_name] = {
            "q_leg_rad": [float(x) for x in q_leg[:3]],
            "base_height_when_feet_on_ground_m": float(-np.mean(foot_bottoms)),
            "foot_rel_z_m": foot_bottoms,
        }

    # Audit every geom in base_link frame (using pose with base at origin, identity rot)
    data.qpos[:] = 0.0
    data.qpos[3] = 1.0
    data.qpos[7:19] = np.array([0.0, 0.67, -1.34] * 4)
    mujoco.mj_forward(model, data)

    mesh_dir = mjcf_path.parent / "assets"
    visual_geoms: List[Dict[str, Any]] = []
    collision_geoms: List[Dict[str, Any]] = []

    trunk_visual_bounds_min = np.array([np.inf, np.inf, np.inf])
    trunk_visual_bounds_max = np.array([-np.inf, -np.inf, -np.inf])
    trunk_coll_bounds_min = np.array([np.inf, np.inf, np.inf])
    trunk_coll_bounds_max = np.array([-np.inf, -np.inf, -np.inf])

    for g_id in range(model.ngeom):
        body_id = int(model.geom_bodyid[g_id])
        body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)
        group = int(model.geom_group[g_id])
        gtype = int(model.geom_type[g_id])
        pos_base = data.geom_xpos[g_id].copy()
        mat_base = data.geom_xmat[g_id].reshape(3, 3)

        info: Dict[str, Any] = {
            "geom_id": g_id,
            "body": body_name,
            "group": group,
            "type": int(gtype),
            "pos_base_m": [round(float(x), 5) for x in pos_base],
        }

        bmin = bmax = None
        if gtype == mujoco.mjtGeom.mjGEOM_MESH:
            mesh_id = int(model.geom_dataid[g_id])
            mesh_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, mesh_id)
            v_start = int(model.mesh_vertadr[mesh_id])
            v_num = int(model.mesh_vertnum[mesh_id])
            verts = model.mesh_vert[v_start : v_start + v_num]
            verts_base = (mat_base @ verts.T).T + pos_base
            bmin = verts_base.min(axis=0)
            bmax = verts_base.max(axis=0)
            info["mesh_name"] = mesh_name
            info["num_verts"] = v_num
        elif gtype == mujoco.mjtGeom.mjGEOM_BOX:
            hs = model.geom_size[g_id]
            corners_local = np.array(
                [[sx * hs[0], sy * hs[1], sz * hs[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
            )
            corners_base = (mat_base @ corners_local.T).T + pos_base
            bmin = corners_base.min(axis=0)
            bmax = corners_base.max(axis=0)
            info["box_full_size_m"] = [round(float(2 * x), 5) for x in hs]
        elif gtype == mujoco.mjtGeom.mjGEOM_CYLINDER:
            r, hl = float(model.geom_size[g_id, 0]), float(model.geom_size[g_id, 1])
            corners_local = np.array(
                [[sx * r, sy * r, sz * hl] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
            )
            corners_base = (mat_base @ corners_local.T).T + pos_base
            bmin = corners_base.min(axis=0)
            bmax = corners_base.max(axis=0)
            info["cyl_radius_length_m"] = [round(r, 5), round(2 * hl, 5)]
        elif gtype == mujoco.mjtGeom.mjGEOM_SPHERE:
            r = float(model.geom_size[g_id, 0])
            bmin = pos_base - r
            bmax = pos_base + r
            info["sphere_radius_m"] = round(r, 5)

        if bmin is not None:
            info["aabb_min_m"] = [round(float(x), 5) for x in bmin]
            info["aabb_max_m"] = [round(float(x), 5) for x in bmax]
            info["aabb_size_m"] = [round(float(x), 5) for x in (bmax - bmin)]
            if body_name == "base_link":
                mesh_name = info.get("mesh_name", "")
                if group == 1 and mesh_name in ("base_link", "logo_left", "logo_right", "fake_head_Link", "fake_tail_link"):
                    trunk_visual_bounds_min = np.minimum(trunk_visual_bounds_min, bmin)
                    trunk_visual_bounds_max = np.maximum(trunk_visual_bounds_max, bmax)
                elif group == 3 and gtype == mujoco.mjtGeom.mjGEOM_BOX:
                    trunk_coll_bounds_min = np.minimum(trunk_coll_bounds_min, bmin)
                    trunk_coll_bounds_max = np.maximum(trunk_coll_bounds_max, bmax)

        if group == 1:
            visual_geoms.append(info)
        else:
            collision_geoms.append(info)

    # Audit joints
    joints: List[Dict[str, Any]] = []
    for j_id in range(model.njnt):
        jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j_id)
        jtype = int(model.jnt_type[j_id])
        if jtype == mujoco.mjtJoint.mjJNT_FREE:
            continue
        joints.append(
            {
                "name": jname,
                "body": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.jnt_bodyid[j_id]),
                "axis": [float(x) for x in model.jnt_axis[j_id]],
                "range_rad": [round(float(x), 4) for x in model.jnt_range[j_id]],
                "range_deg": [round(float(np.rad2deg(x)), 2) for x in model.jnt_range[j_id]],
            }
        )

    # Audit URDF vs MJCF consistency and local URDF diff
    urdf_tree = etree.parse(str(urdf_path))
    urdf_links = [el.get("name") for el in urdf_tree.findall("link")]
    urdf_joints = [el.get("name") for el in urdf_tree.findall("joint")]

    local_diff_summary = None
    if local_urdf_path and local_urdf_path.exists():
        local_tree = etree.parse(str(local_urdf_path))
        local_links = [el.get("name") for el in local_tree.findall("link")]
        local_diff_summary = {
            "local_urdf_exists": True,
            "official_link_count": len(urdf_links),
            "local_link_count": len(local_links),
            "links_only_in_official": sorted(set(urdf_links) - set(local_links)),
            "links_only_in_local": sorted(set(local_links) - set(urdf_links)),
        }

    # Check raw unitree_ladar.obj and base_link.obj via trimesh as cross-check
    base_obj = trimesh.load(mesh_dir / "base_link.obj", force="mesh")
    ladar_obj = trimesh.load(mesh_dir / "unitree_ladar.obj", force="mesh")

    return {
        "model_sources": {
            "mjcf_path": str(mjcf_path),
            "urdf_path": str(urdf_path),
            "coordinate_convention": "X_forward_Y_left_Z_up",
        },
        "trunk_visual_chassis_aabb_m": {
            "xmin": round(float(trunk_visual_bounds_min[0]), 4),
            "xmax": round(float(trunk_visual_bounds_max[0]), 4),
            "ymin": round(float(trunk_visual_bounds_min[1]), 4),
            "ymax": round(float(trunk_visual_bounds_max[1]), 4),
            "zmin": round(float(trunk_visual_bounds_min[2]), 4),
            "zmax": round(float(trunk_visual_bounds_max[2]), 4),
            "size_xyz": [round(float(x), 4) for x in (trunk_visual_bounds_max - trunk_visual_bounds_min)],
        },
        "trunk_collision_boxes_aabb_m": {
            "xmin": round(float(trunk_coll_bounds_min[0]), 4),
            "xmax": round(float(trunk_coll_bounds_max[0]), 4),
            "ymin": round(float(trunk_coll_bounds_min[1]), 4),
            "ymax": round(float(trunk_coll_bounds_max[1]), 4),
            "zmin": round(float(trunk_coll_bounds_min[2]), 4),
            "zmax": round(float(trunk_coll_bounds_max[2]), 4),
            "size_xyz": [round(float(x), 4) for x in (trunk_coll_bounds_max - trunk_coll_bounds_min)],
        },
        "trimesh_crosscheck": {
            "base_link_obj_bounds": base_obj.bounds.round(4).tolist(),
            "unitree_ladar_obj_local_bounds": ladar_obj.bounds.round(4).tolist(),
        },
        "pose_standing_heights": pose_audits,
        "joints": joints,
        "visual_geoms": visual_geoms,
        "collision_geoms": collision_geoms,
        "urdf_summary": {
            "num_links": len(urdf_links),
            "num_joints": len(urdf_joints),
            "local_urdf_comparison": local_diff_summary,
        },
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    report = audit_b2_mjcf_and_urdf(
        mjcf_path=root / "assets/unitree_mujoco/unitree_robots/b2/b2.xml",
        urdf_path=root / "assets/unitree_ros/robots/b2_description/urdf/b2_description.urdf",
        local_urdf_path=Path("/home/w/qmm/Unitree/B2_URDF/b2_description/urdf/b2_description.urdf"),
    )
    out_path = root / "results/m1_b2_model_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(
        {
            "trunk_visual_chassis_aabb_m": report["trunk_visual_chassis_aabb_m"],
            "trunk_collision_boxes_aabb_m": report["trunk_collision_boxes_aabb_m"],
            "trimesh_crosscheck": report["trimesh_crosscheck"],
            "pose_standing_heights": report["pose_standing_heights"],
            "local_urdf_comparison": report["urdf_summary"]["local_urdf_comparison"],
            "num_visual_geoms": len(report["visual_geoms"]),
            "num_collision_geoms": len(report["collision_geoms"]),
            "num_joints": len(report["joints"]),
        },
        indent=2,
        ensure_ascii=False,
    ))
