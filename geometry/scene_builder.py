"""MuJoCo scene assembler for Unitree B2 + floor/slope + industrial obstacles & glass."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import mujoco
import numpy as np
from lxml import etree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent.parent

# Exact B2 front guard cage pillar XY coordinates (base_link frame, m) audited from official base_link.obj
MEASURED_PILLAR_XYS = (
    (0.3779, 0.0650),
    (0.3779, -0.0652),
    (0.2855, 0.0353),
    (0.2855, -0.0354),
)
MEASURED_LIDAR_XY = (0.34218, 0.0)
MEASURED_RTK_STANDOFF_XYS = (
    (0.34218 + 0.036, 0.036),
    (0.34218 + 0.036, -0.036),
    (0.34218 - 0.036, 0.036),
    (0.34218 - 0.036, -0.036),
)


def _write_compact_obj_subset(
    out_path: Path,
    verts: np.ndarray,
    faces: List[List[Tuple[int, Optional[int], Optional[int]]]],
    vnorms: np.ndarray,
    header_comment: str,
) -> None:
    """Write a clean compacted OBJ containing only vertices & normals referenced by `faces`."""
    used_v = sorted({v_i for face in faces for v_i, _, _ in face})
    used_vn = sorted({vn_i for face in faces for _, _, vn_i in face if vn_i is not None})
    v_map = {old: new_i + 1 for new_i, old in enumerate(used_v)}
    vn_map = {old: new_i + 1 for new_i, old in enumerate(used_vn)}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        f.write(f"# {header_comment}\n")
        for idx in used_v:
            x, y, z = verts[idx - 1]
            f.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
        for idx in used_vn:
            nx, ny, nz = vnorms[idx - 1]
            f.write(f"vn {nx:.6f} {ny:.6f} {nz:.6f}\n")
        for face in faces:
            tokens = []
            for v_i, _vt_i, vn_i in face:
                nv = v_map[v_i]
                if vn_i is not None:
                    tokens.append(f"{nv}//{vn_map[vn_i]}")
                else:
                    tokens.append(f"{nv}")
            f.write("f " + " ".join(tokens) + "\n")


def ensure_measured_620_815_meshes(orig_obj: Path, out_dir: Path) -> Tuple[Path, Path]:
    """Derive trimmed body+pedestal OBJ and +31mm raised top guard lid OBJ from official base_link.obj."""
    body_obj = out_dir / "b2_base_link_trimmed_620.obj"
    lid_obj = out_dir / "b2_extended_guard_lid_745.obj"
    if (
        body_obj.exists()
        and lid_obj.exists()
        and body_obj.stat().st_mtime >= orig_obj.stat().st_mtime
        and lid_obj.stat().st_mtime >= orig_obj.stat().st_mtime
    ):
        return body_obj, lid_obj

    verts_list: List[List[float]] = []
    vnorms_list: List[List[float]] = []
    faces_raw: List[List[Tuple[int, Optional[int], Optional[int]]]] = []

    with orig_obj.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.split()
                verts_list.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith("vn "):
                parts = line.split()
                vnorms_list.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith("f "):
                face_items = []
                for tok in line.split()[1:]:
                    segs = tok.split("/")
                    vi = int(segs[0])
                    vni = int(segs[2]) if len(segs) >= 3 and segs[2] else None
                    face_items.append((vi, None, vni))
                faces_raw.append(face_items)

    verts = np.asarray(verts_list, dtype=np.float64)
    vnorms = np.asarray(vnorms_list, dtype=np.float64) if vnorms_list else np.zeros((0, 3), dtype=np.float64)

    r_lidar = np.hypot(verts[:, 0] - MEASURED_LIDAR_XY[0], verts[:, 1] - MEASURED_LIDAR_XY[1])
    in_cage = (verts[:, 0] > 0.24) & (r_lidar < 0.105)
    old_cage_upper = in_cage & (verts[:, 2] > 0.1425)
    old_lid_verts = in_cage & (verts[:, 2] >= 0.2130)

    body_faces = [fc for fc in faces_raw if not any(old_cage_upper[vi - 1] for vi, _, _ in fc)]
    lid_faces = [fc for fc in faces_raw if all(old_lid_verts[vi - 1] for vi, _, _ in fc)]

    _write_compact_obj_subset(
        body_obj,
        verts,
        body_faces,
        vnorms,
        "Unitree B2 base_link retaining lower pedestal (<=0.1425m) with 67mm stock cage upper part removed",
    )

    # Shift official top guard lid upward by +0.0310m (z_base: 0.2443 ~ 0.2735m -> 744.6 ~ 773.8mm at base_z=0.5003m)
    verts_lifted = verts.copy()
    verts_lifted[old_lid_verts, 2] += 0.0310
    _write_compact_obj_subset(
        lid_obj,
        verts_lifted,
        lid_faces,
        vnorms,
        "Unitree B2 top guard lid lifted +0.0310m to clear 100mm Helios 5515 inside 620-815mm real hardware",
    )
    return body_obj, lid_obj


FROZEN_BRACKET_MODES = ("none", "frozen_b8_us", "frozen_b8_t5")


def _append_base_box(
    base_body: etree._Element,
    name: str,
    pos: Tuple[float, float, float] | np.ndarray,
    half_size: Tuple[float, float, float],
    euler_xyz_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    rgba: str = "0.26 0.28 0.32 1",
    add_collision: bool = True,
) -> None:
    """Attach a rigid box geom (visual group=1 and optional collision group=3) to base_link."""
    rot = Rotation.from_euler("xyz", euler_xyz_deg, degrees=True)
    q = rot.as_quat()
    q_str = f"{q[3]:.7f} {q[0]:.7f} {q[1]:.7f} {q[2]:.7f}"
    p_str = f"{float(pos[0]):.5f} {float(pos[1]):.5f} {float(pos[2]):.5f}"
    s_str = f"{float(half_size[0]):.5f} {float(half_size[1]):.5f} {float(half_size[2]):.5f}"
    etree.SubElement(
        base_body,
        "geom",
        name=name,
        type="box",
        pos=p_str,
        quat=q_str,
        size=s_str,
        contype="0",
        conaffinity="0",
        group="1",
        density="0",
        rgba=rgba,
    )
    if add_collision:
        etree.SubElement(
            base_body,
            "geom",
            name=f"{name}_col",
            type="box",
            pos=p_str,
            quat=q_str,
            size=s_str,
            rgba=rgba,
            **{"class": "collision"},
        )


def _append_sensor_backing_pod(
    base_body: etree._Element,
    name: str,
    origin_xyz: Tuple[float, float, float],
    yaw_deg: float,
    pitch_up_deg: float,
    offset_back_m: float,
    half_size: Tuple[float, float, float],
    rgba: str = "0.24 0.26 0.30 1",
    add_collision: bool = True,
) -> None:
    """Place a mounting pod strictly behind (-X_s) a sensor optical/acoustic origin so 0 rays self-hit."""
    rot = Rotation.from_euler("ZYX", [yaw_deg, -pitch_up_deg, 0.0], degrees=True)
    rmat = rot.as_matrix()
    center = np.asarray(origin_xyz, dtype=np.float64) - float(offset_back_m) * rmat[:, 0]
    q = rot.as_quat()
    q_str = f"{q[3]:.7f} {q[0]:.7f} {q[1]:.7f} {q[2]:.7f}"
    p_str = f"{center[0]:.5f} {center[1]:.5f} {center[2]:.5f}"
    s_str = f"{float(half_size[0]):.5f} {float(half_size[1]):.5f} {float(half_size[2]):.5f}"
    etree.SubElement(
        base_body,
        "geom",
        name=name,
        type="box",
        pos=p_str,
        quat=q_str,
        size=s_str,
        contype="0",
        conaffinity="0",
        group="1",
        density="0",
        rgba=rgba,
    )
    if add_collision:
        etree.SubElement(
            base_body,
            "geom",
            name=f"{name}_col",
            type="box",
            pos=p_str,
            quat=q_str,
            size=s_str,
            rgba=rgba,
            **{"class": "collision"},
        )


def attach_sensor_brackets(base_body: etree._Element, mode: str) -> None:
    """Attach verified physical mounting brackets/shrouds for frozen B8-F1 A21 + T5 rear ToF."""
    if mode == "none":
        return
    if mode not in FROZEN_BRACKET_MODES:
        raise ValueError(f"Unsupported sensor_bracket_mode: {mode}")

    # 1. Rear double-layer stepped bracket anchored onto B2 rear upper ridge (x=[-0.428,-0.386], z=[0.0685,0.0725])
    #    Baseplate top z=+0.0725m stays below Helios -10 deg beam (+0.0746m at x=-0.435m) -> 0 blocked rays.
    _append_base_box(base_body, "rear_bk_deck_plate", (-0.407, 0.0, 0.0705), (0.021, 0.062, 0.0020), rgba="0.34 0.36 0.40 1")
    # Twin 3.6mm radial riser blades aligned along Helios rays (only ~1 ray/side on -10 deg channel = 0.032% rear)
    for sgn, tag in ((1.0, "L"), (-1.0, "R")):
        _append_base_box(
            base_body,
            f"rear_bk_riser_{tag}",
            (-0.412, sgn * 0.048, 0.077),
            (0.012, 0.0018, 0.0055),
            (0.0, 0.0, -sgn * 3.8),
            rgba="0.36 0.38 0.42 1",
        )
    # Upper RC1/RC2 cross-shelf tucked cleanly between Helios -10 deg (+0.075m) and -8 deg (+0.101m)
    _append_base_box(base_body, "rear_bk_upper_shelf", (-0.414, 0.0, 0.0825), (0.012, 0.060, 0.0020), rgba="0.36 0.38 0.42 1")
    _append_sensor_backing_pod(base_body, "rear_rc1_pod", (-0.435, 0.055, 0.088), 148.0, -5.0, 0.010, (0.007, 0.011, 0.008))
    _append_sensor_backing_pod(base_body, "rear_rc2_pod", (-0.435, -0.055, 0.088), -148.0, -5.0, 0.010, (0.007, 0.011, 0.008))

    # 2. Front / side / lower-rear flush angle wedges & bumper guards (eliminate unaligned adhesive risk)
    #    - F_C: +10 deg chin wedge bridging -33.5 deg lower front bevel
    _append_sensor_backing_pod(base_body, "fc_chin_wedge", (0.435, 0.0, -0.060), 0.0, 10.0, 0.008, (0.006, 0.013, 0.009))
    #    - FC1/FC2: hung vertically from Helios 620mm pedestal underside overhang (z=0.111m -> 0.078m)
    for sgn, tag in ((1.0, "L"), (-1.0, "R")):
        _append_base_box(base_body, f"fc_{tag}_hang_arm", (0.391, sgn * 0.070, 0.095), (0.006, 0.004, 0.017), rgba="0.30 0.32 0.36 1")
        _append_sensor_backing_pod(base_body, f"fc_{tag}_pod", (0.400, sgn * 0.081, 0.078), sgn * 52.0, -10.0, 0.009, (0.006, 0.011, 0.008))
    #    - W1/W2: -10 deg flat-waist wedges + fore/aft low-profile wall-scrape bumper ribs
    for sgn, tag in ((1.0, "L"), (-1.0, "R")):
        _append_sensor_backing_pod(base_body, f"w_{tag}_wedge", (-0.030, sgn * 0.158, 0.000), sgn * 90.0, -10.0, 0.008, (0.005, 0.013, 0.009))
        _append_base_box(base_body, f"w_{tag}_guard_fwd", (-0.005, sgn * 0.155, 0.000), (0.004, 0.008, 0.012), rgba="0.18 0.20 0.24 1")
        _append_base_box(base_body, f"w_{tag}_guard_aft", (-0.055, sgn * 0.155, 0.000), (0.004, 0.008, 0.012), rgba="0.18 0.20 0.24 1")
    #    - RB_C: flat rear flush bezel on vertical tail panel
    _append_sensor_backing_pod(base_body, "rbc_flat_bezel", (-0.427, 0.0, -0.060), 180.0, 0.0, 0.007, (0.005, 0.013, 0.009))

    # 3. Lower T5 TOFSense-M S angled pockets suspended below rear_bk_deck_plate (z_max <= +0.0725m -> 0 Helios hits)
    if mode == "frozen_b8_t5":
        _append_base_box(base_body, "rear_bk_tof_tie_L", (-0.422, 0.055, 0.068), (0.009, 0.009, 0.0025), rgba="0.34 0.36 0.40 1")
        _append_base_box(base_body, "rear_bk_tof_tie_R", (-0.422, -0.055, 0.068), (0.009, 0.009, 0.0025), rgba="0.34 0.36 0.40 1")
        _append_sensor_backing_pod(base_body, "rear_tof_rl_pod", (-0.435, -0.055, 0.065), 162.0, -40.0, 0.005, (0.0035, 0.016, 0.0032), rgba="0.28 0.30 0.34 1")
        _append_sensor_backing_pod(base_body, "rear_tof_rr_pod", (-0.435, 0.055, 0.065), 198.0, -40.0, 0.005, (0.0035, 0.016, 0.0032), rgba="0.28 0.30 0.34 1")


@dataclass
class ObstacleSpec:
    name: str
    shape: str  # "box" or "cylinder"
    pos_world: Tuple[float, float, float]
    size: Tuple[float, ...]  # box half-extents (hx, hy, hz) or cylinder (radius, half_length)
    rpy_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    is_glass: bool = False
    is_glass_frame: bool = False
    rgba: Tuple[float, float, float, float] = (0.55, 0.58, 0.62, 1.0)


class B2SceneBuilder:
    """Builds clean MuJoCo MjModel scenes around the official Unitree B2 MJCF."""

    def __init__(self, b2_mjcf_path: Path):
        self.b2_mjcf_path = Path(b2_mjcf_path).resolve()
        self.mesh_dir = (self.b2_mjcf_path.parent / "assets").resolve()

    def build_model(
        self,
        obstacles: Iterable[ObstacleSpec] = (),
        remove_stock_unitree_lidar: bool = True,
        cage_variant: str = "stock",  # "stock" or "measured_620_815"
        floor_slope_deg: Tuple[float, float] = (0.0, 0.0),  # (roll_deg, pitch_deg)
        save_xml_path: Optional[Path] = None,
        floor_segments: Optional[Iterable[ObstacleSpec]] = None,
        sensor_bracket_mode: str = "none",  # "none", "frozen_b8_us", "frozen_b8_t5"
    ) -> mujoco.MjModel:
        parser = etree.XMLParser(remove_blank_text=True)
        b2_tree = etree.parse(str(self.b2_mjcf_path), parser)
        b2_root = b2_tree.getroot()

        # Fix meshdir to absolute path
        compiler = b2_root.find("compiler")
        if compiler is not None:
            compiler.set("meshdir", str(self.mesh_dir))

        worldbody = b2_root.find("worldbody")
        assert worldbody is not None
        asset = b2_root.find("asset")
        if asset is None:
            asset = etree.SubElement(b2_root, "asset")

        base_body = worldbody.find("./body[@name='base_link']")

        if remove_stock_unitree_lidar and base_body is not None:
            for g in list(base_body.findall("geom")):
                if g.get("mesh") == "unitree_ladar" or (
                    g.get("type") == "cylinder" and "0.34218" in (g.get("pos") or "")
                ):
                    base_body.remove(g)

        if cage_variant == "measured_620_815":
            body_obj, lid_obj = ensure_measured_620_815_meshes(
                self.mesh_dir / "base_link.obj",
                ROOT / "results/generated_assets",
            )
            for me in asset.findall("mesh"):
                if me.get("name") == "base_link":
                    me.set("file", str(body_obj))
            etree.SubElement(asset, "mesh", name="extended_guard_lid", file=str(lid_obj))

            if base_body is not None:
                # 1. Extended upper aluminum guard lid (744.6 ~ 773.8mm world at base_z=0.5003m)
                etree.SubElement(
                    base_body,
                    "geom",
                    name="measured_extended_guard_lid",
                    type="mesh",
                    contype="0",
                    conaffinity="0",
                    group="1",
                    density="0",
                    rgba="0.72 0.72 0.74 1",
                    mesh="extended_guard_lid",
                )
                etree.SubElement(
                    base_body,
                    "geom",
                    name="measured_extended_guard_lid_col",
                    type="box",
                    pos="0.3444 0.0 0.2595",
                    size="0.074 0.078 0.014",
                    rgba="0.72 0.72 0.74 1",
                    **{"class": "collision"},
                )
                # 2. Four extended black anodized guard pillars spanning pedestal (628mm) -> upper lid (752mm)
                for idx, (px, py) in enumerate(MEASURED_PILLAR_XYS):
                    etree.SubElement(
                        base_body,
                        "geom",
                        name=f"measured_guard_pillar_{idx}",
                        type="cylinder",
                        pos=f"{px:.4f} {py:.4f} 0.1900",
                        size="0.0080 0.0620",
                        contype="0",
                        conaffinity="0",
                        group="1",
                        density="0",
                        rgba="0.14 0.14 0.16 1",
                    )
                    etree.SubElement(
                        base_body,
                        "geom",
                        name=f"measured_guard_pillar_{idx}_col",
                        type="cylinder",
                        pos=f"{px:.4f} {py:.4f} 0.1900",
                        size="0.0080 0.0620",
                        rgba="0.14 0.14 0.16 1",
                        **{"class": "collision"},
                    )
                # 3. Four silver RTK standoffs + RTK bracket plate top at z_base=0.3150m (815.3mm world)
                for idx, (sx, sy) in enumerate(MEASURED_RTK_STANDOFF_XYS):
                    etree.SubElement(
                        base_body,
                        "geom",
                        name=f"measured_rtk_standoff_{idx}",
                        type="cylinder",
                        pos=f"{sx:.5f} {sy:.5f} 0.2870",
                        size="0.0045 0.0190",
                        contype="0",
                        conaffinity="0",
                        group="1",
                        density="0",
                        rgba="0.78 0.78 0.80 1",
                    )
                    etree.SubElement(
                        base_body,
                        "geom",
                        name=f"measured_rtk_standoff_{idx}_col",
                        type="cylinder",
                        pos=f"{sx:.5f} {sy:.5f} 0.2870",
                        size="0.0045 0.0190",
                        rgba="0.78 0.78 0.80 1",
                        **{"class": "collision"},
                    )
                etree.SubElement(
                    base_body,
                    "geom",
                    name="measured_rtk_plate",
                    type="box",
                    pos="0.34218 0.0 0.3100",
                    size="0.0620 0.0620 0.0050",
                    contype="0",
                    conaffinity="0",
                    group="1",
                    density="0",
                    rgba="0.76 0.76 0.78 1",
                )
                etree.SubElement(
                    base_body,
                    "geom",
                    name="measured_rtk_plate_col",
                    type="box",
                    pos="0.34218 0.0 0.3100",
                    size="0.0620 0.0620 0.0050",
                    rgba="0.76 0.76 0.78 1",
                    **{"class": "collision"},
                )
                # 4. White RTK/GNSS dome (815.3 ~ 837.3mm) above RTK plate
                etree.SubElement(
                    base_body,
                    "geom",
                    name="measured_rtk_dome",
                    type="cylinder",
                    pos="0.34218 0.0 0.3260",
                    size="0.0440 0.0110",
                    contype="0",
                    conaffinity="0",
                    group="1",
                    density="0",
                    rgba="0.93 0.93 0.90 1",
                )
                etree.SubElement(
                    base_body,
                    "geom",
                    name="measured_rtk_dome_col",
                    type="cylinder",
                    pos="0.34218 0.0 0.3260",
                    size="0.0440 0.0110",
                    rgba="0.93 0.93 0.90 1",
                    **{"class": "collision"},
                )
        elif cage_variant != "stock":
            raise ValueError(f"Unsupported cage_variant: {cage_variant}")

        if base_body is not None and sensor_bracket_mode != "none":
            attach_sensor_brackets(base_body, sensor_bracket_mode)

        # Ensure asset block exists for floor texture/material (reuses `asset` from above)
        etree.SubElement(
            asset,
            "texture",
            type="2d",
            name="sim_groundplane",
            builtin="checker",
            mark="edge",
            rgb1="0.22 0.28 0.34",
            rgb2="0.14 0.19 0.24",
            markrgb="0.75 0.75 0.75",
            width="300",
            height="300",
        )
        etree.SubElement(
            asset,
            "material",
            name="sim_groundplane",
            texture="sim_groundplane",
            texuniform="true",
            texrepeat="5 5",
            reflectance="0.1",
        )

        # Add light & floor (group 0)
        etree.SubElement(worldbody, "light", pos="0 0 4.0", dir="0 0 -1", directional="true")
        if floor_segments is None:
            floor_rot = Rotation.from_euler("xy", [floor_slope_deg[0], floor_slope_deg[1]], degrees=True)
            fq_xyzw = floor_rot.as_quat()
            fq_wxyz = f"{fq_xyzw[3]:.8f} {fq_xyzw[0]:.8f} {fq_xyzw[1]:.8f} {fq_xyzw[2]:.8f}"
            etree.SubElement(
                worldbody,
                "geom",
                name="floor",
                type="plane",
                pos="0 0 0",
                quat=fq_wxyz,
                size="0 0 0.05",
                group="0",
                material="sim_groundplane",
            )
        else:
            for fseg in floor_segments:
                frot = Rotation.from_euler("xyz", fseg.rpy_deg, degrees=True)
                fq_xyzw = frot.as_quat()
                fq_wxyz = f"{fq_xyzw[3]:.8f} {fq_xyzw[0]:.8f} {fq_xyzw[1]:.8f} {fq_xyzw[2]:.8f}"
                fname = fseg.name if fseg.name.startswith("floor_") else f"floor_{fseg.name}"
                attrs = {
                    "name": fname,
                    "type": fseg.shape,
                    "pos": " ".join(f"{v:.6f}" for v in fseg.pos_world),
                    "quat": fq_wxyz,
                    "size": " ".join(f"{v:.6f}" for v in fseg.size),
                    "group": "0",
                    "rgba": " ".join(f"{c:.3f}" for c in fseg.rgba),
                }
                if fname == "floor_upper":
                    attrs["material"] = "sim_groundplane"
                etree.SubElement(worldbody, "geom", **attrs)

        # Inject static obstacles (group 4 = opaque/frame, group 5 = transparent glass)
        for obs in obstacles:
            rot = Rotation.from_euler("xyz", obs.rpy_deg, degrees=True)
            q_xyzw = rot.as_quat()
            q_wxyz = f"{q_xyzw[3]:.8f} {q_xyzw[0]:.8f} {q_xyzw[1]:.8f} {q_xyzw[2]:.8f}"
            pos_str = " ".join(f"{v:.6f}" for v in obs.pos_world)
            size_str = " ".join(f"{v:.6f}" for v in obs.size)
            if obs.is_glass:
                gname = obs.name if obs.name.startswith("glass_") else f"glass_{obs.name}"
                grp = "5"
                rgba = "0.55 0.85 0.95 0.32"
            elif obs.is_glass_frame:
                gname = obs.name if obs.name.startswith("glassframe_") else f"glassframe_{obs.name}"
                grp = "4"
                rgba = "0.25 0.25 0.28 1.0"
            else:
                gname = obs.name if obs.name.startswith("obs_") else f"obs_{obs.name}"
                grp = "4"
                rgba = " ".join(f"{c:.3f}" for c in obs.rgba)

            etree.SubElement(
                worldbody,
                "geom",
                name=gname,
                type=obs.shape,
                pos=pos_str,
                quat=q_wxyz,
                size=size_str,
                group=grp,
                rgba=rgba,
            )

        xml_str = etree.tostring(b2_root, pretty_print=True, encoding="unicode")
        if save_xml_path is not None:
            save_xml_path.parent.mkdir(parents=True, exist_ok=True)
            save_xml_path.write_text(xml_str)
            return mujoco.MjModel.from_xml_path(str(save_xml_path))
        return mujoco.MjModel.from_xml_string(xml_str)


def set_b2_pose(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    base_pos_world: Tuple[float, float, float] | np.ndarray,
    base_quat_wxyz: Tuple[float, float, float, float] | np.ndarray,
    leg_joints_12: Tuple[float, ...] | np.ndarray,
) -> None:
    """Set B2 free-base pose and 12 leg joint angles, then run mj_forward."""
    data.qpos[0:3] = base_pos_world
    data.qpos[3:7] = base_quat_wxyz
    data.qpos[7:19] = leg_joints_12
    mujoco.mj_forward(model, data)
