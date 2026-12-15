"""Strict 4-step MuJoCo raycaster that NEVER bypasses robot self-geometry.

Uses exact per-ray `mujoco.mj_ray` with surface normals instead of `mj_multiRay`,
avoiding MuJoCo 4.1.0 `mj_multiRay` BVH miss defects on `FL_thigh`/`FR_thigh` meshes.
"""

from __future__ import annotations

from typing import Dict

import mujoco
import numpy as np

from sensors.datatypes import HitEntityType


class SceneRaycaster:
    """Wraps exact per-ray mujoco.mj_ray with semantic hit attribution.

    Geom group convention (set by B2SceneBuilder):
      - group 0: ground / floor
      - group 1: robot visual meshes (accurate shell & leg shrouds)
      - group 3: robot collision primitives (boxes/cylinders/spheres)
      - group 4: opaque external obstacles and glass frames
      - group 5: transparent glass panels
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        mesh_mode: str = "visual",
        include_glass: bool = True,
    ):
        self.model = model
        self.data = data
        if mesh_mode not in ("visual", "collision"):
            raise ValueError(f"Unsupported mesh_mode: {mesh_mode}")
        self.mesh_mode = mesh_mode
        self.include_glass = include_glass

        self._geom_entity_type: list[str] = []
        self._geom_body_name: list[str] = []
        self._build_lookup_tables()

    def _build_lookup_tables(self) -> None:
        self._geom_entity_type.clear()
        self._geom_body_name.clear()
        for g_id in range(self.model.ngeom):
            gname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g_id) or f"geom_{g_id}"
            b_id = int(self.model.geom_bodyid[g_id])
            bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, b_id) or "world"

            if gname == "floor" or gname.startswith("floor_"):
                etype = HitEntityType.GROUND.value
            elif bname == "base_link":
                etype = HitEntityType.ROBOT_TRUNK.value
            elif any(bname.startswith(prefix) for prefix in ("FL_", "FR_", "RL_", "RR_")):
                etype = HitEntityType.ROBOT_LEG.value
            elif gname.startswith("glass_"):
                etype = HitEntityType.GLASS.value
            elif gname.startswith("glassframe_"):
                etype = HitEntityType.GLASS_FRAME.value
            elif gname.startswith("obs_"):
                etype = HitEntityType.OBSTACLE.value
            else:
                etype = HitEntityType.OBSTACLE.value

            self._geom_entity_type.append(etype)
            self._geom_body_name.append(bname if bname != "world" else gname)

        self._entity_arr = np.asarray(self._geom_entity_type, dtype=object)
        self._body_arr = np.asarray(self._geom_body_name, dtype=object)

    def _make_geomgroup(self, include_glass_override: bool | None = None) -> np.ndarray:
        grp = np.zeros(6, dtype=np.uint8)
        grp[0] = 1  # floor
        if self.mesh_mode == "visual":
            grp[1] = 1
        else:
            grp[3] = 1
        grp[4] = 1  # opaque obstacles & frames
        inc_glass = self.include_glass if include_glass_override is None else include_glass_override
        grp[5] = 1 if inc_glass else 0
        return grp

    def _empty_result(self) -> Dict[str, np.ndarray]:
        return {
            "distances_m": np.zeros((0,), dtype=np.float64),
            "geom_ids": np.zeros((0,), dtype=np.int32),
            "normals_world": np.zeros((0, 3), dtype=np.float64),
            "hit_types": np.zeros((0,), dtype=object),
            "hit_body_names": np.zeros((0,), dtype=object),
        }

    def _run_mj_ray_batch(
        self,
        origins_world: np.ndarray,
        dirs_world: np.ndarray,
        shared_origin: bool,
        cutoff_m: float,
        include_glass_override: bool | None = None,
    ) -> Dict[str, np.ndarray]:
        """Cast rays via exact `mujoco.mj_ray` (avoids mj_multiRay 4.1.0 mesh miss defects)."""
        n_rays = len(dirs_world)
        if n_rays == 0:
            return self._empty_result()

        vec = np.asarray(dirs_world, dtype=np.float64)
        norms = np.linalg.norm(vec, axis=1, keepdims=True)
        vec = np.ascontiguousarray(vec / np.maximum(norms, 1e-12), dtype=np.float64)
        orig = np.ascontiguousarray(origins_world, dtype=np.float64)

        geomid = np.full(n_rays, -1, dtype=np.int32)
        dist = np.full(n_rays, -1.0, dtype=np.float64)
        normal = np.zeros((n_rays, 3), dtype=np.float64)
        grp = self._make_geomgroup(include_glass_override)

        cf = float(cutoff_m)
        m, d = self.model, self.data
        mj_ray = mujoco.mj_ray
        g_tmp = np.array([-1], dtype=np.int32)
        n_tmp = np.zeros(3, dtype=np.float64)
        pnt_single = orig if shared_origin else None

        for k in range(n_rays):
            pnt = pnt_single if shared_origin else orig[k]
            d_val = mj_ray(m, d, pnt, vec[k], grp, True, -1, g_tmp, n_tmp)
            if 0.0 <= d_val <= cf and g_tmp[0] >= 0:
                dist[k] = d_val
                geomid[k] = int(g_tmp[0])
                normal[k] = n_tmp

        hit_mask = geomid >= 0
        hit_types = np.full(n_rays, HitEntityType.NONE.value, dtype=object)
        hit_bodies = np.full(n_rays, "NONE", dtype=object)
        hit_types[hit_mask] = self._entity_arr[geomid[hit_mask]]
        hit_bodies[hit_mask] = self._body_arr[geomid[hit_mask]]

        return {
            "distances_m": dist,
            "geom_ids": geomid,
            "normals_world": normal,
            "hit_types": hit_types,
            "hit_body_names": hit_bodies,
        }

    def cast_rays(
        self,
        origin_world: np.ndarray,
        dirs_world: np.ndarray,
        cutoff_m: float = 150.0,
        include_glass_override: bool | None = None,
    ) -> Dict[str, np.ndarray]:
        """Cast N unit rays from a single origin in world frame.

        CRITICAL: bodyexclude=-1 and flg_static=True so robot self-geoms
        are ALWAYS included in first-hit physical intersection!
        """
        pnt = np.ascontiguousarray(np.asarray(origin_world, dtype=np.float64).reshape(3))
        return self._run_mj_ray_batch(pnt, dirs_world, shared_origin=True, cutoff_m=cutoff_m, include_glass_override=include_glass_override)

    def cast_rays_grouped_origins(
        self,
        origins_world: np.ndarray,
        dirs_world: np.ndarray,
        group_size: int = 32,
        cutoff_m: float = 150.0,
        include_glass_override: bool | None = None,
    ) -> Dict[str, np.ndarray]:
        """Cast rays in blocks of `group_size` sharing each azimuth's emission origin.

        Used for spinning LiDARs with radial emission offset R (e.g. Helios 5515 RX=0.03498m).
        """
        n_rays = len(dirs_world)
        if n_rays == 0:
            return self._empty_result()
        if n_rays % group_size != 0:
            raise ValueError(f"n_rays ({n_rays}) must be divisible by group_size ({group_size})")
        return self._run_mj_ray_batch(
            origins_world,
            dirs_world,
            shared_origin=False,
            cutoff_m=cutoff_m,
            include_glass_override=include_glass_override,
        )
