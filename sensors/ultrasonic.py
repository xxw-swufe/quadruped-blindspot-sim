"""Conical and elliptical-cone ultrasonic sensor model with strict information isolation.

IMPORTANT:
  - Ray cones are geometric approximations ONLY, not full acoustic wave physics.
  - Safety and navigation layers ONLY receive `UltrasonicObservation`
    (sensor_id, timestamp_s, range_m, min_range_m, max_range_m, valid, status).
  - Full per-ray hit coordinates, normals, and entity labels stay strictly inside
    `UltrasonicDiagnostics` for offline analysis and visualization.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from sensors.datatypes import (
    HitEntityType,
    UltrasonicDiagnostics,
    UltrasonicObservation,
    UltrasonicStatus,
)


class EchoMode(str, Enum):
    NEAREST_VALID = "NEAREST_VALID"
    STRONGEST_ECHO = "STRONGEST_ECHO"
    CONSERVATIVE_FAULT = "CONSERVATIVE_FAULT"


class GroundEchoModel(str, Enum):
    IDEAL_GEOMETRIC = "IDEAL_GEOMETRIC"
    SPECULAR_ANGLE_GATED = "SPECULAR_ANGLE_GATED"


@dataclass
class UltrasonicConfig:
    sensor_id: str
    model_name: str
    mount_xyz_m: np.ndarray        # [x, y, z] in base_link
    yaw_deg: float                 # +CCW around +Z (0=fwd, 90=left, -90=right, 180=rear)
    pitch_up_deg: float            # >0 tilts beam UPWARD, <0 tilts beam DOWNWARD
    roll_deg: float                # rotation around sensor bore axis (+X_s): 90 swaps H/V FOV
    h_fov_deg: float               # full horizontal beam angle before roll
    v_fov_deg: float               # full vertical beam angle before roll
    min_range_m: float
    max_range_m: float
    sample_period_s: float = 0.050
    output_delay_s: float = 0.012
    range_noise_std_m: float = 0.004
    dropout_prob: float = 0.0
    echo_mode: EchoMode = EchoMode.NEAREST_VALID
    ground_echo_model: GroundEchoModel = GroundEchoModel.SPECULAR_ANGLE_GATED
    ground_max_incidence_deg: float = 55.0
    trigger_group: int = 0
    num_rays: int = 169
    glass_max_incidence_deg: float = 25.0  # used in Task 7 glass reflection scenarios
    glass_reflectivity: float = 0.80


def build_elliptical_cone_rays(h_fov_deg: float, v_fov_deg: float, num_rays: int = 169) -> Tuple[np.ndarray, np.ndarray]:
    """Generate unit ray directions and normalized radial offsets inside an elliptical cone.

    Uses deterministic Fibonacci sunflower sampling on the unit disk mapped into
    (tan(h_fov/2)*u, tan(v_fov/2)*v, x=1) so concentric coverage is uniform without ring gaps.
    Returns:
      dirs_sensor: (R, 3) unit vectors in sensor frame (+X forward, +Y left, +Z up)
      radial_norm: (R,) normalized off-axis radius in [0, 1] for beam taper weighting
    """
    n = max(1, int(num_rays))
    idx = np.arange(n, dtype=np.float64)
    # Include exact center ray at idx=0
    r = np.sqrt(idx / max(1.0, n - 0.5))
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    theta = idx * golden_angle
    u = r * np.cos(theta)
    v = r * np.sin(theta)

    tan_h = np.tan(np.deg2rad(0.5 * h_fov_deg))
    tan_v = np.tan(np.deg2rad(0.5 * v_fov_deg))

    dirs = np.stack([np.ones(n), tan_h * u, tan_v * v], axis=-1)
    norms = np.linalg.norm(dirs, axis=1, keepdims=True)
    dirs = dirs / norms
    return dirs, r


class UltrasonicSensor:
    """Multi-ray 3D volumetric cone ultrasonic sensor with 3 echo modes and strict output isolation."""

    def __init__(self, cfg: UltrasonicConfig, rng_seed: int = 42):
        self.cfg = cfg
        self.rng = np.random.default_rng(rng_seed)

        # R_base_sensor: roll around +X_s, then pitch_up around -Y (so pitch_up>0 tilts +Z up), then yaw around +Z
        r_roll = Rotation.from_euler("x", cfg.roll_deg, degrees=True)
        r_pitch = Rotation.from_euler("y", -cfg.pitch_up_deg, degrees=True)
        r_yaw = Rotation.from_euler("z", cfg.yaw_deg, degrees=True)
        self.R_base_sensor = (r_yaw * r_pitch * r_roll).as_matrix()
        self.t_base_sensor = np.asarray(cfg.mount_xyz_m, dtype=np.float64)

        self.dirs_sensor, self.radial_norm = build_elliptical_cone_rays(
            cfg.h_fov_deg, cfg.v_fov_deg, cfg.num_rays
        )
        self.dirs_base = (self.R_base_sensor @ self.dirs_sensor.T).T
        self.bore_dir_base = self.R_base_sensor[:, 0]

    @property
    def effective_hv_fov_deg(self) -> Tuple[float, float]:
        """Effective (horizontal, vertical) beam angles after probe axial roll (for 0/90 deg check)."""
        # Project each ray individually onto sensor post-roll horizontal/vertical planes
        r_roll = Rotation.from_euler("x", self.cfg.roll_deg, degrees=True).as_matrix()
        dirs_rolled = (r_roll @ self.dirs_sensor.T).T
        h_ang = np.arctan2(dirs_rolled[:, 1], dirs_rolled[:, 0])
        v_ang = np.arctan2(dirs_rolled[:, 2], dirs_rolled[:, 0])
        h_span = float(np.rad2deg(h_ang.max() - h_ang.min()))
        v_span = float(np.rad2deg(v_ang.max() - v_ang.min()))
        return h_span, v_span

    def measure(
        self,
        raycaster,
        base_pos_world: np.ndarray,
        base_quat_wxyz: np.ndarray,
        timestamp_s: float = 0.0,
        add_noise: bool = False,
        glass_echo_enabled: bool = True,
    ) -> Tuple[UltrasonicObservation, UltrasonicDiagnostics]:
        """Cast volumetric cone rays (including robot self) and synthesize scalar observation."""
        R_world_base = Rotation.from_quat(
            [base_quat_wxyz[1], base_quat_wxyz[2], base_quat_wxyz[3], base_quat_wxyz[0]]
        ).as_matrix()

        origin_world = base_pos_world + R_world_base @ self.t_base_sensor
        dirs_world = (R_world_base @ self.dirs_base.T).T

        raw = raycaster.cast_rays(origin_world, dirs_world, cutoff_m=self.cfg.max_range_m)
        dists = raw["distances_m"]
        types = raw["hit_types"]
        bodies = raw["hit_body_names"]
        normals = raw["normals_world"]

        # Incidence angle between incoming ray (-dir) and surface normal
        cos_inc = np.abs(np.sum(-dirs_world * normals, axis=1))
        cos_inc = np.clip(cos_inc, 0.0, 1.0)
        inc_rad = np.arccos(cos_inc)
        inc_deg = np.rad2deg(inc_rad)

        hit_xyz = np.where(
            (dists >= 0.0)[:, None],
            origin_world[None, :] + np.maximum(dists, 0.0)[:, None] * dirs_world,
            np.nan,
        )

        # Attribution statistics across all cone rays
        n_rays = len(dists)
        is_trunk = types == HitEntityType.ROBOT_TRUNK.value
        is_leg = types == HitEntityType.ROBOT_LEG.value
        is_self = is_trunk | is_leg
        is_ground = types == HitEntityType.GROUND.value
        is_obs = (types == HitEntityType.OBSTACLE.value) | (types == HitEntityType.GLASS_FRAME.value)
        is_glass = types == HitEntityType.GLASS.value

        # Determine which hits actually generate candidate acoustic echoes
        in_range = (dists >= self.cfg.min_range_m) & (dists <= self.cfg.max_range_m) & (types != HitEntityType.NONE.value)
        candidate = in_range.copy()

        # Ground reflection gating (Section 14: distinguish ideal geometric hits vs effective echoes)
        if self.cfg.ground_echo_model == GroundEchoModel.SPECULAR_ANGLE_GATED:
            ground_effective = inc_deg <= self.cfg.ground_max_incidence_deg
            candidate = candidate & ((~is_ground) | ground_effective)

        # Glass reflection gating (Section 17)
        if not glass_echo_enabled:
            candidate = candidate & (~is_glass)
        else:
            glass_effective = inc_deg <= self.cfg.glass_max_incidence_deg
            candidate = candidate & ((~is_glass) | glass_effective)

        # Beam center taper & assumed echo strength
        beam_weight = np.exp(-1.5 * (self.radial_norm ** 2))
        mat_refl = np.ones(n_rays, dtype=np.float64)
        mat_refl[is_trunk] = 0.85
        mat_refl[is_leg] = 0.75
        mat_refl[is_ground] = 0.45
        mat_refl[is_glass] = self.cfg.glass_reflectivity
        strength = mat_refl * (cos_inc ** 1.5) * beam_weight / ((np.maximum(dists, 0.05) + 0.10) ** 1.2)
        strength[~candidate] = 0.0

        chosen_idx = -1
        status = UltrasonicStatus.OUT_OF_RANGE
        valid = False
        out_range = np.inf

        cand_indices = np.flatnonzero(candidate)
        if self.cfg.dropout_prob > 0.0 and self.rng.random() < self.cfg.dropout_prob:
            cand_indices = np.zeros((0,), dtype=int)
            status = UltrasonicStatus.DROPOUT

        if len(cand_indices) > 0:
            if self.cfg.echo_mode == EchoMode.NEAREST_VALID:
                chosen_idx = int(cand_indices[np.argmin(dists[cand_indices])])
                out_range = float(dists[chosen_idx])
                valid = True
                status = UltrasonicStatus.OK

            elif self.cfg.echo_mode == EchoMode.STRONGEST_ECHO:
                strong_cands = cand_indices[strength[cand_indices] >= 0.05]
                if len(strong_cands) > 0:
                    chosen_idx = int(strong_cands[np.argmax(strength[strong_cands])])
                    out_range = float(dists[chosen_idx])
                    valid = True
                    status = UltrasonicStatus.OK
                else:
                    status = UltrasonicStatus.OUT_OF_RANGE

            elif self.cfg.echo_mode == EchoMode.CONSERVATIVE_FAULT:
                self_ratio = float(np.sum(is_self)) / max(1, n_rays)
                nearest_idx = int(cand_indices[np.argmin(dists[cand_indices])])
                # If high self-occlusion or weak oblique multipath risk -> conservative abnormal behavior
                if self_ratio >= 0.35 or is_self[nearest_idx]:
                    if is_self[nearest_idx]:
                        chosen_idx = nearest_idx
                        out_range = float(dists[chosen_idx])
                        valid = True
                        status = UltrasonicStatus.SUSPECT_SELF_ECHO
                    else:
                        valid = False
                        out_range = np.inf
                        status = UltrasonicStatus.DROPOUT
                elif inc_deg[nearest_idx] > 55.0 and len(cand_indices) > 1:
                    # Simulate multipath/weak echo either dropping out or returning a longer secondary bounce
                    if self.rng.random() < 0.5:
                        valid = False
                        out_range = np.inf
                        status = UltrasonicStatus.MULTIPATH_SUSPECT
                    else:
                        chosen_idx = int(cand_indices[np.argmax(strength[cand_indices])])
                        out_range = float(dists[chosen_idx])
                        valid = True
                        status = UltrasonicStatus.MULTIPATH_SUSPECT
                else:
                    chosen_idx = nearest_idx
                    out_range = float(dists[chosen_idx])
                    valid = True
                    status = UltrasonicStatus.OK

        if valid and add_noise and self.cfg.range_noise_std_m > 0.0:
            out_range = float(
                np.clip(
                    out_range + self.rng.normal(0.0, self.cfg.range_noise_std_m),
                    self.cfg.min_range_m,
                    self.cfg.max_range_m,
                )
            )

        obs = UltrasonicObservation(
            sensor_id=self.cfg.sensor_id,
            timestamp_s=float(timestamp_s + self.cfg.output_delay_s),
            range_m=out_range,
            min_range_m=self.cfg.min_range_m,
            max_range_m=self.cfg.max_range_m,
            valid=valid,
            status=status,
        )
        diag = UltrasonicDiagnostics(
            sensor_id=self.cfg.sensor_id,
            timestamp_s=float(timestamp_s),
            echo_mode=self.cfg.echo_mode.value,
            ray_hit_types=types,
            ray_hit_body_names=bodies,
            ray_distances_m=dists,
            ray_hit_xyz_world=hit_xyz,
            ray_normals_world=normals,
            ray_incidence_rad=inc_rad,
            self_hit_ratio=float(np.sum(is_self) / max(1, n_rays)),
            leg_hit_ratio=float(np.sum(is_leg) / max(1, n_rays)),
            ground_hit_ratio=float(np.sum(is_ground) / max(1, n_rays)),
            obstacle_hit_ratio=float(np.sum(is_obs) / max(1, n_rays)),
            glass_hit_ratio=float(np.sum(is_glass) / max(1, n_rays)),
            chosen_ray_index=chosen_idx,
        )
        return obs, diag
