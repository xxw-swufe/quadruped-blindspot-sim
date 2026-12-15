"""RoboSense Helios 5515 (H32F70) 32-channel non-uniform 3D LiDAR simulation model.

Includes the official RoboSense radial emission offset RX = 0.03498 m per azimuth
(Helios32.pdf p.11; rs_driver decoder_RSHELIOS.hpp#L139, L277-279):
  x = r * cos(el) * cos(az) + R * cos(az)
  y = r * cos(el) * sin(az) + R * sin(az)
  z = r * sin(el)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from sensors.datatypes import HitEntityType, PointCloudData


@dataclass
class Helios5515Config:
    vertical_angles_deg: np.ndarray
    min_range_m: float
    max_range_m: float
    scan_freq_hz: float
    mount_xyz_m: np.ndarray
    mount_rpy_deg: np.ndarray
    optical_origin_offset_m: np.ndarray
    radial_emission_offset_m: float = 0.03498
    calibration_source: str = "ASSUMED_CANDIDATE"
    azimuth_step_deg: float = 0.2  # 10Hz full density: 576,000 / 32 / 10 = 1800 steps -> 0.2 deg

    @classmethod
    def from_yaml_dict(
        cls,
        cfg: dict,
        extrinsic_name: str = "assumed_b2_top_of_front_mount",
        azimuth_step_deg: Optional[float] = None,
        radial_offset_override_m: Optional[float] = None,
    ) -> "Helios5515Config":
        s = cfg["sensor"]
        ext = cfg["extrinsics"][extrinsic_name]
        v_angles = np.asarray(s["vertical_angles_deg"], dtype=np.float64)
        if len(v_angles) != 32:
            raise ValueError(f"Helios 5515 must have 32 channels, got {len(v_angles)}")
        rad_off = (
            float(radial_offset_override_m)
            if radial_offset_override_m is not None
            else float(s.get("radial_emission_offset_m", 0.03498))
        )
        return cls(
            vertical_angles_deg=v_angles,
            min_range_m=float(s["min_range_m"]),
            max_range_m=float(s["max_range_m"]),
            scan_freq_hz=float(s["default_scan_freq_hz"]),
            mount_xyz_m=np.asarray(ext["mount_xyz_m"], dtype=np.float64),
            mount_rpy_deg=np.asarray(ext["mount_rpy_deg"], dtype=np.float64),
            optical_origin_offset_m=np.asarray(
                ext.get("optical_origin_offset_m", s["optical_origin_from_base_m"]),
                dtype=np.float64,
            ),
            radial_emission_offset_m=rad_off,
            calibration_source=str(ext.get("calibration_source", "ASSUMED_CANDIDATE")),
            azimuth_step_deg=float(
                azimuth_step_deg
                if azimuth_step_deg is not None
                else s.get("horizontal_resolution_deg_at_10hz", 0.2)
            ),
        )


class Helios5515Sensor:
    """Discrete 32-channel non-uniform spinning 3D LiDAR model with radial emission geometry."""

    def __init__(self, config: Helios5515Config):
        self.cfg = config
        self._verify_nonuniform_angles()

        # Sensor mount transform in base_link
        self.R_base_mount = Rotation.from_euler("xyz", self.cfg.mount_rpy_deg, degrees=True).as_matrix()
        self.t_base_mount = self.cfg.mount_xyz_m.copy()

        # Nominal coordinate origin in base_link (63.5mm above base)
        self.optical_origin_base = self.t_base_mount + self.R_base_mount @ self.cfg.optical_origin_offset_m
        self.R_base_sensor = self.R_base_mount

        # Azimuth-major ordering (n_az, 32) so each contiguous 32-ray block shares one emission origin
        n_az = int(round(360.0 / self.cfg.azimuth_step_deg))
        self.n_az = n_az
        self.azimuths_rad = np.linspace(0.0, 2.0 * np.pi, n_az, endpoint=False)
        self.elevations_rad = np.deg2rad(self.cfg.vertical_angles_deg)

        az_grid, el_grid = np.meshgrid(self.azimuths_rad, self.elevations_rad, indexing="ij")
        ch_grid = np.broadcast_to(np.arange(32, dtype=np.int32)[None, :], el_grid.shape)

        cos_el = np.cos(el_grid)
        dirs_sensor = np.stack(
            [
                cos_el * np.cos(az_grid),
                cos_el * np.sin(az_grid),
                np.sin(el_grid),
            ],
            axis=-1,
        )  # (n_az, 32, 3)

        # Per-ray radial emission origin in sensor frame: [R*cos(az), R*sin(az), 0]
        r_off = float(self.cfg.radial_emission_offset_m)
        orig_sensor = np.stack(
            [
                r_off * np.cos(az_grid),
                r_off * np.sin(az_grid),
                np.zeros_like(az_grid),
            ],
            axis=-1,
        )  # (n_az, 32, 3)

        self.dirs_sensor_flat = dirs_sensor.reshape(-1, 3)
        self.dirs_base_flat = (self.R_base_sensor @ self.dirs_sensor_flat.T).T
        self.origins_base_flat = self.optical_origin_base[None, :] + (
            self.R_base_sensor @ orig_sensor.reshape(-1, 3).T
        ).T
        self.channels_flat = ch_grid.reshape(-1)
        self.azimuths_flat = az_grid.reshape(-1)
        self.elevations_flat = el_grid.reshape(-1)

    def _verify_nonuniform_angles(self) -> None:
        diffs = np.diff(np.sort(self.cfg.vertical_angles_deg))
        if np.allclose(diffs, diffs[0], atol=1e-3):
            raise ValueError("Helios 5515 angles cannot be uniformly spaced!")

    def get_world_rays(
        self,
        base_pos_world: np.ndarray,
        base_quat_wxyz: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (origins_world (N,3), dirs_world (N,3), R_world_base (3,3))."""
        R_world_base = Rotation.from_quat(
            [base_quat_wxyz[1], base_quat_wxyz[2], base_quat_wxyz[3], base_quat_wxyz[0]]
        ).as_matrix()
        origins_world = base_pos_world[None, :] + (R_world_base @ self.origins_base_flat.T).T
        dirs_world = (R_world_base @ self.dirs_base_flat.T).T
        return origins_world, dirs_world, R_world_base

    def scan(
        self,
        raycaster,
        base_pos_world: np.ndarray,
        base_quat_wxyz: np.ndarray,
        timestamp_s: float = 0.0,
        cutoff_m: Optional[float] = None,
    ) -> Tuple[PointCloudData, Dict[str, np.ndarray]]:
        """Execute 4-step physical raycast including robot self-geometry and radial emission offset."""
        origins_world, dirs_world, _ = self.get_world_rays(base_pos_world, base_quat_wxyz)
        max_dist = float(cutoff_m if cutoff_m is not None else self.cfg.max_range_m)

        if abs(self.cfg.radial_emission_offset_m) > 1e-9:
            raw_res = raycaster.cast_rays_grouped_origins(
                origins_world, dirs_world, group_size=32, cutoff_m=max_dist
            )
        else:
            raw_res = raycaster.cast_rays(origins_world[0], dirs_world, cutoff_m=max_dist)

        dists = raw_res["distances_m"]
        hit_types = raw_res["hit_types"]
        hit_bodies = raw_res["hit_body_names"]

        valid_return = (
            (dists >= self.cfg.min_range_m)
            & (dists <= max_dist)
            & (hit_types != HitEntityType.NONE.value)
        )

        # Hit points in base_link including radial emission offset
        r_valid = dists[valid_return]
        pts_base = self.origins_base_flat[valid_return] + r_valid[:, None] * self.dirs_base_flat[valid_return]

        pcd = PointCloudData(
            frame_id="base_link",
            timestamp_s=timestamp_s,
            points_xyz=pts_base,
            channels=self.channels_flat[valid_return],
            azimuths_rad=self.azimuths_flat[valid_return],
            elevations_rad=self.elevations_flat[valid_return],
            ranges_m=r_valid,
            intensities=np.full((len(r_valid),), 128.0, dtype=np.float32),
            sim_hit_types=hit_types[valid_return],
            sim_hit_body_names=hit_bodies[valid_return],
        )

        raw_diagnostics = {
            "distances_m": dists,
            "hit_types": hit_types,
            "hit_body_names": hit_bodies,
            "channels": self.channels_flat,
            "azimuths_rad": self.azimuths_flat,
            "elevations_rad": self.elevations_flat,
            "in_min_range_blindzone": (dists >= 0.0) & (dists < self.cfg.min_range_m),
            "valid_return_mask": valid_return,
        }
        return pcd, raw_diagnostics
