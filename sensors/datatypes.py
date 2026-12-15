"""Unified sensor, geometry, and safety data types (ROS2-aligned).

Coordinate convention across the entire project:
  - Frame: base_link (or world)
  - +X: Forward, +Y: Left, +Z: Up
  - Distance units: meters (m)
  - Angle units: radians internally (degrees explicitly suffixed _deg)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np


class HitEntityType(str, Enum):
    NONE = "NONE"
    ROBOT_TRUNK = "ROBOT_TRUNK"
    ROBOT_LEG = "ROBOT_LEG"
    ROBOT_SENSOR_MOUNT = "ROBOT_SENSOR_MOUNT"
    GROUND = "GROUND"
    OBSTACLE = "OBSTACLE"
    GLASS = "GLASS"
    GLASS_FRAME = "GLASS_FRAME"


class UltrasonicStatus(str, Enum):
    OK = "OK"
    OUT_OF_RANGE = "OUT_OF_RANGE"
    DROPOUT = "DROPOUT"
    SUSPECT_SELF_ECHO = "SUSPECT_SELF_ECHO"
    MULTIPATH_SUSPECT = "MULTIPATH_SUSPECT"
    TIMEOUT = "TIMEOUT"
    INVALID = "INVALID"


class TofZoneStatus(str, Enum):
    OK = "OK"
    INVALID_NO_TARGET = "INVALID_NO_TARGET"
    SUNLIGHT_OUT_OF_RANGE = "SUNLIGHT_OUT_OF_RANGE"
    MIN_RANGE_CLIP = "MIN_RANGE_CLIP"
    TIMEOUT = "TIMEOUT"


@dataclass
class PointCloudData:
    """Equivalent to sensor_msgs/PointCloud2 in base_link or sensor frame."""

    frame_id: str
    timestamp_s: float
    points_xyz: np.ndarray  # (N, 3) float64
    channels: np.ndarray  # (N,) int32
    azimuths_rad: np.ndarray  # (N,) float64
    elevations_rad: np.ndarray  # (N,) float64
    ranges_m: np.ndarray  # (N,) float64
    intensities: np.ndarray  # (N,) float32
    # Simulation-only ground-truth attribution per returned point (never fed to nav algorithms)
    sim_hit_types: Optional[np.ndarray] = None  # (N,) object/str
    sim_hit_body_names: Optional[np.ndarray] = None  # (N,) object/str


@dataclass
class LaserScanData:
    """Equivalent to sensor_msgs/LaserScan."""

    frame_id: str
    timestamp_s: float
    angle_min_rad: float
    angle_max_rad: float
    angle_increment_rad: float
    range_min_m: float
    range_max_m: float
    ranges_m: np.ndarray  # (K,) float64 (np.inf if no return)
    points_xyz_base: Optional[np.ndarray] = None  # (M, 3) valid points in base_link


@dataclass(frozen=True)
class UltrasonicObservation:
    """STRICTLY ISOLATED observation exposed to safety & navigation algorithms.

    Real DYP A22/A21 sensors ONLY output scalar distance, validity, and timing.
    NEVER add hit_xyz, surface_normal, or hit_entity to this class!
    """

    sensor_id: str
    timestamp_s: float
    range_m: float  # NaN or np.inf when invalid/out-of-range
    min_range_m: float
    max_range_m: float
    valid: bool
    status: UltrasonicStatus


@dataclass
class UltrasonicDiagnostics:
    """Simulation-only internal diagnostics for analysis & visualization ONLY."""

    sensor_id: str
    timestamp_s: float
    echo_mode: str
    ray_hit_types: np.ndarray  # (R,) HitEntityType strings
    ray_hit_body_names: np.ndarray  # (R,) body/geom names
    ray_distances_m: np.ndarray  # (R,)
    ray_hit_xyz_world: np.ndarray  # (R, 3)
    ray_normals_world: np.ndarray  # (R, 3)
    ray_incidence_rad: np.ndarray  # (R,)
    self_hit_ratio: float
    leg_hit_ratio: float
    ground_hit_ratio: float
    obstacle_hit_ratio: float
    glass_hit_ratio: float
    chosen_ray_index: int  # -1 if no valid echo


@dataclass(frozen=True)
class TofMatrixObservation:
    """Observation exposed by TOFSense-M S (multi-zone dToF, 8x8 @ 15Hz or 4x4 @ 60Hz).

    Exposes ONLY per-zone scalar distance, valid mask, status codes, and sensor geometry metadata —
    NEVER exposes simulation entity labels (no OBSTACLE vs GROUND vs GLASS cheat flags!).
    """

    sensor_id: str
    timestamp_s: float
    rows: int
    cols: int
    h_fov_deg: float
    v_fov_deg: float
    min_range_m: float
    max_range_m: float
    ambient_lux: int
    mount_xyz_m: np.ndarray        # (3,)
    mount_rpy_deg: np.ndarray      # (3,) roll, pitch_up(+)/down(-), yaw
    ranges_m: np.ndarray           # (rows, cols) float64, np.inf when invalid
    valid_mask: np.ndarray         # (rows, cols) bool
    zone_statuses: np.ndarray      # (rows, cols) object TofZoneStatus strings
    zone_dirs_base: np.ndarray     # (rows, cols, 3) unit ray directions in base_link


@dataclass
class RobotState:
    """Equivalent to nav_msgs/Odometry + optional pose tags."""

    timestamp_s: float
    base_pos_world: np.ndarray  # (3,)
    base_quat_wxyz: np.ndarray  # (4,)
    linear_vel_base: np.ndarray  # (3,) vx, vy, vz in base_link
    angular_vel_base: np.ndarray  # (3,) wx, wy, wz in base_link
    motion_label: str = "standing"
    motion_source_tag: str = "GEOMETRIC_APPROX"  # DYNAMIC_GAIT | RECORDED_TRAJECTORY | GEOMETRIC_APPROX


@dataclass
class SafetyCommand:
    """Directional motion constraint and stop/slowdown output."""

    timestamp_s: float
    estop_or_stop: bool
    latched_stop: bool
    slowdown_scale: float  # 0.0 (stop) .. 1.0 (full speed)
    block_forward: bool = False
    block_backward: bool = False
    block_left: bool = False
    block_right: bool = False
    block_yaw_left: bool = False
    block_yaw_right: bool = False
    reason: str = ""
    active_sensor_ids: list[str] = field(default_factory=list)
