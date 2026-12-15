"""Base-link axis-aligned bounding box envelopes and CropBox self-filtering.

Explicitly separates the four envelope concepts required by the specification:
  1. self_filter_box_body_only: Tight around trunk/chassis only
  2. self_filter_box_conservative_legs: Includes normal leg motion sweep range
  3. planning_collision_footprint: Conservative footprint used by local planner
  4. safety_margin_box: Planning collision footprint inflated by extra safety margin
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass(frozen=True)
class AxisAlignedBox:
    name: str
    xmin: float
    xmax: float
    ymin: float
    ymax: float
    zmin: float
    zmax: float

    def contains(self, points_xyz: np.ndarray) -> np.ndarray:
        """Return boolean mask of points strictly/inclusively inside box."""
        if points_xyz.size == 0:
            return np.zeros((0,), dtype=bool)
        return (
            (points_xyz[:, 0] >= self.xmin)
            & (points_xyz[:, 0] <= self.xmax)
            & (points_xyz[:, 1] >= self.ymin)
            & (points_xyz[:, 1] <= self.ymax)
            & (points_xyz[:, 2] >= self.zmin)
            & (points_xyz[:, 2] <= self.zmax)
        )

    def inflate(self, margin_xy: float, margin_z: float = 0.0, new_name: str = "") -> "AxisAlignedBox":
        return AxisAlignedBox(
            name=new_name or f"{self.name}_inflated",
            xmin=self.xmin - margin_xy,
            xmax=self.xmax + margin_xy,
            ymin=self.ymin - margin_xy,
            ymax=self.ymax + margin_xy,
            zmin=self.zmin - margin_z,
            zmax=self.zmax + margin_z,
        )

    @property
    def size_xyz(self) -> Tuple[float, float, float]:
        return (self.xmax - self.xmin, self.ymax - self.ymin, self.zmax - self.zmin)

    def to_dict(self) -> Dict[str, float]:
        return {
            "xmin": float(self.xmin),
            "xmax": float(self.xmax),
            "ymin": float(self.ymin),
            "ymax": float(self.ymax),
            "zmin": float(self.zmin),
            "zmax": float(self.zmax),
        }


def cropbox_self_filter(
    points_base: np.ndarray,
    box: AxisAlignedBox,
    sim_hit_types: np.ndarray | None = None,
) -> dict:
    """Apply base_link CropBox filter and compute false-deletion stats if ground truth exists.

    Returns dict with:
      - kept_mask: bool array (True = kept as external observation)
      - filtered_points: (K, 3) points remaining after CropBox
      - stats: counts of total, removed_self, false_deleted_obstacle, remaining_self_leaks
    """
    inside = box.contains(points_base)
    kept_mask = ~inside
    stats = {
        "total_points": int(len(points_base)),
        "removed_points": int(np.sum(inside)),
        "kept_points": int(np.sum(kept_mask)),
    }
    if sim_hit_types is not None and len(sim_hit_types) == len(points_base):
        is_robot = np.isin(sim_hit_types, ["ROBOT_TRUNK", "ROBOT_LEG", "ROBOT_SENSOR_MOUNT"])
        is_external = np.isin(sim_hit_types, ["OBSTACLE", "GLASS", "GLASS_FRAME"])
        stats.update(
            {
                "true_robot_points": int(np.sum(is_robot)),
                "removed_robot_points": int(np.sum(inside & is_robot)),
                "leaked_robot_points": int(np.sum(kept_mask & is_robot)),
                "true_external_obstacle_points": int(np.sum(is_external)),
                "false_deleted_external_points": int(np.sum(inside & is_external)),
                "false_deletion_rate": (
                    float(np.sum(inside & is_external) / max(1, int(np.sum(is_external))))
                ),
            }
        )
    return {
        "kept_mask": kept_mask,
        "filtered_points": points_base[kept_mask],
        "stats": stats,
    }
