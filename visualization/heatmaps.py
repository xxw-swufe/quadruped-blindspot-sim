"""2D coverage heatmaps and blind-spot breakdown plots for Helios 5515 (separated miss attribution)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import ListedColormap, BoundaryNorm
import numpy as np

from geometry.coverage import (
    CELL_ROBOT_OCCUPIED,
    CELL_DETECTED_POST_FILTER,
    CELL_DELETED_BY_CROPBOX,
    CELL_MIN_RANGE_BLIND,
    CELL_OCCLUDED_BY_TRUNK,
    CELL_OCCLUDED_BY_LEG,
    CELL_OUTSIDE_FOV,
    CELL_VERTICAL_RING_GAP,
    CELL_HORIZONTAL_AZIMUTH_GAP,
    CELL_GROUND_BLOCKED,
)

plt.rcParams["axes.unicode_minus"] = False

ORDERED_CODES = [
    CELL_ROBOT_OCCUPIED,
    CELL_DETECTED_POST_FILTER,
    CELL_DELETED_BY_CROPBOX,
    CELL_MIN_RANGE_BLIND,
    CELL_OCCLUDED_BY_TRUNK,
    CELL_OCCLUDED_BY_LEG,
    CELL_OUTSIDE_FOV,
    CELL_VERTICAL_RING_GAP,
    CELL_HORIZONTAL_AZIMUTH_GAP,
    CELL_GROUND_BLOCKED,
]

LABELS = {
    CELL_ROBOT_OCCUPIED: "Robot Occupied (3D)",
    CELL_DETECTED_POST_FILTER: "Detected (Post-CropBox)",
    CELL_DELETED_BY_CROPBOX: "Visible, Deleted by CropBox",
    CELL_MIN_RANGE_BLIND: "Min-Range Blind (<0.20m)",
    CELL_OCCLUDED_BY_TRUNK: "Occluded by Trunk",
    CELL_OCCLUDED_BY_LEG: "Occluded by Legs",
    CELL_OUTSIDE_FOV: "Outside [-55,+15] FOV",
    CELL_VERTICAL_RING_GAP: "Vertical Channel Gap",
    CELL_HORIZONTAL_AZIMUTH_GAP: "Horizontal Azimuth Gap",
    CELL_GROUND_BLOCKED: "Ground Blocked",
}

COLORS = [
    "#1f2937",  # -1 Robot Occupied
    "#2ecc71",  # 0 Detected post-filter (green)
    "#f1c40f",  # 1 Deleted by CropBox (bright yellow)
    "#9b59b6",  # 2 Min-range blind (purple)
    "#e74c3c",  # 3 Occluded by trunk (red)
    "#e67e22",  # 4 Occluded by leg (orange)
    "#34495e",  # 5 Outside FOV (dark slate)
    "#95a5a6",  # 6 Vertical ring gap (silver gray)
    "#3498db",  # 7 Horizontal azimuth gap (blue)
    "#795548",  # 8 Ground blocked (brown)
]


def plot_multi_height_heatmaps(
    coverage_result: Dict[str, object],
    heights_to_plot: List[float],
    trunk_box_xy: tuple[float, float, float, float],
    cropbox_xy: tuple[float, float, float, float],
    title: str,
    out_path: Path,
) -> None:
    """Plot 2D top-down blind-spot classification heatmaps across multiple obstacle heights."""
    gx = coverage_result["grid_x"]
    gy = coverage_result["grid_y"]
    grids = coverage_result["grids_by_height"]

    n = len(heights_to_plot)
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.7 * cols, 4.5 * rows), squeeze=False)

    cmap = ListedColormap(COLORS)
    norm = BoundaryNorm([-1.5 + i for i in range(len(ORDERED_CODES) + 1)], cmap.N)

    dx = float(gx[1] - gx[0])
    dy = float(gy[1] - gy[0])
    extent = [float(gx[0] - dx / 2), float(gx[-1] + dx / 2), float(gy[0] - dy / 2), float(gy[-1] + dy / 2)]

    for idx, h in enumerate(heights_to_plot):
        ax = axes[idx // cols, idx % cols]
        arr = grids[float(h)].T
        ax.imshow(arr, origin="lower", extent=extent, cmap=cmap, norm=norm, interpolation="nearest")

        tx0, tx1, ty0, ty1 = trunk_box_xy
        cx0, cx1, cy0, cy1 = cropbox_xy
        ax.add_patch(patches.Rectangle((tx0, ty0), tx1 - tx0, ty1 - ty0, fill=False, edgecolor="white", lw=1.2))
        ax.add_patch(patches.Rectangle((cx0, cy0), cx1 - cx0, cy1 - cy0, fill=False, edgecolor="cyan", lw=1.1, ls="--"))
        ax.add_patch(
            patches.Rectangle((cx0 - 1.0, cy0 - 1.0), (cx1 - cx0) + 2.0, (cy1 - cy0) + 2.0, fill=False, edgecolor="white", lw=0.8, ls=":")
        )

        row_stat = next(r for r in coverage_result["summary_by_height"] if abs(r["height_m"] - h) < 1e-6)
        ax.set_title(
            f"h={h:.2f}m | Rear/Side 0-1m: {row_stat['rear_left_right_0_1m_post_filter_pct']:.1f}% "
            f"(CropDel:{row_stat['rear_left_right_0_1m_cropbox_deleted_pct']:.1f}%)",
            fontsize=9.2,
        )
        ax.set_xlabel("X base_link (m) [+Front / -Rear]", fontsize=8)
        ax.set_ylabel("Y base_link (m) [+Left / -Right]", fontsize=8)
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])

    for idx in range(n, rows * cols):
        axes[idx // cols, idx % cols].axis("off")

    legend_handles = [
        patches.Patch(facecolor=COLORS[i], edgecolor="black", linewidth=0.4, label=LABELS[k])
        for i, k in enumerate(ORDERED_CODES)
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=5, fontsize=8.0, frameon=True)
    fig.suptitle(title, fontsize=12.0, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0.0, 0.09, 1.0, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_directional_coverage_bars(
    summary_by_height: List[dict],
    out_path: Path,
    title: str,
) -> None:
    """Plot Left, Right, Rear, and Front coverage vs obstacle height (0-1m and 0-3m)."""
    heights = [r["height_m"] for r in summary_by_height]
    x = np.arange(len(heights))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, rng_tag, rng_title in [
        (axes[0], "0_1m", "Near-Field 0-1m Outside 3D Robot Geometry"),
        (axes[1], "0_3m", "Extended Field 0-3m Outside 3D Robot Geometry"),
    ]:
        for sector, label, marker in [
            ("front", "Front (Baseline)", "o-"),
            ("left_flank", "Left Flank", "s-"),
            ("right_flank", "Right Flank", "^--"),
            ("rear", "Rear", "D-"),
        ]:
            vals = [r[f"{sector}_{rng_tag}_post_filter_pct"] for r in summary_by_height]
            ax.plot(x, vals, marker, linewidth=2.0, markersize=6, label=label)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{h:.2f}m" for h in heights])
        ax.set_xlabel("Obstacle Height (m)")
        ax.set_ylabel("Post-Filter Detection Coverage (%)")
        ax.set_ylim(-2, 105)
        ax.grid(True, alpha=0.3)
        ax.set_title(rng_title)
        ax.legend(loc="lower right", fontsize=9)

    fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
