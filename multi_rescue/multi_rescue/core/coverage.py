"""Camera-coverage bookkeeping ("where could a camera have detected a person?").

LiDAR frontier exploration can map a room through a doorway while the
narrow-FOV camera never looks into it. We therefore keep a team-wide layer
counting how many times each cell has *entered* a camera's useful view.

"Useful" is a ring, not a cone: the Waffle camera is ~12 cm above the floor,
so a person closer than ~2.5 m shows only their legs and YOLOX rarely fires,
and beyond ~5 m detection gets unreliable. Driving right past a victim
therefore does *not* count as having looked (this was the cause of a missed
victim in the offline tests).

Values are visit counts 0..100. The explorer first targets cells with count
0 (search pass 1); if nothing is left and the victim is still missing it
raises the level and searches cells seen only once, and so on.
"""

from __future__ import annotations

import math

import numpy as np

from .grid import OCC_THRESHOLD, GridMap, Pose2D

SEEN = 100          # saturation value (also "seen" at every level)
MAX_COUNT = 100


def camera_footprint(grid: GridMap, pose: Pose2D, fov: float, max_range: float, min_range: float = 0.0,
                     ray_step_deg: float = 1.0) -> np.ndarray:
    """Boolean mask of cells in the camera's useful view at ``pose``.

    Rays stop at the first occupied cell (the wall itself is included, since
    a person standing against it would be visible). Unknown space does not
    occlude: the camera sees further than the LiDAR has mapped. Cells nearer
    than ``min_range`` are excluded.
    """
    mask = np.zeros(grid.data.shape, dtype=bool)
    n_rays = max(2, int(math.degrees(fov) / ray_step_deg) + 1)
    angles = pose.yaw + np.linspace(-fov / 2.0, fov / 2.0, n_rays)
    step = grid.resolution * 0.5
    dists = np.arange(step, max_range + 1e-9, step)
    xs = pose.x + np.cos(angles)[:, None] * dists[None, :]
    ys = pose.y + np.sin(angles)[:, None] * dists[None, :]
    cols = np.floor((xs - grid.origin_x) / grid.resolution).astype(np.int64)
    rows = np.floor((ys - grid.origin_y) / grid.resolution).astype(np.int64)
    inside = (rows >= 0) & (rows < grid.height) & (cols >= 0) & (cols < grid.width)
    occ = np.zeros(rows.shape, dtype=bool)
    occ[inside] = grid.data[rows[inside], cols[inside]] >= OCC_THRESHOLD
    blocked_before = np.zeros_like(occ)
    blocked_before[:, 1:] = np.maximum.accumulate(occ, axis=1)[:, :-1]
    visible = inside & ~blocked_before & (dists[None, :] >= min_range)
    mask[rows[visible], cols[visible]] = True
    return mask


def update_coverage(coverage: np.ndarray, grid: GridMap, pose: Pose2D, fov: float, max_range: float,
                    min_range: float = 0.0, previous: np.ndarray | None = None) -> tuple[np.ndarray, int]:
    """Increment (in place) the count of cells that just entered the view.

    ``previous`` is this robot's footprint from its last update, so a cell
    that stays in view is counted once per visit, not once per update.
    Returns (footprint, number of cells seen for the first time).
    """
    fp = camera_footprint(grid, pose, fov, max_range, min_range)
    entering = fp if previous is None or previous.shape != fp.shape else fp & ~previous
    first_time = int((entering & (coverage <= 0)).sum())
    coverage[entering] = np.minimum(coverage[entering].astype(np.int16) + 1, MAX_COUNT).astype(coverage.dtype)
    return fp, first_time


def unseen_free_mask(grid: GridMap, coverage: GridMap | None, level: int = 1) -> np.ndarray:
    """Free cells seen fewer than ``level`` times."""
    free = grid.free_mask()
    if coverage is None or not grid.same_geometry(coverage):
        return np.zeros_like(free)
    return free & (coverage.data < level)
