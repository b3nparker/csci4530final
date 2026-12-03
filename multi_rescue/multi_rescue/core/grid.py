"""Occupancy-grid helpers shared by the merger, explorer and simulator.

Nothing in ``multi_rescue.core`` imports ROS, so it can be unit-tested and
reused by the offline simulator.

Conventions (same as nav_msgs/OccupancyGrid):
    data[row, col] with row along +y and col along +x
    value -1 = unknown, 0..100 = occupancy probability (slam_toolbox emits 0/100)
    cell (r, c) centre = (origin_x + (c + 0.5) * res, origin_y + (r + 0.5) * res)
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

UNKNOWN = -1
FREE = 0
OCCUPIED = 100
OCC_THRESHOLD = 65  # >= this is treated as an obstacle (map_saver default)


@dataclass
class Pose2D:
    x: float
    y: float
    yaw: float = 0.0

    def distance_to(self, x: float, y: float) -> float:
        return math.hypot(self.x - x, self.y - y)


@dataclass
class GridMap:
    """A 2-D occupancy grid whose origin is not rotated."""

    data: np.ndarray  # int8, shape (height, width)
    resolution: float
    origin_x: float
    origin_y: float
    frame_id: str = "map"
    stamp: float = 0.0

    @property
    def height(self) -> int:
        return int(self.data.shape[0])

    @property
    def width(self) -> int:
        return int(self.data.shape[1])

    def world_to_cell(self, x: float, y: float) -> tuple[int, int]:
        col = int(math.floor((x - self.origin_x) / self.resolution))
        row = int(math.floor((y - self.origin_y) / self.resolution))
        return row, col

    def cell_to_world(self, row, col):
        x = self.origin_x + (np.asarray(col) + 0.5) * self.resolution
        y = self.origin_y + (np.asarray(row) + 0.5) * self.resolution
        return x, y

    def in_bounds(self, row: int, col: int) -> bool:
        return 0 <= row < self.height and 0 <= col < self.width

    def value_at(self, x: float, y: float) -> int:
        r, c = self.world_to_cell(x, y)
        if not self.in_bounds(r, c):
            return UNKNOWN
        return int(self.data[r, c])

    def free_mask(self) -> np.ndarray:
        return (self.data >= 0) & (self.data < OCC_THRESHOLD)

    def occupied_mask(self) -> np.ndarray:
        return self.data >= OCC_THRESHOLD

    def unknown_mask(self) -> np.ndarray:
        return self.data < 0

    def same_geometry(self, other: "GridMap | None") -> bool:
        return (
            other is not None
            and other.data.shape == self.data.shape
            and abs(other.resolution - self.resolution) < 1e-9
            and abs(other.origin_x - self.origin_x) < 1e-6
            and abs(other.origin_y - self.origin_y) < 1e-6
        )

    def copy(self) -> "GridMap":
        return GridMap(
            self.data.copy(),
            self.resolution,
            self.origin_x,
            self.origin_y,
            self.frame_id,
            self.stamp,
        )


def wrap_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def compose(a: Pose2D, b: Pose2D) -> Pose2D:
    """Return a * b (b expressed in a's frame -> parent frame of a)."""
    c, s = math.cos(a.yaw), math.sin(a.yaw)
    return Pose2D(a.x + c * b.x - s * b.y, a.y + s * b.x + c * b.y, wrap_angle(a.yaw + b.yaw))


def inverse(a: Pose2D) -> Pose2D:
    c, s = math.cos(a.yaw), math.sin(a.yaw)
    return Pose2D(-(c * a.x + s * a.y), -(-s * a.x + c * a.y), wrap_angle(-a.yaw))


def disk_kernel(radius_cells: int) -> np.ndarray:
    r = max(0, int(radius_cells))
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    return ((xx * xx + yy * yy) <= r * r + 1e-9).astype(np.uint8)


def dilate(mask: np.ndarray, radius_cells: int) -> np.ndarray:
    """Binary dilation with a disk; pure numpy so OpenCV is optional."""
    mask = mask.astype(bool)
    r = int(radius_cells)
    if r <= 0 or not mask.any():
        return mask.copy()
    k = disk_kernel(r)
    h, w = mask.shape
    padded = np.zeros((h + 2 * r, w + 2 * r), dtype=bool)
    padded[r : r + h, r : r + w] = mask
    out = np.zeros_like(mask)
    for dy, dx in zip(*np.nonzero(k)):
        out |= padded[dy : dy + h, dx : dx + w]
    return out


def box_sum(mask: np.ndarray, radius_cells: int) -> np.ndarray:
    """Sum of ``mask`` over a (2r+1)^2 square centred on each cell."""
    r = max(0, int(radius_cells))
    m = np.asarray(mask, dtype=np.int32)
    h, w = m.shape
    ii = np.zeros((h + 1, w + 1), dtype=np.int64)
    ii[1:, 1:] = m.cumsum(0).cumsum(1)
    rows = np.arange(h)
    cols = np.arange(w)
    r0 = np.clip(rows - r, 0, h)[:, None]
    r1 = np.clip(rows + r + 1, 0, h)[:, None]
    c0 = np.clip(cols - r, 0, w)[None, :]
    c1 = np.clip(cols + r + 1, 0, w)[None, :]
    return ii[r1, c1] - ii[r0, c1] - ii[r1, c0] + ii[r0, c0]


def label_components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """8-connected component labelling (labels start at 1).

    Uses OpenCV when available (it is a dependency of the detector), with a
    small union-find fallback so the core stays dependency-light.
    """
    mask = mask.astype(np.uint8)
    try:
        import cv2  # noqa: WPS433

        n, labels = cv2.connectedComponents(mask, connectivity=8)
        return labels.astype(np.int32), int(n - 1)
    except Exception:  # pragma: no cover - exercised only without OpenCV
        pass
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    current = 0
    for r0, c0 in zip(*np.nonzero(mask)):
        if labels[r0, c0]:
            continue
        current += 1
        stack = [(r0, c0)]
        labels[r0, c0] = current
        while stack:
            r, c = stack.pop()
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < h and 0 <= cc < w and mask[rr, cc] and not labels[rr, cc]:
                        labels[rr, cc] = current
                        stack.append((rr, cc))
    return labels, current


_SHIFTS = [
    (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
    (-1, -1, math.sqrt(2.0)), (-1, 1, math.sqrt(2.0)), (1, -1, math.sqrt(2.0)), (1, 1, math.sqrt(2.0)),
]


def geodesic_distance(passable: np.ndarray, sources: list[tuple[int, int]], max_iters: int = 100000) -> np.ndarray:
    """Octile-metric distance (in cells) through ``passable`` from ``sources``.

    Source cells are always treated as passable. Unreachable cells are
    ``inf``. Uses SciPy's C Dijkstra when available (python3-scipy is a
    declared dependency) and a vectorised numpy relaxation otherwise.
    """
    passable = passable.astype(bool).copy()
    h, w = passable.shape
    srcs = [(r, c) for r, c in sources if 0 <= r < h and 0 <= c < w]
    if not srcs:
        return np.full((h, w), np.inf)
    for r, c in srcs:
        passable[r, c] = True
    try:
        return _geodesic_scipy(passable, srcs)
    except ImportError:  # pragma: no cover - depends on the environment
        return _geodesic_numpy(passable, srcs, max_iters)


def _geodesic_scipy(passable, srcs):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    h, w = passable.shape
    idx = np.arange(h * w).reshape(h, w)
    rows, cols, data = [], [], []
    for dr, dc, cost in _SHIFTS[0:1] + _SHIFTS[3:4] + _SHIFTS[5:6] + _SHIFTS[7:8]:
        # one direction of each neighbour pair; the graph is undirected
        a = (slice(max(0, -dr), h - max(0, dr)), slice(max(0, -dc), w - max(0, dc)))
        b = (slice(max(0, dr), h - max(0, -dr)), slice(max(0, dc), w - max(0, -dc)))
        ok = passable[a] & passable[b]
        rows.append(idx[a][ok])
        cols.append(idx[b][ok])
        data.append(np.full(int(ok.sum()), cost))
    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    data = np.concatenate(data)
    graph = coo_matrix((data, (rows, cols)), shape=(h * w, h * w)).tocsr()
    start = [r * w + c for r, c in srcs]
    d = dijkstra(graph, directed=False, indices=start, min_only=True)
    return np.asarray(d, dtype=float).reshape(h, w)


def _geodesic_numpy(passable, srcs, max_iters):
    h, w = passable.shape
    dist = np.full((h, w), np.inf)
    for r, c in srcs:
        dist[r, c] = 0.0
    blocked = ~passable
    for it in range(max_iters):
        prev = dist.copy() if it % 4 == 0 else None
        for dr, dc, cost in _SHIFTS:
            src = dist[max(0, -dr) : h - max(0, dr), max(0, -dc) : w - max(0, dc)]
            dst = dist[max(0, dr) : h - max(0, -dr), max(0, dc) : w - max(0, -dc)]
            np.minimum(dst, src + cost, out=dst)
            dist[blocked] = np.inf
        if prev is not None and it > 0 and np.array_equal(prev, dist):
            break
    return dist


def downsample(grid: GridMap, factor: int) -> GridMap:
    """Coarsen a grid: occupied if any fine cell is occupied, else free if
    at least half the fine cells are known free, else unknown."""
    if factor <= 1:
        return grid
    h, w = grid.data.shape
    H, W = int(math.ceil(h / factor)), int(math.ceil(w / factor))
    pad = np.full((H * factor, W * factor), UNKNOWN, dtype=np.int16)
    pad[:h, :w] = grid.data
    blocks = pad.reshape(H, factor, W, factor)
    occ = (blocks >= OCC_THRESHOLD).any(axis=(1, 3))
    free_frac = ((blocks >= 0) & (blocks < OCC_THRESHOLD)).mean(axis=(1, 3))
    out = np.full((H, W), UNKNOWN, dtype=np.int8)
    out[free_frac >= 0.5] = FREE
    out[occ] = OCCUPIED
    return GridMap(out, grid.resolution * factor, grid.origin_x, grid.origin_y, grid.frame_id, grid.stamp)


def line_of_sight(grid: GridMap, x0: float, y0: float, x1: float, y1: float, unknown_blocks: bool = False) -> bool:
    """True if the straight segment crosses no occupied (optionally unknown) cell."""
    n = max(2, int(math.hypot(x1 - x0, y1 - y0) / (grid.resolution * 0.5)) + 1)
    xs = np.linspace(x0, x1, n)
    ys = np.linspace(y0, y1, n)
    cols = np.floor((xs - grid.origin_x) / grid.resolution).astype(int)
    rows = np.floor((ys - grid.origin_y) / grid.resolution).astype(int)
    inside = (rows >= 0) & (rows < grid.height) & (cols >= 0) & (cols < grid.width)
    vals = np.full(n, UNKNOWN, dtype=np.int16)
    vals[inside] = grid.data[rows[inside], cols[inside]]
    if (vals >= OCC_THRESHOLD).any():
        return False
    if unknown_blocks and (vals < 0).any():
        return False
    return True
