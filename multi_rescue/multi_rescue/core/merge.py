"""Map merging into one global ``map`` frame.

Every robot runs its own slam_toolbox instance whose map frame is
``<robot>/map``.  The transform ``map -> <robot>/map`` is known once (from the
robot's spawn pose, see :func:`alignment_from_spawn`), so merging is a
resample of each local grid into a shared, growing canvas followed by a
per-cell fusion rule:

    unknown  + x        -> x
    free     + free     -> free
    occupied + anything -> occupied   (conservative: never plan through walls)
"""

from __future__ import annotations

import math

import numpy as np

from .grid import UNKNOWN, GridMap, Pose2D, compose, inverse


def alignment_from_spawn(spawn_in_world: Pose2D, base_in_odom: Pose2D) -> Pose2D:
    """Transform world/map -> robot odom frame, from one stationary reading.

    ``spawn_in_world`` is where the robot was spawned; ``base_in_odom`` is the
    odom->base_footprint transform read while the robot is still at its spawn.
    This covers both Gazebo odometry conventions: world-referenced odometry
    (base_in_odom == spawn, result is identity) and encoder odometry
    (base_in_odom == identity, result is the spawn pose).  slam_toolbox starts
    its map frame on the odom frame, so the same transform is used for
    ``map -> <robot>/map``.
    """
    return compose(spawn_in_world, inverse(base_in_odom))


def transformed_bounds(grid: GridMap, tf: Pose2D) -> tuple[float, float, float, float]:
    xs = [grid.origin_x, grid.origin_x + grid.width * grid.resolution]
    ys = [grid.origin_y, grid.origin_y + grid.height * grid.resolution]
    pts = [compose(tf, Pose2D(x, y)) for x in xs for y in ys]
    return (
        min(p.x for p in pts),
        min(p.y for p in pts),
        max(p.x for p in pts),
        max(p.y for p in pts),
    )


class GridCanvas:
    """A growing global grid on a fixed lattice that keeps extra layers
    (e.g. camera coverage) aligned when it resizes."""

    def __init__(self, resolution: float = 0.05, pad: float = 2.0, frame_id: str = "map"):
        self.resolution = float(resolution)
        self.pad = float(pad)
        self.frame_id = frame_id
        self.origin_x = 0.0
        self.origin_y = 0.0
        self.layers: dict[str, np.ndarray] = {}
        self.fill: dict[str, int] = {}
        self.shape = (0, 0)

    def add_layer(self, name: str, fill: int, dtype=np.int8) -> None:
        self.fill[name] = fill
        self.layers[name] = np.full(self.shape, fill, dtype=dtype)

    def ensure_bounds(self, xmin: float, ymin: float, xmax: float, ymax: float) -> bool:
        """Grow (never shrink) so the box fits. Returns True if resized.

        The canvas edges always sit on a lattice of ``pad`` metres (a multiple
        of the resolution), so growth happens in coarse steps and existing
        cells never shift by a fraction of a cell.
        """
        res = self.resolution
        step = max(1, int(round(self.pad / res))) * res
        h, w = self.shape
        if h and w:
            cxmax = self.origin_x + w * res
            cymax = self.origin_y + h * res
            eps = 1e-9
            if (xmin >= self.origin_x - eps and ymin >= self.origin_y - eps
                    and xmax <= cxmax + eps and ymax <= cymax + eps):
                return False
            nxmin = min(self.origin_x, math.floor(xmin / step) * step)
            nymin = min(self.origin_y, math.floor(ymin / step) * step)
            nxmax = max(cxmax, math.ceil(xmax / step) * step)
            nymax = max(cymax, math.ceil(ymax / step) * step)
        else:
            nxmin = math.floor(xmin / step) * step - step
            nymin = math.floor(ymin / step) * step - step
            nxmax = math.ceil(xmax / step) * step + step
            nymax = math.ceil(ymax / step) * step + step
        nw = int(round((nxmax - nxmin) / res))
        nh = int(round((nymax - nymin) / res))
        off_c = int(round((self.origin_x - nxmin) / res)) if (h and w) else 0
        off_r = int(round((self.origin_y - nymin) / res)) if (h and w) else 0
        for name, arr in self.layers.items():
            new = np.full((nh, nw), self.fill[name], dtype=arr.dtype)
            if h and w:
                new[off_r : off_r + h, off_c : off_c + w] = arr
            self.layers[name] = new
        self.origin_x, self.origin_y = nxmin, nymin
        self.shape = (nh, nw)
        return True

    def grid(self, layer: str, stamp: float = 0.0) -> GridMap:
        return GridMap(self.layers[layer], self.resolution, self.origin_x, self.origin_y, self.frame_id, stamp)


def resample_into(canvas_grid: GridMap, local: GridMap, tf: Pose2D) -> np.ndarray:
    """Nearest-neighbour resample of ``local`` (expressed in a frame given by
    ``tf`` relative to the canvas frame) onto the canvas lattice. Cells the
    local map does not cover are UNKNOWN."""
    out = np.full(canvas_grid.data.shape, UNKNOWN, dtype=np.int8)
    xmin, ymin, xmax, ymax = transformed_bounds(local, tf)
    res = canvas_grid.resolution
    c0 = max(0, int(math.floor((xmin - canvas_grid.origin_x) / res)))
    r0 = max(0, int(math.floor((ymin - canvas_grid.origin_y) / res)))
    c1 = min(canvas_grid.width, int(math.ceil((xmax - canvas_grid.origin_x) / res)))
    r1 = min(canvas_grid.height, int(math.ceil((ymax - canvas_grid.origin_y) / res)))
    if c1 <= c0 or r1 <= r0:
        return out
    cols = np.arange(c0, c1)
    rows = np.arange(r0, r1)
    gx = canvas_grid.origin_x + (cols[None, :] + 0.5) * res
    gy = canvas_grid.origin_y + (rows[:, None] + 0.5) * res
    inv = inverse(tf)
    c, s = math.cos(inv.yaw), math.sin(inv.yaw)
    lx = inv.x + c * gx - s * gy
    ly = inv.y + s * gx + c * gy
    lc = np.floor((lx - local.origin_x) / local.resolution).astype(np.int64)
    lr = np.floor((ly - local.origin_y) / local.resolution).astype(np.int64)
    ok = (lr >= 0) & (lr < local.height) & (lc >= 0) & (lc < local.width)
    patch = np.full(ok.shape, UNKNOWN, dtype=np.int8)
    patch[ok] = local.data[lr[ok], lc[ok]]
    out[r0:r1, c0:c1] = patch
    return out


def fuse(layers: list[np.ndarray]) -> np.ndarray:
    """Per-cell fusion: max over known values, unknown only if all unknown."""
    if not layers:
        raise ValueError("nothing to fuse")
    out = np.full(layers[0].shape, UNKNOWN, dtype=np.int8)
    for layer in layers:
        known = layer >= 0
        take = known & ((out < 0) | (layer > out))
        out[take] = layer[take]
    return out


def crop_to_known(grid: GridMap, margin_cells: int = 2) -> GridMap | None:
    """Sub-grid around the known cells (slam_toolbox maps can carry large
    unknown margins; cropping keeps the merged canvas, and every planner that
    runs on it, small). Returns None if nothing is known yet."""
    known = grid.data >= 0
    if not known.any():
        return None
    rows = np.nonzero(known.any(axis=1))[0]
    cols = np.nonzero(known.any(axis=0))[0]
    r0 = max(0, rows[0] - margin_cells)
    r1 = min(grid.height, rows[-1] + 1 + margin_cells)
    c0 = max(0, cols[0] - margin_cells)
    c1 = min(grid.width, cols[-1] + 1 + margin_cells)
    return GridMap(
        grid.data[r0:r1, c0:c1],
        grid.resolution,
        grid.origin_x + c0 * grid.resolution,
        grid.origin_y + r0 * grid.resolution,
        grid.frame_id,
        grid.stamp,
    )


def merge_maps(
    canvas: GridCanvas,
    maps: dict[str, tuple[GridMap, Pose2D]],
    layer: str = "map",
    keep_around: list[tuple[float, float]] | None = None,
    margin: float = 0.0,
) -> GridMap:
    """Merge ``{robot: (local_grid, tf_global_from_local)}`` into ``canvas``.

    ``keep_around`` (robot positions, victim estimate...) grows the canvas to
    include ``margin`` metres around each point. The camera sees victims well
    beyond LiDAR range; without this the reported victim can lie outside the
    map, and Nav2 rejects goals that are off its global costmap.
    """
    for x, y in keep_around or []:
        canvas.ensure_bounds(x - margin, y - margin, x + margin, y + margin)
    if layer not in canvas.layers:
        canvas.add_layer(layer, UNKNOWN)
    cropped = {}
    for k, (grid, tf) in maps.items():
        c = crop_to_known(grid)
        if c is not None:
            cropped[k] = (c, tf)
    maps = cropped
    if not maps:
        return canvas.grid(layer)
    for grid, tf in maps.values():
        canvas.ensure_bounds(*transformed_bounds(grid, tf))
    target = canvas.grid(layer)
    stamp = max((g.stamp for g, _ in maps.values()), default=0.0)
    resampled = [resample_into(target, g, tf) for g, tf in maps.values()]
    canvas.layers[layer] = fuse(resampled) if resampled else canvas.layers[layer]
    return canvas.grid(layer, stamp)


def mark_swept(layer: np.ndarray, grid: GridMap, p0: tuple[float, float], p1: tuple[float, float], radius: float) -> None:
    """Mark (value 1) cells within ``radius`` of the segment p0-p1 in ``layer``
    (same geometry as ``grid``).

    Space a robot's body has driven through cannot hold a static obstacle.
    Clearing it in the merged map removes the "ghost" a robot leaves in its
    teammate's SLAM map where the teammate saw it standing or passing.
    """
    res = grid.resolution
    steps = max(1, int(math.hypot(p1[0] - p0[0], p1[1] - p0[1]) / (res * 2)) + 1)
    r = int(math.ceil(radius / res))
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    disk = (xx * xx + yy * yy) * res * res <= radius * radius
    dr, dc = yy[disk], xx[disk]
    for k in range(steps + 1):
        t = k / steps
        x = p0[0] + t * (p1[0] - p0[0])
        y = p0[1] + t * (p1[1] - p0[1])
        row, col = grid.world_to_cell(x, y)
        rr, cc = row + dr, col + dc
        ok = (rr >= 0) & (rr < grid.height) & (cc >= 0) & (cc < grid.width)
        layer[rr[ok], cc[ok]] = 1


def clear_swept(merged: np.ndarray, swept: np.ndarray) -> np.ndarray:
    out = merged.copy()
    out[(swept > 0) & (out >= 0)] = 0
    return out


def apply_keepout(grid, zones):
    """Mark discs ``(x, y, r)`` as OCCUPIED in place (configured keep-out
    zones: spots where a robot was physically pinned in Gazebo, so both the
    frontier planner and Nav2's global planner route around them)."""
    import numpy as _np

    from .grid import OCCUPIED as _OCC

    if not zones:
        return grid
    rows, cols = _np.indices(grid.data.shape)
    xs, ys = grid.cell_to_world(rows, cols)
    for x, y, r in zones:
        grid.data[(xs - x) ** 2 + (ys - y) ** 2 <= r * r] = _OCC
    return grid
