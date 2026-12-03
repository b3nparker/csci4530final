"""Coordinated frontier selection on the merged map.

Each robot scores frontier clusters with a utility in the spirit of
Burgard et al., "Coordinated multi-robot exploration" (T-RO 2005):

    U(f) = w_gain * unknown_area(f) + w_visual * unseen_by_camera_area(f)
           - w_dist * path_length(robot, f) - w_turn * |heading change|
           - w_coord * max(0, 1 - |f - teammate_goal| / coord_radius)
           - w_voronoi * [f is closer to a teammate than to me]

* path_length is a geodesic (octile) distance on a 0.1 m planning grid
  through known-free, non-inflated cells, so goals behind walls are not
  mistaken for close ones.
* the teammate terms come from the teammates' broadcast poses and goals and
  split the house between robots without a central allocator.
* when no LiDAR frontiers are left but free space was never in a camera's
  view, unseen regions become "visual" targets: a vantage point 2.8-4 m
  away with line of sight (a low camera cannot detect a person it is right
  next to), then a sweep. ``level`` selects the search pass (see coverage.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from .grid import (
    GridMap,
    Pose2D,
    box_sum,
    dilate,
    downsample,
    geodesic_distance,
    label_components,
    line_of_sight,
    wrap_angle,
)
from .coverage import unseen_free_mask


@dataclass
class ExploreParams:
    gain_radius: float = 1.5          # m, half-size of the information-gain window
    w_gain: float = 1.0               # utility per m^2 of unknown space near the goal
    w_visual: float = 0.3             # utility per m^2 of free space no camera has seen
    w_dist: float = 1.0               # cost per metre of path
    w_turn: float = 0.3               # cost per radian the robot must turn
    w_coord: float = 8.0              # peak penalty at a teammate's goal
    coord_radius: float = 3.0         # m, ~LiDAR range: overlap radius around teammate goals
    w_voronoi: float = 3.0            # penalty if a teammate is closer to the frontier
    min_frontier_cells: int = 6       # ignore smaller frontier clusters (fine cells)
    min_visual_area: float = 0.75     # m^2, smallest unseen region worth visiting
    robot_inflation: float = 0.25     # m, clearance required at goals (>= Nav2 robot_radius 0.22)
    pass_inflation: float = 0.17      # m, clearance for passing through (narrow doorways must stay open)
    planning_resolution: float = 0.05 # m; coarser grids fatten walls and close real doorways
    min_gain_m2: float = 0.25         # a target with less gain counts as explored
    min_goal_distance: float = 0.5    # m, skip targets the robot is already on
    blacklist_radius: float = 1.0     # m
    view_min: float = 2.8             # m, vantage distance for camera-coverage targets
    view_max: float = 4.0


@dataclass
class Teammate:
    robot_id: str
    x: float
    y: float
    goal: tuple[float, float] | None = None


@dataclass
class Candidate:
    x: float
    y: float
    yaw: float
    score: float
    gain: float
    visual_gain: float
    distance: float
    size: int
    kind: str = "frontier"  # or "visual"
    penalties: dict = field(default_factory=dict)
    focus: tuple | None = None  # for "visual": the unseen region the vantage point looks at


@dataclass
class BlacklistEntry:
    x: float
    y: float
    until: float


def frontier_mask(grid: GridMap) -> np.ndarray:
    """Known-free cells with at least one 4-connected unknown neighbour."""
    free = grid.free_mask()
    unknown = grid.unknown_mask()
    nb = np.zeros_like(unknown)
    nb[1:, :] |= unknown[:-1, :]
    nb[:-1, :] |= unknown[1:, :]
    nb[:, 1:] |= unknown[:, :-1]
    nb[:, :-1] |= unknown[:, 1:]
    return free & nb


def _min_filter(a: np.ndarray, radius: int) -> np.ndarray:
    out = a.copy()
    h, w = a.shape
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            if dr == 0 and dc == 0:
                continue
            pen = math.hypot(dr, dc)
            src = a[max(0, -dr) : h - max(0, dr), max(0, -dc) : w - max(0, dc)]
            dst = out[max(0, dr) : h - max(0, -dr), max(0, dc) : w - max(0, -dc)]
            np.minimum(dst, src + pen, out=dst)
    return out


class PlanningGrid:
    """Coarse traversability grid + geodesic distances from the robot."""

    def __init__(self, grid: GridMap, pose: Pose2D, params: ExploreParams):
        self.fine = grid
        self.factor = max(1, int(round(params.planning_resolution / grid.resolution)))
        self.coarse = downsample(grid, self.factor)
        infl = int(math.ceil(params.robot_inflation / self.coarse.resolution))
        occ = self.coarse.occupied_mask()
        free = self.coarse.free_mask()
        # goals are only ever placed in cells with the full safety margin...
        self.passable = free & ~dilate(occ, infl)
        # ...while paths may pass closer, like Nav2 does through doorways
        traversable = free & ~dilate(occ, int(math.ceil(params.pass_inflation / self.coarse.resolution)))
        self.passable &= traversable
        start = self._nearest_passable(pose, traversable)
        self.relaxed = False
        if start is not None:
            pass
        else:
            # ...but a robot squeezed into a tight spot (Nav2 can get there:
            # its footprint margin is smaller than ours) must still be able to
            # plan its way out, so distances use a relaxed margin then.
            traversable = free & ~dilate(occ, max(1, int(math.ceil(0.1 / self.coarse.resolution))))
            start = self._nearest_passable(pose, traversable, search_m=1.0)
            self.relaxed = start is not None
        if start is None:
            self.dist = np.full(self.passable.shape, np.inf)
        else:
            self.dist = geodesic_distance(traversable, [start]) * self.coarse.resolution
        # Frontier cells sit next to unknown space, so their own coarse cell is
        # often not "free"; look up the best reachable neighbour instead.
        self.reach = _min_filter(self.dist / self.coarse.resolution, 2) * self.coarse.resolution

    @property
    def reachable_cells(self) -> int:
        return int(np.isfinite(self.dist).sum())

    def _nearest_passable(self, pose: Pose2D, mask: np.ndarray, search_m: float = 0.6):
        r, c = self.coarse.world_to_cell(pose.x, pose.y)
        rad = int(math.ceil(search_m / self.coarse.resolution))
        best, best_d = None, math.inf
        h, w = mask.shape
        for rr in range(r - rad, r + rad + 1):
            for cc in range(c - rad, c + rad + 1):
                if 0 <= rr < h and 0 <= cc < w and mask[rr, cc]:
                    d = (rr - r) ** 2 + (cc - c) ** 2
                    if d < best_d:
                        best, best_d = (rr, cc), d
        return best

    def distance_to(self, x: float, y: float) -> float:
        r, c = self.coarse.world_to_cell(x, y)
        if not self.coarse.in_bounds(r, c):
            return math.inf
        return float(self.reach[r, c])

    def distances_for_fine_cells(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        rr = np.clip(rows // self.factor, 0, self.reach.shape[0] - 1)
        cc = np.clip(cols // self.factor, 0, self.reach.shape[1] - 1)
        return self.reach[rr, cc]

    def goal_near(self, rows: np.ndarray, cols: np.ndarray, radius_cells: int = 3):
        """A reachable, inflation-free coarse cell next to a frontier cluster
        (given as fine-grid cells), closest to the cluster centroid.

        Frontier cells hug walls and unknown space; sending them to Nav2 as
        goals gets them rejected or aborted, so we stand off slightly.
        Returns (x, y, path_distance) or None.
        """
        H, W = self.passable.shape
        rr = np.clip(rows // self.factor, 0, H - 1)
        cc = np.clip(cols // self.factor, 0, W - 1)
        near = np.zeros((H, W), dtype=bool)
        near[rr, cc] = True
        near = dilate(near, radius_cells)
        ok = near & self.passable & np.isfinite(self.dist)
        if not ok.any():
            return None
        gr, gc = np.nonzero(ok)
        fx, fy = self.fine.cell_to_world(rows, cols)
        cx, cy = float(np.mean(fx)), float(np.mean(fy))
        xs, ys = self.coarse.cell_to_world(gr, gc)
        i = int(np.argmin((xs - cx) ** 2 + (ys - cy) ** 2))
        return float(xs[i]), float(ys[i]), float(self.dist[gr[i], gc[i]])


class FrontierPlanner:
    def __init__(self, params: ExploreParams | None = None):
        self.p = params or ExploreParams()
        self.last_reachable_cells = 0

    # ----------------------------------------------------------------- gains
    def _gain_maps(self, grid: GridMap, coverage: GridMap | None, level: int = 1):
        r = max(1, int(round(self.p.gain_radius / grid.resolution)))
        cell_area = grid.resolution ** 2
        unknown_gain = box_sum(grid.unknown_mask(), r) * cell_area
        visual_gain = box_sum(unseen_free_mask(grid, coverage, level), r) * cell_area
        return unknown_gain, visual_gain

    def target_gain(self, grid: GridMap, coverage: GridMap | None, x: float, y: float, kind: str = "frontier",
                    level: int = 1, focus: tuple | None = None) -> float:
        """Remaining information gain at a target (m^2); for visual targets,
        the unseen area around the region it looks at (``focus``)."""
        if kind == "visual" and focus is not None:
            x, y = focus
        r = max(1, int(round(self.p.gain_radius / grid.resolution)))
        row, col = grid.world_to_cell(x, y)
        r0, r1 = max(0, row - r), min(grid.height, row + r + 1)
        c0, c1 = max(0, col - r), min(grid.width, col + r + 1)
        if r1 <= r0 or c1 <= c0:
            return 0.0
        area = grid.resolution ** 2
        if kind == "visual":
            unseen = unseen_free_mask(grid, coverage, level)
            return float(unseen[r0:r1, c0:c1].sum() * area)
        return float(grid.unknown_mask()[r0:r1, c0:c1].sum() * area)

    # --------------------------------------------------------------- scoring
    def _penalties(self, x: float, y: float, pose: Pose2D, teammates: list[Teammate]) -> dict:
        pen = {"coord": 0.0, "voronoi": 0.0}
        d_self = math.hypot(x - pose.x, y - pose.y)
        for tm in teammates:
            if tm.goal is not None:
                d_goal = math.hypot(x - tm.goal[0], y - tm.goal[1])
                pen["coord"] += self.p.w_coord * max(0.0, 1.0 - d_goal / self.p.coord_radius)
            if math.hypot(x - tm.x, y - tm.y) < d_self:
                pen["voronoi"] += self.p.w_voronoi
        return pen

    def _blacklisted(self, x: float, y: float, blacklist: list[BlacklistEntry], now: float) -> bool:
        return any(b.until > now and math.hypot(x - b.x, y - b.y) < self.p.blacklist_radius for b in blacklist)

    def _make(self, x, y, pose, dist, gain, vgain, size, kind, teammates):
        heading = math.atan2(y - pose.y, x - pose.x)
        turn = abs(wrap_angle(heading - pose.yaw))
        pen = self._penalties(x, y, pose, teammates)
        score = (
            self.p.w_gain * gain
            + self.p.w_visual * vgain
            - self.p.w_dist * dist
            - self.p.w_turn * turn
            - pen["coord"]
            - pen["voronoi"]
        )
        return Candidate(float(x), float(y), heading, float(score), float(gain), float(vgain), float(dist), int(size), kind, pen)

    def evaluate(
        self,
        grid: GridMap,
        pose: Pose2D,
        teammates: list[Teammate] | None = None,
        coverage: GridMap | None = None,
        blacklist: list[BlacklistEntry] | None = None,
        now: float = 0.0,
        include_visual: bool = True,
        level: int = 1,
    ) -> list[Candidate]:
        """All feasible candidates, best first."""
        teammates = teammates or []
        blacklist = blacklist or []
        plan = PlanningGrid(grid, pose, self.p)
        self.last_reachable_cells = plan.reachable_cells
        unknown_gain, visual_gain = self._gain_maps(grid, coverage, level)

        cands: list[Candidate] = []
        labels, n = label_components(frontier_mask(grid))
        if n:
            sizes = np.bincount(labels.ravel(), minlength=n + 1)
            for lab in range(1, n + 1):
                if sizes[lab] < self.p.min_frontier_cells:
                    continue
                rows, cols = np.nonzero(labels == lab)
                goal = plan.goal_near(rows, cols)
                if goal is None:
                    continue
                x, y, d = goal
                if math.hypot(x - pose.x, y - pose.y) < self.p.min_goal_distance:
                    continue
                if self._blacklisted(x, y, blacklist, now):
                    continue
                gr, gc = grid.world_to_cell(x, y)
                gr = min(max(gr, 0), grid.height - 1)
                gc = min(max(gc, 0), grid.width - 1)
                # gain measured around the frontier itself, not the stand-off goal
                xs, ys = grid.cell_to_world(rows, cols)
                k = int(np.argmin((xs - x) ** 2 + (ys - y) ** 2))
                g = float(max(unknown_gain[rows[k], cols[k]], unknown_gain[gr, gc]))
                if g < self.p.min_gain_m2:
                    continue
                cands.append(self._make(x, y, pose, d, g, float(visual_gain[gr, gc]), int(sizes[lab]), "frontier", teammates))

        if not cands and include_visual and coverage is not None:
            cands = self._visual_candidates(grid, coverage, pose, plan, teammates, blacklist, now, level)

        cands.sort(key=lambda c: c.score, reverse=True)
        return cands

    def _visual_candidates(self, grid, coverage, pose, plan, teammates, blacklist, now, level=1):
        unseen = unseen_free_mask(grid, coverage, level)
        f = plan.factor
        h, w = unseen.shape
        H, W = plan.passable.shape
        pad = np.zeros((H * f, W * f), dtype=bool)
        pad[:h, :w] = unseen
        coarse_unseen = (pad.reshape(H, f, W, f).mean(axis=(1, 3)) >= 0.5) & plan.coarse.free_mask()
        labels, n = label_components(coarse_unseen)
        reachable = plan.passable & np.isfinite(plan.dist)
        rr_all, cc_all = np.nonzero(reachable)
        if rr_all.size == 0:
            return []
        vx_all, vy_all = plan.coarse.cell_to_world(rr_all, cc_all)
        d_all = plan.dist[rr_all, cc_all]
        out = []
        cell_area = plan.coarse.resolution ** 2
        for lab in range(1, n + 1):
            rows, cols = np.nonzero(labels == lab)
            area = rows.size * cell_area
            if area < self.p.min_visual_area:
                continue
            xs, ys = plan.coarse.cell_to_world(rows, cols)
            i = int(np.argmin((xs - xs.mean()) ** 2 + (ys - ys.mean()) ** 2))
            fx, fy = float(xs[i]), float(ys[i])  # focus: a cell inside the region
            ring = np.hypot(vx_all - fx, vy_all - fy)
            ok = (ring >= self.p.view_min) & (ring <= self.p.view_max)
            if not ok.any():
                continue
            best = None
            for j in np.argsort(np.where(ok, d_all, np.inf))[:60]:
                if not ok[j]:
                    break
                x, y = float(vx_all[j]), float(vy_all[j])
                if self._blacklisted(x, y, blacklist, now):
                    continue
                if math.hypot(x - pose.x, y - pose.y) < self.p.min_goal_distance:
                    continue
                if line_of_sight(grid, x, y, fx, fy):
                    best = (x, y, float(d_all[j]))
                    break
            if best is None:
                continue
            x, y, d = best
            c = self._make(x, y, pose, d, 0.0, area, rows.size, "visual", teammates)
            c.focus = (fx, fy)
            out.append(c)
        return out

    def best(self, *args, **kwargs) -> Candidate | None:
        c = self.evaluate(*args, **kwargs)
        return c[0] if c else None
