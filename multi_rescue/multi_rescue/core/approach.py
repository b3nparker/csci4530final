"""Choosing where each robot should stand next to the victim.

Success needs both robots within 2 m of the victim, and confirmation needs
the second robot's camera to see the victim. Each robot therefore picks a
"slot" on rings around the victim estimate that is:

* not inside or too close to an obstacle (``clearance``),
* in line of sight of the victim (walls block it, unknown space does not,
  because the finder may have seen the victim from beyond LiDAR range),
* far enough from teammates' positions and slots that the two TurtleBots
  do not fight for the same spot,
* cheapest to reach (geodesic distance when known, else Euclidean plus a
  penalty for standing in unmapped space).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable


from .grid import GridMap, Pose2D, dilate, line_of_sight


@dataclass
class ApproachParams:
    radii: tuple = (0.9, 1.1, 1.3)
    n_angles: int = 16
    clearance: float = 0.3
    teammate_separation: float = 0.9
    unknown_penalty: float = 3.0   # m-equivalent; slots in unmapped space only as a last resort
    radius_weight: float = 0.5  # mild preference for closer slots


@dataclass
class Slot:
    x: float
    y: float
    yaw: float  # facing the victim
    cost: float
    fallback: bool = False


def choose_slot(
    grid: GridMap | None,
    victim: tuple[float, float],
    robot: Pose2D,
    avoid: list[tuple[float, float]] | None = None,
    params: ApproachParams | None = None,
    path_distance: Callable[[float, float], float] | None = None,
) -> Slot:
    p = params or ApproachParams()
    avoid = avoid or []
    vx, vy = victim
    blocked = None
    if grid is not None:
        blocked = dilate(grid.occupied_mask(), int(math.ceil(p.clearance / grid.resolution)))

    best: Slot | None = None
    for r in p.radii:
        for k in range(p.n_angles):
            a = 2.0 * math.pi * k / p.n_angles
            x, y = vx + r * math.cos(a), vy + r * math.sin(a)
            if any(math.hypot(x - ax, y - ay) < p.teammate_separation for ax, ay in avoid):
                continue
            unknown = False
            if grid is not None:
                row, col = grid.world_to_cell(x, y)
                if grid.in_bounds(row, col):
                    if blocked[row, col]:
                        continue
                    unknown = grid.data[row, col] < 0
                else:
                    unknown = True
                if not line_of_sight(grid, x, y, vx, vy):
                    continue
            d = path_distance(x, y) if path_distance is not None else math.inf
            if not math.isfinite(d):
                d = math.hypot(x - robot.x, y - robot.y) + p.unknown_penalty
            elif unknown:
                d += p.unknown_penalty
            cost = d + p.radius_weight * r
            if best is None or cost < best.cost:
                best = Slot(x, y, math.atan2(vy - y, vx - x), cost)
    if best is not None:
        return best
    # Nothing passed the checks (e.g. victim seen in a cramped corner): aim at
    # the point 1 m short of the victim on the robot's side and let Nav2 cope.
    a = math.atan2(robot.y - vy, robot.x - vx)
    r = p.radii[0]
    x, y = vx + r * math.cos(a), vy + r * math.sin(a)
    return Slot(x, y, math.atan2(vy - y, vx - x), math.inf, fallback=True)


def slot_conflicts(slot: tuple[float, float], others: list[tuple[float, float]], separation: float) -> bool:
    return any(math.hypot(slot[0] - x, slot[1] - y) < separation for x, y in others)

