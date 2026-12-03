"""A synthetic floor plan loosely shaped like the TurtleBot3 house.

It is *not* the Gazebo house. It exists so the behaviour tree, exploration
and coordination logic can be exercised offline with the same victim
location (6.1, -4.4) and spawn poses as the Gazebo setup: rooms, doors,
furniture and a victim in a far room.
"""

from __future__ import annotations

import numpy as np

from ..core.grid import FREE, OCCUPIED, GridMap

XMIN, XMAX, YMIN, YMAX = -7.5, 7.5, -5.5, 5.5
VICTIM = (6.1, -4.4)
SPAWNS = {"tb3_0": (-2.5, 3.5, 0.0), "tb3_1": (-2.0, 1.0, 0.0)}


def make_house(resolution: float = 0.05, wall: float = 0.15) -> GridMap:
    pad = 1.0
    ox, oy = XMIN - pad, YMIN - pad
    w = int(round((XMAX - XMIN + 2 * pad) / resolution))
    h = int(round((YMAX - YMIN + 2 * pad) / resolution))
    data = np.full((h, w), FREE, dtype=np.int8)
    g = GridMap(data, resolution, ox, oy)

    def box(x0, y0, x1, y1):
        r0, c0 = g.world_to_cell(min(x0, x1), min(y0, y1))
        r1, c1 = g.world_to_cell(max(x0, x1), max(y0, y1))
        data[max(r0, 0) : r1 + 1, max(c0, 0) : c1 + 1] = OCCUPIED

    def hwall(y, x0, x1, doors=()):
        xs = [x0]
        for a, b in sorted(doors):
            xs += [a, b]
        xs.append(x1)
        for a, b in zip(xs[0::2], xs[1::2]):
            box(a, y - wall / 2, b, y + wall / 2)

    def vwall(x, y0, y1, doors=()):
        ys = [y0]
        for a, b in sorted(doors):
            ys += [a, b]
        ys.append(y1)
        for a, b in zip(ys[0::2], ys[1::2]):
            box(x - wall / 2, a, x + wall / 2, b)

    # outer shell
    hwall(YMIN, XMIN, XMAX)
    hwall(YMAX, XMIN, XMAX)
    vwall(XMIN, YMIN, YMAX)
    vwall(XMAX, YMIN, YMAX)
    # west wing (two rooms)
    vwall(-4.5, YMIN, YMAX, doors=[(1.0, 2.0), (-3.2, -2.2)])
    hwall(-1.0, XMIN, -4.5, doors=[(-6.6, -5.6)])
    # east wing: north room + south room (victim)
    vwall(1.0, YMIN, YMAX, doors=[(2.4, 3.4), (-1.2, -0.2)])
    hwall(0.5, 1.0, XMAX, doors=[(3.8, 4.8)])
    vwall(4.0, YMIN, -1.5, doors=[(-3.6, -2.6)])
    # furniture
    box(2.5, 2.8, 3.5, 3.4)      # sofa, north-east room
    box(5.5, 3.0, 6.5, 4.5)      # bed
    box(-2.0, -3.4, -0.8, -2.6)  # table, hall
    box(-6.8, 3.5, -5.8, 4.2)    # cabinet, north-west room
    box(2.0, -4.6, 2.8, -3.6)    # shelf, south-west of victim room
    box(5.0, -2.0, 5.6, -1.4)    # chair, victim room
    return g
