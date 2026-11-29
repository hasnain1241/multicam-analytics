"""Known geometry of a lane pool, used as calibration targets.

Lane ropes run along the pool (X) at fixed Y; lane centre lines are painted on the floor, ending in a T a fixed
distance before each end wall. Lane widths are given one per lane (outer lanes are often wider).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np


@dataclass
class Pool:
    length: float = 50.0
    lane_widths: List[float] = field(default_factory=lambda: [2.5] * 8)
    depth: float = 2.0
    t_mark_from_wall: float = 2.0

    @property
    def width(self) -> float:
        return float(sum(self.lane_widths))

    def rope_y(self) -> List[float]:
        """Y of every boundary: the near pool edge (0), the ropes between lanes, the far edge."""
        return [0.0] + list(np.cumsum(self.lane_widths).astype(float))

    def lane_centre_y(self) -> List[float]:
        b = self.rope_y()
        return [(b[k] + b[k + 1]) / 2 for k in range(len(self.lane_widths))]

    def lane_of_y(self, y: float) -> int:
        """0-based lane at across-pool position ``y`` (-1 outside the pool)."""
        b = self.rope_y()
        for k in range(len(b) - 1):
            if b[k] <= y < b[k + 1]:
                return k
        return -1

    def t_mark_points(self, lane: int) -> np.ndarray:
        """The two T crossings of a lane's floor line (Z = -depth)."""
        y = self.lane_centre_y()[lane]
        return np.array([[self.t_mark_from_wall, y, -self.depth], [self.length - self.t_mark_from_wall, y, -self.depth]])


def world_line(y: float, x0: float, x1: float, n: int = 500, z: float = 0.0) -> np.ndarray:
    """n points of a straight line along the pool at Y = y, Z = z, from X = x0 to x1."""
    xs = np.linspace(x0, x1, n)
    return np.stack([xs, np.full(n, float(y)), np.full(n, float(z))], 1)
