"""Fitting a camera to known pool geometry.

Observations:
* **lines**: a world polyline (e.g. a lane rope at Y = 2.5 m, Z = 0, or a floor line at Z = -depth) and the picture
  points found on it (any number, any order). The residual is each picture point's distance to the projected line,
  so the points need no correspondence along the line.
* **points**: a known world point and its pixel (e.g. a T-mark, a rope meeting the end wall).
Items flagged ``floor`` sit on the pool floor; their Z follows the fitted pool depth.

Unknowns: focal length, k1, k2, rotation (relative to a start orientation), position (relative to a guess, with a
prior of ``sigma`` metres) and, if any floor item is used, the pool depth (prior ``depth`` +- ``depth_sigma``).
The fit runs from several starts (focal lengths, lens bending, yaw) and keeps the lowest cost.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from .camera import Camera, look_at, rodrigues, rot_z


@dataclass
class Line:
    P: np.ndarray                 # world points (N x 3); Z ignored for floor lines
    pts: np.ndarray               # picture points (M x 2)
    weight: float = 1.0
    floor: bool = False
    name: str = ""
    y: Optional[float] = None     # across-pool position of a line along the pool (for the metric check)


@dataclass
class Point:
    P: np.ndarray                 # world point (3,)
    uv: np.ndarray                # pixel (2,)
    weight: float = 1.0
    floor: bool = False
    name: str = ""


@dataclass
class Setup:
    width: int
    height: int
    C0: np.ndarray                # position guess (m)
    target: np.ndarray            # a world point near the middle of the view
    sigma: np.ndarray = field(default_factory=lambda: np.array([2.0, 2.0, 1.0]))
    depth: float = 2.0
    depth_sigma: float = 0.5
    lines: List[Line] = field(default_factory=list)
    points: List[Point] = field(default_factory=list)


@dataclass
class Result:
    camera: Camera
    depth: float
    cost: float
    q: np.ndarray
    R0: np.ndarray


def _camera(q, s: Setup, R0) -> Camera:
    return Camera(q[0], q[1], q[2], rodrigues(q[3:6]) @ R0, np.asarray(s.C0, float) + q[6:9], s.width, s.height)


def _with_depth(P, depth):
    P = np.array(P, float)
    P[..., 2] = -depth
    return P


def residuals(q, s: Setup, R0) -> np.ndarray:
    cam = _camera(q, s, R0)
    depth = s.depth + q[9]
    res = []
    for ln in s.lines:
        uv, ok = cam.project(_with_depth(ln.P, depth) if ln.floor else ln.P)
        w = np.sqrt(ln.weight * 100.0 / max(len(ln.pts), 1))
        if ok.sum() < 10:
            res.append(np.full(len(ln.pts), 100.0) * w)
            continue
        dist, _ = cKDTree(uv[ok]).query(ln.pts)
        res.append(np.minimum(dist, 100.0) * w)
    for p in s.points:
        uv, ok = cam.project((_with_depth(p.P, depth) if p.floor else np.asarray(p.P, float))[None], soft=True)
        e = (uv[0] - p.uv) if ok[0] else np.array([300.0, 300.0])
        res.append(np.clip(e, -300, 300) * np.sqrt(p.weight * 10.0))
    rr = np.linspace(0, cam.rmax(), 20)
    res.append(np.maximum(0.0, 0.2 - (1 + 3 * q[1] * rr ** 2 + 5 * q[2] * rr ** 4)) * 500.0)   # lens must not fold
    res.append(q[6:9] / np.asarray(s.sigma, float) * 3.0)                                        # position prior
    res.append([q[2] / 0.3 * 2.0])
    res.append([q[9] / s.depth_sigma * 3.0])                                                     # depth prior
    return np.concatenate([np.ravel(r) for r in res])


def _bounds(s: Setup):
    sig = np.asarray(s.sigma, float)
    ds = 3 * s.depth_sigma
    lb = [0.15 * s.width, -0.9, -0.6, -1.2, -1.2, -1.2, *(-4 * sig), max(-ds, 0.8 - s.depth)]
    ub = [2.5 * s.width, 0.6, 0.6, 1.2, 1.2, 1.2, *(4 * sig), ds]
    return np.array(lb), np.array(ub)


def starts(s: Setup, focal_factors=(0.3, 0.47, 0.7, 1.0), k1s=(-0.25, 0.0), yaws=(-25, 0, 25)):
    R = look_at(s.C0, s.target)
    return [(ff * s.width, k1, R @ rot_z(np.radians(yaw))) for ff in focal_factors for k1 in k1s for yaw in yaws]


def calibrate(s: Setup, start_list: Optional[Sequence] = None, max_nfev: int = 150) -> Optional[Result]:
    lb, ub = _bounds(s)
    best = None
    for f0, k10, R0 in (start_list if start_list is not None else starts(s)):
        q0 = np.clip(np.array([f0, k10, 0, 0, 0, 0, 0, 0, 0, 0], float), lb + 1e-9, ub - 1e-9)
        try:
            r = least_squares(residuals, q0, args=(s, R0), bounds=(lb, ub), loss="soft_l1", f_scale=3.0,
                              max_nfev=max_nfev, diff_step=1e-4)
        except (ValueError, np.linalg.LinAlgError):
            continue
        if best is None or r.cost < best[0].cost:
            best = (r, R0)
    if best is None:
        return None
    r, R0 = best
    return Result(_camera(r.x, s, R0), s.depth + r.x[9], float(r.cost), r.x, R0)


def refit(s: Setup, prev: Result, max_nfev: int = 200) -> Result:
    lb, ub = _bounds(s)
    r = least_squares(residuals, np.clip(prev.q, lb + 1e-9, ub - 1e-9), args=(s, prev.R0), bounds=(lb, ub),
                      loss="soft_l1", f_scale=3.0, max_nfev=max_nfev, diff_step=1e-4)
    return Result(_camera(r.x, s, prev.R0), s.depth + r.x[9], float(r.cost), r.x, prev.R0)


def line_error_m(cam: Camera, ln: Line, depth: float) -> np.ndarray:
    """Across-pool error (m) of each picture point of a line along the pool, mapped back to its plane."""
    XY, ok = cam.pixel_to_floor(ln.pts, depth) if ln.floor else cam.pixel_to_plane(ln.pts)
    y = ln.y if ln.y is not None else float(np.median(ln.P[:, 1]))
    return np.abs(XY[ok, 1] - y)


def point_error_m(cam: Camera, p: Point, depth: float) -> float:
    XY, ok = cam.pixel_to_floor(p.uv[None], depth) if p.floor else cam.pixel_to_plane(p.uv[None], float(p.P[2]))
    return float(np.hypot(*(XY[0] - p.P[:2]))) if ok[0] else float("inf")


def leave_one_out(s: Setup, res: Result) -> List[dict]:
    """For every line and point: refit without it, then measure its error in metres. An honest accuracy check:
    the item being measured had no say in the fit."""
    out = []
    items = [("line", i) for i in range(len(s.lines))] + [("point", i) for i in range(len(s.points))]
    for kind, i in items:
        sub = Setup(**{**s.__dict__, "lines": [l for k, l in enumerate(s.lines) if not (kind == "line" and k == i)],
                       "points": [p for k, p in enumerate(s.points) if not (kind == "point" and k == i)]})
        r = refit(sub, res)
        if kind == "line":
            e = line_error_m(r.camera, s.lines[i], r.depth)
            out.append(dict(item=s.lines[i].name or f"line {i}", kind=kind,
                            median_m=float(np.median(e)) if len(e) else np.nan,
                            p90_m=float(np.percentile(e, 90)) if len(e) else np.nan))
        else:
            e = point_error_m(r.camera, s.points[i], r.depth)
            out.append(dict(item=s.points[i].name or f"point {i}", kind=kind, median_m=e, p90_m=e))
    return out
