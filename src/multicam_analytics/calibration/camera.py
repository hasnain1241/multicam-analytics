"""Camera model for fixed pool cameras, with refraction at the water surface.

World frame: X along the pool (m, 0 = start wall), Y across it (m), Z up (0 = water surface). Pinhole camera with
two radial distortion terms (k1, k2) around the picture centre, rotation R (world -> camera, rows = right, down,
forward) and position C.

A camera above the water sees the pool floor through the surface: the ray bends (Snell's law, water n = 1.333), so a
floor point appears where its refracted ray meets the surface. Ignoring this puts floor markings in the wrong place
by tens of centimetres for a 2 m deep pool.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

N_WATER = 1.333


def look_at(C, T) -> np.ndarray:
    """Rotation of a camera at C looking at T with no roll (picture x to the right, y down)."""
    z = np.asarray(T, float) - np.asarray(C, float)
    z /= np.linalg.norm(z)
    x = np.cross(z, [0.0, 0.0, 1.0])
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0.0, 0.0])
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z])


def rot_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def rodrigues(r) -> np.ndarray:
    """Rotation matrix from a rotation vector."""
    r = np.asarray(r, float)
    th = np.linalg.norm(r)
    if th < 1e-12:
        return np.eye(3)
    k = r / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def surface_point(P: np.ndarray, C: np.ndarray, n: float = N_WATER, iters: int = 50) -> np.ndarray:
    """Where underwater points P (N x 3, Z < 0) appear on the surface Z = 0 seen from C above the water: the point
    S on the line between them (seen from above) with sin(a_air) = n sin(a_water). Vectorised bisection."""
    P = np.asarray(P, float)
    h, D = C[2], -P[:, 2]
    v = P[:, :2] - C[None, :2]
    r = np.hypot(v[:, 0], v[:, 1])
    lo, hi = np.zeros_like(r), r.copy()
    for _ in range(iters):
        s = (lo + hi) / 2
        g = s / np.sqrt(s * s + h * h) - n * (r - s) / np.sqrt((r - s) ** 2 + D * D)
        lo, hi = np.where(g < 0, s, lo), np.where(g < 0, hi, s)
    s = (lo + hi) / 2
    out = np.zeros_like(P)
    out[:, :2] = C[None, :2] + v * (s / np.maximum(r, 1e-9))[:, None]
    return out


def undistort_norm(xd, yd, k1, k2, iters: int = 40):
    xu, yu = np.array(xd, float), np.array(yd, float)
    for _ in range(iters):
        r2 = xu * xu + yu * yu
        d = 1 + k1 * r2 + k2 * r2 * r2
        xu, yu = xd / d, yd / d
    return xu, yu


@dataclass
class Camera:
    f: float
    k1: float
    k2: float
    R: np.ndarray
    C: np.ndarray
    width: int
    height: int
    n_water: float = N_WATER

    @property
    def cx(self) -> float:
        return self.width / 2

    @property
    def cy(self) -> float:
        return self.height / 2

    def rmax(self) -> float:
        """Largest normalised radius the lens model is trusted for (a bit beyond the picture corners)."""
        return 1.3 * np.hypot(self.cx, self.cy) / self.f

    def project(self, P, soft: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        """World points (N x 3) -> pixels (N x 2), valid flag. Underwater points are refracted first when the camera
        is above the water. ``soft``: beyond the trusted radius the distortion is held at its edge value instead of
        flagging the point invalid (used in fitting, so off-picture points still pull the model)."""
        P = np.atleast_2d(np.asarray(P, float))
        C = np.asarray(self.C, float)
        if C[2] > 0 and (P[:, 2] < -1e-6).any():
            P = P.copy()
            u = P[:, 2] < -1e-6
            P[u] = surface_point(P[u], C, self.n_water)
        Xc = (P - C) @ np.asarray(self.R).T
        z = Xc[:, 2]
        ok = z > 0.05
        zs = np.where(ok, z, 1.0)
        x, y = Xc[:, 0] / zs, Xc[:, 1] / zs
        r2 = x * x + y * y
        rm2 = self.rmax() ** 2
        if soft:
            r2 = np.minimum(r2, rm2)
        else:
            ok &= r2 < rm2
        d = 1 + self.k1 * r2 + self.k2 * r2 * r2
        return np.stack([self.f * x * d + self.cx, self.f * y * d + self.cy], 1), ok

    def rays(self, uv) -> np.ndarray:
        uv = np.asarray(uv, float).reshape(-1, 2)
        xu, yu = undistort_norm((uv[:, 0] - self.cx) / self.f, (uv[:, 1] - self.cy) / self.f, self.k1, self.k2)
        r = np.stack([xu, yu, np.ones_like(xu)], 1) @ np.asarray(self.R)
        return r / np.linalg.norm(r, axis=1, keepdims=True)

    def pixel_to_plane(self, uv, z: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
        """Pixels -> (X, Y) on the plane Z = z (no refraction), valid flag."""
        r = self.rays(uv)
        rz = np.where(np.abs(r[:, 2]) < 1e-9, -1e-9, r[:, 2])
        t = (z - self.C[2]) / rz
        P = np.asarray(self.C)[None, :] + t[:, None] * r
        return P[:, :2], t > 0

    def pixel_to_floor(self, uv, depth: float) -> Tuple[np.ndarray, np.ndarray]:
        """Pixels -> (X, Y) on the pool floor ``depth`` below the surface, for a camera above the water: the ray
        meets the surface, bends, and goes on to the floor."""
        r = self.rays(uv)
        rz = np.where(np.abs(r[:, 2]) < 1e-9, -1e-9, r[:, 2])
        t = -self.C[2] / rz
        S = np.asarray(self.C)[None, :] + t[:, None] * r
        eta = 1.0 / self.n_water
        cos_i = -r[:, 2]
        k = 1 - eta ** 2 * (1 - cos_i ** 2)
        tr = eta * r + (eta * cos_i - np.sqrt(np.maximum(k, 0)))[:, None] * np.array([0.0, 0.0, 1.0])
        s = depth / np.maximum(-tr[:, 2], 1e-9)
        return (S + s[:, None] * tr)[:, :2], (t > 0) & (cos_i > 0)
