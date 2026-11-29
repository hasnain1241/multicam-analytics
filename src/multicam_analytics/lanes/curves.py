"""Lane boundaries as 2nd-order curves ``w = a*u^2 + b*u + c`` along the rope direction.

``u`` runs along the rope (x for ropes running left-right in the picture, y for up-down ones) and ``w`` across it.
A curve is a dict ``{c: [a, b, c], lo, hi, thick, ...}``; outside [lo, hi] it continues along the end tangent.
"""
from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np


def eval_w(r: dict, uu) -> np.ndarray:
    uu = np.asarray(uu, float)
    c, lo, hi = np.asarray(r["c"], float), r["lo"], r["hi"]
    d = np.polyder(c)
    w = np.polyval(c, np.clip(uu, lo, hi))
    w = np.where(uu < lo, w + np.polyval(d, lo) * (uu - lo), w)
    return np.where(uu > hi, w + np.polyval(d, hi) * (uu - hi), w)


def curve_xy(r: dict, vertical: bool, step: float = 1.0, lo=None, hi=None) -> Tuple[np.ndarray, np.ndarray]:
    uu = np.arange(r["lo"] if lo is None else lo, (r["hi"] if hi is None else hi) + step, step)
    ww = eval_w(r, uu)
    return (ww, uu) if vertical else (uu, ww)


def position(r: dict, vertical: bool, shape) -> float:
    """Where the curve crosses the middle of the picture, across the rope direction."""
    h, w = shape[:2]
    return float(eval_w(r, (h if vertical else w) / 2))


def mean_gap(a: dict, b: dict) -> float:
    lo, hi = max(a["lo"], b["lo"]), min(a["hi"], b["hi"])
    if hi - lo < 20:
        lo, hi = min(a["lo"], b["lo"]), max(a["hi"], b["hi"])
    uu = np.linspace(lo, hi, 50)
    return float(np.mean(np.abs(eval_w(a, uu) - eval_w(b, uu))))


def crosses(a: dict, b: dict) -> bool:
    """True if two curves cross inside the part of the picture both cover (lane ropes never do)."""
    lo, hi = max(a["lo"], b["lo"]), min(a["hi"], b["hi"])
    if hi - lo < 20:
        return False
    uu = np.linspace(lo, hi, 60)
    d = eval_w(a, uu) - eval_w(b, uu)
    return bool(np.any(d > 3) and np.any(d < -3))


def fit_curves(cand: np.ndarray, vertical: bool, max_n: int = 16, min_cov: float = 0.22,
               tol: float = 4.0) -> List[dict]:
    """Find up to ``max_n`` curves in a 0/1 evidence mask. Each is proposed from a straight Hough segment of the
    remaining evidence, grown along the rope and refined to 2nd order; the proposal covering most of the picture
    wins, its pixels are removed, repeat. Deterministic (same picture -> same result)."""
    H, W = cand.shape
    ys, xs = np.nonzero(cand)
    u, w = ((ys, xs) if vertical else (xs, ys))
    u, w = u.astype(float), w.astype(float)
    L = H if vertical else W
    alive = np.ones(len(u), bool)
    out = []
    for _ in range(max_n):
        idx = np.flatnonzero(alive)
        if len(idx) < 100:
            break
        m = np.zeros((H, W), np.uint8)
        m[ys[idx], xs[idx]] = 255
        segs = cv2.HoughLinesP(m, 1, np.pi / 180, 30, minLineLength=max(30, int(0.04 * L)), maxLineGap=25)
        if segs is None:
            break
        segs = np.asarray(segs).reshape(-1, 4).astype(float)
        segs = segs[np.argsort(-np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1]))][:60]
        best = None
        for x1, y1, x2, y2 in segs:
            u1, w1, u2, w2 = (y1, x1, y2, x2) if vertical else (x1, y1, x2, y2)
            if abs(u2 - u1) < 5:
                continue
            c = np.array([0.0, (w2 - w1) / (u2 - u1), 0.0])
            c[2] = w1 - c[1] * u1
            for t in (8.0, 5.0, tol):                     # grow along the rope, then tighten
                inl = idx[np.abs(np.polyval(c, u[idx]) - w[idx]) < t]
                if len(inl) < 20:
                    break
                c2 = np.polyfit(u[inl], w[inl], 2)
                if abs(c2[0]) * L * L > L * 0.5:          # too bent to be a rope
                    break
                c = c2
            inl = idx[np.abs(np.polyval(c, u[idx]) - w[idx]) < tol]
            cov = len(np.unique((u[inl] // 8).astype(int)))
            if best is None or cov > best[0]:
                best = (cov, c)
        if best is None or best[0] * 8 < L * min_cov:
            break
        c = best[1]
        r = np.polyval(c, u[idx]) - w[idx]
        core = idx[np.abs(r) < 6]
        thick = max(6.0, 2.5 * float(np.std(r[np.abs(r) < 15])))
        alive[idx[np.abs(r) < thick]] = False
        out.append(dict(c=c, lo=float(u[core].min()), hi=float(u[core].max()), cov=best[0] * 8 / L, thick=thick))
    return out
