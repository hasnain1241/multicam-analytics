"""Recognising a fixed camera by what it sees, and carrying its lanes over to a new recording.

Recorder channel numbers often change between sessions, so cameras are identified by view: ORB features of the
background picture are matched to a reference picture of every camera, with a RANSAC homography. When the camera has
not moved much, the reference lanes are warped through that homography instead of being found again.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import cv2
import numpy as np

from .curves import eval_w

Box = Tuple[int, int, int, int]


def features(rgb: np.ndarray, ignore: Sequence[Box] = (), n: int = 4000):
    """ORB keypoints + descriptors on a contrast-equalised grey picture; ``ignore`` boxes (clock, labels) masked."""
    g = cv2.createCLAHE(3.0, (8, 8)).apply(cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY))
    m = np.full(g.shape, 255, np.uint8)
    for x, y, w, h in ignore:
        m[y:y + h, x:x + w] = 0
    return cv2.ORB_create(n).detectAndCompute(g, m)


def match_views(fa, fb, ratio: float = 0.8, ransac_px: float = 4.0):
    """Homography taking picture a to picture b: (inlier points, H or None, median error px or None)."""
    (ka, da), (kb, db) = fa, fb
    if da is None or db is None or len(ka) < 12 or len(kb) < 12:
        return 0, None, None
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < ratio * p[1].distance]
    if len(good) < 12:
        return len(good), None, None
    A = np.float32([ka[g.queryIdx].pt for g in good])
    B = np.float32([kb[g.trainIdx].pt for g in good])
    Hm, inl = cv2.findHomography(A, B, cv2.RANSAC, ransac_px)
    if Hm is None:
        return 0, None, None
    inl = inl.ravel().astype(bool)
    if inl.sum() < 4:
        return int(inl.sum()), None, None
    err = np.linalg.norm(cv2.perspectiveTransform(A[inl].reshape(-1, 1, 2), Hm).reshape(-1, 2) - B[inl], axis=1)
    return int(inl.sum()), Hm, float(np.median(err))


def identify(rgb: np.ndarray, refs: Dict[str, tuple], min_points: int = 40, margin: float = 2.0,
             ignore: Sequence[Box] = ()) -> Tuple[Optional[str], dict]:
    """Which reference view this picture is. ``refs`` = {name: features(reference picture)}. The best must have
    >= ``min_points`` inliers and ``margin`` times more than the runner-up, else None. Returns (name, scores)."""
    fv = features(rgb, ignore)
    scores = {k: match_views(f, fv) for k, f in refs.items()}
    order = sorted(scores, key=lambda k: -scores[k][0])
    n1 = scores[order[0]][0]
    n2 = scores[order[1]][0] if len(order) > 1 else 0
    return (order[0] if n1 >= min_points and n1 >= margin * max(n2, 1) else None), scores


def mean_shift(Hm: np.ndarray, shape) -> float:
    """Average movement (px) of a grid of points under the homography: how far the camera moved."""
    h, w = shape[:2]
    gx, gy = np.meshgrid(np.linspace(0.1 * w, 0.9 * w, 8), np.linspace(0.1 * h, 0.9 * h, 5))
    p = np.stack([gx.ravel(), gy.ravel()], 1).astype(np.float32).reshape(-1, 1, 2)
    return float(np.mean(np.linalg.norm(cv2.perspectiveTransform(p, Hm).reshape(-1, 2) - p.reshape(-1, 2), axis=1)))


def warp_curve(b: dict, Hm: np.ndarray, vertical: bool, shape) -> dict:
    """Warp one saved boundary (``{coeffs, range, ...}``) through the homography and refit it."""
    h, w = shape[:2]
    lo, hi = b["range"]
    uu = np.linspace(min(lo, 0), max(hi, (h if vertical else w) - 1), 200)
    ww = np.polyval(b["coeffs"], uu)
    pts = np.stack([ww, uu], 1) if vertical else np.stack([uu, ww], 1)
    q = cv2.perspectiveTransform(pts.astype(np.float32).reshape(-1, 1, 2), Hm).reshape(-1, 2)
    u2, w2 = (q[:, 1], q[:, 0]) if vertical else (q[:, 0], q[:, 1])
    seen = (uu >= lo) & (uu <= hi)
    return dict(c=np.polyfit(u2, w2, 2), lo=float(u2[seen].min()), hi=float(u2[seen].max()), thick=8.0,
                estimated=bool(b.get("estimated", False)))


def carry_lanes(saved: dict, Hm: np.ndarray, shape) -> list:
    """All boundaries of a saved ``lanes_to_json`` result, warped into the new picture."""
    vertical = saved["rope_direction"] == "up-down"
    return [warp_curve(b, Hm, vertical, shape) for b in saved["boundaries"]]


def curve_points(b: dict, vertical: bool, n: int = 50) -> np.ndarray:
    """n (x, y) points along a boundary's fitted range."""
    uu = np.linspace(b["lo"], b["hi"], n)
    ww = eval_w(b, uu)
    return np.stack([ww, uu], 1) if vertical else np.stack([uu, ww], 1)
