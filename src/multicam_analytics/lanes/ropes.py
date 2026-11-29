"""Lane finding above water from lane ropes (classic computer vision, no trained model).

1. **Water** by colour (biggest blue / cyan region, holes filled). Pale water seen from high up gets a looser colour
   test; with ``grey=True`` colourless shaded water is counted too (used as a retry, because it can also take in a
   grey gutter beside the pool).
2. **Rope evidence**: rope-coloured (warm: red / yellow / orange), long thin pieces inside the water, plus strong
   texture across the rope direction (the float pattern).
3. **Curves** fitted to the evidence (``curves.fit_curves``), kept if rope-coloured or patterned, duplicates merged.
4. **Order** from the camera side (where neighbouring ropes are furthest apart, i.e. nearest the camera), keeping
   ropes whose spacing changes plausibly (lanes further away look narrower, never much wider) and never cross.
5. **Lanes**: lane k is the water between boundary k-1 and k (boundary 0 = picture edge on the near side).
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ..tracking.field import fill_holes
from .curves import crosses, curve_xy, eval_w, fit_curves, mean_gap, position

Box = Tuple[int, int, int, int]   # x, y, w, h


def _blank(mask: np.ndarray, boxes: Sequence[Box]) -> None:
    for x, y, w, h in boxes:
        mask[y:y + h, x:x + w] = 0


def water_and_rope_colour(rgb: np.ndarray, grey: bool = False, ignore: Sequence[Box] = ()):
    """(water 0/1, warm rope-coloured long thin pieces 0/1). ``ignore`` = boxes to blank (on-screen text)."""
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)
    water = ((h >= 80) & (h <= 125) & (s > 35) & (v > 45)).astype(np.uint8)
    water = cv2.morphologyEx(water, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(water)
    if n < 2:
        raise ValueError("no water found")
    water = fill_holes((lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8))
    water = cv2.morphologyEx(water, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    if water.mean() < 0.25:        # pale water: looser test, then the outline (convex hull) of that region
        hue_ok = ((h >= 75) & (h <= 125)) | (s < 30) if grey else (h >= 75) & (h <= 125)
        loose = (hue_ok & (s > (3 if grey else 8)) & (v > (110 if grey else 100))).astype(np.uint8)
        loose = cv2.morphologyEx(loose, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
        n2, lab2, st2, _ = cv2.connectedComponentsWithStats(loose)
        if n2 >= 2:
            big = (lab2 == 1 + np.argmax(st2[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
            if big.mean() > 1.5 * water.mean():
                water = np.zeros_like(big)
                cv2.fillPoly(water, [cv2.convexHull(cv2.findNonZero(big))], 1)
    warm = (((h < 75) | (h > 150)) & (s > 90) & (v > 70)).astype(np.uint8) & water
    _blank(warm, ignore)
    warm = cv2.morphologyEx(warm, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(warm)
    keep = np.zeros(n, bool)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < 15:
            continue
        pts = np.column_stack(np.nonzero(lab == i)).astype(np.float32)
        _, (a, b), _ = cv2.minAreaRect(pts)
        L, T = max(a, b), max(1.0, min(a, b))
        keep[i] = (L / T >= 3.0) or (L >= 80 and L / T >= 2)      # long thin pieces only
    return water, keep[lab].astype(np.uint8)


def rope_direction(warm: np.ndarray) -> bool:
    """True if ropes run mostly up-down in the picture (camera at the end of the pool)."""
    lines = cv2.HoughLinesP(warm * 255, 1, np.pi / 180, 50, minLineLength=50, maxLineGap=30)
    if lines is None:
        return False
    L4 = np.asarray(lines).reshape(-1, 4).astype(float)
    ang = np.abs(np.degrees(np.arctan2(L4[:, 3] - L4[:, 1], L4[:, 2] - L4[:, 0])))
    ang = np.minimum(ang, 180 - ang)
    length = np.hypot(L4[:, 2] - L4[:, 0], L4[:, 3] - L4[:, 1])
    return bool(np.sum(length * (ang > 45)) > np.sum(length * (ang <= 45)))


def _along_change(gray, r, vertical, off):
    x, y = curve_xy(r, vertical)
    if vertical:
        x = x + off
    else:
        y = y + off
    v = cv2.remap(gray, x.astype(np.float32)[None], y.astype(np.float32)[None], cv2.INTER_LINEAR).ravel()
    return float(np.mean(np.abs(np.diff(v)))) if len(v) > 5 else 0.0


def check_rope(gray, warm, r, vertical) -> Tuple[float, float]:
    """(share of the curve on rope colour, float pattern = brightness change along the curve vs beside it)."""
    H, W = gray.shape
    x, y = curve_xy(r, vertical, 2.0)
    xi, yi = np.clip(x.astype(int), 0, W - 1), np.clip(y.astype(int), 0, H - 1)
    warm_share = float(np.mean(cv2.dilate(warm, np.ones((5, 5), np.uint8))[yi, xi]))
    t = r["thick"]
    on = np.mean([_along_change(gray, r, vertical, o) for o in (-1, 0, 1)])
    side = np.mean([_along_change(gray, r, vertical, o) for o in (-2.5 * t, 2.5 * t)])
    return warm_share, on / (side + 1e-6)


def detect_ropes(rgb: np.ndarray, grey: bool = False, ignore: Sequence[Box] = ()):
    """(water, warm, vertical, ropes): every rope-like curve found, strongest first."""
    water, warm = water_and_rope_colour(rgb, grey, ignore)
    gray = cv2.GaussianBlur(cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY).astype(np.float32), (3, 3), 0)
    vertical = rope_direction(warm)
    d = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0 if vertical else 1, 1 if vertical else 0, ksize=3))
    tex = cv2.blur(d, (3, 31)) if vertical else cv2.blur(d, (31, 3))
    tex[water == 0] = 0
    cand = ((warm > 0) | (tex > np.percentile(tex[water > 0], 95))).astype(np.uint8)
    _blank(cand, ignore)
    ropes = []
    for r in fit_curves(cand, vertical):
        r["warm"], r["pattern"] = check_rope(gray, warm, r, vertical)
        r["score"] = r["warm"] + 0.25 * min(r["pattern"], 8) + r["cov"]
        if r["warm"] >= 0.25 or r["pattern"] >= 2.2:
            ropes.append(r)
    ropes.sort(key=lambda r: -r["score"])
    kept = []
    for r in ropes:                     # merge duplicates (thick ropes, reflections)
        if all(mean_gap(r, k) > 1.6 * max(r["thick"], k["thick"]) + 6 for k in kept):
            kept.append(r)
    return water, warm, vertical, kept


def near_side_auto(ropes: List[dict], vertical: bool, shape) -> str:
    """The side nearest the camera = where neighbouring ropes are furthest apart."""
    if len(ropes) < 3:
        return "right" if vertical else "bottom"
    gaps = np.diff(sorted(position(r, vertical, shape) for r in ropes))
    k = max(1, len(gaps) // 2)
    if vertical:
        return "left" if gaps[:k].mean() > gaps[-k:].mean() else "right"
    return "top" if gaps[:k].mean() > gaps[-k:].mean() else "bottom"


def order_ropes(ropes: List[dict], vertical: bool, side: str, shape, n: int = 3) -> Tuple[List[dict], float]:
    """Up to ``n`` ropes ordered from ``side``; missing far ropes are continued from the spacing (``estimated``)."""
    H, W = shape[:2]
    far_first = side in ("top", "left")
    ropes = sorted(ropes, key=lambda r: position(r, vertical, shape), reverse=not far_first)
    edge = 0.0 if far_first else float(W if vertical else H)
    chosen, prev_gap, last = [], None, edge
    for r in ropes:
        p = position(r, vertical, shape)
        gap = abs(p - last)
        if gap < 10:
            continue
        if prev_gap is not None and not (0.3 * prev_gap <= gap <= 1.25 * prev_gap):
            break                       # a much bigger jump is not the next rope (far wall, glare, ...)
        if chosen and crosses(chosen[-1], r):
            continue
        if chosen:                      # wall-to-first-rope gap is not a lane spacing
            prev_gap = gap
        chosen.append(r)
        last = p
        if len(chosen) == n:
            break
    while 2 <= len(chosen) < n:         # far rope not seen: continue the spacing, a bit narrower
        a, b = chosen[-2], chosen[-1]
        uu = np.linspace(b["lo"], b["hi"], 30)
        c = np.polyfit(uu, eval_w(b, uu) + 0.85 * (eval_w(b, uu) - eval_w(a, uu)), 2)
        chosen.append(dict(c=c, lo=b["lo"], hi=b["hi"], thick=b["thick"], estimated=True))
    return chosen, edge


def lane_masks(water: np.ndarray, bounds: List[dict], vertical: bool, edge: float, n: Optional[int] = None):
    """Lane k (0-based) = water between boundary k-1 and k; boundary -1 is the picture edge ``edge``."""
    H, W = water.shape
    yy, xx = np.mgrid[0:H, 0:W]
    u, w = (yy, xx) if vertical else (xx, yy)
    walls = [np.full((H, W), edge)] + [eval_w(r, u.ravel()).reshape(H, W) for r in bounds]
    n = len(bounds) if n is None else min(n, len(bounds))
    return [((w >= np.minimum(walls[k], walls[k + 1])) & (w < np.maximum(walls[k], walls[k + 1])) &
             (water > 0)).astype(np.uint8) for k in range(n)]


def detect_lanes(rgb: np.ndarray, n: int = 3, side: str = "auto", ignore: Sequence[Box] = ()) -> dict:
    """Lanes nearest the camera. Retries with shaded (grey) water when fewer than ``n`` lanes are found and keeps
    that only if it finds more. Returns {water, vertical, side, edge, boundaries, masks, how}."""
    def once(grey):
        water, _, vertical, ropes = detect_ropes(rgb, grey, ignore)
        s = near_side_auto(ropes, vertical, rgb.shape) if side == "auto" else side
        bounds, edge = order_ropes(ropes, vertical, s, rgb.shape, n)
        return dict(water=water, vertical=vertical, side=s, edge=edge, boundaries=bounds,
                    masks=lane_masks(water, bounds, vertical, edge, n), how="ropes" + (", shaded water" if grey else ""))
    out = once(False)
    if len(out["masks"]) < n:
        try:
            alt = once(True)
            if len(alt["masks"]) > len(out["masks"]) and alt["water"].mean() > out["water"].mean() + 0.03:
                out = alt
        except ValueError:
            pass
    return out


def lanes_to_json(res: dict) -> dict:
    """The parts of a ``detect_lanes`` result worth saving (curves, not masks)."""
    return dict(rope_direction="up-down" if res["vertical"] else "left-right", near_side=res["side"],
                edge=res["edge"], how=res["how"],
                boundaries=[dict(name=f"boundary {k + 1}", coeffs=[float(v) for v in b["c"]],
                                 range=[float(b["lo"]), float(b["hi"])], estimated=bool(b.get("estimated", False)))
                            for k, b in enumerate(res["boundaries"])])


def lane_of_point(x: float, y: float, bounds: List[dict], vertical: bool, edge: float) -> int:
    """0-based lane of a picture point (e.g. a box's foot point), -1 if beyond the last boundary."""
    u, w = (y, x) if vertical else (x, y)
    walls = [edge] + [float(eval_w(b, u)) for b in bounds]
    for k in range(len(walls) - 1):
        if min(walls[k], walls[k + 1]) <= w < max(walls[k], walls[k + 1]):
            return k
    return -1
