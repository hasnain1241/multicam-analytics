"""Turning raw tracker output into one id per athlete.

Input: a DataFrame of boxes with ``frame, raw_track_id, x1, y1, x2, y2, score`` (one tracker per camera).

1. ``clean_tracks`` finds raw tracks that are not athletes:
   * **outside**: the box's foot point / centre is outside the field of play most of the time (people on the deck),
     or the box is upright with the feet outside (someone standing near the camera whose box overlaps the water);
   * **mirror** (underwater views): the box sits right above a stronger box most of the time - the athlete's mirror
     image on the water surface seen from below;
   * **double**: the box lies mostly inside a stronger box most of the time.
2. ``join_tracks`` gives a track that starts shortly after another one ended, near where that one was heading (or
   where it stopped, e.g. a wall turn), the same id; repeated, so one athlete keeps one id over several gaps.
3. ``drop_weak_short`` removes whole ids that never reach the sure score or last less than ``min_s`` seconds.

``finalize`` runs all three and numbers the ids 1, 2, 3 ... by first appearance.
"""
from __future__ import annotations

from typing import Dict, Optional

import cv2
import numpy as np
import pandas as pd


def clean_tracks(d: pd.DataFrame, field: Optional[np.ndarray], underwater: bool = False, outside_share: float = 0.3,
                 mirror_share: float = 0.6, double_share: float = 0.6, edge_px: int = 10,
                 upright_share: float = 0.8) -> Dict[int, str]:
    """{raw track id: reason} for tracks to remove. ``field`` = 0/1 mask in the same pixels as the boxes."""
    out: Dict[int, str] = {}
    if d.empty:
        return out
    n_rows = d.groupby("raw_track_id").size()
    upright = ((d.y2 - d.y1) > 1.3 * (d.x2 - d.x1)).groupby(d.raw_track_id).mean()
    if field is not None and not underwater:
        wet = cv2.dilate(field.astype(np.uint8), np.ones((2 * edge_px + 1, 2 * edge_px + 1), np.uint8))
        H, W = wet.shape
        cx = ((d.x1 + d.x2) / 2).clip(0, W - 1).astype(int).values
        cy = ((d.y1 + d.y2) / 2).clip(0, H - 1).astype(int).values
        fy = (d.y2 - 0.1 * (d.y2 - d.y1)).clip(0, H - 1).astype(int).values
        inside = pd.Series((wet[cy, cx] > 0) | (wet[fy, cx] > 0), index=d.index).groupby(d.raw_track_id).mean()
        dry_foot = pd.Series(wet[fy, cx] == 0, index=d.index).groupby(d.raw_track_id).mean()
        for t in inside.index:
            if inside[t] < outside_share or (upright.get(t, 0) >= upright_share and dry_foot[t] >= 0.5):
                out[int(t)] = "outside"
    elif not underwater:                 # no field found: athletes in the water lie flat, standing people do not
        for t, u in upright.items():
            if u >= 0.9:
                out[int(t)] = "outside"
    hit_m: Dict[int, set] = {}
    hit_d: Dict[int, set] = {}
    for f, g in d.groupby("frame"):
        if len(g) < 2:
            continue
        b = g[["x1", "y1", "x2", "y2", "score"]].values
        ids = g.raw_track_id.values
        for i in range(len(b)):
            for j in range(len(b)):
                if i == j or ids[i] == ids[j] or b[i, 4] >= b[j, 4]:
                    continue                                   # only against a stronger box of another track
                xo = min(b[i, 2], b[j, 2]) - max(b[i, 0], b[j, 0])
                yo = min(b[i, 3], b[j, 3]) - max(b[i, 1], b[j, 1])
                area_i = max(1.0, (b[i, 2] - b[i, 0]) * (b[i, 3] - b[i, 1]))
                if xo > 0 and yo > 0 and xo * yo / area_i >= 0.6:
                    hit_d.setdefault(int(ids[i]), set()).add(f)
                narrow = min(b[i, 2] - b[i, 0], b[j, 2] - b[j, 0])
                if underwater and xo > 0.5 * narrow and b[i, 3] <= b[j, 1] + 0.25 * (b[j, 3] - b[j, 1]):
                    hit_m.setdefault(int(ids[i]), set()).add(f)
    for hits, share, why in ((hit_m, mirror_share, "mirror"), (hit_d, double_share, "double")):
        for t, frames in hits.items():
            if t not in out and len(frames) >= share * n_rows[t]:
                out[t] = why
    return out


def join_tracks(d: pd.DataFrame, fps: float, join_s: float = 10.0, join_dist: float = 1.5) -> Dict[int, int]:
    """{raw id: final id}. A track B joins the athlete whose latest piece A ended at most ``join_s`` before B starts
    (never overlapping in time) when B starts within ``join_dist`` box sizes of where A was heading or where A
    stopped. Final ids are 1, 2, 3 ... by first appearance."""
    if d.empty:
        return {}
    d = d.sort_values("frame")
    d = d.assign(cx=(d.x1 + d.x2) / 2, cy=(d.y1 + d.y2) / 2, size=np.hypot(d.x2 - d.x1, d.y2 - d.y1))
    tr = {}
    for t, g in d.groupby("raw_track_id"):
        last = g[g.frame >= g.frame.iloc[-1] - fps]           # the last ~1 s gives the speed
        span = max(1, last.frame.iloc[-1] - last.frame.iloc[0])
        tr[int(t)] = dict(start=g.frame.iloc[0], end=g.frame.iloc[-1],
                          first=(g.cx.iloc[0], g.cy.iloc[0]), last=(g.cx.iloc[-1], g.cy.iloc[-1]),
                          v=((last.cx.iloc[-1] - last.cx.iloc[0]) / span, (last.cy.iloc[-1] - last.cy.iloc[0]) / span),
                          size=max(g["size"].iloc[-3:].mean(), g["size"].iloc[:3].mean()))
    final = {t: t for t in tr}           # raw id -> athlete (its first raw id)
    chain_end = {t: t for t in tr}       # athlete -> raw id of its latest piece
    for b in (sorted(tr, key=lambda t: tr[t]["start"]) if join_s > 0 else []):
        B, best = tr[b], None
        for root in set(final.values()):
            if root == final[b]:
                continue
            A = tr[chain_end[root]]
            gap = B["start"] - A["end"]
            if gap <= 0 or gap > join_s * fps:
                continue
            px, py = A["last"][0] + A["v"][0] * gap, A["last"][1] + A["v"][1] * gap
            dist = min(np.hypot(B["first"][0] - px, B["first"][1] - py),
                       np.hypot(B["first"][0] - A["last"][0], B["first"][1] - A["last"][1]))
            cost = dist / max(1.0, (A["size"] + B["size"]) / 2)
            if cost <= join_dist and (best is None or (cost, gap) < best[0]):
                best = ((cost, gap), root)
        if best:
            root, old = best[1], final[b]
            for t in final:
                if final[t] == old:
                    final[t] = root
            chain_end[root] = b
    order = sorted(set(final.values()), key=lambda r: min(tr[t]["start"] for t in final if final[t] == r))
    new = {r: i + 1 for i, r in enumerate(order)}
    return {t: new[r] for t, r in final.items()}


def drop_weak_short(d: pd.DataFrame, fps: float, sure: float = 0.5, min_s: float = 1.0) -> Dict[int, str]:
    """{track id: "weak" | "short"} for whole ids that never reach ``sure`` or last less than ``min_s``."""
    out: Dict[int, str] = {}
    if d.empty:
        return out
    g = d.groupby("track_id")
    for t, s in g.score.max().items():
        if s < sure:
            out[int(t)] = "weak"
    for t, span in ((g.frame.max() - g.frame.min()) / fps).items():
        if int(t) not in out and span < min_s:
            out[int(t)] = "short"
    return out


def finalize(d: pd.DataFrame, fps: float, field: Optional[np.ndarray] = None, underwater: bool = False,
             clean: bool = True, join_s: float = 10.0, join_dist: float = 1.5, sure: float = 0.5,
             min_s: float = 1.0) -> pd.DataFrame:
    """Adds ``track_id`` (final id, -1 = removed) and ``removed`` (empty or the reason) to the raw tracker rows."""
    d = d.copy()
    d["removed"] = ""
    d["track_id"] = -1
    if d.empty:
        return d
    if clean:
        bad = clean_tracks(d, field, underwater)
        d["removed"] = [bad.get(int(t), "") for t in d.raw_track_id]
    keep = d.removed == ""
    d.loc[keep, "track_id"] = d.loc[keep, "raw_track_id"].map(join_tracks(d[keep], fps, join_s, join_dist))
    if clean:
        bad = drop_weak_short(d[keep], fps, sure, min_s)
        d.loc[keep, "removed"] = [bad.get(int(t), "") for t in d.loc[keep, "track_id"]]
        keep = d.removed == ""
        first = d[keep].groupby("track_id").frame.min().sort_values()
        d.loc[keep, "track_id"] = d.loc[keep, "track_id"].map({t: i + 1 for i, t in enumerate(first.index)})
    d.loc[~keep, "track_id"] = -1
    d["track_id"] = d.track_id.astype(int)
    return d


def track_table(d: pd.DataFrame, fps: float) -> pd.DataFrame:
    """One row per final id: first / last second, length, boxes, raw pieces joined, mean / max score."""
    k = d[d.track_id >= 0]
    if k.empty:
        return pd.DataFrame(columns=["track_id", "first_s", "last_s", "seconds", "frames", "joined", "mean_score",
                                     "max_score"])
    g = k.groupby("track_id")
    t = pd.DataFrame({"first_s": g.frame.min() / fps, "last_s": g.frame.max() / fps, "frames": g.size(),
                      "joined": g.raw_track_id.nunique(), "mean_score": g.score.mean(), "max_score": g.score.max()})
    t["seconds"] = t.last_s - t.first_s
    return t.reset_index().round(3)
