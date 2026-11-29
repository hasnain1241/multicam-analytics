"""Sub-frame timing from a burnt-in on-screen clock.

Most recorders burn ``HH:MM:SS`` into the picture. The seconds digit changes once per second; finding the frames
where it changes ("ticks") and fitting ``tick_time = c + s * k`` gives the clock time of every frame to ~15 ms,
much finer than one frame, and shows encoder drift (s != 1).

``crops`` = the clock area of every frame (N x h x w grey). The area is cut into vertical bands; the seconds band is
the one whose change repeats every ~1 s (autocorrelation at one second) but not every half second.
"""
from __future__ import annotations

from typing import Optional

import numpy as np


def band_diffs(crops: np.ndarray, band_w: int = 20, thr: Optional[int] = None, chunk: int = 2000) -> np.ndarray:
    """(N-1) x bands: mean absolute change between neighbouring frames in each vertical band (or the share of
    pixels changing by more than ``thr``)."""
    nb = crops.shape[2] // band_w
    out = np.empty((len(crops) - 1, nb), np.float32)
    for s in range(0, len(crops) - 1, chunk):
        e = min(len(crops) - 1, s + chunk)
        d = np.abs(crops[s + 1:e + 1].astype(np.int16) - crops[s:e].astype(np.int16))
        if thr is not None:
            d = d > thr
        out[s:e] = d[:, :, :nb * band_w].reshape(e - s, crops.shape[1], nb, band_w).mean(axis=(1, 3))
    return out


def autocorr(x: np.ndarray, k: int) -> float:
    x = x - x.mean()
    return float(np.dot(x[:-k], x[k:]) / (np.dot(x, x) + 1e-9))


def detect_ticks(x: np.ndarray, zmin: float = 6.0, min_gap: int = 10) -> np.ndarray:
    """Indices of robust peaks (median / MAD z-score > ``zmin``) at least ``min_gap`` samples apart."""
    med = np.median(x)
    z = (x - med) / (np.median(np.abs(x - med)) * 1.4826 + 1e-6)
    cand = np.flatnonzero((z > zmin) & (x >= np.roll(x, 1)) & (x >= np.roll(x, -1)))
    keep = []
    for i in cand[np.argsort(-z[cand])]:
        if all(abs(i - j) > min_gap for j in keep):
            keep.append(i)
    return np.array(sorted(keep), int)


def fit_ticks(tt: np.ndarray, tol_s: float = 0.06):
    """Fit ``tt ~ c + s * k`` (k = whole seconds) robustly: misdetections further than ``tol_s`` and second picks
    in the same second drop out. Returns (c, s, k, residuals, inliers) or None if it is not a 1-per-second signal."""
    tt = np.asarray(tt, float)
    k = np.round(tt - tt[0]).astype(int)
    inl = np.ones(len(tt), bool)
    c = s = None
    for _ in range(6):
        A = np.vstack([np.ones(inl.sum()), k[inl]]).T
        (c, s), *_ = np.linalg.lstsq(A, tt[inl], rcond=None)
        if not (np.isfinite(c) and np.isfinite(s) and 0.9 < s < 1.1):
            return None
        k = np.round((tt - c) / s).astype(int)
        res = tt - (c + s * k)
        inl = np.abs(res) < tol_s
        for kk in np.unique(k[inl]):
            idx = np.flatnonzero(inl & (k == kk))
            if len(idx) > 1:
                inl[idx[np.argsort(np.abs(res[idx]))[1:]]] = False
    return float(c), float(s), k, res, inl


def find_ticks(crops: np.ndarray, pts: np.ndarray, band_w: int = 20, thr: Optional[int] = None) -> Optional[dict]:
    """Ticks of the seconds digit. ``pts`` = time of every frame (container time, s). Returns dict with the band,
    tick times ``tt``, the fit (c, s) and inliers, or None."""
    fps = 1.0 / np.median(np.diff(pts))
    if len(crops) < 4 * fps:
        return None
    diffs = band_diffs(crops, band_w, thr)
    loc = diffs - np.median(diffs, axis=1, keepdims=True)    # change of the whole crop (keyframe refresh) removed
    one_s, half_s = int(round(fps)), max(1, int(round(fps / 2)))
    scores = [max(autocorr(loc[:, b], k) for k in (one_s - 1, one_s, one_s + 1)) - autocorr(loc[:, b], half_s)
              for b in range(loc.shape[1])]
    band = int(np.argmax(scores))
    sig = loc[:, band] + (loc[:, band + 1] if band + 1 < loc.shape[1] else 0)
    sig = sig - sig.min()
    ti = detect_ticks(sig, min_gap=max(2, int(0.4 * fps)))
    if len(ti) < 3:
        return None
    mid = (pts[:-1] + pts[1:]) / 2
    F = fit_ticks(mid[ti])
    if F is None:
        return None
    c, s, k, res, inl = F
    return dict(band=band, tt=mid[ti], c=c, s=s, k=k, res=res, inl=inl, expected=int(round((pts[-1] - pts[0]) / s)))


def clock_time(pts, c: float, s: float, first_second: float) -> np.ndarray:
    """On-screen clock time (s) of frames at container times ``pts``. ``first_second`` = the clock reading
    (seconds of day) during tick k = 0, i.e. right after the first fitted tick."""
    return first_second + (np.asarray(pts, float) - c) / s
