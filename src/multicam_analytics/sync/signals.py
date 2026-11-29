"""Activity signals that different cameras share: movement in a grid of cells and sound onsets.

Movement is measured per cell of a coarse grid on small grey frames, so cameras with different viewpoints can still
be lined up cell against cell. Encoders refresh the picture on keyframes; that change is cut out and anything that
repeats with the keyframe cycle is removed (it would otherwise look like movement shared by all cameras).
"""
from __future__ import annotations

from typing import Optional

import numpy as np


def grid_motion(frames: np.ndarray, pts: np.ndarray, keyframes: Optional[np.ndarray] = None, grid: int = 4,
                top_mask: int = 0, chunk: int = 1000):
    """frames: N x h x w grey (small, e.g. 160 x 90). Returns (t, m): mid-times (N-1) and movement per cell
    (N-1 x grid*grid). ``top_mask`` rows are skipped (on-screen clock)."""
    n = min(len(pts), len(frames))
    pts, frames = np.asarray(pts[:n], float), frames[:n]
    key = np.zeros(n, bool) if keyframes is None else np.asarray(keyframes[:n], bool)
    rows = np.array_split(np.arange(top_mask, frames.shape[1]), grid)
    cols = np.array_split(np.arange(frames.shape[2]), grid)
    m = np.empty((n - 1, grid * grid), np.float32)
    for s in range(0, n - 1, chunk):
        e = min(n - 1, s + chunk)
        d = np.abs(frames[s + 1:e + 1].astype(np.int16) - frames[s:e].astype(np.int16)).astype(np.float32)
        for i, r in enumerate(rows):
            for j, c in enumerate(cols):
                m[s:e, i * grid + j] = d[:, r[0]:r[-1] + 1, c[0]:c[-1] + 1].mean(axis=(1, 2))
    t = (pts[:-1] + pts[1:]) / 2
    bad = np.zeros(n - 1, bool)
    for kk in np.flatnonzero(key):
        bad[max(0, kk - 1):min(n - 1, kk + 1)] = True
    if bad.any() and (~bad).sum() > 10:
        for col in range(m.shape[1]):
            m[bad, col] = np.interp(t[bad], t[~bad], m[~bad, col])
    kf = np.flatnonzero(key)
    if len(kf) >= 4:                    # remove what repeats with the keyframe cycle
        idx = np.arange(n - 1)
        last = np.maximum.accumulate(np.where(np.isin(idx, kf), idx, 0))
        phase = idx - last
        for ph in np.unique(phase):
            sel = phase == ph
            if sel.sum() >= 3:
                m[sel] -= np.median(m[sel], axis=0)
        m -= m.min(axis=0)
    return t, m


def feature(m: np.ndarray, smooth: int = 51) -> np.ndarray:
    """Log movement minus its slow trend, standardised per cell: what is left are the bursts worth matching."""
    x = np.log(np.asarray(m, float) + 0.05)
    k = np.ones(smooth) / smooth
    pad = smooth // 2
    trend = np.vstack([np.convolve(np.pad(x[:, i], pad, mode="edge"), k, "valid") for i in range(x.shape[1])]).T
    z = x - trend
    return (z - z.mean(0)) / (z.std(0) + 1e-6)


def sound_onsets(x: np.ndarray, nfft: int = 256, hop: int = 80) -> np.ndarray:
    """Spectral flux of mono audio (e.g. 8 kHz): one value per ``hop`` samples, high at sound onsets."""
    n = max(0, (len(x) - nfft) // hop + 1)
    if n == 0:
        return np.zeros(0, np.float32)
    idx = np.arange(n)[:, None] * hop + np.arange(nfft)[None, :]
    lm = np.log1p(np.abs(np.fft.rfft(x[idx] * np.hanning(nfft), axis=1)))
    return np.maximum(np.diff(lm, axis=0, prepend=lm[:1]), 0).sum(axis=1).astype(np.float32)
