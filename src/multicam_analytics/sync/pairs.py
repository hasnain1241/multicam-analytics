"""Measuring the time offset between cameras and solving all offsets together.

Convention: each camera's clock reads ``true time + err``. If an event at time t on camera a's clock appears at
t + lag on camera b's clock, then ``lag = err_b - err_a``.

``measure_pair`` lines up two cameras' activity features (every cell of a against every cell of b, so different
viewpoints still match) and also measures each half of the overlap: a real offset holds in both halves, a chance
peak usually does not. ``solve`` then finds one error per camera from all pairs, robustly (a few strong wrong peaks
cannot pull the result), with the reference camera at 0.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd


def pair_curve(A: np.ndarray, B: np.ndarray, L: int) -> np.ndarray:
    """Sum over all cell pairs of the squared positive cross-correlation, for lags -L ... L samples."""
    n = len(A)
    FA = np.fft.rfft(A, 2 * n, axis=0)
    FB = np.fft.rfft(B, 2 * n, axis=0)
    S = np.zeros(2 * L + 1)
    for i in range(A.shape[1]):
        r = np.fft.irfft(FB * np.conj(FA[:, i:i + 1]), 2 * n, axis=0)
        r = np.concatenate([r[-L:], r[:L + 1]]) / n
        S += (np.maximum(r, 0) ** 2).sum(axis=1)
    return S


def xcorr(a: np.ndarray, b: np.ndarray, L: int) -> np.ndarray:
    """Cross-correlation of two 1-D signals for lags -L ... L (positive = b later)."""
    n = len(a)
    r = np.fft.irfft(np.fft.rfft(b, 2 * n) * np.conj(np.fft.rfft(a, 2 * n)), 2 * n)
    return np.concatenate([r[-L:], r[:L + 1]]) / n


def peak(curve: np.ndarray, lags: np.ndarray, absval: bool = False) -> Tuple[float, float]:
    """(lag at the highest point, refined by a parabola through its neighbours; strength = peak / median)."""
    c = np.abs(curve) if absval else curve
    i = int(np.argmax(c))
    lag = float(lags[i])
    if 0 < i < len(c) - 1:
        y0, y1, y2 = c[i - 1:i + 2]
        den = y0 - 2 * y1 + y2
        if den != 0:
            lag += 0.5 * (y0 - y2) / den * (lags[1] - lags[0])
    return lag, float(c[i] / (np.median(c) + 1e-12))


def resample(t: np.ndarray, F: np.ndarray, grid: np.ndarray) -> np.ndarray:
    F = np.asarray(F, float).reshape(len(t), -1)
    return np.stack([np.interp(grid, t, F[:, i]) for i in range(F.shape[1])], 1)


def measure_pair(ta, Fa, tb, Fb, max_lag: float = 3.0, step: float = 0.02) -> dict:
    """Lag of camera b against a (s), its strength, and the lag in each half of the overlap."""
    lo, hi = max(ta[0], tb[0]), min(ta[-1], tb[-1])
    if hi - lo < 4 * max_lag:
        return dict(lag_s=np.nan, strength=0.0, first_half_s=np.nan, second_half_s=np.nan, overlap_s=hi - lo)
    grid = np.arange(lo, hi, step)
    A, B = resample(ta, Fa, grid), resample(tb, Fb, grid)
    L = int(round(max_lag / step))
    lags = np.arange(-L, L + 1) * step
    lag, strength = peak(pair_curve(A, B, L), lags)
    h = len(grid) // 2
    halves = [peak(pair_curve(A[s], B[s], L), lags)[0] for s in (slice(0, h), slice(h, None))]
    return dict(lag_s=round(lag, 4), strength=round(strength, 2), first_half_s=round(halves[0], 4),
                second_half_s=round(halves[1], 4), overlap_s=round(hi - lo, 1))


def _component(pairs: pd.DataFrame, ref: str) -> set:
    seen, grew = {ref}, True
    while grew:
        grew = False
        for a, b in zip(pairs.a, pairs.b):
            if (a in seen) != (b in seen):
                seen |= {a, b}
                grew = True
    return seen


def _lsq(pairs: pd.DataFrame, cams: set, ref: str, w: np.ndarray) -> Dict[str, float]:
    others = sorted(c for c in cams if c != ref)
    idx = {c: k for k, c in enumerate(others)}
    A = np.zeros((len(pairs), len(others)))
    for r, (a, b) in enumerate(zip(pairs.a, pairs.b)):
        if b in idx:
            A[r, idx[b]] += 1
        if a in idx:
            A[r, idx[a]] -= 1
    sw = np.sqrt(w)
    sol, *_ = np.linalg.lstsq(A * sw[:, None], pairs.lag_s.values * sw, rcond=None)
    return {ref: 0.0, **{c: float(sol[k]) for c, k in idx.items()}}


def solve(P: pd.DataFrame, ref: str, min_strength: float = 3.0, tol: float = 0.08,
          half_tol: float = 0.05) -> Tuple[Dict[str, float], pd.DataFrame]:
    """Clock error per camera from pair lags (columns a, b, lag_s, strength, first_half_s, second_half_s).

    Candidates: strong enough and holding in at least one half. Iteratively reweighted least squares (Cauchy
    weights, a scale that starts wide and narrows) finds the consensus; then only pairs within ``tol`` of it are
    kept and solved again, weighted by strength. Cameras with no agreeing pair to the reference are left out.
    Returns ({camera: err_s}, P with used / fit_s / leftover_s)."""
    P = P.copy()
    P["candidate"] = (P.strength >= min_strength) & (((P.lag_s - P.first_half_s).abs() <= half_tol) |
                                                     ((P.lag_s - P.second_half_s).abs() <= half_tol))
    C = P[P.candidate]
    cams = _component(C, ref)
    C = C[C.a.isin(cams) & C.b.isin(cams)]
    err = {ref: 0.0}
    if len(C):
        w0 = np.ones(len(C))
        w = w0.copy()
        for it in range(40):
            err = _lsq(C, cams, ref, w)
            res = C.lag_s.values - np.array([err[b] - err[a] for a, b in zip(C.a, C.b)])
            w = w0 / (1 + (res / max(0.04, 0.8 ** it)) ** 2)
        U = C[np.abs(res) <= tol]
        cams = _component(U, ref)
        U = U[U.a.isin(cams) & U.b.isin(cams)]
        err = _lsq(U, cams, ref, U.strength.values.astype(float)) if len(U) else {ref: 0.0}
    fit = [err[b] - err[a] if (a in err and b in err) else np.nan for a, b in zip(P.a, P.b)]
    P["fit_s"] = np.round(fit, 4)
    P["leftover_s"] = (P.lag_s - P.fit_s).round(4)
    P["used"] = P.candidate & (P.leftover_s.abs() <= tol)
    return err, P
