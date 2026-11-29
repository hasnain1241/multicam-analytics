import numpy as np
import pandas as pd
import pytest

from multicam_analytics.sync import (clock_time, detect_ticks, feature, find_ticks, fit_ticks, grid_motion,
                                     measure_pair, peak, solve, sound_onsets, xcorr)


def test_fit_ticks_with_outlier_and_drift():
    k = np.arange(60)
    tt = 0.37 + 1.0005 * k + np.random.default_rng(0).normal(0, 0.005, 60)
    tt = np.sort(np.append(tt, 20.6))                  # one misdetection between two ticks
    c, s, kk, res, inl = fit_ticks(tt)
    assert c == pytest.approx(0.37, abs=0.01) and s == pytest.approx(1.0005, abs=1e-3)
    assert inl.sum() == 60


def test_fit_ticks_keeps_one_tick_per_second():
    c, s, k, res, inl = fit_ticks(np.arange(0, 30, 0.5))   # extra picks half-way between seconds
    assert s == pytest.approx(1.0) and inl.sum() == 30 and np.all(np.abs(res[inl]) < 1e-9)


def test_find_ticks_on_synthetic_clock():
    fps, n = 25.0, 25 * 40
    pts = np.arange(n) / fps + 0.013
    crops = np.full((n, 16, 80), 40, np.uint8)
    rng = np.random.default_rng(1)
    for i in range(n):
        sec = int((pts[i] - 0.2) // 1)                   # the digit changes at 0.2, 1.2, 2.2 ... s
        crops[i, :, 60:80] = 40 + 180 * ((sec + np.arange(20)) % 3 == 0)   # seconds digit pattern
        crops[i, :, 40:60] = 40 + 180 * ((sec // 10 + np.arange(20)) % 2 == 0)
        crops[i] = np.clip(crops[i].astype(int) + rng.integers(-3, 4, (16, 80)), 0, 255)
    T = find_ticks(crops, pts)
    assert T is not None and T["band"] == 3
    assert T["s"] == pytest.approx(1.0, abs=0.01)
    assert (T["c"] - 0.2) % 1.0 == pytest.approx(0.0, abs=0.03) or (T["c"] - 0.2) % 1.0 == pytest.approx(1.0, abs=0.03)
    assert clock_time([T["c"] + 2 * T["s"]], T["c"], T["s"], 100.0)[0] == pytest.approx(102.0)


def test_detect_ticks():
    x = np.zeros(200)
    x[[20, 45, 70, 71]] = [10, 9, 8, 7]
    assert detect_ticks(x).tolist() == [20, 45, 70]


def test_peak_subsample():
    lags = np.arange(-10, 11) * 0.1
    curve = np.exp(-((lags - 0.23) ** 2) / 0.05)
    lag, strength = peak(curve, lags)
    assert lag == pytest.approx(0.23, abs=0.02) and strength > 1


def test_xcorr_sign():
    rng = np.random.default_rng(2)
    a = rng.normal(size=500)
    b = np.roll(a, 7)                                   # b sees everything 7 samples later
    L = 20
    assert np.argmax(xcorr(a, b, L)) - L == 7


def events(t, times, width=0.15):
    return np.exp(-((t[:, None] - np.asarray(times)[None, :]) ** 2) / (2 * width ** 2)).sum(1)


def test_measure_pair_recovers_offset():
    rng = np.random.default_rng(3)
    true = np.sort(rng.uniform(0, 120, 80))            # shared events (true time)
    t = np.arange(0, 120, 0.04)
    Fa = np.stack([events(t, true + 0.0), events(t, true[::2])], 1) + rng.normal(0, 0.02, (len(t), 2))
    Fb = np.stack([events(t, true + 0.62), events(t, true[1::3] + 0.62)], 1) + rng.normal(0, 0.02, (len(t), 2))
    m = measure_pair(t, Fa, t, Fb, max_lag=2.0)
    assert m["lag_s"] == pytest.approx(0.62, abs=0.03)
    assert m["first_half_s"] == pytest.approx(0.62, abs=0.05) and m["strength"] > 3


def test_solve_drops_wrong_pair():
    err = {"a": 0.0, "b": 0.5, "c": -1.2, "d": 2.0}
    rows = []
    for x in err:
        for y in err:
            if x < y:
                lag = err[y] - err[x]
                rows.append(dict(a=x, b=y, lag_s=lag, strength=10.0, first_half_s=lag, second_half_s=lag))
    rows[0].update(lag_s=1.7, first_half_s=1.7, second_half_s=1.7, strength=30.0)   # one strong wrong peak (a-b)
    got, P = solve(pd.DataFrame(rows), "a")
    for k in err:
        assert got[k] == pytest.approx(err[k], abs=1e-6)
    assert not P.used.iloc[0] and P.used.iloc[1:].all()


def test_solve_leaves_unlinked_camera_out():
    P = pd.DataFrame([dict(a="a", b="b", lag_s=0.3, strength=9.0, first_half_s=0.3, second_half_s=0.3),
                      dict(a="a", b="c", lag_s=0.1, strength=1.0, first_half_s=0.1, second_half_s=0.1)])
    got, _ = solve(P, "a")
    assert set(got) == {"a", "b"}


def test_grid_motion_and_feature():
    n, h, w = 300, 90, 160
    fr = np.zeros((n, h, w), np.uint8)
    for i in range(n):
        x = (i * 2) % (w - 10)
        fr[i, 50:60, x:x + 10] = 255                       # a square moving through the lower half
    pts = np.arange(n) / 25.0
    t, m = grid_motion(fr, pts, keyframes=np.arange(n) % 25 == 0, grid=4)
    assert m.shape == (n - 1, 16) and len(t) == n - 1
    assert m[:, :8].sum() == 0 and m[:, 8:].sum() > 0     # nothing moves in the top half
    f = feature(m[:, 8:12] + 0.01)
    assert np.allclose(f.mean(0), 0, atol=1e-6)


def test_sound_onsets():
    sr = 8000
    x = np.zeros(sr * 2)
    x[sr: sr + 400] = np.sin(np.arange(400) * 0.3)          # a short sound at 1 s
    env = sound_onsets(x)
    assert abs(np.argmax(env) * 80 / sr - 1.0) < 0.05
