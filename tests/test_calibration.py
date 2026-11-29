import numpy as np
import pytest

from multicam_analytics.calibration import (Camera, Line, Point, Pool, Setup, calibrate, leave_one_out, look_at,
                                            rodrigues, starts, surface_point, world_line)

W, H = 1280, 720


def true_camera():
    C = np.array([25.0, -5.0, 6.0])
    return Camera(800.0, -0.08, 0.01, look_at(C, [25.0, 5.0, 0.0]), C, W, H)


def test_rodrigues():
    R = rodrigues([0, 0, np.pi / 2])
    assert R @ np.array([1.0, 0, 0]) == pytest.approx([0, 1, 0])


def test_surface_point_obeys_snell():
    C = np.array([0.0, 0.0, 5.0])
    P = np.array([[4.0, 3.0, -2.0]])
    S = surface_point(P, C)[0]
    r_air = np.hypot(*(S[:2] - C[:2]))
    r_wat = np.hypot(*(P[0, :2] - S[:2]))
    sin_air = r_air / np.hypot(r_air, C[2])
    sin_wat = r_wat / np.hypot(r_wat, 2.0)
    assert sin_air == pytest.approx(1.333 * sin_wat, rel=1e-6)
    a, b = S[:2] - C[:2], P[0, :2] - C[:2]
    assert a[0] * b[1] - a[1] * b[0] == pytest.approx(0, abs=1e-9)          # in the same vertical plane


def test_plane_round_trip_with_distortion():
    cam = true_camera()
    P = np.array([[20.0, 1.0, 0.0], [28.0, 6.0, 0.0], [25.0, 3.0, 0.0]])
    uv, ok = cam.project(P)
    assert ok.all()
    XY, ok2 = cam.pixel_to_plane(uv)
    assert ok2.all() and XY == pytest.approx(P[:, :2], abs=1e-6)


def test_floor_round_trip_and_refraction_matters():
    cam = true_camera()
    P = np.array([[22.0, 3.75, -2.0], [27.0, 6.25, -2.0]])
    uv, ok = cam.project(P)
    XY, ok2 = cam.pixel_to_floor(uv, 2.0)
    assert ok.all() and ok2.all() and XY == pytest.approx(P[:, :2], abs=1e-5)
    naive = Camera(cam.f, cam.k1, cam.k2, cam.R, cam.C, W, H, n_water=1.0).project(P)[0]
    assert np.max(np.linalg.norm(uv - naive, axis=1)) > 20          # tens of pixels if refraction is ignored


def observed(cam, P, rng, n=250, noise=0.5):
    uv, ok = cam.project(P)
    inside = ok & (uv[:, 0] > 0) & (uv[:, 0] < W) & (uv[:, 1] > 0) & (uv[:, 1] < H)
    uv = uv[inside]
    uv = uv[np.linspace(0, len(uv) - 1, min(n, len(uv))).astype(int)]
    return uv + rng.normal(0, noise, uv.shape)


def test_calibrate_recovers_camera_and_depth():
    rng = np.random.default_rng(0)
    cam = true_camera()
    pool = Pool(length=50, lane_widths=[2.5] * 4, depth=2.0)
    lines = []
    for y in pool.rope_y():
        P = world_line(y, -2, 52, n=2500)
        lines.append(Line(P, observed(cam, P, rng), name=f"rope y={y}", y=y))
    for y in pool.lane_centre_y():
        P = world_line(y, 2, 48, n=2500, z=-pool.depth)
        lines.append(Line(P, observed(cam, P, rng), weight=0.7, floor=True, name=f"floor y={y}", y=y))
    points = []
    # marks along and across the pool (in a real pool: rope ends at the walls, T-bars, rope colour changes)
    for x, y in ((19.0, 2.5), (31.0, 2.5), (25.0, 0.0), (25.0, 7.5)):
        P = np.array([x, y, 0.0])
        points.append(Point(P, cam.project(P[None])[0][0] + rng.normal(0, 0.5, 2), weight=1.5, name=f"mark {x},{y}"))
    s = Setup(W, H, C0=np.array([25.6, -4.5, 6.4]), target=np.array([25.0, 5.0, 0.0]), depth=1.8, depth_sigma=0.5,
              lines=lines, points=points)
    res = calibrate(s, starts(s, focal_factors=(0.47, 0.7), k1s=(0.0,), yaws=(0,)), max_nfev=400)
    assert res is not None
    assert res.camera.f == pytest.approx(800, rel=0.03)
    assert res.depth == pytest.approx(2.0, abs=0.1)
    assert np.linalg.norm(res.camera.C - cam.C) < 0.25
    check = leave_one_out(s, res)
    assert len(check) == len(lines) + len(points)
    assert max(c["median_m"] for c in check) < 0.05
