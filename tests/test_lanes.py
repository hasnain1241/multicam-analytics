import cv2
import numpy as np
import pytest

from multicam_analytics.lanes import (carry_lanes, detect_lanes, eval_w, features, fit_curves, identify,
                                      lane_of_point, lanes_to_json, match_views, mean_shift, warp_curve)

W, H = 640, 360
ROPES_Y = (110, 170, 250)          # far ... near (the camera looks from the bottom edge)


def pool(ropes=ROPES_Y, slope=0.02):
    """Synthetic pool seen from the side: deck, blue water, lane ropes with red / yellow floats."""
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = (200, 180, 150)
    img[40:340, :] = (30, 120, 200)
    for y0 in ropes:
        for x in range(0, W, 2):
            y = int(round(y0 + slope * (x - W / 2)))
            colour = (220, 40, 40) if (x // 16) % 2 else (240, 200, 0)
            cv2.circle(img, (x, y), 2, colour, -1)
    return img


def test_fit_curves_on_lines():
    m = np.zeros((H, W), np.uint8)
    for y0 in (100, 200):
        for x in range(W):
            m[int(y0 + 0.05 * x), x] = 1
    curves = fit_curves(m, vertical=False)
    assert len(curves) == 2
    ys = sorted(float(eval_w(c, 0)) for c in curves)
    assert ys == pytest.approx([100, 200], abs=2)


def test_detect_three_lanes():
    res = detect_lanes(pool())
    assert not res["vertical"] and res["side"] == "bottom"
    assert len(res["boundaries"]) == 3 and len(res["masks"]) == 3
    mids = [float(eval_w(b, W / 2)) for b in res["boundaries"]]
    assert mids == pytest.approx([250, 170, 110], abs=4)          # ordered from the camera side
    assert res["masks"][0][300, 320] == 1 and res["masks"][1][200, 320] == 1 and res["masks"][2][140, 320] == 1
    j = lanes_to_json(res)
    assert j["rope_direction"] == "left-right" and len(j["boundaries"]) == 3


def test_missing_far_rope_is_estimated():
    res = detect_lanes(pool(ropes=(170, 250)), side="bottom")
    assert len(res["boundaries"]) == 3 and res["boundaries"][2].get("estimated")


def test_lane_of_point():
    res = detect_lanes(pool())
    b, v, e = res["boundaries"], res["vertical"], res["edge"]
    assert [lane_of_point(320, y, b, v, e) for y in (300, 200, 140, 60)] == [0, 1, 2, -1]


def texture(seed):
    rng = np.random.default_rng(seed)
    g = cv2.GaussianBlur(rng.integers(0, 255, (H, W)).astype(np.uint8), (5, 5), 0)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)


def test_identify_and_shift():
    ref_a, ref_b = texture(1), texture(2)
    M = np.float32([[1, 0, 12], [0, 1, 7]])
    moved = cv2.warpAffine(ref_a, M, (W, H), borderMode=cv2.BORDER_REFLECT)
    name, scores = identify(moved, {"cam_a": features(ref_a), "cam_b": features(ref_b)})
    assert name == "cam_a"
    n, Hm, err = match_views(features(ref_a), features(moved))
    assert Hm is not None and err < 2
    assert mean_shift(Hm, (H, W)) == pytest.approx(np.hypot(12, 7), abs=1.5)


def test_warp_curve_translation():
    saved = dict(rope_direction="left-right",
                 boundaries=[dict(coeffs=[0.0, 0.02, 100.0], range=[0.0, W - 1.0])])
    Hm = np.array([[1, 0, 10], [0, 1, 5], [0, 0, 1]], float)
    b = carry_lanes(saved, Hm, (H, W))[0]
    assert float(eval_w(b, 310)) == pytest.approx(100 + 0.02 * 300 + 5, abs=0.5)
    assert warp_curve(saved["boundaries"][0], np.eye(3), False, (H, W))["lo"] == pytest.approx(0)
