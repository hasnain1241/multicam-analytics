import numpy as np
import pandas as pd

from multicam_analytics.tracking import (clean_tracks, drop_weak_short, field_mask, fill_holes, finalize, join_tracks,
                                         track_table)
from multicam_analytics.tracking.draw import draw_tracks

FPS = 10


def track(tid, frames, x0, vx=5.0, y=100, w=60, h=20, score=0.8):
    return [dict(frame=f, raw_track_id=tid, x1=x0 + vx * (f - frames[0]), y1=y,
                 x2=x0 + vx * (f - frames[0]) + w, y2=y + h, score=score) for f in frames]


def df(*parts):
    return pd.DataFrame([r for p in parts for r in p])


def test_join_continues_motion():
    # athlete moves right 5 px / frame; tracker loses it for 2 s and gives a new id where it should be
    a = track(1, range(0, 50), 0)
    b = track(2, range(70, 120), 0 + 5 * 70)
    other = track(3, range(70, 120), 0, y=400)            # different place: must stay separate
    m = join_tracks(df(a, b, other), FPS)
    assert m[1] == m[2] and m[3] != m[1]
    assert sorted(set(m.values())) == [1, 2]


def test_join_never_overlapping_or_too_late():
    a = track(1, range(0, 50), 0)
    b = track(2, range(40, 90), 5 * 40)                   # overlaps a in time
    c = track(3, range(300, 320), 5 * 300)                # starts 25 s later
    m = join_tracks(df(a, b, c), FPS, join_s=10)
    assert len(set(m.values())) == 3


def test_join_where_it_stopped():
    a = track(1, range(0, 50), 0)                          # stops at the wall ...
    b = track(2, range(60, 100), 5 * 49, vx=-5.0)          # ... and comes back the other way
    m = join_tracks(df(a, b), FPS)
    assert m[1] == m[2]


def test_clean_outside_and_double():
    field = np.zeros((300, 600), np.uint8)
    field[50:250, :] = 1
    swimmer = track(1, range(30), 0, y=100)
    on_deck = track(2, range(30), 0, vx=0, y=260, w=20, h=30)          # below the water
    double = [dict(r, raw_track_id=3, x1=r["x1"] + 5, x2=r["x2"] - 5, y1=r["y1"] + 2, y2=r["y2"] - 2, score=0.4)
              for r in swimmer]
    standing = track(4, range(30), 300, vx=0, y=180, w=30, h=100)      # tall box, centre over water, feet on deck
    bad = clean_tracks(df(swimmer, on_deck, double, standing), field)
    assert bad == {2: "outside", 3: "double", 4: "outside"}


def test_clean_mirror_underwater():
    athlete = track(1, range(30), 0, y=150, h=40, score=0.9)
    mirror = track(2, range(30), 0, y=100, h=40, score=0.5)            # right above, weaker
    assert clean_tracks(df(athlete, mirror), None, underwater=True) == {2: "mirror"}


def test_drop_weak_short_and_finalize():
    d = df(track(1, range(0, 50), 0), track(2, range(0, 50), 0, y=300, score=0.3), track(3, range(0, 5), 0, y=500))
    d["track_id"] = d.raw_track_id
    assert drop_weak_short(d, FPS) == {2: "weak", 3: "short"}
    out = finalize(d.drop(columns="track_id"), FPS, clean=True)
    assert set(out[out.removed == ""].track_id) == {1}
    assert (out[out.removed != ""].track_id == -1).all()
    t = track_table(out, FPS)
    assert len(t) == 1 and t.iloc[0].seconds == 4.9


def test_field_mask():
    img = np.zeros((200, 300, 3), np.uint8)
    img[:] = (200, 180, 150)                               # deck
    img[40:160, 20:280] = (30, 120, 200)                   # blue water
    img[95:100, 20:280] = (230, 60, 40)                    # a red rope across it
    m = field_mask(img)            # default closing (25 px) bridges the rope
    assert m is not None and m[97, 150] == 1 and m[10, 10] == 0
    assert abs(m.mean() - (120 * 260) / (200 * 300)) < 0.02


def test_fill_holes():
    m = np.zeros((20, 20), np.uint8)
    m[2:18, 2:18] = 1
    m[8:12, 8:12] = 0
    assert fill_holes(m)[10, 10] == 1 and fill_holes(m)[0, 0] == 0


def test_draw_tracks(test_video, tmp_path):
    d = df(track(1, range(0, 20), 10, vx=2))
    d["track_id"] = 1
    d["removed"] = ""
    out = draw_tracks(test_video, d, tmp_path / "out.mp4", fps=10, width=160)
    from multicam_analytics.video import video_info
    w, h, _, dur = video_info(out)
    assert (w, h) == (160, 120) and dur > 10
