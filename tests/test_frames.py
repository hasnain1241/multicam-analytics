import json
import zipfile

import numpy as np
import pytest

from multicam_analytics.detectors import Detections
from multicam_analytics.frames import (coco_dict, detect_tiled, filter_dets, frames_with_objects, labelling_set, nms,
                                       pick_spread, share_frames, tiles, time_split, write_coco_zip)
from multicam_analytics.video import read_every, read_frames, scaled_size, video_info


def test_share_frames_proportional_and_capped():
    assert share_frames(30, [100, 200], gap=1) == [10, 20]
    assert share_frames(100, [10, 1000], gap=3) == [1, 99]
    # asking for more than the videos hold: each video gives at most (length - 1) // gap frames
    assert share_frames(400, [10, 1000], gap=3) == [3, 333]


def test_pick_spread_bins_and_quiet():
    times = np.arange(100.0)
    activity = (np.arange(100) % 10).tolist()          # busiest frame at the end of each 10 s
    picks = pick_spread(activity, times, 10, 100, quiet_share=0.2)
    assert len(picks) == 10
    kinds = [k for _, k in picks]
    assert kinds.count("quiet") == 2 and kinds[0] == "quiet" and kinds[-1] == "quiet"
    for b, (i, k) in enumerate(picks):
        assert b * 10 <= times[i] < (b + 1) * 10          # one pick per time bin
        assert activity[i] == (0 if k == "quiet" else 9)


def test_time_split():
    assert [time_split(t, 100) for t in (10, 64, 65, 79, 80, 99)] == ["train", "train", "val", "val", "test", "test"]


def test_tiles_cover_picture():
    t = tiles(2000, 1000, 960, 0.2)
    xs, ys = sorted({x for x, _ in t}), sorted({y for _, y in t})
    assert xs[0] == 0 and xs[-1] == 2000 - 960 and ys == [0, 40]
    assert tiles(500, 400, 960) == [(0, 0)]


def test_nms():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]])
    assert nms(boxes, np.array([0.9, 0.8, 0.7]), 0.5).tolist() == [0, 2]
    assert nms(boxes, np.array([0.5, 0.8, 0.7]), 0.5).tolist() == [1, 2]


def test_filter_dets():
    d = Detections(np.array([[0, 0, 10, 10], [0, 0, 10, 10], [0, 0, 100, 100]], float),
                   np.array([0.9, 0.9, 0.9]), np.array([1, 2, 1]))
    kept = filter_dets(d, classes=[1], min_score=0.5, frame_area=100 * 100, max_area=0.5)
    assert len(kept) == 1                         # wrong class and too-big box removed


def test_detect_tiled_offsets():
    def fake(rgb):     # finds one box in the top-left corner of whatever it is given
        return Detections(np.array([[1.0, 1.0, 5.0, 5.0]]), np.array([0.9]), np.array([1]))
    d = detect_tiled(fake, np.zeros((100, 200, 3), np.uint8), tile=100, overlap=0.0)
    assert sorted(d.boxes[:, 0].tolist()) == [1.0, 101.0]   # whole-frame and first-tile boxes merged by NMS


def test_coco(tmp_path):
    c = coco_dict([dict(id=1, file_name="a.jpg", width=10, height=10)], [(1, 0, 1, 2, 4, 6)], ["swimmer"])
    assert c["annotations"][0]["bbox"] == [1.0, 2.0, 3.0, 4.0] and c["categories"][0]["name"] == "swimmer"
    p = tmp_path / "x.zip"
    write_coco_zip(p, c["images"], [(1, 0, 1, 2, 4, 6)], ["swimmer"])
    with zipfile.ZipFile(p) as z:
        assert json.loads(z.read("annotations/instances_default.json"))["annotations"][0]["area"] == 12.0


def test_scaled_size():
    assert scaled_size(1920, 1080, 1280) == (1280, 720)
    assert scaled_size(640, 480, 1280) == (640, 480)


def test_video_reading(test_video):
    w, h, fps, dur = video_info(test_video)
    assert (w, h) == (320, 240) and fps == pytest.approx(25) and dur == pytest.approx(12, abs=0.1)
    ts = [t for t, _ in read_every(test_video, 2.0)]
    assert ts[:3] == [0.0, 2.0, 4.0] and 5 <= len(ts) <= 7
    frames = list(read_frames(test_video, fps=10, width=160, duration=1.0))
    assert len(frames) == 10 and frames[0][1].shape == (120, 160, 3)


def test_frames_with_objects(test_video, tmp_path):
    calls = {"n": 0}

    def fake(rgb):       # every other frame has a "person" with score 0.9, the rest 0.4 (unsure)
        calls["n"] += 1
        s = 0.9 if calls["n"] % 2 else 0.4
        return Detections(np.array([[10.0, 10, 50, 80]]), np.array([s]), np.array([1]))
    rows = frames_with_objects(test_video, tmp_path, fake, "clip", every=2.0)
    labels = [r["label"] for r in rows]
    assert set(labels) == {"sure", "unsure"}
    assert len(list((tmp_path / "sure").glob("*.jpg"))) == labels.count("sure")
    assert (tmp_path / "clip_frames.csv").exists()


def test_labelling_set(test_video, tmp_path):
    rows = labelling_set(test_video, tmp_path, n=3, name="clip", det=None, gap=1.0)
    assert len(rows) == 3 and len(list((tmp_path / "images").glob("*.jpg"))) == 3
    assert [r["split"] for r in rows][-1] == "test"
