import numpy as np
import pandas as pd
import pytest

from multicam_analytics.metrics import evaluate, iou, read_mot


def two_objects(n=100):
    rows = []
    for f in range(1, n + 1):
        for k, x in ((1, 100), (2, 400)):
            rows.append(dict(frame=f, id=k, x1=x + f, y1=200, x2=x + f + 60, y2=240))
    return pd.DataFrame(rows)


def test_iou():
    m = iou([[0, 0, 10, 10]], [[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
    assert m.shape == (1, 3)
    assert m[0, 0] == pytest.approx(1.0)
    assert m[0, 1] == pytest.approx(50 / 150)
    assert m[0, 2] == 0


def test_perfect_tracker():
    gt = two_objects()
    m = evaluate(gt, gt.copy())
    for k in ("HOTA", "DetA", "AssA", "MOTA", "IDF1"):
        assert m[k] == pytest.approx(1.0), k
    assert m["IDSW"] == 0 and m["MT"] == 2


def test_one_id_switch():
    gt = two_objects()
    trk = gt.copy()
    trk.loc[(trk.frame > 50) & (trk.id == 1), "id"] = 9  # object 1 gets a new id halfway
    m = evaluate(gt, trk)
    assert m["IDSW"] == 1
    assert m["MOTA"] == pytest.approx(199 / 200)
    assert m["IDF1"] == pytest.approx(0.75)  # 150 of 200 boxes keep a matched identity
    assert m["DetA"] == pytest.approx(1.0)
    assert m["AssA"] < 1


def test_one_object_missed():
    gt = two_objects()
    m = evaluate(gt, gt[gt.id == 1])
    assert m["MOTA"] == pytest.approx(0.5)
    assert m["MT"] == 1 and m["ML"] == 1


def test_empty_tracker():
    m = evaluate(two_objects(10), pd.DataFrame(columns=["frame", "id", "x1", "y1", "x2", "y2"]))
    assert m["HOTA"] == 0 and m["MOTA"] == 0 and m["IDF1"] == 0


def test_read_mot(tmp_path):
    p = tmp_path / "gt.txt"
    p.write_text("1,1,10,20,30,40,1,1,1\n1,2,0,0,5,5,0,1,1\n2,1,12,20,30,40,1,1,1\n")
    df = read_mot(p)
    assert len(df) == 2  # the ignored box (7th column 0) is dropped
    assert df.iloc[0][["x1", "y1", "x2", "y2"]].tolist() == [10, 20, 40, 60]
    assert len(read_mot(p, keep_ignored=True)) == 3
