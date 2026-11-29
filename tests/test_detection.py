import json
import os

import numpy as np
import pytest
from PIL import Image

from multicam_analytics.detection import (add_items, evaluate, iou_xywh, load_split, match, predict_split, read_coco,
                                          read_yolo, repeat_split, split_stats, spread)
from multicam_analytics.detectors import Detections


def _img(path, w=64, h=48):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.new("RGB", (w, h), (30, 90, 160)).save(path)
    return str(path)


def test_spread():
    assert spread(list(range(10)), 5) == [0, 2, 4, 6, 8]
    assert spread([1, 2], 5) == [1, 2]


def test_add_and_repeat(tmp_path):
    src = _img(tmp_path / "src" / "a.jpg")
    items = [dict(src=src, file_name="a.jpg", width=64, height=48, camera="c1", boxes=[[1, 2, 10, 20]])]
    root = tmp_path / "ds"
    assert add_items(root, "train", items, "swimmer") == 1
    assert add_items(root, "train", items, "swimmer") == 0           # same file name skipped
    assert repeat_split(root, "train", 3, "swimmer") == 2
    d = load_split(root, "train")
    assert len(d["images"]) == 3 and len(d["annotations"]) == 3
    assert d["categories"][1]["name"] == "swimmer" and d["images"][0]["camera"] == "c1"
    assert split_stats(root)["train"] == dict(images=3, boxes=3, empty=0)


def test_read_yolo(tmp_path):
    _img(tmp_path / "y" / "images" / "train" / "x.jpg", 100, 50)
    lab = tmp_path / "y" / "labels" / "train" / "x.txt"
    lab.parent.mkdir(parents=True)
    lab.write_text("0 0.5 0.5 0.2 0.4\n3 0.1 0.1 0.1 0.1\n")
    items, st = read_yolo(tmp_path / "y", "ext", keep_class_ids=[0])
    assert len(items) == 1 and st["classes_seen"] == {0: 1, 3: 1}
    assert items[0]["boxes"] == [pytest.approx([40, 15, 20, 20])]


def test_read_coco(tmp_path):
    d = tmp_path / "c" / "train"
    _img(d / "1.jpg")
    _img(d / "2.jpg")
    coco = dict(categories=[{"id": 1, "name": "Swimmer"}, {"id": 2, "name": "referee"}],
                images=[{"id": 1, "file_name": "1.jpg", "width": 64, "height": 48},
                        {"id": 2, "file_name": "2.jpg", "width": 64, "height": 48}],
                annotations=[{"id": 1, "image_id": 1, "category_id": 1, "bbox": [1, 1, 5, 5]},
                             {"id": 2, "image_id": 2, "category_id": 2, "bbox": [1, 1, 5, 5]}])
    (d / "_annotations.coco.json").write_text(json.dumps(coco))
    items, st = read_coco(tmp_path / "c", "ext", keep_names=["swimmer"], drop_image_if=["referee"])
    assert len(items) == 1 and st["dropped_images"] == 1 and items[0]["boxes"] == [[1, 1, 5, 5]]


def test_match_and_iou():
    assert iou_xywh([0, 0, 10, 10], [0, 0, 10, 10]) == pytest.approx(1)
    gts = [[0, 0, 10, 10], [50, 50, 10, 10]]
    preds = [dict(bbox=[0, 0, 10, 10], score=0.9), dict(bbox=[1, 1, 10, 10], score=0.8),
             dict(bbox=[100, 100, 5, 5], score=0.7)]
    assert match(gts, preds) == (1, 2, 1)


def test_evaluate_groups_and_thresholds():
    d = dict(images=[{"id": 1, "camera": "a"}, {"id": 2, "camera": "b"}],
             annotations=[{"image_id": 1, "bbox": [0, 0, 10, 10]}, {"image_id": 2, "bbox": [0, 0, 10, 10]}])
    preds = [dict(image_id=1, bbox=[0, 0, 10, 10], score=0.9), dict(image_id=2, bbox=[0, 0, 10, 10], score=0.4)]
    overall, rows = evaluate(d, preds, thresholds=(0.3, 0.5), group_key="camera", with_map=False)
    assert overall["recall@0.3"] == 1 and overall["recall@0.5"] == 0.5 and overall["precision@0.5"] == 1
    b = [r for r in rows if r["group"] == "b" and r["threshold"] == 0.5][0]
    assert b["fn"] == 1 and b["tp"] == 0


def test_predict_split(tmp_path):
    root = tmp_path / "ds"
    add_items(root, "test", [dict(src=_img(tmp_path / "a.jpg"), file_name="a.jpg", width=64, height=48, boxes=[])])
    fake = lambda rgb: Detections(np.array([[2.0, 3, 12, 23], [0, 0, 5, 5]]), np.array([0.8, 0.6]), np.array([1, 7]))
    res = predict_split(fake, root / "test", classes=[1])
    assert len(res) == 1 and res[0]["bbox"] == [2.0, 3.0, 10.0, 20.0]
