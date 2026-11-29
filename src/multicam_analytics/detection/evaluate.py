"""Detector evaluation on a COCO split: precision / recall / F1 at score thresholds (overall and per group, e.g. per
camera), and mAP50 / mAP50-95 with pycocotools when it is installed."""
from __future__ import annotations

import collections
import contextlib
import io
import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..detectors import Detector
from .dataset import ANN_FILE


def iou_xywh(a, b) -> float:
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


def match(gts: Sequence[list], preds: Sequence[dict], iou_thr: float = 0.5) -> Tuple[int, int, int]:
    """Greedy one-to-one match by score (highest first). Returns TP, FP, FN."""
    used, tp = set(), 0
    for p in sorted(preds, key=lambda p: -p["score"]):
        best, bi = iou_thr, None
        for i, g in enumerate(gts):
            if i not in used:
                v = iou_xywh(p["bbox"], g)
                if v >= best:
                    best, bi = v, i
        if bi is not None:
            used.add(bi)
            tp += 1
    return tp, len(preds) - tp, len(gts) - tp


def predict_split(det: Detector, folder, classes: Optional[Sequence[int]] = None) -> List[dict]:
    """Run ``det`` on every image of a COCO folder -> COCO results (image_id, category_id 1, bbox xywh, score)."""
    from PIL import Image
    with open(os.path.join(folder, ANN_FILE)) as f:
        d = json.load(f)
    res = []
    for im in d["images"]:
        rgb = np.asarray(Image.open(os.path.join(folder, im["file_name"])).convert("RGB"))
        r = det(rgb)
        for (x1, y1, x2, y2), s, c in zip(r.boxes, r.scores, r.classes):
            if classes is None or int(c) in classes:
                res.append({"image_id": im["id"], "category_id": 1,
                            "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)], "score": float(s)})
    return res


def coco_map(d: dict, preds: List[dict]) -> Dict[str, float]:
    """mAP50-95 and mAP50 for category 1 (needs pycocotools)."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    if not preds:
        return dict(mAP50_95=0.0, mAP50=0.0)
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = d
        gt.createIndex()
        E = COCOeval(gt, gt.loadRes(preds), "bbox")
        E.params.catIds = [1]
        E.evaluate()
        E.accumulate()
        E.summarize()
    return dict(mAP50_95=float(E.stats[0]), mAP50=float(E.stats[1]))


def evaluate(d: dict, preds: List[dict], thresholds=(0.3, 0.5), iou_thr: float = 0.5,
             group_key: Optional[str] = None, with_map: bool = True) -> Tuple[dict, List[dict]]:
    """``d`` = COCO dict of the split, ``preds`` = COCO results. Returns (overall, rows per group and threshold)."""
    out = {"images": len(d["images"]), "boxes": len(d["annotations"])}
    if with_map:
        try:
            out.update(coco_map(d, preds))
        except ImportError:
            pass
    G, P = collections.defaultdict(list), collections.defaultdict(list)
    for a in d["annotations"]:
        G[a["image_id"]].append(a["bbox"])
    for p in preds:
        P[p["image_id"]].append(p)
    rows = []
    for t in thresholds:
        tot = collections.Counter()
        per = collections.defaultdict(collections.Counter)
        for im in d["images"]:
            tp, fp, fn = match(G[im["id"]], [p for p in P[im["id"]] if p["score"] >= t], iou_thr)
            g = im.get(group_key, "all") if group_key else "all"
            for c in (tot, per[g]):
                c["tp"] += tp
                c["fp"] += fp
                c["fn"] += fn
        groups = [("ALL", tot)] + (sorted(per.items()) if group_key else [])
        for g, c in groups:
            pr = c["tp"] / max(1, c["tp"] + c["fp"])
            rc = c["tp"] / max(1, c["tp"] + c["fn"])
            f1 = 2 * pr * rc / max(1e-9, pr + rc)
            rows.append(dict(group=g, threshold=t, tp=c["tp"], fp=c["fp"], fn=c["fn"],
                             precision=round(pr, 4), recall=round(rc, 4), f1=round(f1, 4)))
            if g == "ALL":
                out.update({f"precision@{t}": rows[-1]["precision"], f"recall@{t}": rows[-1]["recall"],
                            f"f1@{t}": rows[-1]["f1"]})
    return out, rows
