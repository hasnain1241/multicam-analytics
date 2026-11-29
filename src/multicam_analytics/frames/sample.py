"""Two ways to take frames from a video.

``frames_with_objects``: one frame every N s, kept only if the detector finds the class you want (e.g. people);
"sure" and "unsure" frames go to separate folders so the unsure ones can be checked by eye.

``labelling_set``: a fixed number of frames for labelling, spread over the video (see ``select.pick_spread``), with a
time-block train / val / test split and, optionally, pre-labels from the detector (to be corrected by hand).
"""
from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import numpy as np

from ..detectors import Detections, Detector
from ..video import read_every, video_info
from .coco import write_coco_zip
from .select import nms, pick_spread, time_split, tiles


def _save(rgb: np.ndarray, path: Path, quality: int = 95) -> None:
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(path, quality=quality)


def detect_tiled(det: Detector, rgb: np.ndarray, tile: Optional[int] = None, overlap: float = 0.2,
                 nms_iou: float = 0.5) -> Detections:
    """Whole frame plus overlapping zoomed tiles (finds small, far-away objects), merged with NMS."""
    parts = [det(rgb)]
    if tile:
        h, w = rgb.shape[:2]
        for x, y in tiles(w, h, tile, overlap):
            d = det(rgb[y:y + tile, x:x + tile])
            if len(d):
                parts.append(Detections(d.boxes + [x, y, x, y], d.scores, d.classes))
    d = Detections.concat(parts)
    return d.keep(nms(d.boxes, d.scores, nms_iou)) if len(d) else d


def filter_dets(d: Detections, classes: Optional[Iterable[int]], min_score: float, frame_area: float,
                max_area: float = 0.10) -> Detections:
    """Keep the wanted classes above ``min_score`` and drop boxes bigger than ``max_area`` of the frame."""
    if not len(d):
        return d
    ok = d.scores >= min_score
    if classes is not None:
        ok &= np.isin(d.classes, list(classes))
    area = (d.boxes[:, 2] - d.boxes[:, 0]) * (d.boxes[:, 3] - d.boxes[:, 1])
    return d.keep(ok & (area <= max_area * frame_area))


def frames_with_objects(video, out_dir, det: Detector, name: str, every: float = 1.0, classes=(1,),
                        sure: float = 0.5, unsure: float = 0.3, tile: Optional[int] = None) -> List[dict]:
    """Save frames where the best wanted detection is >= ``sure`` (out/sure/) or in [unsure, sure) (out/unsure/).
    Writes out/<name>_frames.csv listing every frame looked at. Returns the rows."""
    out_dir = Path(out_dir)
    _, _, fps, _ = video_info(video)
    rows = []
    for t, rgb in read_every(video, every):
        d = filter_dets(detect_tiled(det, rgb, tile), classes, unsure, rgb.shape[0] * rgb.shape[1], 1.0)
        best = float(d.scores.max()) if len(d) else 0.0
        label = "sure" if best >= sure else "unsure" if best >= unsure else "none"
        frame_no = int(round(t * fps))
        fname = f"{name}_f{frame_no:06d}.jpg"
        if label != "none":
            _save(rgb, out_dir / label / fname)
        rows.append(dict(video=str(video), frame=frame_no, time_s=round(t, 2), label=label, best_score=round(best, 3),
                         n_sure=int((d.scores >= sure).sum()), n_unsure=int(((d.scores >= unsure) & (d.scores < sure)).sum()),
                         file=f"{label}/{fname}" if label != "none" else ""))
    _write_csv(out_dir / f"{name}_frames.csv", rows)
    return rows


def labelling_set(video, out_dir, n: int, name: str, det: Optional[Detector] = None, gap: float = 3.0,
                  quiet_share: float = 0.18, classes=(1,), activity_score: float = 0.3, prelabel: bool = False,
                  prelabel_score: float = 0.25, tile: Optional[int] = 960, category: str = "object",
                  val_from: float = 0.65, test_from: float = 0.80) -> List[dict]:
    """Pick ``n`` frames (at least ``gap`` s apart) from one video for labelling.

    Pass 1 counts wanted detections in a candidate frame every ``gap`` s (no detector = all frames equally busy, so
    frames are simply spread evenly). Pass 2 saves the picked frames untouched to out/images/, writes
    out/<name>_frames.csv and, with ``prelabel``, out/<name>_prelabels_coco.zip for CVAT."""
    out_dir = Path(out_dir)
    w, h, _, dur = video_info(video)
    times, activity = [], []
    for t, rgb in read_every(video, gap):
        if t > dur - 0.5:
            break
        times.append(t)
        activity.append(len(filter_dets(det(rgb), classes, activity_score, w * h)) if det else 0)
    chosen = dict(pick_spread(activity, times, n, dur, quiet_share))
    rows, images, boxes = [], [], []
    for i, (t, rgb) in enumerate(read_every(video, gap)):
        if i > max(chosen, default=-1):
            break
        if i not in chosen:
            continue
        fname = f"{name}_t{int(round(t * 10)):06d}.jpg"   # time in tenths of a second
        _save(rgb, out_dir / "images" / fname)
        d = filter_dets(detect_tiled(det, rgb, tile), classes, prelabel_score, w * h) if (prelabel and det) else Detections()
        img_id = len(images) + 1
        images.append(dict(id=img_id, file_name=fname, width=w, height=h))
        boxes += [(img_id, 0, *b) for b in d.boxes]
        rows.append(dict(file=fname, video=str(video), time_s=round(t, 1), split=time_split(t, dur, val_from, test_from),
                         kind=chosen[i], activity=activity[i], prelabels=len(d)))
    if prelabel and det:
        write_coco_zip(out_dir / f"{name}_prelabels_coco.zip", images, boxes, [category])
    _write_csv(out_dir / f"{name}_frames.csv", rows)
    return rows


def _write_csv(path: Path, rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
