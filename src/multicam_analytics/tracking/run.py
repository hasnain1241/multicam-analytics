"""Detect + track one video with ByteTrack or BoT-SORT (Roboflow ``trackers`` package, optional dependency).

The detector runs at a low score (``det_thr``); the tracker matches the sure boxes (>= ``sure``) first and uses the
low-score boxes only to keep existing tracks alive (splashes, an athlete under water), so an id is not lost when
the score drops. A new track starts only from a sure box seen ``min_frames`` frames in a row, and a lost track is
kept ``lost_s`` seconds. With BoT-SORT a Re-ID model adds appearance, so an athlete can be re-matched by how they
look (fixed cameras: camera-motion compensation off).
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from ..video import read_frames
from .field import background, field_mask
from .postprocess import finalize


def make_tracker(fps: float, sure: float = 0.5, lost_s: float = 5.0, min_frames: int = 3, kind: str = "bytetrack",
                 reid=None, reid_thr: float = 0.25):
    if kind == "botsort":
        from trackers import BoTSORTTracker, ReIDConfig
        return BoTSORTTracker(lost_track_buffer=int(round(lost_s * 30)), frame_rate=float(fps),
                              track_activation_threshold=sure, high_conf_det_threshold=sure,
                              minimum_consecutive_frames=min_frames, enable_cmc=False, reid_model=reid,
                              reid_config=ReIDConfig(appearance_threshold=reid_thr))
    from trackers import ByteTrackTracker
    return ByteTrackTracker(lost_track_buffer=int(round(lost_s * 30)), frame_rate=float(fps),
                            track_activation_threshold=sure, high_conf_det_threshold=sure,
                            minimum_consecutive_frames=min_frames, minimum_iou_threshold=0.1)


def load_reid(name: str = "osnet_x1_0_sportsmot"):
    """Appearance encoder (``pip install "trackers[reid]"``); the SportsMOT one is trained on athletes."""
    from reid import ReIDModel
    return ReIDModel.from_pretrained(source=name, device="auto")


def track_video(video, model, fps: float = 10, width: Optional[int] = 1280, sure: float = 0.5, det_thr: float = 0.1,
                kind: str = "bytetrack", reid=None, lost_s: float = 5.0, min_frames: int = 3,
                underwater: Optional[bool] = None, clean: bool = True, join_s: float = 10.0,
                max_seconds: Optional[float] = None, n_background: int = 40) -> pd.DataFrame:
    """``model`` = an RF-DETR model (``model.predict(PIL image, threshold)`` returning supervision Detections).
    Returns one row per box: frame, time_s, raw_track_id, track_id (final, -1 = removed), removed, x1..y2, score,
    in the pixels of the ``fps`` / ``width`` decode."""
    from PIL import Image
    tracker = make_tracker(fps, sure, lost_s, min_frames, kind, reid)
    rows, bgs = [], []
    for i, rgb in read_frames(video, fps, width, duration=max_seconds):
        if i % max(1, int(fps * 5)) == 0 and len(bgs) < n_background:
            bgs.append(rgb)
        det = model.predict(Image.fromarray(rgb), threshold=min(det_thr, sure))
        det = tracker.update(det, frame=np.ascontiguousarray(rgb[:, :, ::-1])) if kind == "botsort" else tracker.update(det)
        det = det[det.tracker_id >= 0]
        for (x1, y1, x2, y2), s, t in zip(det.xyxy, det.confidence, det.tracker_id):
            rows.append(dict(frame=i, time_s=round(i / fps, 2), raw_track_id=int(t), x1=float(x1), y1=float(y1),
                             x2=float(x2), y2=float(y2), score=round(float(s), 3)))
    d = pd.DataFrame(rows, columns=["frame", "time_s", "raw_track_id", "x1", "y1", "x2", "y2", "score"])
    field = field_mask(background(bgs)) if (clean and bgs) else None
    if underwater is None:
        underwater = field is not None and field.mean() > 0.85      # all water: seen from below
    return finalize(d, fps, field, underwater, clean, join_s, sure=sure)
