"""Choosing frames from long videos for labelling.

Good labelling sets from fixed cameras need frames that are spread over time (neighbouring frames are near copies),
mostly busy (many objects) with some quiet ones (teach the model what is *not* an object), and a train / val / test
split by time block so near-identical frames never end up on both sides.
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np


def share_frames(total: int, durations: Sequence[float], gap: float) -> List[int]:
    """Frames per video for ``total`` frames over several videos: in proportion to length, but never more than a
    video can give with frames at least ``gap`` seconds apart."""
    cap = [max(0, int((d - 1.0) // gap)) for d in durations]
    n = [0] * len(durations)
    left = total
    while left > 0:
        free = [i for i in range(len(n)) if n[i] < cap[i]]
        if not free:
            break
        tot = sum(durations[i] for i in free)
        want = {i: max(1, int(round(left * durations[i] / tot))) for i in free}   # from the same `left` for all
        for i in free:
            k = min(want[i], cap[i] - n[i], left)
            n[i] += k
            left -= k
            if left == 0:
                break
    return n


def pick_spread(activity: Sequence[float], times: Sequence[float], n: int, duration: float,
                quiet_share: float = 0.18) -> List[Tuple[int, str]]:
    """Pick ``n`` of the candidate frames: the video is cut into ``n`` equal time bins with one pick per bin.
    About ``quiet_share`` of the bins (spread evenly) take their least active frame, the rest their most active one;
    ties go to the frame nearest the bin middle. Returns (candidate index, "active" | "quiet")."""
    n = min(n, len(times))
    if n <= 0:
        return []
    times = np.asarray(times, float)
    edges = np.linspace(0, duration, n + 1)
    n_quiet = int(round(n * quiet_share))
    quiet_bins = set(np.linspace(0, n - 1, n_quiet).round().astype(int)) if n_quiet else set()
    out = []
    for b in range(n):
        cand = np.nonzero((times >= edges[b]) & (times < edges[b + 1]))[0]
        if len(cand) == 0:
            continue
        mid = (edges[b] + edges[b + 1]) / 2
        if b in quiet_bins:
            i = min(cand, key=lambda i: (activity[i], abs(times[i] - mid)))
            out.append((int(i), "quiet"))
        else:
            i = max(cand, key=lambda i: (activity[i], -abs(times[i] - mid)))
            out.append((int(i), "active"))
    return out


def time_split(t: float, duration: float, val_from: float = 0.65, test_from: float = 0.80) -> str:
    """Split by time block: the last part of each video is test, the part before it validation, the rest train."""
    f = t / duration
    return "test" if f >= test_from else "val" if f >= val_from else "train"


def tiles(w: int, h: int, tile: int, overlap: float = 0.2) -> List[Tuple[int, int]]:
    """Top-left corners of overlapping ``tile`` x ``tile`` crops covering a w x h picture (for small objects)."""
    def pos(size):
        if size <= tile:
            return [0]
        step = max(1, int(tile * (1 - overlap)))
        return sorted(set(list(range(0, size - tile, step)) + [size - tile]))
    return [(x, y) for y in pos(h) for x in pos(w)]


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.5) -> np.ndarray:
    """Class-agnostic non-maximum suppression; returns kept indices, best score first."""
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    order = np.argsort(-np.asarray(scores, float))
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep = []
    while len(order):
        i = order[0]
        keep.append(i)
        rest = order[1:]
        x1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        y1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        x2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        y2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        ov = inter / np.maximum(area[i] + area[rest] - inter, 1e-9)
        order = rest[ov <= iou_thr]
    return np.array(keep, int)
