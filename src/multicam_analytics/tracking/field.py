"""The field of play (e.g. pool water) in a fixed camera's view, from a background picture.

With a fixed camera, the per-pixel median of frames spread over the video removes moving people and ripples. The
water is then the biggest blue / cyan region (holes such as lane ropes filled).
"""
from __future__ import annotations

from typing import Iterable, Optional, Tuple

import cv2
import numpy as np

POOL_WATER_HSV = ((80, 35, 45), (125, 255, 255))   # OpenCV HSV (hue 0-180): blue / cyan pool water


def background(frames: Iterable[np.ndarray]) -> np.ndarray:
    """Per-pixel median of the given frames."""
    return np.median(np.stack(list(frames)), axis=0).astype(np.uint8)


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill the parts of the background that cannot be reached from the picture edge."""
    m = (mask > 0).astype(np.uint8)
    h, w = m.shape
    pad = np.ones((h + 2, w + 2), np.uint8)       # a ring of background around the picture
    pad[1:-1, 1:-1] = 1 - m
    ff = np.zeros((h + 4, w + 4), np.uint8)
    cv2.floodFill(pad, ff, (0, 0), 2)
    out = m.copy()
    out[pad[1:-1, 1:-1] == 1] = 1
    return out


def field_mask(bg_rgb: np.ndarray, hsv_range: Tuple[tuple, tuple] = POOL_WATER_HSV, close_px: int = 25,
               open_px: int = 15, min_share: float = 0.02) -> Optional[np.ndarray]:
    """0/1 mask of the biggest region in ``hsv_range``, holes filled. None if it covers < ``min_share``."""
    hsv = cv2.cvtColor(np.ascontiguousarray(bg_rgb), cv2.COLOR_RGB2HSV)
    lo, hi = np.array(hsv_range[0], np.uint8), np.array(hsv_range[1], np.uint8)
    m = cv2.inRange(hsv, lo, hi) // 255
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((close_px, close_px), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    m = (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    m = fill_holes(m)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((open_px, open_px), np.uint8))
    return m if m.mean() > min_share else None
