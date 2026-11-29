"""A small detector interface so every module can use any detector.

A detector is any callable ``det(rgb) -> Detections`` (rgb = H x W x 3 uint8). ``load_rfdetr`` wraps a pretrained
or fine-tuned RF-DETR model (needs ``pip install rfdetr``); tests use fake detectors.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np

COCO_PERSON = 1  # class id of "person" in the COCO-trained RF-DETR models


@dataclass
class Detections:
    boxes: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))   # N x 4, x1 y1 x2 y2, pixels
    scores: np.ndarray = field(default_factory=lambda: np.zeros(0))
    classes: np.ndarray = field(default_factory=lambda: np.zeros(0, int))

    def __len__(self):
        return len(self.scores)

    def keep(self, mask) -> "Detections":
        mask = np.asarray(mask)
        return Detections(self.boxes[mask], self.scores[mask], self.classes[mask])

    @staticmethod
    def concat(parts: Sequence["Detections"]) -> "Detections":
        parts = [p for p in parts if len(p)]
        if not parts:
            return Detections()
        return Detections(np.concatenate([p.boxes for p in parts]), np.concatenate([p.scores for p in parts]),
                          np.concatenate([p.classes for p in parts]))


Detector = Callable[[np.ndarray], Detections]

RFDETR_SIZES = {"nano": "RFDETRNano", "small": "RFDETRSmall", "medium": "RFDETRMedium",
                "base": "RFDETRBase", "large": "RFDETRLarge"}


def load_rfdetr(size: str = "large", weights: Optional[str] = None, threshold: float = 0.3,
                resolution: Optional[int] = None) -> Detector:
    """RF-DETR as a ``Detector``. ``weights`` = a fine-tuned checkpoint; None = the COCO-pretrained model."""
    import rfdetr  # optional dependency
    from PIL import Image

    kw = {}
    if weights:
        kw["pretrain_weights"] = weights
    if resolution:
        kw["resolution"] = resolution
    model = getattr(rfdetr, RFDETR_SIZES[size])(**kw)

    def detect(rgb: np.ndarray) -> Detections:
        d = model.predict(Image.fromarray(rgb), threshold=threshold)
        return Detections(np.asarray(d.xyxy, float).reshape(-1, 4), np.asarray(d.confidence, float),
                          np.asarray(d.class_id, int))

    return detect
