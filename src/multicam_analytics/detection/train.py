"""Fine-tuning RF-DETR on a dataset built with ``detection.dataset`` (needs ``pip install rfdetr``).

Settings that fit a 16 GB GPU (e.g. a T4) with RF-DETR Large: batch 2 x gradient accumulation 8 (= 16), lr 1e-4,
early stopping on. A bigger ``resolution`` (a multiple of 32) helps with small, far-away objects but needs more
memory; use the same resolution again when loading the trained weights.
"""
from __future__ import annotations

from typing import Optional

from ..detectors import RFDETR_SIZES


def train_rfdetr(dataset_dir, output_dir, size: str = "large", epochs: int = 80, batch_size: int = 2,
                 grad_accum_steps: int = 8, lr: float = 1e-4, resolution: Optional[int] = None,
                 start_weights: Optional[str] = None, early_stopping: bool = True, **extra) -> str:
    """Train and return the path of the best checkpoint. ``start_weights`` = continue from an earlier fine-tune
    (None = start from the COCO-pretrained weights)."""
    import os

    import rfdetr
    if resolution is not None and resolution % 32:
        raise ValueError("resolution must be a multiple of 32")
    init = {"pretrain_weights": start_weights} if start_weights else {}
    if resolution:
        init["resolution"] = resolution
    model = getattr(rfdetr, RFDETR_SIZES[size])(**init)
    model.train(dataset_dir=str(dataset_dir), output_dir=str(output_dir), epochs=epochs, batch_size=batch_size,
                grad_accum_steps=grad_accum_steps, lr=lr, early_stopping=early_stopping, **extra)
    for name in ("checkpoint_best_total.pth", "checkpoint_best_ema.pth", "checkpoint_best_regular.pth"):
        p = os.path.join(output_dir, name)
        if os.path.exists(p):
            return p
    return os.path.join(output_dir, "checkpoint.pth")
