"""COCO 1.0 export (the layout CVAT imports: annotations/instances_default.json inside a zip)."""
from __future__ import annotations

import json
import zipfile
from typing import Iterable, List


def coco_dict(images: List[dict], boxes: Iterable[tuple], categories: List[str]) -> dict:
    """images: dicts with id, file_name, width, height. boxes: (image_id, category_index, x1, y1, x2, y2)."""
    anns = []
    for img_id, cat, x1, y1, x2, y2 in boxes:
        w, h = float(x2 - x1), float(y2 - y1)
        anns.append(dict(id=len(anns) + 1, image_id=int(img_id), category_id=int(cat) + 1,
                         bbox=[float(x1), float(y1), w, h], area=w * h, iscrowd=0, segmentation=[]))
    return dict(info={"description": "multicam-analytics export"}, licenses=[],
                categories=[{"id": k + 1, "name": c, "supercategory": ""} for k, c in enumerate(categories)],
                images=images, annotations=anns)


def write_coco_zip(path, images: List[dict], boxes: Iterable[tuple], categories: List[str]) -> None:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("annotations/instances_default.json", json.dumps(coco_dict(images, boxes, categories)))
