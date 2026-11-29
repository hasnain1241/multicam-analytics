"""Building a single-class detection dataset in the RF-DETR / Roboflow COCO layout:

    dataset/
      train/  images + _annotations.coco.json
      valid/  ...
      test/   ...

Recipe that works well for fixed cameras:
* split your own frames by **time block** (see ``frames.select.time_split``), never at random;
* outside datasets go into **train only**, so valid / test measure your own cameras;
* repeat your own train frames (``repeat_split``) so a big outside set does not drown them;
* take outside frames spread over each sequence (``spread``): neighbouring video frames are near copies.

An *item* is a dict ``{src, file_name, width, height, boxes: [[x, y, w, h], ...], <any extra image fields>}``.
"""
from __future__ import annotations

import collections
import glob
import json
import os
import shutil
from typing import Iterable, List, Optional, Sequence, Tuple

ANN_FILE = "_annotations.coco.json"


def categories(name: str) -> List[dict]:
    """Roboflow-style categories: id 0 is a placeholder super-category, id 1 the real class."""
    return [{"id": 0, "name": f"{name}s", "supercategory": "none"}, {"id": 1, "name": name, "supercategory": f"{name}s"}]


def write_split(root, split: str, images: List[dict], anns: List[dict], name: str = "object") -> None:
    os.makedirs(os.path.join(root, split), exist_ok=True)
    with open(os.path.join(root, split, ANN_FILE), "w") as f:
        json.dump({"info": {"description": f"{split} split"}, "licenses": [], "categories": categories(name),
                   "images": images, "annotations": anns}, f)


def load_split(root, split: str) -> dict:
    p = os.path.join(root, split, ANN_FILE)
    if not os.path.exists(p):
        return {"images": [], "annotations": []}
    with open(p) as f:
        return json.load(f)


def add_items(root, split: str, items: Iterable[dict], name: str = "object") -> int:
    """Copy items into ``root/split`` (keeps what is there, skips file names already present). Returns #added."""
    d = load_split(root, split)
    images, anns = d["images"], d["annotations"]
    used = {im["file_name"] for im in images}
    iid = max((im["id"] for im in images), default=0)
    aid = max((a["id"] for a in anns), default=0)
    os.makedirs(os.path.join(root, split), exist_ok=True)
    added = 0
    for it in items:
        if it["file_name"] in used:
            continue
        shutil.copy(it["src"], os.path.join(root, split, it["file_name"]))
        iid += 1
        used.add(it["file_name"])
        added += 1
        images.append({**{k: v for k, v in it.items() if k not in ("src", "boxes")}, "id": iid})
        for x, y, w, h in it["boxes"]:
            aid += 1
            anns.append({"id": aid, "image_id": iid, "category_id": 1, "bbox": [float(x), float(y), float(w), float(h)],
                         "area": float(w * h), "iscrowd": 0})
    write_split(root, split, images, anns, name)
    return added


def repeat_split(root, split: str, times: int, name: str = "object") -> int:
    """Add ``times - 1`` extra copies of every image in ``root/split`` (more weight for your own frames)."""
    d = load_split(root, split)
    boxes = collections.defaultdict(list)
    for a in d["annotations"]:
        boxes[a["image_id"]].append(a["bbox"])
    items = [{**{k: v for k, v in im.items() if k != "id"}, "src": os.path.join(root, split, im["file_name"]),
              "file_name": f"rep{k}_{im['file_name']}", "boxes": boxes[im["id"]]}
             for k in range(1, times) for im in d["images"]]
    return add_items(root, split, items, name)


def spread(items: Sequence, n: Optional[int]) -> list:
    """``n`` items spread evenly over the list (all of them if ``n`` is None or the list is short)."""
    if not n or len(items) <= n:
        return list(items)
    return [items[int(i * len(items) / n)] for i in range(n)]


def _image_size(path) -> Tuple[int, int]:
    from PIL import Image
    with Image.open(path) as im:
        return im.size


def read_yolo(root, prefix: str, keep_class_ids: Optional[Iterable[int]] = None,
              max_images: Optional[int] = None) -> Tuple[List[dict], dict]:
    """YOLO folder (``.../images/<split>/x.jpg`` + ``.../labels/<split>/x.txt``) -> items; all kept classes become
    the one class. Images without a label file are skipped. Returns (items, stats)."""
    keep = None if keep_class_ids is None else set(keep_class_ids)
    imgs = sorted(p for p in glob.glob(os.path.join(root, "**", "images", "**", "*"), recursive=True)
                  if p.lower().endswith((".jpg", ".jpeg", ".png")))
    pairs = []
    for p in imgs:
        lp = os.path.splitext(p.replace(f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}"))[0] + ".txt"
        if os.path.exists(lp):
            pairs.append((p, lp))
    seen, items = collections.Counter(), []
    for p, lp in spread(pairs, max_images):
        W, H = _image_size(p)
        boxes = []
        with open(lp) as f:
            for line in f.read().splitlines():
                v = line.split()
                if len(v) < 5:
                    continue
                c = int(float(v[0]))
                seen[c] += 1
                if keep is not None and c not in keep:
                    continue
                xc, yc, w, h = (float(x) for x in v[1:5])
                if w * W > 1 and h * H > 1:
                    boxes.append([(xc - w / 2) * W, (yc - h / 2) * H, w * W, h * H])
        sub = os.path.basename(os.path.dirname(p))
        items.append(dict(src=p, file_name=f"{prefix}_{sub}_{os.path.basename(p)}", width=W, height=H,
                          source=prefix, boxes=boxes))
    return items, dict(found=len(imgs), with_labels=len(pairs), used=len(items),
                       boxes=sum(len(i["boxes"]) for i in items), classes_seen=dict(seen))


def read_coco(root, prefix: str, keep_names: Iterable[str], drop_image_if: Iterable[str] = (),
              max_images: Optional[int] = None) -> Tuple[List[dict], dict]:
    """COCO folders (any ``_annotations.coco.json`` / ``*.json`` under ``root``) -> items. Classes in ``keep_names``
    (any case) become the one class; images containing a class in ``drop_image_if`` are skipped (e.g. a class that
    overlaps yours but was not boxed the same way). Returns (items, stats)."""
    keep = {n.lower() for n in keep_names}
    drop = {n.lower() for n in drop_image_if}
    seen, items, dropped = collections.Counter(), [], 0
    for j in sorted(glob.glob(os.path.join(root, "**", "*.json"), recursive=True)):
        with open(j) as f:
            d = json.load(f)
        if not {"images", "annotations", "categories"} <= set(d):
            continue
        names = {c["id"]: c["name"].lower() for c in d["categories"]}
        by_img = collections.defaultdict(list)
        for a in d["annotations"]:
            by_img[a["image_id"]].append(a)
            seen[names.get(a["category_id"], "?")] += 1
        sub = os.path.basename(os.path.dirname(j))
        for im in d["images"]:
            if {names.get(a["category_id"]) for a in by_img[im["id"]]} & drop:
                dropped += 1
                continue
            boxes = [a["bbox"] for a in by_img[im["id"]]
                     if names.get(a["category_id"]) in keep and a["bbox"][2] > 1 and a["bbox"][3] > 1]
            items.append(dict(src=os.path.join(os.path.dirname(j), im["file_name"]),
                              file_name=f"{prefix}_{sub}_{os.path.basename(im['file_name'])}",
                              width=im["width"], height=im["height"], source=prefix, boxes=boxes))
    items = spread(items, max_images)
    return items, dict(used=len(items), boxes=sum(len(i["boxes"]) for i in items), dropped_images=dropped,
                       classes_seen=dict(seen))


def split_stats(root) -> dict:
    out = {}
    for s in ("train", "valid", "test"):
        d = load_split(root, s)
        with_box = {a["image_id"] for a in d["annotations"]}
        out[s] = dict(images=len(d["images"]), boxes=len(d["annotations"]), empty=len(d["images"]) - len(with_box))
    return out
