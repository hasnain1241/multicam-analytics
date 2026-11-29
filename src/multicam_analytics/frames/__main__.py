"""Command line:

    python -m multicam_analytics.frames people VIDEO OUT [--every 1] [--sure 0.5] [--unsure 0.3] [--tile 960]
    python -m multicam_analytics.frames label  VIDEO OUT --n 50 [--gap 3] [--no-detector] [--prelabel]

Uses the COCO-pretrained RF-DETR (``pip install rfdetr``) and its "person" class unless --no-detector.
"""
import argparse
from pathlib import Path

from ..detectors import COCO_PERSON, load_rfdetr
from .sample import frames_with_objects, labelling_set


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m multicam_analytics.frames", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("people", help="keep frames with a person in them")
    p.add_argument("video")
    p.add_argument("out")
    p.add_argument("--every", type=float, default=1.0)
    p.add_argument("--sure", type=float, default=0.5)
    p.add_argument("--unsure", type=float, default=0.3)
    p.add_argument("--tile", type=int, default=None)
    q = sub.add_parser("label", help="pick frames for labelling")
    q.add_argument("video")
    q.add_argument("out")
    q.add_argument("--n", type=int, default=50)
    q.add_argument("--gap", type=float, default=3.0)
    q.add_argument("--quiet-share", type=float, default=0.18)
    q.add_argument("--prelabel", action="store_true")
    q.add_argument("--no-detector", action="store_true")
    for s in (p, q):
        s.add_argument("--model", default="large", help="RF-DETR size: nano, small, medium, base, large")
        s.add_argument("--weights", default=None, help="fine-tuned checkpoint (default: COCO-pretrained)")
    a = ap.parse_args(argv)
    name = Path(a.video).stem
    if a.cmd == "people":
        det = load_rfdetr(a.model, a.weights, threshold=a.unsure)
        rows = frames_with_objects(a.video, a.out, det, name, a.every, (COCO_PERSON,), a.sure, a.unsure, a.tile)
    else:
        det = None if a.no_detector else load_rfdetr(a.model, a.weights, threshold=0.25)
        rows = labelling_set(a.video, a.out, a.n, name, det, a.gap, a.quiet_share, prelabel=a.prelabel)
    print(f"{len(rows)} frames listed in {a.out}")


if __name__ == "__main__":
    main()
