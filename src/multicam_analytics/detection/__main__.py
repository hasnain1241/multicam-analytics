"""Command line:

    python -m multicam_analytics.detection train DATASET OUT [--size large] [--epochs 80] [--resolution 960]
    python -m multicam_analytics.detection eval  DATASET/test WEIGHTS [--size large] [--group camera]
"""
import argparse
import json
import os

from ..detectors import load_rfdetr
from .dataset import ANN_FILE
from .evaluate import evaluate, predict_split
from .train import train_rfdetr


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m multicam_analytics.detection", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("dataset")
    t.add_argument("out")
    t.add_argument("--epochs", type=int, default=80)
    t.add_argument("--batch", type=int, default=2)
    t.add_argument("--accum", type=int, default=8)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--start", default=None, help="continue from these weights")
    e = sub.add_parser("eval")
    e.add_argument("split_dir")
    e.add_argument("weights")
    e.add_argument("--group", default=None, help="image field to group by, e.g. camera")
    e.add_argument("--thresholds", default="0.3,0.5")
    for s in (t, e):
        s.add_argument("--size", default="large")
        s.add_argument("--resolution", type=int, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "train":
        best = train_rfdetr(a.dataset, a.out, a.size, a.epochs, a.batch, a.accum, a.lr, a.resolution, a.start)
        print("best checkpoint:", best)
        return
    det = load_rfdetr(a.size, a.weights, threshold=0.05, resolution=a.resolution)
    with open(os.path.join(a.split_dir, ANN_FILE)) as f:
        d = json.load(f)
    overall, rows = evaluate(d, predict_split(det, a.split_dir), [float(x) for x in a.thresholds.split(",")],
                             group_key=a.group)
    print(json.dumps(overall, indent=1))
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
