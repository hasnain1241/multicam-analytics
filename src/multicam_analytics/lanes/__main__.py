"""Command line:

    python -m multicam_analytics.lanes VIDEO OUT [--lanes 3] [--side auto|top|bottom|left|right]

Builds a background picture (median of frames spread over the video), finds the lanes nearest the camera and writes
OUT/<video>_lanes.json (boundary curves) and OUT/<video>_lanes.png (lanes tinted on the background).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from ..tracking.field import background
from ..video import read_every, video_info
from .ropes import detect_lanes, lanes_to_json

TINTS = [(255, 60, 60), (60, 220, 60), (255, 200, 0), (200, 60, 255), (0, 200, 255), (255, 120, 0)]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m multicam_analytics.lanes", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("out")
    ap.add_argument("--lanes", type=int, default=3)
    ap.add_argument("--side", default="auto")
    ap.add_argument("--frames", type=int, default=30, help="frames for the background picture")
    a = ap.parse_args(argv)
    dur = video_info(a.video)[3]
    bg = background(f for _, f in read_every(a.video, max(0.5, dur / a.frames)))
    res = detect_lanes(bg, a.lanes, a.side)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    name = Path(a.video).stem
    (out / f"{name}_lanes.json").write_text(json.dumps(lanes_to_json(res), indent=1))
    img = bg.astype(float)
    for k, m in enumerate(res["masks"]):
        img[m > 0] = 0.55 * img[m > 0] + 0.45 * np.array(TINTS[k % len(TINTS)])
    Image.fromarray(img.astype(np.uint8)).save(out / f"{name}_lanes.png")
    print(f"{len(res['masks'])} lanes ({res['how']}, near side {res['side']}) -> {out}")


if __name__ == "__main__":
    main()
