"""Command line (needs ``pip install -e ".[tracking]"``):

    python -m multicam_analytics.tracking VIDEO OUT --weights best.pth [--tracker botsort] [--fps 10] [--width 1280]

Writes OUT/<video>_tracks.csv (every box), OUT/<video>_ids.csv (one row per id) and OUT/<video>_tracked.mp4.
"""
import argparse
from pathlib import Path

from ..detectors import RFDETR_SIZES
from .draw import draw_tracks
from .postprocess import track_table
from .run import load_reid, track_video


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m multicam_analytics.tracking", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("out")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--size", default="large")
    ap.add_argument("--tracker", default="bytetrack", choices=["bytetrack", "botsort"])
    ap.add_argument("--reid-model", default="osnet_x1_0_sportsmot")
    ap.add_argument("--fps", type=float, default=10)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--sure", type=float, default=0.5)
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--no-clean", action="store_true")
    ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args(argv)
    import rfdetr
    model = getattr(rfdetr, RFDETR_SIZES[a.size])(pretrain_weights=a.weights)
    reid = load_reid(a.reid_model) if a.tracker == "botsort" else None
    d = track_video(a.video, model, a.fps, a.width, a.sure, kind=a.tracker, reid=reid, clean=not a.no_clean,
                    max_seconds=a.max_seconds)
    out, name = Path(a.out), Path(a.video).stem
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / f"{name}_tracks.csv", index=False)
    track_table(d, a.fps).to_csv(out / f"{name}_ids.csv", index=False)
    if not a.no_video:
        draw_tracks(a.video, d, out / f"{name}_tracked.mp4", a.fps, a.width, title=name)
    print(f"{d[d.track_id >= 0].track_id.nunique()} ids, {len(d)} boxes -> {out}")


if __name__ == "__main__":
    main()
