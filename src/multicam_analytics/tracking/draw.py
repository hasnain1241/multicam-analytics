"""Drawing tracked boxes onto a video (ffmpeg in and out)."""
from __future__ import annotations

import os
import subprocess
from typing import Optional

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from ..video import read_frames, scaled_size, video_info

# strong colours that stand out from blue / green water and white reflections
PALETTE = [(230, 0, 0), (255, 220, 0), (255, 0, 255), (255, 120, 0), (130, 0, 200), (255, 90, 160), (128, 0, 0),
           (20, 20, 20)]


def color(track_id: int):
    return PALETTE[0] if track_id < 0 else PALETTE[(track_id - 1) % len(PALETTE)]


def _font(size: int):
    for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"):
        if os.path.exists(f):
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


def draw_box(dr: ImageDraw.ImageDraw, box, text: str, c, font) -> None:
    """Box with a black edge (visible on any background) and a label on a solid patch of the box colour."""
    x1, y1, x2, y2 = box
    dr.rectangle([x1 - 2, y1 - 2, x2 + 2, y2 + 2], outline=(0, 0, 0), width=6)
    dr.rectangle([x1, y1, x2, y2], outline=c, width=3)
    l, t, r, b = dr.textbbox((x1 + 4, max(0, y1 - 22)), text, font=font)
    dr.rectangle([l - 4, t - 2, r + 4, b + 2], fill=c, outline=(0, 0, 0), width=1)
    dark = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2] < 140
    dr.text((x1 + 4, max(0, y1 - 22)), text, fill=(255, 255, 255) if dark else (0, 0, 0), font=font)


def draw_tracks(video, d: pd.DataFrame, out_mp4, fps: float, width: Optional[int] = None, show_removed: bool = True,
                crf: int = 23, title: str = "") -> str:
    """Write ``out_mp4``: frames at ``fps`` / ``width`` (the same decode as the tracking run) with boxes in their id
    colour. ``d`` rows: frame (index at ``fps``), track_id, x1..y2 in those pixels, score, optional ``removed``."""
    W, H, _, _ = video_info(video)
    w, h = scaled_size(W, H, width)
    wr = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", str(crf), "-preset", "veryfast",
                           "-pix_fmt", "yuv420p", str(out_mp4)], stdin=subprocess.PIPE)
    f_small, f_big = _font(max(12, h // 50)), _font(max(16, h // 30))
    by_frame = {k: g for k, g in d.groupby("frame")}
    seen = set()
    for i, rgb in read_frames(video, fps, width):
        img = Image.fromarray(np.array(rgb))
        dr = ImageDraw.Draw(img)
        n = 0
        for r in (by_frame[i].itertuples() if i in by_frame else []):
            if getattr(r, "removed", ""):
                if show_removed:
                    dr.rectangle([r.x1, r.y1, r.x2, r.y2], outline=(150, 150, 150), width=1)
                    dr.text((r.x1 + 2, r.y2 + 2), f"x {r.removed}", fill=(200, 200, 200), font=f_small)
                continue
            draw_box(dr, (r.x1, r.y1, r.x2, r.y2), (f"#{r.track_id} " if r.track_id >= 0 else "") + f"{r.score:.2f}",
                     color(r.track_id), f_small)
            seen.add(r.track_id)
            n += 1
        dr.rectangle([0, h - h // 18, int(w * 0.7), h], fill=(0, 0, 0))
        dr.text((8, h - h // 18 + 2), f"{title}  {i / fps:6.1f} s  in view: {n}  ids so far: {len(seen)}",
                fill=(255, 255, 0), font=f_big)
        wr.stdin.write(img.tobytes())
    wr.stdin.close()
    wr.wait()
    return str(out_mp4)
