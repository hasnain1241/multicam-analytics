"""Reading video with ffmpeg (no OpenCV decoder quirks, exact frame timing).

    w, h, fps, dur = video_info("cam1.mp4")
    for t, rgb in read_every("cam1.mp4", every=2.0):   # one RGB frame every 2 s
        ...
    for i, rgb in read_frames("cam1.mp4", fps=10, width=1280):   # whole video at 10 fps, 1280 wide
        ...
"""
from __future__ import annotations

import json
import shutil
import subprocess
from typing import Iterator, Optional, Tuple

import numpy as np


def has_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def video_info(path) -> Tuple[int, int, float, float]:
    """(width, height, fps, duration in s) of the first video stream."""
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height,r_frame_rate:format=duration", "-of", "json", str(path)],
                       capture_output=True, text=True, check=True)
    j = json.loads(r.stdout)
    s = j["streams"][0]
    num, den = s["r_frame_rate"].split("/")
    return int(s["width"]), int(s["height"]), float(num) / float(den), float(j["format"]["duration"])


def _pipe(path, vf: str, w: int, h: int, start: float = 0.0, duration: Optional[float] = None) -> Iterator[np.ndarray]:
    cmd = ["ffmpeg", "-v", "error"]
    if start:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(path)]
    if duration is not None:
        cmd += ["-t", f"{duration:.3f}"]
    cmd += ["-an", "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    size = w * h * 3
    try:
        while True:
            buf = p.stdout.read(size)
            if len(buf) < size:
                break
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    finally:
        p.stdout.close()
        p.kill()
        p.wait()


def read_every(path, every: float) -> Iterator[Tuple[float, np.ndarray]]:
    """Yields (time in s, RGB frame) for one frame every ``every`` seconds, full size."""
    w, h, _, _ = video_info(path)
    for i, frame in enumerate(_pipe(path, f"fps=1/{every}", w, h)):
        yield i * every, frame


def scaled_size(w: int, h: int, width: Optional[int]) -> Tuple[int, int]:
    """Output size for a resize to ``width`` keeping the aspect ratio (even height, as ffmpeg scale=W:-2)."""
    if not width or width >= w:
        return w, h
    return width, int(round(h * width / w / 2)) * 2


def read_frames(path, fps: Optional[float] = None, width: Optional[int] = None,
                start: float = 0.0, duration: Optional[float] = None) -> Iterator[Tuple[int, np.ndarray]]:
    """Yields (index, RGB frame) at ``fps`` (None = the video's own rate), resized to ``width`` (None = full size)."""
    w, h, _, _ = video_info(path)
    ow, oh = scaled_size(w, h, width)
    vf = []
    if fps:
        vf.append(f"fps={fps}")
    if (ow, oh) != (w, h):
        vf.append(f"scale={ow}:{oh}")
    yield from enumerate(_pipe(path, ",".join(vf) or "null", ow, oh, start, duration))
