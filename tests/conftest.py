import subprocess

import pytest

from multicam_analytics.video import has_ffmpeg


@pytest.fixture(scope="session")
def test_video(tmp_path_factory):
    """A 12 s, 320x240, 25 fps synthetic video (ffmpeg testsrc)."""
    if not has_ffmpeg():
        pytest.skip("ffmpeg not installed")
    p = tmp_path_factory.mktemp("video") / "clip.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=duration=12:size=320x240:rate=25",
                    "-pix_fmt", "yuv420p", str(p)], check=True)
    return p
