import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))


def make_video(path: Path, segments, fps=10, size=(160, 96), codec="libx264"):
    """Write a synthetic MP4. `segments` is a list of (duration_s, rgb) solid-colour scenes
    with a moving white square, so frames differ slightly over time."""
    import av

    w, h = size
    with av.open(str(path), "w") as c:
        s = c.add_stream(codec, rate=fps)
        s.width, s.height, s.pix_fmt = w, h, "yuv420p"
        i = 0
        for dur, rgb in segments:
            for _ in range(int(round(dur * fps))):
                img = np.zeros((h, w, 3), np.uint8)
                img[:] = rgb
                x = (i * 3) % (w - 16)
                img[10:26, x:x + 16] = 255
                fr = av.VideoFrame.from_ndarray(img, format="rgb24")
                for p in s.encode(fr):
                    c.mux(p)
                i += 1
        for p in s.encode():
            c.mux(p)
    return path


@pytest.fixture
def video_factory(tmp_path):
    def _f(name="clip.mp4", segments=((2.0, (200, 40, 40)), (2.0, (40, 40, 200))), **kw):
        return make_video(tmp_path / name, list(segments), **kw)

    return _f
