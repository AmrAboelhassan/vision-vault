"""Video probing and decoding with real presentation timestamps.

PyAV (FFmpeg bindings) is preferred: `frame.time` is pts * time_base, so timestamps
are exact and fractional, and they stay correct on variable-frame-rate video. OpenCV
is the fallback, using CAP_PROP_POS_MSEC (also PTS-derived), never frame_no / fps.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterator

import numpy as np

log = logging.getLogger(__name__)


class VideoDecodeError(RuntimeError):
    pass


@dataclass
class VideoInfo:
    duration_s: float
    fps: float
    width: int
    height: int
    codec: str
    frame_count: int | None
    time_base: str | None
    backend: str
    is_vfr: bool | None = None

    def as_dict(self) -> dict:
        return asdict(self)


def file_fingerprint(path: Path, chunk: int = 1 << 20) -> str:
    """sha256 of the full file content (stable, filename-independent identity)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def probe(path: Path) -> VideoInfo:
    path = Path(path)
    if not path.is_file():
        raise VideoDecodeError(f"File not found: {path.name}")
    try:
        import av

        with av.open(str(path)) as c:
            if not c.streams.video:
                raise VideoDecodeError("No video stream found.")
            s = c.streams.video[0]
            duration = None
            if s.duration is not None and s.time_base is not None:
                duration = float(s.duration * s.time_base)
            elif c.duration is not None:
                duration = c.duration / 1_000_000
            fps = float(s.average_rate) if s.average_rate else 0.0
            guessed = float(s.guessed_rate) if getattr(s, "guessed_rate", None) else fps
            info = VideoInfo(
                duration_s=float(duration or 0.0),
                fps=fps,
                width=int(s.codec_context.width),
                height=int(s.codec_context.height),
                codec=str(s.codec_context.name),
                frame_count=int(s.frames) if s.frames else None,
                time_base=str(s.time_base),
                backend="pyav",
                is_vfr=bool(fps and guessed and abs(fps - guessed) > 0.01 * max(fps, 1.0)),
            )
            # Validate that at least one frame decodes.
            for _ in c.decode(video=0):
                break
            else:
                raise VideoDecodeError("Video stream contains no decodable frames.")
            if info.duration_s <= 0:
                raise VideoDecodeError("Could not determine video duration.")
            return info
    except ImportError:
        pass
    except VideoDecodeError:
        raise
    except Exception as exc:  # av.error.* and friends
        raise VideoDecodeError(f"Could not decode video: {exc}") from exc
    return _probe_cv2(path)


def _probe_cv2(path: Path) -> VideoInfo:
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise VideoDecodeError("OpenCV could not open the video.")
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        ok, frame = cap.read()
        if not ok:
            raise VideoDecodeError("Video contains no decodable frames.")
        return VideoInfo(
            duration_s=(n / fps) if fps else 0.0,
            fps=fps,
            width=frame.shape[1],
            height=frame.shape[0],
            codec="unknown",
            frame_count=n or None,
            time_base=None,
            backend="opencv",
        )
    finally:
        cap.release()


@dataclass
class DecodedFrame:
    index: int  # decode-order index
    t: float  # presentation time (seconds, fractional)
    frame: object  # backend-specific handle; call .rgb() to materialise

    _rgb_fn: object = None

    def rgb(self, max_side: int | None = None) -> np.ndarray:
        return self._rgb_fn(max_side)  # type: ignore[misc]


def iter_frames(path: Path, prefer: str = "pyav") -> Iterator[DecodedFrame]:
    """Yield every decoded frame lazily. Pixel conversion only happens on .rgb()."""
    if prefer == "pyav":
        try:
            import av  # noqa: F401

            yield from _iter_pyav(Path(path))
            return
        except ImportError:
            log.warning("PyAV unavailable; falling back to OpenCV decoding")
    yield from _iter_cv2(Path(path))


def _iter_pyav(path: Path) -> Iterator[DecodedFrame]:
    import av

    try:
        container = av.open(str(path))
    except Exception as exc:
        raise VideoDecodeError(f"Could not open video: {exc}") from exc
    with container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        last_t = -1.0
        idx = 0
        try:
            for fr in container.decode(stream):
                if fr.pts is None:
                    t = last_t + (1.0 / float(stream.average_rate or 30))
                else:
                    t = float(fr.pts * fr.time_base)
                if t < 0:
                    t = 0.0
                last_t = t

                def _rgb(max_side, _fr=fr):
                    if max_side and max(_fr.width, _fr.height) > max_side:
                        s = max_side / max(_fr.width, _fr.height)
                        w = max(2, int(round(_fr.width * s / 2)) * 2)
                        h = max(2, int(round(_fr.height * s / 2)) * 2)
                        return _fr.to_ndarray(format="rgb24", width=w, height=h)
                    return _fr.to_ndarray(format="rgb24")

                yield DecodedFrame(index=idx, t=t, frame=fr, _rgb_fn=_rgb)
                idx += 1
        except av.error.InvalidDataError as exc:  # truncated/corrupt tail
            log.warning("Decode stopped early on %s: %s", path.name, exc)
            if idx == 0:
                raise VideoDecodeError(f"Could not decode video: {exc}") from exc


def _iter_cv2(path: Path) -> Iterator[DecodedFrame]:
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise VideoDecodeError("OpenCV could not open the video.")
    idx = 0
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            t = max(0.0, cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)

            def _rgb(max_side, _bgr=bgr):
                img = cv2.cvtColor(_bgr, cv2.COLOR_BGR2RGB)
                if max_side and max(img.shape[:2]) > max_side:
                    s = max_side / max(img.shape[:2])
                    img = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
                return img

            yield DecodedFrame(index=idx, t=t, frame=bgr, _rgb_fn=_rgb)
            idx += 1
    finally:
        cap.release()
    if idx == 0:
        raise VideoDecodeError("Video contains no decodable frames.")
