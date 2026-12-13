"""Frame sampling strategies and classical-CV change / duplicate signals.

* fixed  : one frame every `interval_s` of presentation time. Uses PTS, so it is
           correct for variable frame rates (the original used frame_no % int(fps*k)).
* hybrid : periodic floor (`interval_s` max gap) plus extra samples when the visual
           content changes. The change score is the max of the HSV-histogram
           Bhattacharyya distance (colour/scene composition) and the normalised mean
           absolute grey-level frame difference (motion/structure). This is the same
           family of signals as PySceneDetect's ContentDetector. `min_gap_s` bounds
           the extra-frame budget.
* dedup  : 64-bit DCT perceptual hash (pHash). A sample whose hash is within
           `dedup_hamming` bits of the previously embedded sample is not re-embedded;
           instead the previous record's coverage interval [t_start, t_end] is
           extended, so no timestamp evidence is lost. A record never covers more
           than `max_dedup_span_s`.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

ANALYSIS_SIDE = 96  # px, longest side used for change/dup signals


def small_gray_and_hist(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h, w = rgb.shape[:2]
    s = ANALYSIS_SIDE / max(h, w)
    small = cv2.resize(rgb, (max(8, int(w * s)), max(8, int(h * s))), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [16, 4, 4], [0, 180, 0, 256, 0, 256])
    cv2.normalize(hist, hist)
    return gray, hist


def change_score(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]) -> float:
    ga, ha = a
    gb, hb = b
    hist_d = float(cv2.compareHist(ha, hb, cv2.HISTCMP_BHATTACHARYYA))
    if ga.shape != gb.shape:
        gb = cv2.resize(gb, (ga.shape[1], ga.shape[0]))
    mad = float(np.mean(cv2.absdiff(ga, gb))) / 50.0
    return float(min(1.0, max(hist_d, mad)))


def phash(rgb: np.ndarray) -> int:
    """64-bit perceptual hash: DCT of a 32x32 grey image, top-left 8x8 vs. median."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(small)[:8, :8].flatten()
    med = np.median(d[1:])
    bits = d > med
    v = 0
    for bit in bits:
        v = (v << 1) | int(bit)
    return v


def hamming(a: int, b: int) -> int:
    return int(bin(a ^ b).count("1"))


@dataclass
class SamplerState:
    last_kept_t: float | None = None
    last_sig: tuple | None = None
    next_fixed_t: float = 0.0


class FrameSampler:
    """Decides, frame by frame, which decoded frames are sampled.

    `wants_signal(t)` lets the caller skip computing the (cheap) visual signal for
    frames that cannot be selected anyway.
    """

    def __init__(self, strategy: str, interval_s: float, min_gap_s: float = 0.25,
                 change_threshold: float = 0.35, analysis_fps: float = 6.0):
        if strategy not in {"fixed", "hybrid"}:
            raise ValueError(f"Unknown sampling strategy: {strategy}")
        if interval_s <= 0:
            raise ValueError("interval_s must be > 0")
        self.strategy = strategy
        self.interval_s = interval_s
        self.min_gap_s = min_gap_s
        self.change_threshold = change_threshold
        self.analysis_dt = 1.0 / analysis_fps
        self._last_analysed_t: float | None = None
        self.state = SamplerState()

    def wants_signal(self, t: float) -> bool:
        if self.strategy == "fixed":
            return False
        if self._last_analysed_t is not None and t - self._last_analysed_t < self.analysis_dt - 1e-6:
            # Still allow the periodic floor to fire without a signal.
            return False
        return True

    def offer(self, t: float, signal: tuple | None = None) -> bool:
        st = self.state
        if self.strategy == "fixed":
            if st.last_kept_t is None or t + 1e-6 >= st.next_fixed_t:
                st.last_kept_t = t
                # Advance on the PTS grid; skip ahead if there was a gap in the stream.
                st.next_fixed_t = (np.floor(t / self.interval_s + 1e-6) + 1) * self.interval_s
                return True
            return False

        # hybrid
        if signal is not None:
            self._last_analysed_t = t
        if st.last_kept_t is None:
            return self._keep(t, signal)
        gap = t - st.last_kept_t
        if gap + 1e-6 >= self.interval_s:
            return self._keep(t, signal)
        if signal is not None and st.last_sig is not None and gap + 1e-6 >= self.min_gap_s:
            if change_score(signal, st.last_sig) >= self.change_threshold:
                return self._keep(t, signal)
        return False

    def _keep(self, t: float, signal: tuple | None) -> bool:
        self.state.last_kept_t = t
        if signal is not None:
            self.state.last_sig = signal
        return True


class TemporalDeduplicator:
    """Conservative near-duplicate suppression between consecutive samples."""

    def __init__(self, max_hamming: int = 4, max_span_s: float = 4.0, enabled: bool = True):
        self.max_hamming = max_hamming
        self.max_span_s = max_span_s
        self.enabled = enabled
        self._last_hash: int | None = None
        self._anchor_t: float | None = None

    def is_duplicate(self, t: float, h: int) -> bool:
        if (
            self.enabled
            and self._last_hash is not None
            and self._anchor_t is not None
            and t - self._anchor_t <= self.max_span_s
            and hamming(h, self._last_hash) <= self.max_hamming
        ):
            return True
        self._last_hash = h
        self._anchor_t = t
        return False
