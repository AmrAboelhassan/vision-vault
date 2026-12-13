"""Temporal grouping of frame hits into ranked video segments.

Hits from the same video are merged when the gap between their coverage
intervals is at most `gap_s`. Segment bounds are approximate: they are the
union of the sampled frames' coverage, padded by `pad_s` and clipped to the
video duration. A segment's score is its best frame score. Ranking is
deterministic: score desc, then video_id, then start time.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Segment:
    video_id: str
    start: float
    end: float
    peak_t: float
    score: float
    n_hits: int
    peak_thumb: str | None = None
    hits: list[dict] = field(default_factory=list)

    def as_dict(self, include_hits: bool = False) -> dict:
        d = {
            "video_id": self.video_id,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "peak_t": round(self.peak_t, 3),
            "score": round(self.score, 5),
            "n_hits": self.n_hits,
            "thumb": self.peak_thumb,
        }
        if include_hits:
            d["hits"] = [
                {"t": h["t"], "score": round(h["score"], 5), "thumb": h.get("thumb")} for h in self.hits
            ]
        return d


def group_hits(hits: list[dict], *, gap_s: float, pad_s: float,
               durations: dict[str, float | None] | None = None,
               max_span_s: float | None = None) -> list[Segment]:
    durations = durations or {}
    by_video: dict[str, list[dict]] = {}
    for h in hits:
        by_video.setdefault(h["video_id"], []).append(h)
    segments: list[Segment] = []
    for vid, hs in by_video.items():
        hs.sort(key=lambda h: (h["t_start"], h["t"]))
        cur: list[dict] = []
        cur_end = None
        for h in hs:
            if (cur and h["t_start"] - cur_end <= gap_s  # type: ignore[operator]
                    and (max_span_s is None or max(cur_end, h["t_end"]) - cur[0]["t_start"] <= max_span_s)):
                cur.append(h)
                cur_end = max(cur_end, h["t_end"])  # type: ignore[type-var]
            else:
                if cur:
                    segments.append(_make(vid, cur, pad_s, durations.get(vid)))
                cur = [h]
                cur_end = h["t_end"]
        if cur:
            segments.append(_make(vid, cur, pad_s, durations.get(vid)))
    segments.sort(key=lambda s: (-s.score, s.video_id, s.start))
    return segments


def _make(vid: str, hs: list[dict], pad_s: float, duration: float | None) -> Segment:
    best = max(hs, key=lambda h: (h["score"], -h["t"]))
    start = max(0.0, min(h["t_start"] for h in hs) - pad_s)
    end = max(h["t_end"] for h in hs) + pad_s
    if duration:
        end = min(end, float(duration))
    if end <= start:
        end = start + 1e-3
    return Segment(vid, start, end, float(best["t"]), float(best["score"]), len(hs), best.get("thumb"), hs)


def suppress_duplicates(hits: list[dict], min_sep_s: float) -> list[dict]:
    """Frame-level NMS: keep the best hit within each +/- min_sep_s window per video."""
    kept: list[dict] = []
    for h in sorted(hits, key=lambda h: (-h["score"], h["video_id"], h["t"])):
        if all(k["video_id"] != h["video_id"] or abs(k["t"] - h["t"]) > min_sep_s for k in kept):
            kept.append(h)
    return kept
