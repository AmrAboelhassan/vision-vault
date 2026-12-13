"""Text and image retrieval over active index generations."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from PIL import Image

from ..config import RetrievalConfig
from .grouping import Segment, group_hits

SearchPolicy = Literal["strict", "ranked"]
RANKED_SEGMENT_SPAN_S = 12.0
RANKED_PRIORITY_PEAKS = 3


@dataclass
class SearchRequest:
    text: str | None = None
    image: Image.Image | None = None
    model_key: str = "siglip2-base-p16-224"
    video_ids: list[str] | None = None
    t_min: float | None = None
    t_max: float | None = None
    threshold: float | None = None  # cosine acceptance threshold; None -> model default
    max_results: int = 20
    candidate_k: int | None = None
    policy: SearchPolicy = "strict"


@dataclass
class SearchResponse:
    mode: str
    model_key: str
    threshold: float | None
    segments: list[dict]
    no_match: bool
    best_score: float | None
    n_candidates: int
    n_accepted_frames: int
    latency_ms: float
    timings: dict = field(default_factory=dict)
    searched_videos: int = 0
    policy: SearchPolicy = "strict"


def encode_query(encoder, req: SearchRequest) -> tuple[str, np.ndarray]:
    if (req.text is None) == (req.image is None):
        raise ValueError("Provide exactly one of text or image.")
    if req.text is not None:
        text = req.text.strip()
        if not text:
            raise ValueError("Text query must not be empty.")
        if len(text) > 300:
            raise ValueError("Text query is too long (max 300 characters).")
        if req.policy == "ranked" and req.model_key == "siglip2-base-p16-224":
            text = f"This is a photo of {text.rstrip('.!?') or text}."
        return "text", encoder.encode_texts([text])[0]
    return "image", encoder.encode_images([req.image])[0]


def _diverse_segments(segments: list[Segment], priority_floor: float) -> list[Segment]:
    """Prioritize a few high-scoring peaks before interleaving the remaining videos."""
    priority = [s for s in segments[:RANKED_PRIORITY_PEAKS] if s.score >= priority_floor]
    seen: dict[str, int] = {}
    for segment in priority:
        seen[segment.video_id] = seen.get(segment.video_id, 0) + 1
    ranked: list[tuple[int, Segment]] = []
    for segment in segments[len(priority):]:
        rank = seen.get(segment.video_id, 0)
        ranked.append((rank, segment))
        seen[segment.video_id] = rank + 1
    return priority + [segment for _, segment in sorted(ranked, key=lambda pair: pair[0])]


def search(req: SearchRequest, *, encoder, store, db, cfg: RetrievalConfig,
           default_threshold: float | dict, infer_lock=None,
           extend_margin: float | None = None) -> SearchResponse:
    """default_threshold: a float, or {"text": t, "image": t} per query mode.
    extend_margin: hysteresis margin; None -> cfg.extend_margin."""
    t0 = time.perf_counter()
    if req.t_min is not None and req.t_max is not None and req.t_min > req.t_max:
        raise ValueError("t_min must be <= t_max.")
    if req.threshold is not None and not (-1.0 <= req.threshold <= 1.0):
        raise ValueError("threshold must be a cosine similarity in [-1, 1].")
    if req.policy not in ("strict", "ranked"):
        raise ValueError("policy must be strict or ranked.")
    if req.policy == "ranked" and req.threshold is not None:
        raise ValueError("threshold is only available in strict search.")
    if lock := infer_lock:
        with lock:
            mode, q = encode_query(encoder, req)
    else:
        mode, q = encode_query(encoder, req)
    t_enc = time.perf_counter()

    gens = db.active_generations(req.model_key, req.video_ids)
    durations = {g["video_id"]: g["duration_s"] for g in gens}
    if isinstance(default_threshold, dict):
        default_threshold = default_threshold[mode]
    threshold = default_threshold if req.threshold is None else float(req.threshold)
    margin = cfg.extend_margin if extend_margin is None else float(extend_margin)
    n = req.candidate_k or cfg.candidate_k
    limit = max(1, min(req.max_results, cfg.max_results))
    if req.policy == "ranked":
        # Keep each video's local peaks eligible even when a long video owns the global top-k.
        budget = min(n, max(30, 3 * limit))
        hits = [hit for gen in gens for hit in store.query(
            req.model_key, q, generation_ids=[gen["id"]], n=budget, t_min=req.t_min, t_max=req.t_max,
        )]
    else:
        hits = store.query(req.model_key, q, generation_ids=[g["id"] for g in gens],
                           n=n, t_min=req.t_min, t_max=req.t_max)
    t_ret = time.perf_counter()
    best = max((h["score"] for h in hits), default=None)
    if req.policy == "ranked":
        accepted = []
        priority_floor = threshold - margin
        threshold = None
        segments = group_hits(hits, gap_s=cfg.group_gap_s, pad_s=cfg.segment_pad_s,
                              durations=durations, max_span_s=RANKED_SEGMENT_SPAN_S)
        segs = _diverse_segments(segments, priority_floor)
    else:
        accepted = [h for h in hits if h["score"] >= threshold]
        support = [h for h in hits if h["score"] >= threshold - margin]
        segs = group_hits(support, gap_s=cfg.group_gap_s, pad_s=cfg.segment_pad_s, durations=durations)
        segs = [s for s in segs if s.score >= threshold]  # hysteresis: needs >=1 accepted frame
    segs = segs[:limit]
    t_end = time.perf_counter()
    return SearchResponse(
        mode=mode,
        model_key=req.model_key,
        threshold=threshold,
        segments=[s.as_dict(include_hits=True) for s in segs],
        no_match=len(segs) == 0,
        best_score=None if best is None else round(best, 5),
        n_candidates=len(hits),
        n_accepted_frames=len(accepted),
        latency_ms=round((t_end - t0) * 1000, 2),
        timings={
            "encode_ms": round((t_enc - t0) * 1000, 2),
            "retrieve_ms": round((t_ret - t_enc) * 1000, 2),
            "group_ms": round((t_end - t_ret) * 1000, 2),
        },
        searched_videos=len(gens),
        policy=req.policy,
    )
