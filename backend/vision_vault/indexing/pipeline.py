"""Indexing pipeline: decode -> sample -> dedup -> batch encode -> stage -> publish.

Nothing is written to the vector store until every frame is embedded. The new
generation is then added and published atomically in SQLite, and the superseded
generation is removed. On failure the previous active generation stays searchable.
"""

from __future__ import annotations

import logging
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

import cv2
import numpy as np

from ..config import INDEX_SCHEMA_VERSION, SamplingConfig
from ..video.decode import VideoDecodeError, iter_frames
from ..video.sampling import FrameSampler, TemporalDeduplicator, phash, small_gray_and_hist

log = logging.getLogger(__name__)

ENCODE_SIDE = 448  # longest side handed to the model processors (they resize to 224)
THUMB_WIDTH = 320


class IndexingCancelled(Exception):
    pass


@dataclass
class Sample:
    t: float
    t_start: float
    t_end: float
    rgb: np.ndarray


@dataclass
class ExtractStats:
    n_decoded: int = 0
    n_candidates: int = 0  # frames selected by the sampler
    n_samples: int = 0  # after dedup
    n_dedup_removed: int = 0
    decode_s: float = 0.0
    last_t: float = 0.0


def iter_samples(path: Path, cfg: SamplingConfig, stats: ExtractStats | None = None,
                 on_frame: Callable[[float], None] | None = None) -> Iterator[Sample]:
    """Yield sampled frames with coverage intervals. One-sample lookahead lets a
    duplicate extend the previous sample's t_end before it is emitted."""
    stats = stats or ExtractStats()
    sampler = FrameSampler(
        "fixed" if cfg.strategy == "fixed" else "hybrid",
        interval_s=cfg.interval_s,
        min_gap_s=cfg.min_gap_s,
        change_threshold=cfg.change_threshold,
    )
    dedup = TemporalDeduplicator(cfg.dedup_hamming, cfg.max_dedup_span_s, enabled=cfg.dedup)
    pending: Sample | None = None
    t0 = time.perf_counter()
    for fr in iter_frames(path):
        stats.n_decoded += 1
        stats.last_t = fr.t
        if on_frame and stats.n_decoded % 15 == 0:
            on_frame(fr.t)
        signal = None
        if sampler.wants_signal(fr.t):
            signal = small_gray_and_hist(fr.rgb(max_side=160))
        if not sampler.offer(fr.t, signal):
            continue
        rgb = fr.rgb(max_side=ENCODE_SIDE)
        if signal is None and sampler.strategy == "hybrid":
            sampler.state.last_sig = small_gray_and_hist(rgb)
        stats.n_candidates += 1
        if cfg.dedup and dedup.is_duplicate(fr.t, phash(rgb)):
            stats.n_dedup_removed += 1
            if pending is not None:
                pending.t_end = fr.t
            continue
        if pending is not None:
            stats.decode_s += time.perf_counter() - t0
            yield pending
            t0 = time.perf_counter()
        pending = Sample(t=fr.t, t_start=fr.t, t_end=fr.t, rgb=rgb)
        stats.n_samples += 1
    stats.decode_s += time.perf_counter() - t0
    if pending is not None:
        yield pending


def write_thumb(rgb: np.ndarray, path: Path) -> None:
    h, w = rgb.shape[:2]
    if w > THUMB_WIDTH:
        rgb = cv2.resize(rgb, (THUMB_WIDTH, int(h * THUMB_WIDTH / w)), interpolation=cv2.INTER_AREA)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not ok or not path.is_file():
        raise OSError(f"Failed to write thumbnail {path.name}")


@dataclass
class IndexResult:
    generation_id: str
    n_decoded: int
    n_sampled: int
    n_vectors: int
    timings: dict = field(default_factory=dict)


def index_video(*, video: dict, encoder, store, db, thumbs_root: Path, sampling: SamplingConfig,
                batch_size: int = 32, infer_lock: threading.Lock | None = None,
                progress: Callable[[float, str], None] | None = None,
                cancel: threading.Event | None = None, publish: bool = True) -> IndexResult:
    model_key = encoder.spec.key
    info = encoder.describe()
    gid = db.new_generation(video["id"], model_key, info, sampling.as_dict(), INDEX_SCHEMA_VERSION)
    thumb_dir = thumbs_root / video["id"] / gid
    duration = float(video.get("duration_s") or 0) or None
    lock = infer_lock or threading.Lock()
    stats = ExtractStats()
    embeds: list[np.ndarray] = []
    metas: list[dict] = []
    batch: list[Sample] = []
    t_embed = 0.0
    t_thumb = 0.0
    t_start = time.perf_counter()

    def report(t: float) -> None:
        if cancel is not None and cancel.is_set():
            raise IndexingCancelled()
        if progress and duration:
            progress(min(0.95, 0.95 * t / duration), "embedding")

    def flush() -> None:
        nonlocal t_embed, t_thumb
        if not batch:
            return
        s = time.perf_counter()
        with lock:
            vecs = encoder.encode_arrays([b.rgb for b in batch], batch_size=batch_size)
        t_embed += time.perf_counter() - s
        s = time.perf_counter()
        for b, v in zip(batch, vecs):
            i = len(metas)
            tp = thumb_dir / f"{i:06d}.jpg"
            write_thumb(b.rgb, tp)
            embeds.append(v)
            metas.append({
                "video_id": video["id"],
                "generation_id": gid,
                "t": round(b.t, 4),
                "t_start": round(b.t_start, 4),
                "t_end": round(b.t_end, 4),
                "thumb": f"{video['id']}/{gid}/{i:06d}.jpg",
            })
        t_thumb += time.perf_counter() - s
        batch.clear()

    try:
        if progress:
            progress(0.0, "decoding")
        for smp in iter_samples(Path(video["stored_path"]), sampling, stats, on_frame=report):
            batch.append(smp)
            if len(batch) >= batch_size:
                flush()
        flush()
        if not metas:
            raise VideoDecodeError("No frames could be sampled from this video.")
        if progress:
            progress(0.96, "publishing")
        s = time.perf_counter()
        ids = [f"{gid}:{i:06d}" for i in range(len(metas))]
        store.add(model_key, ids, np.stack(embeds), metas)
        if store.count_generation(model_key, gid) != len(ids):
            raise RuntimeError("Vector store write verification failed.")
        t_persist = time.perf_counter() - s
        timings = {
            "total_s": round(time.perf_counter() - t_start, 3),
            "decode_sample_s": round(stats.decode_s, 3),
            "embed_s": round(t_embed, 3),
            "thumbs_s": round(t_thumb, 3),
            "persist_s": round(t_persist, 3),
            "n_candidates": stats.n_candidates,
            "n_dedup_removed": stats.n_dedup_removed,
        }
        db.finish_generation(gid, status="ready", n_decoded=stats.n_decoded, n_sampled=stats.n_candidates,
                             n_vectors=len(metas), timings=timings)
        if progress:
            progress(1.0, "publishing")
        if cancel is not None and cancel.is_set():
            raise IndexingCancelled()
        if publish:
            db.publish_generation(gid)
        return IndexResult(gid, stats.n_decoded, stats.n_candidates, len(metas), timings)
    except BaseException as exc:
        err = "cancelled" if isinstance(exc, IndexingCancelled) else str(exc)[:500]
        try:
            store.delete_generation(model_key, gid)
        except Exception:  # pragma: no cover - best effort; search filters by active gens anyway
            log.exception("Cleanup of failed generation %s failed", gid)
        shutil.rmtree(thumb_dir, ignore_errors=True)
        db.finish_generation(gid, status="failed", n_decoded=stats.n_decoded, n_sampled=stats.n_candidates,
                             error=err)
        raise
