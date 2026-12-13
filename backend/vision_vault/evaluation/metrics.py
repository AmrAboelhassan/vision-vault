"""Retrieval metrics following BENCHMARK_PLAN.md section 5.

Units are kept separate:
* segment level: ranked (video_id, start, end) predictions vs. labelled windows,
  greedy one-to-one matching in rank order at a tIoU threshold.
* video level  : ranked unique video ids vs. the set of relevant videos.
* frame level  : ranked frame hits (video_id, t); a hit is relevant when t lies
  inside a labelled window of the same video.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

Interval = tuple[str, float, float]  # (video_id, start, end)


def tiou(a: tuple[float, float], b: tuple[float, float]) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return 0.0 if union <= 0 else inter / union


def match_segments(preds: Sequence[Interval], gts: Sequence[Interval], thr: float) -> list[int]:
    """Return rel[i] = index of matched GT (or -1) for each ranked prediction."""
    used: set[int] = set()
    rel: list[int] = []
    for pv, ps, pe in preds:
        best, best_j = 0.0, -1
        for j, (gv, gs, ge) in enumerate(gts):
            if j in used or gv != pv:
                continue
            iou = tiou((ps, pe), (gs, ge))
            if iou >= thr and iou > best:
                best, best_j = iou, j
        if best_j >= 0:
            used.add(best_j)
        rel.append(best_j)
    return rel


def precision_at(rel: Sequence[bool], k: int) -> float:
    return sum(1 for r in rel[:k] if r) / k


def recall_at(rel_ids: Sequence[int], n_relevant: int, k: int) -> float:
    if n_relevant == 0:
        return 0.0
    return len({r for r in rel_ids[:k] if r >= 0}) / n_relevant


def hit_at(rel: Sequence[bool], k: int) -> float:
    return 1.0 if any(rel[:k]) else 0.0


def average_precision(rel: Sequence[bool], n_relevant: int, k: int | None = None) -> float:
    """AP@k: mean of precision at each relevant rank, divided by #relevant items."""
    if n_relevant == 0:
        return 0.0
    hits, s = 0, 0.0
    for i, r in enumerate(rel[:k] if k else rel, start=1):
        if r:
            hits += 1
            s += hits / i
    return s / n_relevant


def mean_best_tiou(preds: Sequence[Interval], gts: Sequence[Interval], k: int) -> float:
    if not gts:
        return 0.0
    vals = []
    for gv, gs, ge in gts:
        vals.append(max((tiou((ps, pe), (gs, ge)) for pv, ps, pe in preds[:k] if pv == gv), default=0.0))
    return sum(vals) / len(vals)


@dataclass
class QueryEval:
    query_id: str
    category: str
    positive: bool
    accepted: int  # number of accepted (above-threshold) results
    seg: dict
    vid: dict
    frame: dict


def evaluate_query(query_id: str, category: str, gts: Sequence[Interval], seg_preds: Sequence[Interval],
                   frame_preds: Sequence[tuple[str, float]], *, k_p: int = 5, k_r: int = 10,
                   map_k: int = 50, thresholds: Iterable[float] = (0.3, 0.5, 0.7)) -> QueryEval:
    positive = len(gts) > 0
    seg: dict = {}
    vid: dict = {}
    frame: dict = {}
    if positive:
        for thr in thresholds:
            rel_ids = match_segments(seg_preds, gts, thr)
            rel = [r >= 0 for r in rel_ids]
            seg[f"P@{k_p}@{thr}"] = precision_at(rel, k_p)
            seg[f"R@{k_r}@{thr}"] = recall_at(rel_ids, len(gts), k_r)
            seg[f"Hit@{k_p}@{thr}"] = hit_at(rel, k_p)
            seg[f"mAP@{map_k}@{thr}"] = average_precision(rel, len(gts), map_k)
        seg["mean_best_tIoU@10"] = mean_best_tiou(seg_preds, gts, k_r)

        # video level
        rel_vids = sorted({g[0] for g in gts})
        ranked_vids: list[str] = []
        for v, _, _ in seg_preds:
            if v not in ranked_vids:
                ranked_vids.append(v)
        vrel = [v in rel_vids for v in ranked_vids]
        vid[f"P@{k_p}"] = precision_at(vrel, k_p)
        vid[f"R@{k_r}"] = len({v for v in ranked_vids[:k_r] if v in rel_vids}) / len(rel_vids)
        vid[f"Hit@{k_p}"] = hit_at(vrel, k_p)
        vid[f"mAP@{map_k}"] = average_precision(vrel, len(rel_vids), map_k)
        vid["Hit@1"] = hit_at(vrel, 1)

        # frame level
        frel = [any(gv == v and gs <= t <= ge for gv, gs, ge in gts) for v, t in frame_preds]
        frame[f"P@{k_p}"] = precision_at(frel, k_p)
        frame["P@10"] = precision_at(frel, 10)
        frame[f"Hit@{k_p}"] = hit_at(frel, k_p)
        frame["Hit@1"] = hit_at(frel, 1)
        covered = {j for j, (gv, gs, ge) in enumerate(gts)
                   for v, t in frame_preds[:k_r] if gv == v and gs <= t <= ge}
        frame[f"WindowRecall@{k_r}"] = len(covered) / len(gts)
    return QueryEval(query_id, category, positive, len(seg_preds), seg, vid, frame)


def aggregate(evals: Sequence[QueryEval]) -> dict:
    pos = [e for e in evals if e.positive]
    neg = [e for e in evals if not e.positive]
    out: dict = {"n_queries": len(evals), "n_positive": len(pos), "n_negative": len(neg)}
    for level in ("seg", "vid", "frame"):
        keys = sorted({k for e in pos for k in getattr(e, level)})
        out[level] = {k: round(sum(getattr(e, level).get(k, 0.0) for e in pos) / max(1, len(pos)), 4) for k in keys}
    out["false_match_rate"] = None if not neg else round(sum(1 for e in neg if e.accepted > 0) / len(neg), 4)
    out["positive_rejection_rate"] = None if not pos else round(sum(1 for e in pos if e.accepted == 0) / len(pos), 4)
    return out


def aggregate_by_category(evals: Sequence[QueryEval]) -> dict:
    cats: dict[str, list[QueryEval]] = {}
    for e in evals:
        cats.setdefault(e.category, []).append(e)
    return {c: aggregate(es) for c, es in sorted(cats.items())}
