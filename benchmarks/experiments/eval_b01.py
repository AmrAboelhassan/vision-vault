"""Score B01 raw output with the shared metric code.

Original results are frame hits (integer-second timestamps) in the original's order.
Segment metrics use the predeclared fixed-duration conversion of BENCHMARK_PLAN B07:
each accepted frame -> [t - 1 s, t + 1 s] (half the 2 s sampling interval), clipped.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "backend"))
from vision_vault.evaluation.metrics import aggregate, aggregate_by_category, evaluate_query  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--corpus", type=Path, default=REPO / "benchmarks/datasets/qvh_subset.json")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    raw = json.loads(a.raw.read_text())
    c = json.loads(a.corpus.read_text(encoding="utf-8"))
    qmap = {q["query_id"]: q for q in c["queries"]}
    dur = {v["video_id"]: v["duration_s"] for v in c["videos"]}
    evals = []
    for pq in raw["per_query"]:
        q = qmap[pq["query_id"]]
        gts = [(m["video_id"], m["start_seconds"], m["end_seconds"]) for m in q["expected_matches"]]
        frames = [(h["video_id"], h["t"]) for h in pq["hits"]]
        segs = [(v, max(0.0, t - 1.0), min(dur.get(v, 1e9), t + 1.0)) for v, t in frames]
        evals.append(evaluate_query(q["query_id"], q["category"], gts, segs, frames))
    lat = [x * 1000 for x in raw["search"]["latencies_s"]]
    lat_sorted = sorted(lat)
    hours = sum(s["duration_s"] for s in raw["indexing"]["videos"]) / 3600 if raw["indexing"]["videos"] else None
    out = {
        "experiment": "B01", "split": raw["split"], "corpus_hash": raw["corpus_hash"], "settings": raw["settings"],
        "env": raw["env"], "metrics": aggregate(evals), "by_category": aggregate_by_category(evals),
        "indexing": {"total_s": raw["indexing"]["total_s"], "frames": raw["indexing"]["frames"],
                     "peak_vram_mb": raw["indexing"]["peak_vram_mb"],
                     "frames_per_hour": round(raw["indexing"]["frames"] / hours, 1) if hours else None,
                     "realtime_factor": round(hours * 3600 / raw["indexing"]["total_s"], 1) if hours else None},
        "search": {"n": len(lat), "p50_ms": round(statistics.median(lat), 1),
                   "p95_ms": round(lat_sorted[min(len(lat) - 1, int(0.95 * (len(lat) - 1) + 0.5))], 1),
                   "peak_vram_mb": raw["search"]["peak_vram_mb"]},
        "storage_bytes": raw["storage_bytes"],
        "segment_conversion": "accepted frame t -> [t-1, t+1] s",
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    m = out["metrics"]
    print(json.dumps({"seg": m["seg"], "vid": m["vid"], "frame": m["frame"], "FMR": m["false_match_rate"],
                      "PRR": m["positive_rejection_rate"], "search": out["search"], "indexing": out["indexing"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
