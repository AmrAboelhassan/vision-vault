"""B09: the frozen final configuration, run through the REAL application pipeline.

Uses VaultService exactly as the API does: register -> background index job ->
ChromaDB -> service.search (threshold + temporal grouping). An isolated data dir is
used. All queries of the split are scored with the shared metric code.

  python benchmarks/experiments/b09_final.py --split test --data-dir D:/VisionVault/runs/b09_test
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "backend"))

from PIL import Image  # noqa: E402

from vision_vault.config import Settings  # noqa: E402
from vision_vault.evaluation.metrics import aggregate, aggregate_by_category, evaluate_query  # noqa: E402
from vision_vault.retrieval.search import SearchRequest  # noqa: E402
from vision_vault.service import VaultService  # noqa: E402


def du(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.exists() else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, default=REPO / "benchmarks/datasets/qvh_subset.json")
    ap.add_argument("--split", default="test")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--fresh", action="store_true")
    a = ap.parse_args()
    import torch

    c = json.loads(a.corpus.read_text(encoding="utf-8"))
    root = Path(c["media_root"])
    vids = [v for v in c["videos"] if v["split"] == a.split]
    qs = [q for q in c["queries"] if q["split"] == a.split]
    if a.fresh and a.data_dir.exists():
        shutil.rmtree(a.data_dir)
    settings = Settings(data_dir=a.data_dir)
    svc = VaultService(settings)
    enc = svc.runtime.get(settings.model_key)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    id_map = {}
    t0 = time.perf_counter()
    for v in vids:
        rec, _ = svc.register_file(root / v["path"], Path(v["path"]).name, move=False, source="benchmark")
        id_map[rec["id"]] = v["video_id"]
        svc.enqueue_index(rec["id"])
    ok = svc.wait_idle(timeout=6 * 3600)
    t_index = time.perf_counter() - t0
    peak_index = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None
    jobs = svc.db.list_jobs(1000)
    failed = [j for j in jobs if j["status"] != "done"]
    gens = svc.db.q("SELECT * FROM generations WHERE status='active'")
    rev = {v: k for k, v in id_map.items()}

    # warm-up
    svc.search(SearchRequest(text="warm up", model_key=settings.model_key))
    evals, lat, per_query = [], [], []
    for q in qs:
        if q["query_type"] == "text":
            req = SearchRequest(text=q["query"], model_key=settings.model_key, max_results=50)
        else:
            req = SearchRequest(image=Image.open(root / q["reference_image"]).convert("RGB"),
                                model_key=settings.model_key, max_results=50)
        t = time.perf_counter()
        res = svc.search(req)
        lat.append((time.perf_counter() - t) * 1000)
        segs = [(id_map[s["video_id"]], s["start"], s["end"]) for s in res.segments]
        frames = sorted(((id_map[s["video_id"]], h["t"], h["score"]) for s in res.segments for h in s["hits"]),
                        key=lambda x: -x[2])
        gts = [(m["video_id"], m["start_seconds"], m["end_seconds"]) for m in q["expected_matches"]]
        cat = q["category"] if q["query_type"] == "text" else "image_query"
        evals.append(evaluate_query(q["query_id"], cat, gts, segs, [(v, t) for v, t, _ in frames]))
        per_query.append({"query_id": q["query_id"], "n_segments": len(segs), "best_score": res.best_score,
                          "top": segs[:5]})
    peak_search = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None
    text_e = [e for e, q in zip(evals, qs) if q["query_type"] == "text"]
    img_e = [e for e, q in zip(evals, qs) if q["query_type"] == "image"]
    ls = sorted(lat)
    hours = sum(v["duration_s"] for v in vids) / 3600
    out = {
        "experiment": "B09", "arm": "final-v2", "split": a.split, "corpus_hash": c.get("hash"),
        "model": enc.describe(), "settings": {"sampling": settings.sampling.as_dict(),
                                              "retrieval": settings.retrieval.__dict__,
                                              "batch_size": settings.batch_size, "preprocess": settings.preprocess},
        "indexing": {"total_s": round(t_index, 2), "all_ok": ok and not failed, "failed_jobs": len(failed),
                     "vectors": sum(g["n_vectors"] for g in gens), "decoded": sum(g["n_decoded"] for g in gens),
                     "realtime_factor": round(hours * 3600 / t_index, 1), "peak_vram_mb": peak_index,
                     "vectors_per_hour": round(sum(g["n_vectors"] for g in gens) / hours, 1)},
        "search": {"n": len(lat), "p50_ms": round(statistics.median(lat), 1),
                   "p95_ms": round(ls[min(len(ls) - 1, int(0.95 * (len(ls) - 1) + 0.5))], 1),
                   "peak_vram_mb": peak_search},
        "storage_bytes": {"chroma": du(settings.chroma_path), "thumbs": du(settings.thumbs_path),
                          "sqlite": sum(p.stat().st_size for p in settings.db_path.parent.glob(settings.db_path.name + "*"))},
        "metrics_text": aggregate(text_e), "metrics_image": aggregate(img_e),
        "by_category": aggregate_by_category(evals), "per_query": per_query,
    }
    svc.shutdown()
    dest = a.out or REPO / "benchmarks" / "reports" / f"B09_{a.split}.json"
    dest.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("indexing", "search", "storage_bytes")}, indent=1))
    print("text", json.dumps(out["metrics_text"]))
    print("image", json.dumps(out["metrics_image"]))
    _ = rev
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
