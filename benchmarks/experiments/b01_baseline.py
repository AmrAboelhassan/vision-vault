"""B01: run the ORIGINAL indexer.py / searcher.py unmodified on a declared corpus.

Only instrumentation (wall-clock timing, VRAM peak) wraps the original functions.
Decisions (sampling, model, Chroma defaults, distractor verification, top-k 100,
threshold 0.80, export) are the original code paths. Everything is written to an
isolated run directory; the user's security_db/ and db_images/ are never touched.

Usage (baseline env):
  python benchmarks/experiments/b01_baseline.py --corpus benchmarks/datasets/qvh_subset.json \
      --split dev --run-dir D:/VisionVault/runs/b01_dev
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import indexer  # noqa: E402  (original module)
import searcher  # noqa: E402  (original module)


def hms_to_s(s: str) -> float:
    parts = [float(p) for p in s.split(":")]
    out = 0.0
    for p in parts:
        out = out * 60 + p
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--media-root", type=Path, default=None)
    ap.add_argument("--top-k", type=int, default=100)  # original CLI default
    ap.add_argument("--threshold", type=float, default=0.80)  # original default
    ap.add_argument("--skip-index", action="store_true")
    args = ap.parse_args()

    corpus = json.loads(args.corpus.read_text(encoding="utf-8"))
    media_root = Path(args.media_root or corpus["media_root"])
    videos = [v for v in corpus["videos"] if v["split"] == args.split]
    queries = [q for q in corpus["queries"] if q["split"] == args.split and q["query_type"] == "text"]
    args.run_dir.mkdir(parents=True, exist_ok=True)
    db_path = args.run_dir / "security_db"
    frames_path = args.run_dir / "db_images"
    out_path = args.run_dir / "search_results"

    indexer.load_runtime_dependencies()
    searcher.load_runtime_dependencies()
    import chromadb
    import torch

    device = indexer.resolve_device("auto")
    model, processor = indexer.load_clip(device)
    client = chromadb.PersistentClient(path=str(db_path))

    index_stats = []
    if not args.skip_index:
        frames_path.mkdir(parents=True, exist_ok=True)
        collection = client.get_or_create_collection(name=indexer.COLLECTION_NAME)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t_all = time.perf_counter()
        for v in videos:
            p = media_root / v["path"]
            t0 = time.perf_counter()
            n = indexer.index_video(p, collection=collection, model=model, processor=processor, device=device,
                                    frames_path=frames_path, sample_every=2.0)
            index_stats.append({"video_id": v["video_id"], "frames": n, "seconds": time.perf_counter() - t0,
                                "duration_s": v["duration_s"]})
        index_total = time.perf_counter() - t_all
        peak_index = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None
    else:
        index_total, peak_index = None, None

    collection = client.get_collection(name=searcher.COLLECTION_NAME)
    name_to_vid = {Path(v["path"]).name: v["video_id"] for v in videos}
    per_query = []
    lat = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    # warm-up (not timed)
    searcher.search_matches("warm up", collection=collection, model=model, processor=processor, device=device,
                            output_path=args.run_dir / "_warmup", top_k=5, threshold=1.1)
    for q in queries:
        t0 = time.perf_counter()
        matches = searcher.search_matches(q["query"], collection=collection, model=model, processor=processor,
                                          device=device, output_path=out_path, top_k=args.top_k,
                                          threshold=args.threshold)
        dt = time.perf_counter() - t0
        lat.append(dt)
        per_query.append({
            "query_id": q["query_id"],
            "latency_s": dt,
            # original order (Chroma L2 order, filtered by verification score; not re-sorted)
            "hits": [{"video_id": name_to_vid.get(m["source"], m["source"]), "t": hms_to_s(m["timestamp"]),
                      "score": m["score"]} for m in matches],
        })
    peak_search = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None

    def du(p: Path) -> int:
        return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.exists() else 0

    import transformers

    result = {
        "experiment": "B01",
        "arm": "original-unmodified",
        "split": args.split,
        "corpus": corpus["name"],
        "corpus_hash": corpus.get("hash"),
        "settings": {"model": indexer.MODEL_ID, "sample_every_s": 2.0, "top_k": args.top_k,
                     "threshold": args.threshold, "verification": "softmax vs 5 fixed distractors",
                     "chroma_metric": "default (l2)", "precision": "fp16" if device.type == "cuda" else "fp32"},
        "env": {"python": platform.python_version(), "torch": torch.__version__,
                "transformers": transformers.__version__, "chromadb": chromadb.__version__,
                "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"},
        "indexing": {"total_s": index_total, "videos": index_stats, "peak_vram_mb": peak_index,
                     "frames": sum(s["frames"] for s in index_stats)},
        "search": {"n": len(lat), "latencies_s": lat, "peak_vram_mb": peak_search},
        "storage_bytes": {"chroma": du(db_path), "frames": du(frames_path), "exports": du(out_path)},
        "per_query": per_query,
    }
    (args.run_dir / "b01_raw.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("indexing", "storage_bytes")}, default=str)[:2000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
