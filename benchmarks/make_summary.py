"""Build benchmarks/reports/summary.json (read by the Analytics page) and REPORT.md
from measured harness outputs only. Missing inputs -> section omitted, never invented.

  python benchmarks/make_summary.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RES = Path("D:/VisionVault/bench/results")
EMB = Path("D:/VisionVault/bench/qvh_subset/emb")
REP = REPO / "benchmarks" / "reports"
FINAL_MODEL = "siglip2-base-p16-224"
FINAL_ARM = "fixed1+dedup"
LABEL = {"clip-vit-b32": "CLIP ViT-B/32 (original)", "openclip-vit-b32-laion2b": "OpenCLIP ViT-B/32 LAION-2B",
         "siglip2-base-p16-224": "SigLIP 2 Base/16-224"}


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def pick(res, **kw):
    for r in res["results"]:
        if all(r.get(k) == v for k, v in kw.items()):
            return r
    return None


def m(r, path):
    cur = r["metrics"]
    for k in path.split(".", 1):
        cur = None if cur is None else cur.get(k)
    return cur


def col(key, label, fmt="3"):
    return {"key": key, "label": label, "fmt": fmt}


def model_table(split: str):
    rank = load(RES / f"b10_models_{split}.json") or load(RES / f"b03_rank_{split}.json")
    if not rank:
        return None
    rows = []
    for model in LABEL:
        arm = FINAL_ARM if pick(rank, model=model, arm=FINAL_ARM) else "fixed1"
        rr = pick(rank, model=model, arm=arm, query_type="text", threshold_mode="rank", grouping="grouped")
        tt = pick(rank, model=model, arm=arm, query_type="text", threshold_mode="tuned", grouping="grouped")
        ii = pick(rank, model=model, arm=arm, query_type="image", threshold_mode="rank", grouping="grouped")
        meta = load(EMB / model / "meta_dev.json") or {}
        if not rr:
            continue
        rows.append({
            "model": LABEL[model],
            "seg_hit5": m(rr, "seg.Hit@5@0.5"), "seg_map": m(rr, "seg.mAP@50@0.5"),
            "vid_hit1": m(rr, "vid.Hit@1"), "frame_hit1": m(rr, "frame.Hit@1"),
            "img_seg_hit5": m(ii, "seg.Hit@5@0.5") if ii else None,
            "fmr": tt["metrics"]["false_match_rate"] if tt else None,
            "prr": tt["metrics"]["positive_rejection_rate"] if tt else None,
            "fps": meta.get("frames_per_s"), "text_ms": meta.get("text_latency_ms_p50"),
            "vram": meta.get("peak_vram_mb"),
        })
    return {
        "title": "Vision model comparison", "split": split,
        "note": f"Same frames ({FINAL_ARM if split == 'test' else 'fixed 1 s'}), same queries, cosine metric, "
                "temporal grouping (gap 3 s). Quality columns: rank mode (no threshold). FMR/PRR: dev-tuned "
                "thresholds. Throughput/VRAM: native preprocessing, batch 32, fp16, measured on dev.",
        "columns": [col("model", "Model", "text"), col("seg_hit5", "Seg Hit@5 (tIoU≥0.5)"),
                    col("seg_map", "Seg mAP (tIoU≥0.5)"), col("vid_hit1", "Video Hit@1"),
                    col("frame_hit1", "Frame Hit@1"), col("img_seg_hit5", "Image Seg Hit@5"),
                    col("fmr", "False-match rate"), col("prr", "Positive rejection"),
                    col("fps", "Frames/s", "1"), col("text_ms", "Text enc. p50 ms", "1"),
                    col("vram", "Peak VRAM MB", "int")],
        "rows": rows, "chart_metric": "seg_map",
    }


def sampling_tables():
    r = load(RES / "b04_sampling_dev.json")
    if not r:
        return None, None
    rows = []
    for arm in ["fixed0.5", "fixed1", "fixed2", "fixed5", "hybrid2", "hybrid4", "hybrid2-t25",
                "fixed0.5+dedup", "fixed1+dedup", "hybrid2+dedup"]:
        rk = pick(r, model=FINAL_MODEL, arm=arm, query_type="text", threshold_mode="rank")
        tu = pick(r, model=FINAL_MODEL, arm=arm, query_type="text", threshold_mode="tuned")
        if not rk:
            continue
        rows.append({"arm": arm + (" (default)" if arm == FINAL_ARM else ""), "frames": rk["n_vectors"],
                     "per_hour": rk["vectors_per_hour"],
                     "seg_hit5": m(rk, "seg.Hit@5@0.5"), "seg_map": m(rk, "seg.mAP@50@0.5"),
                     "vid_hit1": m(rk, "vid.Hit@1"),
                     "tuned_seg_hit5": m(tu, "seg.Hit@5@0.5") if tu else None,
                     "fmr": tu["metrics"]["false_match_rate"] if tu else None})
    cols = [col("arm", "Sampling arm", "text"), col("frames", "Embedded frames", "int"),
            col("per_hour", "Frames / video-hour", "int"), col("seg_hit5", "Seg Hit@5 (rank)"),
            col("seg_map", "Seg mAP (rank)"), col("vid_hit1", "Video Hit@1"),
            col("tuned_seg_hit5", "Seg Hit@5 (tuned)"), col("fmr", "False-match rate")]
    samp = {"title": "Sampling strategies", "split": "dev", "columns": cols,
            "rows": [x for x in rows if "dedup" not in x["arm"]],
            "note": "SigLIP 2, dev split (51 videos, 2.1 h), text queries. hybrid = periodic floor + "
                    "HSV-histogram / frame-difference change detection."}
    dd = {"title": "Near-duplicate removal (64-bit pHash, Hamming ≤ 4)", "split": "dev", "columns": cols,
          "rows": [x for x in rows if x["arm"].split(" ")[0] in
                   ("fixed0.5", "fixed0.5+dedup", "fixed1", "fixed1+dedup", "hybrid2", "hybrid2+dedup")],
          "note": "Dedup keeps one frame per run of near-identical frames and extends its time coverage, "
                  "so timestamps of removed frames stay recoverable (max span 4 s)."}
    return samp, dd


def batching_table():
    b = load(RES / f"B06_{FINAL_MODEL}.json")
    pp = load(RES / "b06_preprocess_dev.json")
    if not b:
        return None
    rows = [{"preprocess": r["preprocess"], "batch_size": r["batch_size"], "frames_per_s": r["frames_per_s"],
             "peak_vram_mb": r["peak_vram_mb"], "mean_cos": r["mean_cos_vs_ref"],
             "min_cos": r["min_cos_vs_ref"]} for r in b["results"]]
    note = ("SigLIP 2, 1,024 decoded frames in memory, fp16, median of 3 runs (JPEG decode excluded). "
            "Reference = native preprocessing at batch 1.")
    if pp:
        n = pick(pp, model=FINAL_MODEL, arm=FINAL_ARM, query_type="text")
        g = pick(pp, model=FINAL_MODEL + "@gpu", arm=FINAL_ARM, query_type="text")
        if n and g:
            note += (f" Retrieval with GPU preprocessing on dev ({FINAL_ARM}): Seg Hit@5 "
                     f"{m(g, 'seg.Hit@5@0.5'):.3f} vs {m(n, 'seg.Hit@5@0.5'):.3f} native.")
    return {"title": "Batch size and preprocessing", "split": "dev",
            "columns": [col("preprocess", "Preprocess", "text"), col("batch_size", "Batch", "int"),
                        col("frames_per_s", "Frames/s", "1"), col("peak_vram_mb", "Peak VRAM MB", "int"),
                        col("mean_cos", "Mean cos vs ref", "4"), col("min_cos", "Min cos vs ref", "4")],
            "rows": rows, "note": note}


def grouping_table():
    r = load(RES / "b07_grouping_dev.json")
    if not r:
        return None
    rows = []
    for model in ("clip-vit-b32", FINAL_MODEL):
        for g in ("fixed", "grouped"):
            x = pick(r, model=model, arm=FINAL_ARM, query_type="text", threshold_mode="tuned", grouping=g)
            if x:
                rows.append({"model": LABEL[model], "grouping": "fixed ±1 s window" if g == "fixed" else
                             "temporal grouping + hysteresis", "seg_hit5": m(x, "seg.Hit@5@0.5"),
                             "seg_map": m(x, "seg.mAP@50@0.5"), "tiou": m(x, "seg.mean_best_tIoU@10")})
    return {"title": "Temporal grouping", "split": "dev",
            "columns": [col("model", "Model", "text"), col("grouping", "Segment construction", "text"),
                        col("seg_hit5", "Seg Hit@5 (tIoU≥0.5)"), col("seg_map", "Seg mAP"),
                        col("tiou", "Mean best tIoU@10")],
            "rows": rows, "note": "Dev-tuned thresholds, gap 3 s, hysteresis margin 0.02 for both models (fixed1+dedup frames). Same frames and scores; only segment construction differs."}


def baseline_table(split: str):
    b01 = load(REP / f"B01_{split}.json")
    b09 = load(REP / f"B09_{split}.json")
    if not (b01 and b09):
        return None
    t = b09["metrics_text"]
    bm = b01.get("metrics") or b01.get("metrics_text") or {}

    def g(d, p):
        for k in p.split(".", 1):
            d = None if d is None else d.get(k)
        return d

    rows = []
    for key, label, fmt in [("seg.Hit@5@0.5", "Segment Hit@5 (tIoU≥0.5)", "3"),
                            ("seg.mAP@50@0.5", "Segment mAP (tIoU≥0.5)", "3"),
                            ("seg.mean_best_tIoU@10", "Mean best tIoU@10", "3"),
                            ("vid.Hit@1", "Video Hit@1", "3"), ("frame.Hit@1", "Frame Hit@1", "3"),
                            ("false_match_rate", "False-match rate (no-match queries)", "3"),
                            ("positive_rejection_rate", "Positive rejection rate", "3")]:
        rows.append({"metric": label, "original": g(bm, key), "final": g(t, key), "fmt": fmt})
    bi, fi = b01.get("indexing", {}), b09["indexing"]
    bs, fs = b01.get("search", {}), b09["search"]
    rows += [
        {"metric": "Indexing time (s)", "original": bi.get("total_s"), "final": fi["total_s"], "fmt": "1"},
        {"metric": "Indexing speed (× real time)", "original": bi.get("realtime_factor"),
         "final": fi["realtime_factor"], "fmt": "1"},
        {"metric": "Search latency p50 (ms)", "original": bs.get("p50_ms"), "final": fs["p50_ms"], "fmt": "1"},
        {"metric": "Search latency p95 (ms)", "original": bs.get("p95_ms"), "final": fs["p95_ms"], "fmt": "1"},
        {"metric": "Peak VRAM, indexing (MB)", "original": bi.get("peak_vram_mb"),
         "final": round(fi["peak_vram_mb"]) if fi["peak_vram_mb"] else None, "fmt": "int"},
        {"metric": "Stored embeddings", "original": bi.get("vectors", bi.get("frames")), "final": fi["vectors"], "fmt": "int"},
    ]
    return {"title": "Original system vs. Vision Vault v2", "split": split,
            "note": "Original = unmodified indexer.py/searcher.py (CLIP, 2 s sampling, 0.80 distractor-softmax "
                    "gate, one frame per hit scored as [t-1 s, t+1 s]). Final = the application pipeline "
                    "(VaultService) with the frozen configuration. Text queries.",
            "columns": [col("metric", "Metric", "text"), col("original", "Original (B01)"),
                        col("final", "Vision Vault v2 (B09)")], "rows": rows}


def category_table(split: str):
    b09 = load(REP / f"B09_{split}.json")
    if not b09:
        return None
    rows = []
    for cat, a in sorted(b09["by_category"].items()):
        rows.append({"category": cat, "n": a["n_queries"],
                     "seg_hit5": a["seg"].get("Hit@5@0.5") if a.get("seg") else None,
                     "vid_hit1": a["vid"].get("Hit@1") if a.get("vid") else None,
                     "fmr": a.get("false_match_rate")})
    return {"title": "Quality by query category", "split": split,
            "columns": [col("category", "Category", "text"), col("n", "Queries", "int"),
                        col("seg_hit5", "Seg Hit@5"), col("vid_hit1", "Video Hit@1"),
                        col("fmr", "False-match rate")], "rows": rows,
            "note": "Categories with few queries are indicative only."}


def main() -> int:
    split = "test" if (REP / "B09_test.json").exists() else "dev"
    corpus = json.loads((REPO / "benchmarks/datasets/qvh_subset.json").read_text(encoding="utf-8"))
    nv = {s: sum(1 for v in corpus["videos"] if v["split"] == s) for s in ("dev", "test")}
    nq = {s: sum(1 for q in corpus["queries"] if q["split"] == s) for s in ("dev", "test")}
    samp, dd = sampling_tables()
    out = {
        "generated_utc": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
        "corpus": f"QVHighlights subset ({nv['dev']} dev / {nv['test']} test videos, "
                  f"{nq['dev']} / {nq['test']} queries, split by YouTube source)",
        "notes": [
            "Scores are cosine similarities between L2-normalised embeddings, not probabilities.",
            "All tuning (model choice, thresholds, sampling, grouping) used the dev split only; "
            "test numbers come from one run of the frozen configuration.",
            "Hardware: RTX 3060 Laptop 6 GB, i7-12700H, Windows 11, PyTorch 2.5.1+cu121.",
            "QVHighlights annotations: CC BY-NC-SA 4.0 (research/educational use).",
        ],
        "model_comparison": model_table(split if (RES / f"b10_models_{split}.json").exists() else "dev"),
        "sampling": samp, "dedup": dd, "batching": batching_table(), "grouping": grouping_table(),
        "baseline_vs_final": baseline_table(split), "categories": category_table(split),
    }
    out = {k: v for k, v in out.items() if v is not None}
    (REP / "summary.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    (REP / "REPORT.md").write_text(to_markdown(out), encoding="utf-8")
    print("wrote", REP / "summary.json", "sections:", [k for k in out if isinstance(out[k], dict)])
    return 0


def fmt(v, f):
    if v is None:
        return "–"
    if f == "text" or isinstance(v, str):
        return str(v)
    if f == "int":
        return f"{round(v):,}"
    if f == "1":
        return f"{v:,.1f}"
    if f == "4":
        return f"{v:.4f}"
    return f"{v:.3f}" if isinstance(v, float) else str(v)


def to_markdown(s: dict) -> str:
    lines = ["# Vision Vault v2 — Benchmark Report", "", f"_Generated {s['generated_utc']} by "
             "`benchmarks/make_summary.py` from harness outputs._", "", f"Corpus: {s['corpus']}", ""]
    lines += [f"- {n}" for n in s["notes"]] + [""]
    for key in ("baseline_vs_final", "model_comparison", "sampling", "dedup", "batching", "grouping",
                "categories"):
        t = s.get(key)
        if not t:
            continue
        lines += [f"## {t['title']} ({t.get('split', '')} split)", ""]
        if t.get("note"):
            lines += [t["note"], ""]
        lines.append("| " + " | ".join(c["label"] for c in t["columns"]) + " |")
        lines.append("|" + "---|" * len(t["columns"]))
        for r in t["rows"]:
            lines.append("| " + " | ".join(fmt(r.get(c["key"]), r.get("fmt") if c["key"] != "metric" and
                                               r.get("fmt") else c.get("fmt", "3")) for c in t["columns"]) + " |")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
