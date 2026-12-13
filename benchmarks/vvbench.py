"""Vision Vault benchmark harness (B02-B07).

Stages (all outputs go to --work, outside Git):
  extract : one decode pass per video, fed to every sampling arm simultaneously.
            Unique selected frames are cached once (JPEG, 448 px max side).
  embed   : per model, embed every cached frame once (+ text and image queries).
            Records throughput and peak VRAM.
  eval    : per (model, arm), exact cosine retrieval over the split corpus, the
            same threshold/grouping code as the application, and all metrics.
  batch   : B06 batch-size throughput / output-consistency sweep.

Usage (v2 env):
  python benchmarks/vvbench.py extract --corpus benchmarks/datasets/qvh_subset.json --split dev
  python benchmarks/vvbench.py embed   --corpus ... --split dev --model clip-vit-b32
  python benchmarks/vvbench.py eval    --corpus ... --split dev --models clip-vit-b32 --arms fixed2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "backend"))

from vision_vault.config import SamplingConfig  # noqa: E402
from vision_vault.evaluation.metrics import aggregate, aggregate_by_category, evaluate_query  # noqa: E402
from vision_vault.retrieval.grouping import group_hits  # noqa: E402
from vision_vault.video.decode import iter_frames  # noqa: E402
from vision_vault.video.sampling import (  # noqa: E402
    FrameSampler, TemporalDeduplicator, phash, small_gray_and_hist)

DEFAULT_WORK = Path("D:/VisionVault/bench")

# Sampling arms (B04/B05). Names are stable keys in result files.
ARMS: dict[str, SamplingConfig] = {
    "fixed0.5": SamplingConfig(strategy="fixed", interval_s=0.5, dedup=False),
    "fixed1": SamplingConfig(strategy="fixed", interval_s=1.0, dedup=False),
    "fixed2": SamplingConfig(strategy="fixed", interval_s=2.0, dedup=False),
    "fixed5": SamplingConfig(strategy="fixed", interval_s=5.0, dedup=False),
    "hybrid2": SamplingConfig(strategy="hybrid", interval_s=2.0, min_gap_s=0.5, change_threshold=0.35, dedup=False),
    "hybrid4": SamplingConfig(strategy="hybrid", interval_s=4.0, min_gap_s=0.5, change_threshold=0.35, dedup=False),
    "hybrid2-t25": SamplingConfig(strategy="hybrid", interval_s=2.0, min_gap_s=0.5, change_threshold=0.25, dedup=False),
    "fixed1+dedup": SamplingConfig(strategy="fixed", interval_s=1.0, dedup=True, dedup_hamming=4),
    "fixed0.5+dedup": SamplingConfig(strategy="fixed", interval_s=0.5, dedup=True, dedup_hamming=4),
    "hybrid2+dedup": SamplingConfig(strategy="hybrid", interval_s=2.0, min_gap_s=0.5, change_threshold=0.35,
                                    dedup=True, dedup_hamming=4),
}


def git_state() -> dict:
    try:
        c = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
        d = subprocess.run(["git", "status", "--porcelain"], cwd=REPO, capture_output=True, text=True).stdout
        return {"commit": c, "dirty": bool(d.strip())}
    except Exception:
        return {"commit": None, "dirty": None}


def env_info() -> dict:
    import torch

    d = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.cuda.is_available()}
    if torch.cuda.is_available():
        d["gpu"] = torch.cuda.get_device_name(0)
    try:
        import transformers

        d["transformers"] = transformers.__version__
    except Exception:
        pass
    try:
        import open_clip

        d["open_clip"] = open_clip.__version__
    except Exception:
        pass
    return d


def load_corpus(path: Path, split: str, media_root: Path | None = None):
    c = json.loads(Path(path).read_text(encoding="utf-8"))
    root = Path(media_root or c["media_root"])
    vids = [v for v in c["videos"] if v["split"] == split]
    qs = [q for q in c["queries"] if q["split"] == split]
    return c, root, vids, qs


# ---------------------------------------------------------------- extract
def cmd_extract(a) -> None:
    import cv2

    c, root, vids, _ = load_corpus(a.corpus, a.split, a.media_root)
    work = a.work / c["name"]
    fdir = work / "frames"
    arms_path = work / f"arms_{a.split}.json"
    arms_data = json.loads(arms_path.read_text()) if arms_path.exists() else {"arms": {}, "videos": {}}
    for k, cfg in ARMS.items():
        arms_data["arms"].setdefault(k, {"config": cfg.as_dict(), "videos": {}})
    t_total = time.perf_counter()
    for n, v in enumerate(vids, 1):
        vid = v["video_id"]
        if vid in arms_data["videos"] and not a.force:
            continue
        samplers = {k: FrameSampler("fixed" if cfg.strategy == "fixed" else "hybrid", cfg.interval_s,
                                    cfg.min_gap_s, cfg.change_threshold) for k, cfg in ARMS.items()}
        dedups = {k: TemporalDeduplicator(cfg.dedup_hamming, cfg.max_dedup_span_s, enabled=cfg.dedup)
                  for k, cfg in ARMS.items()}
        recs: dict[str, list[list[float]]] = {k: [] for k in ARMS}
        saved: dict[int, float] = {}
        (fdir / vid).mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        n_dec = 0
        for fr in iter_frames(root / v["path"]):
            n_dec += 1
            sig = None
            need_sig = any(s.wants_signal(fr.t) for s in samplers.values())
            if need_sig:
                sig = small_gray_and_hist(fr.rgb(max_side=160))
            rgb = None
            h = None
            for k, s in samplers.items():
                if not s.offer(fr.t, sig if s.strategy == "hybrid" else None):
                    continue
                if rgb is None:
                    rgb = fr.rgb(max_side=448)
                    h = phash(rgb)
                if s.strategy == "hybrid" and sig is None:
                    s.state.last_sig = small_gray_and_hist(rgb)
                if dedups[k].is_duplicate(fr.t, h):
                    if recs[k]:
                        recs[k][-1][3] = round(fr.t, 4)
                    continue
                recs[k].append([fr.index, round(fr.t, 4), round(fr.t, 4), round(fr.t, 4)])
                if fr.index not in saved:
                    ok = cv2.imwrite(str(fdir / vid / f"{fr.index:07d}.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                                     [cv2.IMWRITE_JPEG_QUALITY, 92])
                    if not ok:
                        raise OSError(f"failed to write frame {vid}:{fr.index}")
                    saved[fr.index] = fr.t
        dt = time.perf_counter() - t0
        arms_data["videos"][vid] = {"n_decoded": n_dec, "decode_s": round(dt, 3), "n_saved": len(saved)}
        for k in ARMS:
            arms_data["arms"][k]["videos"][vid] = recs[k]
        print(f"[{n}/{len(vids)}] {vid}: decoded {n_dec} in {dt:.1f}s, unique saved {len(saved)}", flush=True)
        arms_path.write_text(json.dumps(arms_data))
    print(f"extract done in {time.perf_counter() - t_total:.1f}s")


# ---------------------------------------------------------------- embed
def cmd_embed(a) -> None:
    import torch
    from PIL import Image

    from vision_vault.models.registry import build_encoder

    c, root, vids, qs = load_corpus(a.corpus, a.split, a.media_root)
    work = a.work / c["name"]
    arms_data = json.loads((work / f"arms_{a.split}.json").read_text())
    edir = work / "emb" / a.model
    edir.mkdir(parents=True, exist_ok=True)
    if a.queries_only:
        meta = json.loads((edir / f"meta_{a.split}.json").read_text())
        enc = build_encoder(a.model, device=a.device)
        tq = [q for q in qs if q["query_type"] == "text"]
        iq = [q for q in qs if q["query_type"] == "image"]
        np.save(edir / f"text_{a.split}.npy", enc.encode_texts([q["query"] for q in tq]))
        np.save(edir / f"image_{a.split}.npy", enc.encode_images(
            [Image.open(root / q["reference_image"]).convert("RGB") for q in iq]) if iq
            else np.zeros((0, enc.dim), np.float32))
        meta["text_ids"] = [q["query_id"] for q in tq]
        meta["image_ids"] = [q["query_id"] for q in iq]
        (edir / f"meta_{a.split}.json").write_text(json.dumps(meta))
        print(a.model, "queries re-embedded", len(tq), len(iq))
        return
    keys = sorted({(vid, int(r[0])) for arm in arms_data["arms"].values()
                   for vid, rs in arm["videos"].items() if vid in {v["video_id"] for v in vids} for r in rs})
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    enc = build_encoder(a.model, device=a.device)
    load_s = time.perf_counter() - t0
    # warm-up
    enc.encode_images([Image.new("RGB", (224, 224))] * 4, batch_size=4)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    embs = []
    t_img = 0.0
    t_io = 0.0
    B = a.batch_size
    for i in range(0, len(keys), B):
        s = time.perf_counter()
        ims = [Image.open(work / "frames" / vid / f"{idx:07d}.jpg").convert("RGB") for vid, idx in keys[i:i + B]]
        t_io += time.perf_counter() - s
        s = time.perf_counter()
        embs.append(enc.encode_images(ims, batch_size=B))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_img += time.perf_counter() - s
    E = np.concatenate(embs) if embs else np.zeros((0, enc.dim), np.float32)
    # text queries
    tq = [q for q in qs if q["query_type"] == "text"]
    s = time.perf_counter()
    T = enc.encode_texts([q["query"] for q in tq]) if tq else np.zeros((0, enc.dim), np.float32)
    t_txt = time.perf_counter() - s
    # per-query text latency (warm, batch of 1)
    lat = []
    for q in tq[:50]:
        s = time.perf_counter()
        enc.encode_texts([q["query"]])
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        lat.append((time.perf_counter() - s) * 1000)
    iq = [q for q in qs if q["query_type"] == "image"]
    I = (enc.encode_images([Image.open(root / q["reference_image"]).convert("RGB") for q in iq])
         if iq else np.zeros((0, enc.dim), np.float32))
    peak = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None
    np.save(edir / f"frames_{a.split}.npy", E)
    np.save(edir / f"text_{a.split}.npy", T)
    np.save(edir / f"image_{a.split}.npy", I)
    meta = {"model": enc.describe(), "keys": keys, "text_ids": [q["query_id"] for q in tq],
            "image_ids": [q["query_id"] for q in iq], "load_s": round(load_s, 2),
            "n_frames": len(keys), "embed_s": round(t_img, 3), "io_s": round(t_io, 3),
            "frames_per_s": round(len(keys) / t_img, 1) if t_img else None, "batch_size": B,
            "text_batch_s": round(t_txt, 3), "text_latency_ms_p50": round(float(np.median(lat)), 2) if lat else None,
            "text_latency_ms_p95": round(float(np.percentile(lat, 95)), 2) if lat else None,
            "peak_vram_mb": round(peak, 1) if peak else None, "env": env_info()}
    (edir / f"meta_{a.split}.json").write_text(json.dumps(meta))
    print(json.dumps({k: v for k, v in meta.items() if k not in ("keys", "text_ids", "image_ids")}))


# ---------------------------------------------------------------- eval
def frame_index(arms_data: dict, arm: str, vids: set[str]):
    rows = []
    for vid, rs in arms_data["arms"][arm]["videos"].items():
        if vid in vids:
            for idx, t, ts, te in rs:
                rows.append((vid, int(idx), float(t), float(ts), float(te)))
    return rows


def run_queries(E_all, key_pos, rows, qvecs, queries, *, threshold, candidate_k, gap_s, pad_s, durations,
                mode="grouped", fixed_half=None, margin=0.0):
    """Returns per-query (seg_preds, frame_preds, n_accepted, top_score)."""
    sel = np.array([key_pos[(r[0], r[1])] for r in rows], dtype=np.int64)
    E = E_all[sel]
    out = []
    S = qvecs @ E.T if len(rows) else np.zeros((len(queries), 0))
    for qi, q in enumerate(queries):
        s = S[qi]
        order = np.lexsort((np.arange(len(s)), -s))[:candidate_k]
        hits = [{"video_id": rows[j][0], "t": rows[j][2], "t_start": rows[j][3], "t_end": rows[j][4],
                 "score": float(s[j])} for j in order]
        top = hits[0]["score"] if hits else None
        acc = [h for h in hits if h["score"] >= threshold]
        frame_preds = [(h["video_id"], h["t"]) for h in acc]
        if mode == "grouped":
            support = [h for h in hits if h["score"] >= threshold - margin]
            segs = [sg for sg in group_hits(support, gap_s=gap_s, pad_s=pad_s, durations=durations)
                    if sg.score >= threshold]
            seg_preds = [(sg.video_id, sg.start, sg.end) for sg in segs]
        else:  # fixed-duration interval around each frame hit (B07 baseline)
            seg_preds = []
            for h in acc:
                d = durations.get(h["video_id"]) or 1e9
                seg_preds.append((h["video_id"], max(0.0, h["t"] - fixed_half), min(d, h["t"] + fixed_half)))
        out.append((seg_preds, frame_preds, len(seg_preds), top))
    return out


def gts_of(q):
    return [(m["video_id"], float(m["start_seconds"]), float(m["end_seconds"])) for m in q["expected_matches"]]


def tune_threshold(tops_pos, tops_neg):
    """Youden-J optimal threshold on the max score per query (dev only)."""
    cands = sorted(set([t for t in tops_pos + tops_neg if t is not None]))
    if not tops_neg or not cands:
        return None
    best, best_t = -1.0, None
    for t in cands:
        tpr = sum(1 for x in tops_pos if x is not None and x >= t) / len(tops_pos)
        fpr = sum(1 for x in tops_neg if x is not None and x >= t) / len(tops_neg)
        if tpr - fpr > best:
            best, best_t = tpr - fpr, t
    return best_t


def cmd_eval(a) -> None:
    c, root, vids, qs = load_corpus(a.corpus, a.split, a.media_root)
    work = a.work / c["name"]
    arms_data = json.loads((work / f"arms_{a.split}.json").read_text())
    vid_set = {v["video_id"] for v in vids}
    durations = {v["video_id"]: v["duration_s"] for v in vids}
    total_hours = sum(durations.values()) / 3600
    thresholds_file = REPO / "benchmarks" / "reports" / "thresholds_dev.json"
    tuned = json.loads(thresholds_file.read_text()) if thresholds_file.exists() else {}
    results = []
    for model in a.models.split(","):
        edir = work / "emb" / model
        meta = json.loads((edir / f"meta_{a.split}.json").read_text())
        E_all = np.load(edir / f"frames_{a.split}.npy")
        key_pos = {(k[0], int(k[1])): i for i, k in enumerate(meta["keys"])}
        Tm = np.load(edir / f"text_{a.split}.npy")
        Im = np.load(edir / f"image_{a.split}.npy")
        if Im.ndim == 1:
            Im = Im.reshape(0, Tm.shape[1])
        qmap = {q["query_id"]: q for q in qs}
        # queries excluded from the manifest after embedding (e.g. rejected negatives) are skipped
        tsel = [j for j, i in enumerate(meta["text_ids"]) if i in qmap]
        isel = [j for j, i in enumerate(meta["image_ids"]) if i in qmap]
        tq = [qmap[meta["text_ids"][j]] for j in tsel]
        iq = [qmap[meta["image_ids"][j]] for j in isel]
        Tm, Im = Tm[tsel], Im[isel]
        for arm in a.arms.split(","):
            rows = frame_index(arms_data, arm, vid_set)
            cfg = ARMS[arm]
            for qtype, qlist, qv in (("text", tq, Tm), ("image", iq, Im)):
                if not qlist:
                    continue
                # threshold: tuned on dev (or "rank" mode: accept everything -> pure ranking metrics)
                for thr_mode in a.modes.split(","):
                    if thr_mode == "rank":
                        thr = -1.0
                    else:
                        thr = tuned.get(model, {}).get(qtype)
                        if thr is None:
                            continue
                    for gmode in (["grouped", "fixed"] if a.b07 else ["grouped"]):
                        t0 = time.perf_counter()
                        res = run_queries(E_all, key_pos, rows, qv, qlist, threshold=thr, candidate_k=a.candidate_k,
                                          gap_s=a.gap, pad_s=a.pad, durations=durations, mode=gmode,
                                          fixed_half=cfg.interval_s / 2, margin=a.margin)
                        dt = (time.perf_counter() - t0) / max(1, len(qlist)) * 1000
                        evals = [evaluate_query(q["query_id"], q.get("category", qtype), gts_of(q), sp, fp)
                                 for q, (sp, fp, _, _) in zip(qlist, res)]
                        tops = {q["query_id"]: r[3] for q, r in zip(qlist, res)}
                        agg = aggregate(evals)
                        results.append({
                            "model": model, "arm": arm, "query_type": qtype, "threshold_mode": thr_mode,
                            "threshold": thr, "grouping": gmode, "n_vectors": len(rows),
                            "vectors_per_hour": round(len(rows) / total_hours, 1) if total_hours else None,
                            "retrieval_ms_per_query": round(dt, 3), "metrics": agg,
                            "by_category": aggregate_by_category(evals) if thr_mode == "tuned" else None,
                            "top_scores": tops,
                            "per_query": [{"query_id": e.query_id, "seg": e.seg, "vid": e.vid, "frame": e.frame,
                                           "accepted": e.accepted} for e in evals] if a.per_query else None,
                        })
                        m = agg
                        print(f"{model:26s} {arm:14s} {qtype:5s} {thr_mode:5s} {gmode:7s} n={len(rows):6d} "
                              f"segHit@5@0.5={m['seg'].get('Hit@5@0.5')} segmAP@0.5={m['seg'].get('mAP@50@0.5')} "
                              f"vidHit@1={m['vid'].get('Hit@1')} frameHit@1={m['frame'].get('Hit@1')} "
                              f"FMR={m['false_match_rate']} PRR={m['positive_rejection_rate']}", flush=True)
    out = {"experiment": a.name, "split": a.split, "corpus": c["name"], "corpus_hash": c.get("hash"),
           "git": git_state(), "env": env_info(), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "settings": {"candidate_k": a.candidate_k, "group_gap_s": a.gap, "segment_pad_s": a.pad,
                        "extend_margin": a.margin,
                        "tiou_matching": "greedy one-to-one in rank order", "search": "exact cosine (NumPy)"},
           "results": results}
    dest = a.work / "results" / f"{a.name}_{a.split}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1))
    print("wrote", dest)


def cmd_tune(a) -> None:
    """Tune per-model, per-query-type thresholds from a dev eval result (rank mode, grouped)."""
    src = json.loads(Path(a.result).read_text())
    if src["split"] != "dev":
        raise SystemExit("Thresholds may only be tuned on the dev split.")
    c, _, _, qs = load_corpus(a.corpus, "dev", a.media_root)
    pos = {q["query_id"] for q in qs if q["expected_matches"]}
    out = json.loads(Path(a.out).read_text()) if Path(a.out).exists() else {}
    for r in src["results"]:
        if r["threshold_mode"] != "rank" or r["grouping"] != "grouped" or r["arm"] != a.arm:
            continue
        tp = [v for k, v in r["top_scores"].items() if k in pos]
        tn = [v for k, v in r["top_scores"].items() if k not in pos]
        thr = tune_threshold(tp, tn)
        if thr is None and r["query_type"] == "image":
            continue
        out.setdefault(r["model"], {})[r["query_type"]] = None if thr is None else round(thr, 4)
        out[r["model"]]["_source"] = f"{Path(a.result).name} arm={a.arm} (dev, Youden J on per-query max score)"
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


# ---------------------------------------------------------------- batch (B06)
def cmd_batch(a) -> None:
    import torch
    from PIL import Image

    from vision_vault.models.registry import build_encoder

    c, _, vids, _ = load_corpus(a.corpus, a.split, a.media_root)
    work = a.work / c["name"]
    files = sorted((work / "frames").rglob("*.jpg"))[: a.n]
    arrs = [np.asarray(Image.open(f).convert("RGB")) for f in files]  # JPEG decode excluded from timing
    enc = build_encoder(a.model, device=a.device)
    enc.encode_arrays(arrs[:8], batch_size=8)
    ref = None
    out = []
    for pp in a.preprocess.split(","):
        enc.fast_preprocess = pp == "gpu"
        enc.encode_arrays(arrs[:16], batch_size=16)  # warm-up for this path
        for bs in [int(x) for x in a.sizes.split(",")]:
            reps = []
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            for _ in range(a.reps):
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                s = time.perf_counter()
                E = enc.encode_arrays(arrs, batch_size=bs)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                reps.append(time.perf_counter() - s)
            if ref is None:
                ref = E
            cos = np.sum(ref * E, axis=1)
            med = float(np.median(reps))
            row = {"preprocess": pp, "batch_size": bs, "n": len(arrs), "median_s": round(med, 3),
                   "min_s": round(min(reps), 3), "max_s": round(max(reps), 3), "frames_per_s": round(len(arrs) / med, 1),
                   "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1) if torch.cuda.is_available() else None,
                   "min_cos_vs_ref": round(float(cos.min()), 6), "mean_cos_vs_ref": round(float(cos.mean()), 6),
                   "max_abs_diff_vs_ref": round(float(np.abs(ref - E).max()), 6)}
            out.append(row)
            print(row, flush=True)
    dest = a.work / "results" / f"B06_{a.model}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps({"experiment": "B06", "model": a.model, "env": env_info(), "device": enc.device,
                                "precision": enc.precision, "note": "preprocessing included; JPEG decode excluded; reference = first row (native, smallest batch)",
                                "results": out}, indent=1))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, default=DEFAULT_WORK)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--corpus", type=Path, required=True)
        p.add_argument("--split", default="dev")
        p.add_argument("--media-root", type=Path, default=None)

    p = sub.add_parser("extract"); common(p); p.add_argument("--force", action="store_true")
    p = sub.add_parser("embed"); common(p); p.add_argument("--model", required=True)
    p.add_argument("--device", default="auto"); p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--queries-only", action="store_true")
    p = sub.add_parser("eval"); common(p)
    p.add_argument("--models", required=True); p.add_argument("--arms", default="fixed1")
    p.add_argument("--name", default="eval"); p.add_argument("--candidate-k", type=int, default=300)
    p.add_argument("--gap", type=float, default=3.0); p.add_argument("--pad", type=float, default=0.5)
    p.add_argument("--margin", type=float, default=0.0)
    p.add_argument("--modes", default="rank,tuned")
    p.add_argument("--b07", action="store_true"); p.add_argument("--per-query", action="store_true")
    p = sub.add_parser("tune"); common(p)
    p.add_argument("--result", required=True); p.add_argument("--arm", required=True)
    p.add_argument("--out", default=str(REPO / "benchmarks" / "reports" / "thresholds_dev.json"))
    p = sub.add_parser("batch"); common(p)
    p.add_argument("--model", required=True); p.add_argument("--device", default="auto")
    p.add_argument("--n", type=int, default=1024); p.add_argument("--reps", type=int, default=3)
    p.add_argument("--sizes", default="1,8,16,32,64")
    p.add_argument("--preprocess", default="native,gpu")
    a = ap.parse_args()
    {"extract": cmd_extract, "embed": cmd_embed, "eval": cmd_eval, "tune": cmd_tune, "batch": cmd_batch}[a.cmd](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
