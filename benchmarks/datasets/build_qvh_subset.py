"""Build the QVHighlights subset manifest from locally available clips.

* Only clips that were actually obtained and decode successfully are included.
* Queries come verbatim from the official train/val annotation files (CC BY-NC-SA 4.0).
* The split is by YouTube source id (clips cut from the same source video stay in the
  same split) and is assigned deterministically from a hash of that id.
* Query categories are a keyword heuristic, labelled as such.

Usage (v2 env):
  python benchmarks/datasets/build_qvh_subset.py --root D:/VisionVault/datasets/qvh
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "backend"))

from vision_vault.video.decode import VideoDecodeError, file_fingerprint, probe  # noqa: E402

COLORS = r"\b(red|blue|green|yellow|black|white|pink|purple|orange|brown|grey|gray|golden|silver)\b"
SPATIAL = r"\b(on top of|in front of|next to|behind|under|beside|between|above|below|inside|on the)\b"
SCENE = r"\b(beach|street|city|kitchen|room|park|forest|mountain|ocean|sea|lake|restaurant|store|market|airport|car|road|snow|desert|view|sunset|night|outside|building)\b"
ACTION = r"\b(\w+ing)\b"


def categorize(q: str) -> str:
    ql = q.lower()
    if re.search(COLORS, ql):
        return "color_attribute"
    if re.search(SPATIAL, ql):
        return "spatial_relationship"
    if re.search(SCENE, ql):
        return "scene"
    if re.search(ACTION, ql):
        return "action"
    return "object"


def split_for(source_id: str, dev_fraction: float) -> str:
    h = int(hashlib.sha256(source_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "dev" if h < dev_fraction else "test"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=REPO / "benchmarks" / "datasets" / "qvh_subset.json")
    ap.add_argument("--dev-fraction", type=float, default=0.5)
    args = ap.parse_args()

    ann = {}
    for split_name in ("train", "val"):
        p = args.root / "ann" / f"highlight_{split_name}_release.jsonl"
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                r["_ann_split"] = split_name
                ann.setdefault(r["vid"], []).append(r)

    videos, queries, excluded = [], [], []
    for f in sorted((args.root / "videos").glob("*.mp4")):
        vid = f.stem
        if vid not in ann:
            excluded.append({"file": f.name, "reason": "no annotation in train/val (likely test split)"})
            continue
        try:
            info = probe(f)
        except VideoDecodeError as exc:
            excluded.append({"file": f.name, "reason": f"decode failed: {exc}"})
            continue
        source_id = vid.rsplit("_", 2)[0]
        split = split_for(source_id, args.dev_fraction)
        video_id = "QVH-" + vid
        videos.append({
            "video_id": video_id, "path": f"videos/{f.name}", "sha256": file_fingerprint(f),
            "duration_s": round(info.duration_s, 3), "fps": round(info.fps, 3), "width": info.width,
            "height": info.height, "codec": info.codec, "split": split, "source_group": source_id,
            "rights": "QVHighlights research release (YouTube-sourced); non-commercial research/education use",
        })
        for r in ann[vid]:
            wins = [[float(a), float(min(b, info.duration_s))] for a, b in r["relevant_windows"]]
            wins = [w for w in wins if w[1] > w[0]]
            if not wins:
                excluded.append({"query": r["qid"], "reason": "empty window after clipping"})
                continue
            queries.append({
                "query_id": f"QVH-Q{r['qid']}", "split": split, "query_type": "text", "query": r["query"],
                "category": categorize(r["query"]), "category_source": "keyword-heuristic",
                "expected_matches": [{"video_id": video_id, "start_seconds": a, "end_seconds": b} for a, b in wins],
                "provenance": {"dataset": "QVHighlights", "qid": r["qid"], "annotation_split": r["_ann_split"]},
                "exhaustive": False,
            })

    body = {
        "name": "qvh_subset",
        "description": "QVHighlights clips obtained from the first part of the official raw-video archive.",
        "media_root": str(args.root),
        "license": "Annotations CC BY-NC-SA 4.0 (Lei et al., NeurIPS 2021). Videos: research release, not redistributed.",
        "relevance": "Per-query windows in the query's own video only; not exhaustive across the corpus.",
        "videos": videos,
        "queries": queries,
        "excluded": excluded,
    }
    body["hash"] = hashlib.sha256(json.dumps([videos, queries], sort_keys=True).encode()).hexdigest()[:16]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(body, indent=1), encoding="utf-8")
    by = lambda s: sum(1 for v in videos if v["split"] == s)  # noqa: E731
    byq = lambda s: sum(1 for q in queries if q["split"] == s)  # noqa: E731
    print(f"videos dev={by('dev')} test={by('test')} | queries dev={byq('dev')} test={byq('test')} | excluded={len(excluded)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
