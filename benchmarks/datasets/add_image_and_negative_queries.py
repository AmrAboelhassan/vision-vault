"""Add reference-image queries and no-match (negative) text queries to a manifest.

Image queries: for a deterministic sample of positive text queries, decode a frame
inside the labelled window at an off-grid timestamp (never an exact sampled frame),
then apply a random crop (70-90% area) plus brightness/contrast jitter. Ground truth
equals the source query's windows. Images are stored next to the media (not in Git).

Negatives: split-specific lists from negatives.json. Every negative must later be
verified by inspecting the corpus-wide top results (verify_negatives.py); queries
found to have true matches are removed and recorded under "excluded".
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "backend"))
from vision_vault.video.decode import iter_frames  # noqa: E402


def grab(path: Path, t: float) -> np.ndarray:
    best = None
    for fr in iter_frames(path):
        if fr.t >= t:
            return fr.rgb()
        best = fr
    return best.rgb()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=REPO / "benchmarks/datasets/qvh_subset.json")
    ap.add_argument("--negatives", type=Path, default=REPO / "benchmarks/datasets/negatives.json")
    ap.add_argument("--per-split", type=int, default=15)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    m = json.loads(args.manifest.read_text(encoding="utf-8"))
    root = Path(m["media_root"])
    m["queries"] = [q for q in m["queries"] if q["query_type"] == "text" and q["category"] != "no_match"]
    rng = random.Random(args.seed)
    vids = {v["video_id"]: v for v in m["videos"]}
    out_dir = root / "refimg"
    out_dir.mkdir(exist_ok=True)
    new = []
    for split in ("dev", "test"):
        pos = sorted([q for q in m["queries"] if q["split"] == split], key=lambda q: q["query_id"])
        for q in rng.sample(pos, min(args.per_split, len(pos))):
            w = max(q["expected_matches"], key=lambda e: e["end_seconds"] - e["start_seconds"])
            t = w["start_seconds"] + (w["end_seconds"] - w["start_seconds"]) * rng.uniform(0.3, 0.7) + 0.137
            rgb = grab(root / vids[w["video_id"]]["path"], t)
            img = Image.fromarray(rgb)
            W, H = img.size
            s = rng.uniform(0.70, 0.90) ** 0.5
            cw, ch = int(W * s), int(H * s)
            x, y = rng.randint(0, W - cw), rng.randint(0, H - ch)
            img = img.crop((x, y, x + cw, y + ch))
            img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.85, 1.15))
            img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.85, 1.15))
            qid = q["query_id"].replace("QVH-Q", "QVH-I")
            rel = f"refimg/{qid}.jpg"
            img.save(root / rel, quality=90)
            new.append({"query_id": qid, "split": split, "query_type": "image", "reference_image": rel,
                        "category": "image_query", "source_query": q["query_id"],
                        "derivation": {"t": round(t, 3), "crop_area": round(s * s, 3)},
                        "expected_matches": q["expected_matches"], "exhaustive": False})
    # Image negatives: frames from downloaded clips that are NOT part of the corpus
    # (no public annotations -> excluded), i.e. disjoint footage. Split by source hash.
    import hashlib as _h
    outside = sorted(e["file"] for e in m.get("excluded", []) if "file" in e and "no annotation" in e["reason"])
    for f in outside:
        src = f.rsplit("_", 2)[0]
        split = "dev" if int(_h.sha256(src.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < 0.5 else "test"
        rgb = grab(root / "videos" / f, 75.0 + rng.uniform(-20, 20))
        img = Image.fromarray(rgb)
        W, H = img.size
        s = rng.uniform(0.70, 0.90) ** 0.5
        cw, ch = int(W * s), int(H * s)
        x, y = rng.randint(0, W - cw), rng.randint(0, H - ch)
        img = img.crop((x, y, x + cw, y + ch))
        qid = "NEGI-" + Path(f).stem
        rel = f"refimg/{qid}.jpg"
        img.save(root / rel, quality=90)
        new.append({"query_id": qid, "split": split, "query_type": "image", "reference_image": rel,
                    "category": "no_match_image", "expected_matches": [], "verified": False,
                    "derivation": {"source_clip_outside_corpus": f}})
    negs = json.loads(args.negatives.read_text(encoding="utf-8"))
    for split in ("dev", "test"):
        for i, text in enumerate(negs[split], 1):
            new.append({"query_id": f"NEG-{split}-{i:02d}", "split": split, "query_type": "text", "query": text,
                        "category": "no_match", "expected_matches": [], "verified": False})
    m["queries"] += new
    m["hash"] = hashlib.sha256(json.dumps([m["videos"], m["queries"]], sort_keys=True).encode()).hexdigest()[:16]
    args.manifest.write_text(json.dumps(m, indent=1), encoding="utf-8")
    print(f"added {sum(q['query_type'] == 'image' for q in new)} image and "
          f"{sum(q['category'] == 'no_match' for q in new)} negative queries")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
