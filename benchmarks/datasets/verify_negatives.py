"""Build inspection sheets for candidate no-match queries.

For each negative query, the top-N frames over the whole split (fixed1 arm) under each
embedded model are tiled into one image for human/visual inspection. Verdicts are
recorded with `--record verdicts.json` ({query_id: true|false|"reason"}), which marks
queries verified or moves them to `excluded` in the manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
WORK = Path("D:/VisionVault/bench")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=REPO / "benchmarks/datasets/qvh_subset.json")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--models", default="clip-vit-b32,openclip-vit-b32-laion2b,siglip2-base-p16-224")
    ap.add_argument("--top", type=int, default=6)
    ap.add_argument("--out", type=Path, default=Path("D:/VisionVault/scratch/negatives"))
    ap.add_argument("--record", type=Path, default=None)
    a = ap.parse_args()
    m = json.loads(a.manifest.read_text(encoding="utf-8"))
    if a.record:
        verdicts = json.loads(a.record.read_text(encoding="utf-8"))
        keep = []
        for q in m["queries"]:
            if q["query_id"] in verdicts:
                v = verdicts[q["query_id"]]
                if v is True:
                    q["verified"] = True
                    q["verification"] = "top frames from all embedded models inspected; no match found"
                else:
                    m.setdefault("excluded", []).append({"query": q["query_id"], "text": q.get("query"),
                                                         "reason": f"negative rejected on inspection: {v}"})
                    continue
            keep.append(q)
        m["queries"] = keep
        m["hash"] = hashlib.sha256(json.dumps([m["videos"], m["queries"]], sort_keys=True).encode()).hexdigest()[:16]
        a.manifest.write_text(json.dumps(m, indent=1), encoding="utf-8")
        print("recorded", len(verdicts), "verdicts")
        return 0

    work = WORK / m["name"]
    arms = json.loads((work / f"arms_{a.split}.json").read_text())
    vids = {v["video_id"] for v in m["videos"] if v["split"] == a.split}
    rows = [(vid, int(r[0]), r[1]) for vid, rs in arms["arms"]["fixed1"]["videos"].items() if vid in vids for r in rs]
    a.out.mkdir(parents=True, exist_ok=True)
    negs = [q for q in m["queries"] if q["split"] == a.split and q["category"] in ("no_match", "no_match_image")
            and not q.get("verified")]
    for q in negs:
        strips = []
        for model in a.models.split(","):
            ed = work / "emb" / model
            meta = json.loads((ed / f"meta_{a.split}.json").read_text())
            pos = {(k[0], int(k[1])): i for i, k in enumerate(meta["keys"])}
            E = np.load(ed / f"frames_{a.split}.npy")[[pos[(r[0], r[1])] for r in rows]]
            if q["query_type"] == "text":
                T = np.load(ed / f"text_{a.split}.npy")[meta["text_ids"].index(q["query_id"])]
            else:
                T = np.load(ed / f"image_{a.split}.npy")[meta["image_ids"].index(q["query_id"])]
            s = E @ T
            tiles = []
            if q["query_type"] == "image":
                ref = cv2.resize(cv2.imread(str(Path(m["media_root"]) / q["reference_image"])), (240, 135))
                cv2.rectangle(ref, (0, 0), (239, 134), (0, 0, 255), 3)
                tiles.append(ref)
            for j in np.argsort(-s)[: a.top]:
                vid, idx, t = rows[j]
                img = cv2.imread(str(work / "frames" / vid / f"{idx:07d}.jpg"))
                img = cv2.resize(img, (240, 135))
                cv2.putText(img, f"{s[j]:.3f}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                tiles.append(img)
            strip = np.hstack(tiles)
            label = np.zeros((20, strip.shape[1], 3), np.uint8)
            cv2.putText(label, model, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            strips += [label, strip]
        sheet = np.vstack(strips)
        cv2.imwrite(str(a.out / f"{q['query_id']}.jpg"), sheet)
        print(q["query_id"], q.get("query", q.get("reference_image")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
