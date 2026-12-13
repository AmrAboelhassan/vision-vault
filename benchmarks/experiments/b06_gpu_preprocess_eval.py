"""B06b: retrieval impact of on-device preprocessing.

Re-embeds the cached dev frames of an existing model through the GPU preprocessing
path and stores them as a separate model alias (<model>@gpu) so `vvbench.py eval`
can compare native vs GPU preprocessing on identical frames and queries (rank mode).
Query embeddings are copied: only frame preprocessing differs.
"""
import argparse, json, shutil, sys, time
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "backend"))
from vision_vault.models.registry import build_encoder  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--work", type=Path, default=Path("D:/VisionVault/bench/qvh_subset"))
ap.add_argument("--model", default="siglip2-base-p16-224")
ap.add_argument("--split", default="dev")
a = ap.parse_args()
src, dst = a.work / "emb" / a.model, a.work / "emb" / f"{a.model}@gpu"
dst.mkdir(parents=True, exist_ok=True)
meta = json.loads((src / f"meta_{a.split}.json").read_text())
enc = build_encoder(a.model)
enc.fast_preprocess = True
ref = np.load(src / f"frames_{a.split}.npy")
out, t = [], 0.0
for i in range(0, len(meta["keys"]), 256):
    arrs = [np.asarray(Image.open(a.work / "frames" / k[0] / f"{int(k[1]):07d}.jpg").convert("RGB"))
            for k in meta["keys"][i:i + 256]]
    s = time.perf_counter(); out.append(enc.encode_arrays(arrs, 32)); t += time.perf_counter() - s
E = np.concatenate(out)
np.save(dst / f"frames_{a.split}.npy", E)
for f in (f"text_{a.split}.npy", f"image_{a.split}.npy", f"meta_{a.split}.json"):
    shutil.copy(src / f, dst / f)
c = (E * ref).sum(1)
print(json.dumps({"n": len(E), "embed_s": round(t, 1), "frames_per_s": round(len(E) / t, 1),
                  "cos_vs_native_mean": float(c.mean()), "cos_min": float(c.min()),
                  "cos_p1": float(np.percentile(c, 1))}))
