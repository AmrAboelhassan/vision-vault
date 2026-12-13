# Benchmarks

The protocol follows `BENCHMARK_PLAN.md`. Every number in `reports/` was produced by the scripts below on the project machine (RTX 3060 Laptop, 6 GB). Nothing here is hand-entered.

## Data

- `datasets/qvh_subset.json`: 121 QVHighlights clips, taken in archive order from the official raw-video archive (the first ~1.6 GB was streamed). It includes clips whose annotations are in the public train/val files.
  - Split by YouTube source ID: dev = 51 videos, test = 70.
  - Text queries are the official annotations (CC BY-NC-SA 4.0).
  - Categories come from a keyword heuristic.
  - Relevance is per query and *not exhaustive* across the corpus, so video-level precision is a lower bound.
- Image queries (15 per split) are frames decoded at off-grid times inside a labeled window, then cropped and color-jittered. They are never identical to an indexed frame.
- No-match queries (12 per split, disjoint between dev and test) were each verified by inspecting the corpus-wide top frames from all three models (`datasets/verify_negatives.py`). Rejected candidates are listed under `excluded`.
- Public copies contain aggregate results. Obtain the dataset annotations directly from the upstream QVHighlights project and generate the local manifests with the provided scripts. Media and reference images stay in `D:\VisionVault\datasets\qvh` and are not redistributed.

Rebuild:

```powershell
python benchmarks/datasets/build_qvh_subset.py --root D:/VisionVault/datasets/qvh
python benchmarks/datasets/add_image_and_negative_queries.py
```

## Experiments

| ID | Command | Output |
|---|---|---|
| B01 original | `baseline` env: `python benchmarks/experiments/b01_baseline.py --corpus benchmarks/datasets/qvh_subset.json --split dev --run-dir D:/VisionVault/runs/b01_dev`, then `eval_b01.py` | `reports/B01_<split>.json` |
| decode/sample once | `python benchmarks/vvbench.py extract --corpus ... --split dev` | frame cache + `arms_dev.json` |
| embed | `python benchmarks/vvbench.py embed --corpus ... --split dev --model <key>` | embeddings + throughput/VRAM |
| B02/B03/B04/B05/B07 | `python benchmarks/vvbench.py eval --models ... --arms ... --name <ID> [--b07]` | `D:/VisionVault/bench/results/<ID>_<split>.json` |
| thresholds | `python benchmarks/vvbench.py tune --result <dev result> --arm <arm>` (dev only) | `reports/thresholds_dev.json` |
| B06 | `python benchmarks/vvbench.py batch --model <key>` | `B06_<model>.json` |
| B06b preprocess retrieval | `python benchmarks/experiments/b06_gpu_preprocess_eval.py`, then `eval --models siglip2-base-p16-224,siglip2-base-p16-224@gpu` | `b06_preprocess_dev.json` |
| negatives | `python benchmarks/datasets/verify_negatives.py --split <s>` (inspect sheets), then `--record verdicts.json` | `negative_verdicts_*.json` |
| B10 frozen model comparison (test) | `eval --split test --arms fixed1+dedup --modes rank,tuned --gap 3 --margin 0.02` (SigLIP 2) / `--margin 0.08` (CLIP family), merged into `b10_models_test.json` | `results/b10_models_test.json` |
| B09 final | `python benchmarks/experiments/b09_final.py --split test` (runs the real application pipeline) | `reports/B09_test.json` |
| summary | `python benchmarks/make_summary.py` | `reports/summary.json` (shown on the Analytics page), `reports/REPORT.md` |

## Matching rules

- **Segment level:** greedy one-to-one matching in rank order at tIoU ≥ 0.3, 0.5 and 0.7. Repeated hits on the same window count once.
- **Video level:** the ranked unique video IDs.
- **Frame level:** a hit is relevant when its timestamp falls inside a labeled window of the same video.
- **mAP:** mAP@50.
- **False Match Rate:** share of verified negatives that return ≥ 1 accepted result.
- **Positive rejection rate:** share of positives that return nothing.
