# Vision Vault v2 — Benchmark Report

_Generated 2026-12-13 00:30 UTC by `benchmarks/make_summary.py` from harness outputs._

Corpus: QVHighlights subset (51 dev / 70 test videos, 92 / 105 queries, split by YouTube source)

- Scores are cosine similarities between L2-normalised embeddings, not probabilities.
- All tuning (model choice, thresholds, sampling, grouping) used the dev split only; test numbers come from one run of the frozen configuration.
- Hardware: RTX 3060 Laptop 6 GB, i7-12700H, Windows 11, PyTorch 2.5.1+cu121.
- QVHighlights annotations: CC BY-NC-SA 4.0 (research/educational use).

## Original system vs. Vision Vault v2 (test split)

Original = unmodified indexer.py/searcher.py (CLIP, 2 s sampling, 0.80 distractor-softmax gate, one frame per hit scored as [t-1 s, t+1 s]). Final = the application pipeline (VaultService) with the frozen configuration. Text queries.

| Metric | Original (B01) | Vision Vault v2 (B09) |
|---|---|---|
| Segment Hit@5 (tIoU≥0.5) | 0.014 | 0.507 |
| Segment mAP (tIoU≥0.5) | 0.002 | 0.402 |
| Mean best tIoU@10 | 0.070 | 0.481 |
| Video Hit@1 | 0.535 | 0.718 |
| Frame Hit@1 | 0.422 | 0.634 |
| False-match rate (no-match queries) | 1.000 | 0.000 |
| Positive rejection rate | 0.000 | 0.042 |
| Indexing time (s) | 173.4 | 106.8 |
| Indexing speed (× real time) | 60.4 | 98.1 |
| Search latency p50 (ms) | 3,311.2 | 116.9 |
| Search latency p95 (ms) | 4,627.8 | 140.6 |
| Peak VRAM, indexing (MB) | 313 | 886 |
| Stored embeddings | 5,317 | 9,113 |

## Vision model comparison (test split)

Same frames (fixed1+dedup), same queries, cosine metric, temporal grouping (gap 3 s). Quality columns: rank mode (no threshold). FMR/PRR: dev-tuned thresholds. Throughput/VRAM: native preprocessing, batch 32, fp16, measured on dev.

| Model | Seg Hit@5 (tIoU≥0.5) | Seg mAP (tIoU≥0.5) | Video Hit@1 | Frame Hit@1 | Image Seg Hit@5 | False-match rate | Positive rejection | Frames/s | Text enc. p50 ms | Peak VRAM MB |
|---|---|---|---|---|---|---|---|---|---|---|
| CLIP ViT-B/32 (original) | 0.563 | 0.393 | 0.549 | 0.408 | 0.400 | 0.200 | 0.141 | 169.8 | 6.5 | 625 |
| OpenCLIP ViT-B/32 LAION-2B | 0.563 | 0.404 | 0.648 | 0.507 | 0.333 | 0.200 | 0.056 | 257.7 | 8.5 | 584 |
| SigLIP 2 Base/16-224 | 0.592 | 0.447 | 0.747 | 0.662 | 0.467 | 0.000 | 0.042 | 177.7 | 5.6 | 1,807 |

## Sampling strategies (dev split)

SigLIP 2, dev split (51 videos, 2.1 h), text queries. hybrid = periodic floor + HSV-histogram / frame-difference change detection.

| Sampling arm | Embedded frames | Frames / video-hour | Seg Hit@5 (rank) | Seg mAP (rank) | Video Hit@1 | Seg Hit@5 (tuned) | False-match rate |
|---|---|---|---|---|---|---|---|
| fixed0.5 | 15,165 | 7,200 | 0.673 | 0.547 | 0.827 | 0.654 | 0.000 |
| fixed1 | 7,584 | 3,601 | 0.635 | 0.518 | 0.846 | 0.635 | 0.000 |
| fixed2 | 3,794 | 1,801 | 0.654 | 0.513 | 0.865 | 0.500 | 0.000 |
| fixed5 | 1,518 | 721 | 0.000 | 0.000 | 0.808 | 0.000 | 0.000 |
| hybrid2 | 9,809 | 4,657 | 0.577 | 0.466 | 0.846 | 0.635 | 0.083 |
| hybrid4 | 9,213 | 4,374 | 0.481 | 0.359 | 0.846 | 0.481 | 0.083 |
| hybrid2-t25 | 10,833 | 5,143 | 0.635 | 0.480 | 0.846 | 0.635 | 0.083 |

## Near-duplicate removal (64-bit pHash, Hamming ≤ 4) (dev split)

Dedup keeps one frame per run of near-identical frames and extends its time coverage, so timestamps of removed frames stay recoverable (max span 4 s).

| Sampling arm | Embedded frames | Frames / video-hour | Seg Hit@5 (rank) | Seg mAP (rank) | Video Hit@1 | Seg Hit@5 (tuned) | False-match rate |
|---|---|---|---|---|---|---|---|
| fixed0.5 | 15,165 | 7,200 | 0.673 | 0.547 | 0.827 | 0.654 | 0.000 |
| fixed1 | 7,584 | 3,601 | 0.635 | 0.518 | 0.846 | 0.635 | 0.000 |
| hybrid2 | 9,809 | 4,657 | 0.577 | 0.466 | 0.846 | 0.635 | 0.083 |
| fixed0.5+dedup | 11,682 | 5,546 | 0.615 | 0.499 | 0.808 | 0.654 | 0.000 |
| fixed1+dedup (default) | 6,500 | 3,086 | 0.615 | 0.509 | 0.846 | 0.635 | 0.000 |
| hybrid2+dedup | 9,291 | 4,411 | 0.577 | 0.466 | 0.846 | 0.635 | 0.083 |

## Batch size and preprocessing (dev split)

SigLIP 2, 1,024 decoded frames in memory, fp16, median of 3 runs (JPEG decode excluded). Reference = native preprocessing at batch 1. Retrieval with GPU preprocessing on dev (fixed1+dedup): Seg Hit@5 0.635 vs 0.615 native.

| Preprocess | Batch | Frames/s | Peak VRAM MB | Mean cos vs ref | Min cos vs ref |
|---|---|---|---|---|---|
| native | 1 | 107.3 | 763 | 1.0000 | 1.0000 |
| native | 8 | 173.4 | 789 | 1.0000 | 0.9999 |
| native | 16 | 143.2 | 818 | 1.0000 | 0.9999 |
| native | 32 | 120.4 | 877 | 1.0000 | 1.0000 |
| native | 64 | 129.6 | 997 | 1.0000 | 1.0000 |
| gpu | 1 | 139.0 | 763 | 0.9989 | 0.9825 |
| gpu | 8 | 287.8 | 789 | 0.9989 | 0.9828 |
| gpu | 16 | 312.0 | 818 | 0.9989 | 0.9833 |
| gpu | 32 | 329.8 | 877 | 0.9989 | 0.9826 |
| gpu | 64 | 334.4 | 997 | 0.9989 | 0.9826 |

## Temporal grouping (dev split)

Dev-tuned thresholds, gap 3 s, hysteresis margin 0.02 for both models (fixed1+dedup frames). Same frames and scores; only segment construction differs.

| Model | Segment construction | Seg Hit@5 (tIoU≥0.5) | Seg mAP | Mean best tIoU@10 |
|---|---|---|---|---|
| CLIP ViT-B/32 (original) | fixed ±1 s window | 0.019 | 0.003 | 0.030 |
| CLIP ViT-B/32 (original) | temporal grouping + hysteresis | 0.385 | 0.263 | 0.319 |
| SigLIP 2 Base/16-224 | fixed ±1 s window | 0.019 | 0.004 | 0.036 |
| SigLIP 2 Base/16-224 | temporal grouping + hysteresis | 0.635 | 0.527 | 0.510 |

## Quality by query category (test split)

Categories with few queries are indicative only.

| Category | Queries | Seg Hit@5 | Video Hit@1 | False-match rate |
|---|---|---|---|---|
| action | 21 | 0.524 | 0.619 | – |
| color_attribute | 12 | 0.500 | 0.833 | – |
| image_query | 24 | 0.533 | 0.867 | 0.111 |
| no_match | 10 | – | – | 0.000 |
| object | 21 | 0.381 | 0.667 | – |
| scene | 10 | 0.600 | 0.700 | – |
| spatial_relationship | 7 | 0.714 | 1.000 | – |
