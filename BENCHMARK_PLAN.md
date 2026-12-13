# Vision Vault v2.0 — Benchmark Plan

**Version:** 1.0 | **Date:** 2026-12-11\
**Status:** Experimental design only. No measured results or final model selection.\
**Purpose:** Demonstrate course-project quality and select practical local CV methods, not prepare a paper.

## 1. Questions to answer

- Does corrected ranking improve over the original CLIP pipeline?
- Which feasible model provides the best retrieval quality for the target hardware?
- Can smart sampling, deduplication and batching improve cost/performance without unacceptable missed matches?
- Can temporal grouping recover useful intervals, and does a native-video model offer enough additional value?

## 2. Data plan and rights

| Corpus | Planned role and size |
|---|---|
| [QVHighlights](https://github.com/jayleicn/moment_detr) | Primary public candidate: 50–100 available authorized clips with temporal annotations. Verify actual media availability, licenses and allowed redistribution first. |
| Vision Vault custom corpus | Target 24 authorized short videos with exhaustively annotated matches across the library. |
| Existing mall clips | Three short local videos from the supplied snapshot: smoke tests only, if permission is established. No existing ground truth. |
| [MSR-VTT](https://www.microsoft.com/en-us/research/publication/msr-vtt-a-large-video-description-dataset-for-bridging-video-and-language/) | Backup for video-level retrieval if needed; not an additional mandatory corpus. |

If public media cannot be acquired legally/reliably, use a documented authorized custom evaluation corpus instead. Do not silently drop difficult examples or download private footage. Keep media and derived frames outside Git; version manifests and safe annotations only where redistribution is permitted.

Custom video coverage: approximately four videos each for indoor objects, outdoor scenes, colors/attributes, actions, low light and visually similar hard negatives. Use non-identifying content and avoid biometric or cross-camera identity queries.

### Query distribution (custom target: 100)

| Type | Count |
|---|---:|
| Objects | 20 |
| Colors and attributes | 15 |
| Scenes | 15 |
| Spatial relationships | 10 |
| Actions | 10 |
| Reference image queries | 10 |
| No-match queries | 20 |

Targets may be adjusted before freezing for feasibility. Include short events, similar but incorrect colors/objects, different viewpoints, motion blur and long gaps between appearances. Reference images must not be exact copies of indexed frames. Action queries remain a diagnostic slice unless native temporal understanding becomes a required feature.

### Split and annotation rules

- Split by source video (and near-duplicate group) before tuning, not by random frames. Proposed custom split: 12 development and 12 held-out videos, balanced where feasible; freeze actual split and queries before testing. Search only within the declared split corpus. Verify negatives against that entire corpus.
- Use development data for model choices, sampling, threshold selection, gap settings and experiments. Hold out test videos and labels until final configuration is frozen. Any post-test tuning requires a new independent evaluation set or disclosure that the test is no longer held out.
- Annotate all relevant time windows for each custom query across its declared corpus. Use two reviewers for ambiguous cases where feasible; reconcile boundaries/labels before evaluation. Record ambiguous or excluded cases and reasons.
- QVHighlights provides per-query, per-video relevant windows, not exhaustive relevance judgments across a video library. Evaluate temporal localization in the annotated video, separately from custom corpus-wide retrieval. Do not treat other unannotated public videos as verified negatives. Keep public development and held-out groups disjoint, and report actual available subset and potential pretrained-data overlap as limitations.

### Manifest and ground truth

Example schema (illustrative, not actual labeled data):

```json
{
  "query_id": "VV-Q001",
  "split": "dev",
  "query_type": "text",
  "query": "A red backpack on a chair",
  "category": "spatial_relationship",
  "expected_matches": [
    {"video_id": "VV-003", "start_seconds": 12.5, "end_seconds": 19.0},
    {"video_id": "VV-011", "start_seconds": 4.0, "end_seconds": 8.5}
  ]
}
```

A no-match query uses `expected_matches: []`. An image query references an authorized `reference_image_id` instead of text. Each video manifest entry records stable ID, source/rights status, relative local media reference, content hash, duration and split. Validate bounds, nonempty intervals, unique IDs, references, split isolation and availability before a run. Store public dataset provenance and original annotation IDs.

## 3. Frozen baseline and model arms

Original baseline: `indexer.py`, `searcher.py`, `app.py` as supplied; CLIP `openai/clip-vit-base-patch32`, fixed 2-second sampling, normalized image/text vectors, original Chroma collection defaults and verification threshold 0.80. CLI top-k 100 and UI top-k 50 differ. Prefer CLI default as the canonical B01 arm; separately label any UI run. Record actual model revision, dependency versions and commit. Do not fix the original algorithm and call it B01.

Primary model comparison: original CLIP ViT-B/32; OpenCLIP ViT-B/32 with explicitly chosen alternative training weights; SigLIP 2 Base with explicitly chosen checkpoint. Select exact revisions and native preprocessing before running. Optional: Qwen3-VL-Embedding-2B and WeMM-Embedding-2B, subject to compatibility, license and memory preflight. Different models get separate indexes. Use comparable candidate budgets and tune model-specific acceptance thresholds only on development data.

## 4. Experiment matrix

| ID | Arms | Controls and evidence |
|---|---|---|
| B01 | Original unmodified baseline | Preserve defaults; record raw candidates, accepted results and original export behavior. Any instrumentation must not change decisions. |
| B02 | Original CLIP vs explicit cosine ranking and corrected filtering | Same frames, model and data; isolate metric/score changes where possible; report impact of removing fixed-distractor verification. |
| B03 | CLIP vs OpenCLIP vs SigLIP 2 | Same sampling/query set, device and candidate budget; native preprocessing per model; development quality, latency, memory. |
| B04 | Fixed intervals (0.5/1/2/5 s) vs hybrid periodic+visual-change sampling | Same selected model and retrieval settings; compare equal frame-budget or quality/cost trade-off, not only raw frame count. Measure short-event coverage. |
| B05 | Dedup off vs conservative dedup on | Same sampling; report removed embeddings, temporal coverage and missed events. Preserve timestamp associations. |
| B06 | Single inference vs bounded batches (e.g. 8/16/32 if feasible) | Same selected frames/model/precision, warm runtime; compare throughput, total duration, peak memory and output consistency. |
| B07 | Frame hits vs temporal grouping | Same scores and candidate set. Convert frame hits to a predeclared fixed-duration interval baseline for tIoU, label the conversion, then compare grouped segments. |
| B08 | Frame-based vs native video embeddings / optional temporal reranking | Optional; separate hardware preflight, fixed eligible data and resource budget. Report temporal/action slice and failures. |
| B09 | Original vs frozen final full pipeline | Held-out only, same eligible corpus and query IDs. Report text and image support separately; baseline unsupported features marked N/A. |

Do not combine uncontrolled improvements in individual ablations. B09 intentionally compares the entire final system. B01 can be re-run on the held-out corpus using its frozen settings at final evaluation; no test-guided changes. Record skipped or failed arms, not fabricated values.

## 5. Metric definitions

Evaluate frame, video and segment results separately when relevant. Never compare incompatible units as if equivalent.

| Metric | Definition |
|---|---|
| Precision@5 | Number of relevant ranked results in first five divided by five; missing slots count as non-relevant. Report on positive queries. |
| Recall@10 | Number of distinct matched ground-truth items in top ten divided by total labeled relevant items. Positive queries only. |
| Hit Rate@5 | Fraction of positive queries with at least one correct result in first five. |
| mAP | Mean AP over positive queries with exhaustive labels. AP averages precision at ranks of correctly matched relevant items, dividing by number of relevant ground-truth items. Declare ranked list cutoff; use mAP@K when truncated. |
| Temporal IoU | Intersection duration / union duration of predicted and ground-truth intervals for same video; zero if disjoint or wrong video. |
| Temporal retrieval | Report Hit/Recall@K at tIoU >= 0.3, 0.5 and 0.7, with explicit one-to-one matching for segment-level metrics. Report mean best tIoU (missing matches = 0). |
| False Match Rate | Fraction of annotated no-match queries returning at least one accepted result; also report positive-query rejection rate to detect overly conservative thresholds. |
| Indexing performance | End-to-end wall time, processed frames, unique vectors, frames/sec, video-duration/elapsed-time ratio. |
| Search latency | Warm query-to-result time (p50/p95); cold model startup separately. Include retrieval/ranking/grouping and exclude playback unless measured separately. |
| Resource usage | Peak VRAM, peak process RAM if measurable, on-disk generated storage, index size and model cache separately. |

For segment ranking, a predicted item can match at most one previously unmatched labeled interval in rank order at a declared tIoU threshold; repeated hits do not inflate recall or AP. For frame metrics, define relevant sampled frames using annotated interval membership at their true timestamp and report sampling coverage separately. Use consistent units and per-query denominators. Report negative-query metrics only for verified negatives. Avoid interpreting raw embedding similarity or distractor softmax as calibrated confidence.

## 6. Reproducibility and hardware protocol

Record run ID, UTC date, Git commit and dirty state, corpus/annotation hash, split, model/checkpoint/revision, preprocessing, precision, normalization, vector dimensions, metric, sampling and dedup settings, batch size, threshold, top-k, grouping rules, software/hardware, device, cache state and seed where relevant. Use the same machine and settings for comparisons unless intentionally varied. Preflight device memory and storage; no large downloads without owner approval. Never write to the user's original index.

Use a warm-up before timing, synchronize GPU where appropriate, run at least three timed repetitions when feasible, record median and range; disclose fewer repetitions. Record search p50/p95 over the declared query set. Separate decode, embed, persistence and search timings when possible. Report end-to-end time as well. Capture OOM, corrupt files, unsupported codecs, failures and skips with their reasons. Do not substitute theoretical speedups for measured performance.

## 7. Selection and gates

Before tuning, agree numeric quality/resource gates after B01 establishes feasibility. Prioritize correctness and no-match behavior over a faster system that misses important events. Choose the simplest eligible model/configuration that meets those gates on development data; if none meets them, record a blocker and seek approval for a revised scope or target. Compare hybrid sampling at similar budget or report a Pareto trade-off. Batching must not materially change output quality beyond a declared tolerance. Freeze the final configuration before B09 and do not cherry-pick results.

## 8. Expected outputs

```text
benchmarks/
  datasets/       # safe manifests and annotations, not private media
  experiments/    # executable run configs and harness
  metrics/        # metric implementations and tests
  reports/        # reviewed summaries; generated/private outputs ignored
```

Each run must retain a configuration, environment manifest, per-query ranked results (source ID/timestamps/score/decision), raw measurements, aggregate metrics, errors/exclusions and an interpretation. Keep any sensitive raw results local. Final report: baseline vs final, comparison table per model, sampling and batching trade-offs, per-category failure analysis, resource use, unsupported features and limitations. No paper required.
