# Vision Vault v2.0 — Project Specification

**Version:** 1.0 planning baseline\
**Date:** 2026-12-11\
**Status:** Agreed product direction; technical choices provisional until tested\
**Repository:** https://github.com/AmrAboelhassan/vision-vault\
**Context:** Computer Vision course; team of 4–6; instructor accepted the idea as reported by owner. Paper is explicitly out of scope.

## 1. Product definition

Vision Vault is a local multimodal video retrieval system. A user registers or uploads videos, indexes their visual content once, then searches a video library with text or a reference image. The application returns ranked visual matches, their source videos and approximate time intervals, and allows direct playback at those intervals. Its core value is faster visual review without repeatedly processing all video frames for each query.

Use the term video corpus moment retrieval (VCMR) as the target problem formulation, not a claim that the current system already solves arbitrary video grounding. The initial release focuses on objects, colors, visual attributes and scenes. Action/sequence understanding is experimental.

## 2. Verified starting point and gaps

Source: the supplied `Computer Vision task.zip` snapshot and the published repository reviewed earlier. The current core is `indexer.py`, `searcher.py`, `app.py`, `requirements.txt` and `README.md`. The snapshot contains legacy experiments and three short mall videos; they are not an annotated dataset and may only be used if authorized.

- `indexer.py`: OpenCV decoding, fixed sampling (2 s by default), CLIP `openai/clip-vit-base-patch32`, normalized image embeddings, one-frame inference, JPEG storage and persistent ChromaDB collection `video_vault`.
- `searcher.py`: normalized text embeddings, vector retrieval (CLI default top-k 100), second CLIP pass against five fixed distractor labels, threshold 0.80, image export. This softmax is not calibrated confidence; rankings are not explicitly sorted by verification score.
- `app.py`: local Streamlit interface with upload/local path, indexing progress, search and result cards. UI default top-k 50 and threshold 0.80; cached model resource. It is an existing prototype, not the intended final UI.
- `fast_multi_indexer.py` and other local experiments contain earlier batch, GPU and multi-source processing ideas. They are not the current engine and their correctness must be verified independently.
- Dependencies currently pin PyTorch CUDA 12.1 wheels, ChromaDB 0.6.3, OpenCV 4.11.0.86, Transformers 4.48.3 and Streamlit 1.41.1. Reassess compatibility before changing them.

Known gaps: filename-based ID collisions; integer-second timestamps; stale records after re-indexing; possible upload-name collisions; implicit distance metric; uncalibrated verification score; repeated image inference during search; no explicit model/index compatibility contract; no comprehensive automated tests or measured benchmark. The broad `test*.py` ignore rule can hide real tests. Local GPU, databases and model inference have not been verified in this planning work.

## 3. Feature scope

| ID | Required release feature | Acceptance behavior |
|---|---|---|
| F01 | Video library and multi-video ingestion | Register multiple authorized videos, inspect metadata and indexing status, re-index and remove registered data safely. |
| F02 | Text-to-video search | Ranked matches across selected indexed videos for natural-language visual descriptions. |
| F03 | Image-to-video search | Reference image produces visually relevant matches in the same compatible embedding space; no biometric search. |
| F04 | Smart sampling | Implement and evaluate a periodic + visual-change strategy against fixed sampling; retain the measured winner as default. |
| F05 | Batch indexing | Bounded batch inference on supported hardware, with safe CPU fallback. |
| F06 | Semantic ranking | Explicit metric, sorted relevance, configurable calibrated-on-dev acceptance threshold, no-match behavior. |
| F07 | Temporal segment retrieval | Group related matches within each video, preserve real timestamps and avoid merging across unrelated gaps; disclose approximate boundaries. |
| F08 | Playback and timeline | Click a result to seek to the matching source interval; show matching ranges and source attribution. |
| F09 | Filters and analytics | Video/time/relevance filters; real indexing progress, timings, frame counts and measured benchmark results. |
| F10 | Local deployment | Documented reproducible startup, local inference after setup, demo with new authorized video. |

Optional only after required gates: native video embeddings and action search, Arabic queries, object localization. Do not imply support without testing. Live camera processing and audio/transcript retrieval are deferred. Face recognition, identity matching, automated surveillance decisions, chatbot/agents, cloud inference and a paper are excluded.

## 4. Target architecture

A modular monolith on one machine, with logically separated modules. Avoid multi-service orchestration unless a measured need arises.

```text
React + TypeScript UI (Library / Search / Explorer / Analytics)
                         |
                     FastAPI
                         |
         Library / indexing jobs / search / media APIs
                 |                       |
           Indexing engine          Retrieval engine
      decode -> sample -> dedup   text/image -> encode
          -> batch -> persist     -> retrieve -> rank -> group
                 |                       |
                 Shared model runtime / adapter
                         |
          ChromaDB vectors | SQLite metadata/jobs | file storage

Independent benchmark harness -> controlled data and metrics
```

### Indexing and data integrity

Use a stable `video_id` and content fingerprint; record source, duration, format and time base. Validate decoding before publication. Retain fractional source timestamps (prefer PTS where appropriate). Stage indexing results and publish only a complete, compatible index generation; keep the prior valid generation on failure. Use bounded batches and report progress and errors. Delete/re-index operations must update both metadata and vectors consistently; do not delete original source media unless explicitly requested.

### Retrieval

Use one compatible embedding space per search mode/index. Normalize embeddings where specified by the model, choose the metric explicitly, rank consistently, support no-match and deduplicate/group adjacent hits. Store score semantics and distinguish raw similarity from any learned or calibrated relevance estimate. Retain evidence linking every result to original video, timestamp and index version. Never silently mix model revisions or dimensions.

### UI and operations

Four pages: Video Library, Visual Search, Video Explorer and Analytics. Keep progress, failures, empty states, current index configuration and results visible. Use HTML5 video with supported codecs and bounded range serving or local compatible transcodes. Use a local bounded job worker; do not block all request handling during long indexing. Single-user loopback is the release baseline; no login system needed for that boundary. LAN access requires separate authorization and access controls.

## 5. Technology decisions

| Technology | Status / reason |
|---|---|
| Python, PyTorch, OpenCV | Retain existing CV foundation. |
| CLIP ViT-B/32 | Frozen baseline, not necessarily final model. |
| OpenCLIP ViT-B/32 alternative weights; SigLIP 2 Base | Primary model challengers; select exact checkpoints/revisions before testing. |
| Qwen3-VL-Embedding-2B; WeMM-Embedding-2B | Optional native-video experiments only after hardware/license checks. |
| FFmpeg; PySceneDetect; PyAV | FFmpeg and PySceneDetect planned; PyAV candidate for reliable PTS access. Verify builds/licenses and actual need. |
| Frame differencing; color histograms; perceptual hashing | Candidate classical CV methods with a clear sampling/dedup role; measure benefit. |
| ChromaDB | Retain initially with explicit metric and isolated compatible collections. NumPy exact search is an evaluation reference; FAISS optional. |
| SQLite | Planned metadata/job store, simple local persistence. |
| FastAPI; React + TypeScript; Tailwind | Proposed product stack. Keep Streamlit as baseline until replacement verified. |
| Pytest; Playwright | Planned test stack. |
| Native Windows; Docker | Windows first; Docker target if validated on intended CPU/GPU environment. LAN deferred. |

External reference projects (patterns, not adopted dependencies): [vitrivr](https://github.com/vitrivr), [MomentSearch](https://github.com/traversaal-ai/momentsearch), [SentrySearch](https://github.com/ssrajadh/sentrysearch), [FrameScout](https://github.com/bobgsning/FrameScout), [Lighthouse](https://github.com/line/lighthouse), [FiftyOne](https://github.com/voxel51/fiftyone). Verify current availability, license and actual implementation before borrowing code. Lighthouse and video rerankers are optional temporal-localization candidates.

## 6. Proposed repository layout

Use a staged migration, not an immediate bulk rewrite.

```text
AGENTS.md
PROJECT_SPEC.md
IMPLEMENTATION_ROADMAP.md
BENCHMARK_PLAN.md
backend/  (api, core, models, indexing, retrieval, video, storage, workers)
frontend/
benchmarks/  (datasets, experiments, metrics, reports)
tests/
configs/
scripts/
docs/
legacy/  (only reviewed source safe to retain)
assets/
README.md
pyproject.toml  (when packaging is migrated)
Dockerfile, compose.yaml  (when deployment is validated)
```

Private videos, model caches, embeddings, temporary jobs and database files are not tracked. Do not relocate or commit ignored legacy files without checking for private paths/data and owner approval.

## 7. Release acceptance and open decisions

Required: all F01–F10 behavior verified; held-out evaluation on authorized media; reproducible model comparison; baseline/final performance report; integrity and error handling tests; polished local UI and a reproducible demo; documented limitations. Numeric quality gates must be set after baseline measurement, not fabricated now.

Open: actual course syllabus topics, deadline/team division, hardware/VRAM and runtime compatibility, public dataset availability and rights, exact model revisions, sampling/threshold/segment settings, final codec/storage decisions and Docker compatibility. The user approved the direction, not measured results or every candidate dependency. See `BENCHMARK_PLAN.md` and `IMPLEMENTATION_ROADMAP.md`.
