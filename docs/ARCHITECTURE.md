# Vision Vault v2 Architecture

Vision Vault is a modular monolith: one Python process serves the API and the built UI on `127.0.0.1`. A single background worker thread indexes videos. Search runs concurrently and shares the loaded model.

```text
React + TypeScript + Tailwind (frontend/)          Library | Search | Explorer | Analytics
                     │  fetch /api/*  (same origin, loopback)
FastAPI  (backend/vision_vault/api/app.py)
  ├─ VaultService (service.py): library, jobs, search, safe file handling
  │     ├─ indexing worker thread (bounded: one job at a time)
  │     └─ ModelRuntime (models/registry.py): loads each model once, GPU inference lock
  ├─ Indexing engine (indexing/pipeline.py)
  │     PyAV decode (PTS) → sampler (fixed 1 s default | hybrid change-aware) → pHash dedup
  │     → batched encode (SigLIP 2 default, fp16 CUDA, on-GPU preprocessing) → stage → publish
  ├─ Retrieval engine (retrieval/search.py, grouping.py)
  │     encode text/image → cosine kNN over active generations → per-mode threshold → hysteresis temporal grouping
  └─ Storage
        SQLite (storage/db.py): videos, index generations, jobs, search log
        ChromaDB (storage/vectors.py): one collection per model; hnsw:space=cosine
        files: uploads/<video_id>/source.ext, thumbs/<video_id>/<generation>/<n>.jpg (320 px)

Benchmark harness (benchmarks/vvbench.py, experiments/) → reports/*.json → /api/benchmarks → Analytics
```

## Key invariants and where they are enforced

| Concern | Mechanism |
|---|---|
| Stable identity | `video_id = "vid_" + sha256(content)[:16]`. Duplicate content maps to the same ID, and duplicate filenames don't collide (`service.register_file`). |
| Accurate timestamps | PyAV `frame.pts * time_base` in float seconds. Fixed sampling runs on the PTS grid, so it is correct on VFR video (`video/decode.py`, `video/sampling.py`). |
| No stale or partial results | Vectors are staged in memory and written only after the whole video is embedded. The write is verified by count, then the generation is published atomically in SQLite. Search filters on the *active* generation IDs, and superseded generations are deleted afterwards (`indexing/pipeline.py`, `storage/db.py`). |
| Failure safety | A failed or cancelled re-index deletes only its own generation, so the previous one stays searchable. Restart recovery marks interrupted jobs and generations as failed (`db.recover_interrupted`). |
| Embedding compatibility | One Chroma collection per model key and schema version. Every generation records the model ID, dimension, precision, preprocessing, normalization, metric and sampling config. |
| Score semantics | L2-normalized embeddings with an explicit cosine metric. The score is the raw cosine similarity, and the API and UI label it "not a probability". Acceptance thresholds are per model and tuned on dev only. |
| Temporal segments | Hysteresis: a segment needs ≥1 frame ≥ threshold and may extend through frames ≥ threshold − `extend_margin` (per model). Frame hits per video are merged when gaps are ≤ `group_gap_s` (3 s), using each record's dedup coverage interval, padded and clipped to the duration. Segments are ranked by best score with deterministic tie-breaks. |
| Safe file access | Uploads are streamed to a temp file with size limits, decoded before registration, and stored under app-generated names. Media and thumbnails are served only by validated IDs with path containment checks. Delete removes only app-owned files under `uploads/<video_id>`. Server paths are never exposed. |
| Local only | The server refuses non-loopback binds. `start.ps1` sets `HF_HUB_OFFLINE=1`, so inference after setup makes no network calls. |

## Data flow for one indexing job

1. `POST /api/videos` streams the upload to `uploads/_incoming/<uuid>`, probes it with PyAV (it must decode), fingerprints it, and moves it to `uploads/<video_id>/source.ext`.
2. The job is queued. The worker decodes the video, the sampler selects frames, and pHash dedup either skips a near-duplicate (extending the previous record's `t_end`) or keeps the frame.
3. Batches of 32 frames are encoded on the GPU. A 320 px thumbnail is written per vector, and the write is checked.
4. The generation is added to Chroma, the count is verified, and the generation is published. The old generation is then removed.
5. Job progress (by presentation time / duration) is persisted to SQLite and polled by the UI.

## Not in scope (by design)

Face recognition, identity or person tracking, live cameras, cloud inference, multi-user authentication, and LAN exposure. Temporal grouping is not action understanding.
