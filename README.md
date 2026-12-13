# Vision Vault v2

**Local-first semantic video search.** You describe a moment in words, or show a reference image, and Vision Vault returns ranked, playable time segments from your own videos. All of this runs on your machine.

The pipeline decodes video using presentation timestamps, samples frames, optionally removes near-duplicates with perceptual hashing, and embeds frames with SigLIP 2 by default. Cosine retrieval groups nearby frames into playable segments.

## Features

- **Video library:** upload (streamed, size-limited, decode-validated), thumbnails, metadata, indexing progress, re-index, and safe deletion.
- **Visual search:** natural-language or reference-image queries across all indexed videos.
  - Filters: videos, time range, similarity threshold, and result count.
  - Results are ranked segments with start/end times and preview frames.
  - **Ranked** is the default for text in the web UI. It searches each selected video for candidates, including weak matches.
  - **Strict** is the default for image search and existing API clients. It returns an explicit no-match when no segment reaches the threshold.
- **Video explorer:** playback with a timeline that marks the matching segments. You can jump to and loop a segment, and search within one video.
- **Analytics:** live library and search statistics, plus the measured benchmark tables (model comparison, sampling, dedup, batching, grouping, original vs v2).
- **Honest scores:** scores are raw cosine similarities, never presented as percentages or probabilities. Each model has dev-tuned acceptance thresholds, separate for text and image queries.
- **Offline inference** once the model is downloaded. The server binds only to `127.0.0.1`.

## Architecture

```text
React + TS + Tailwind UI ──/api──► FastAPI (one process, 127.0.0.1)
                                     ├─ indexing worker: PyAV decode (PTS) → fixed/adaptive sampling → optional pHash
                                     │                   → SigLIP 2 fp16 batched encode (GPU preprocessing)
                                     │                   → stage → verify → publish generation
                                     ├─ search: encode query → cosine kNN (ChromaDB) → threshold
                                     │          → hysteresis temporal grouping → ranked segments
                                     └─ SQLite (videos, generations, jobs, search log) + ChromaDB + thumbnails
```

Details are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), and the reasons for each choice are in [docs/DECISION_LOG.md](docs/DECISION_LOG.md).

| Component | Choice |
|---|---|
| Default model | `google/siglip2-base-patch16-224` at revision `75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2` (Apache-2.0). Other available adapters require their own cached weights and indexes. |
| Video decoding | PyAV (FFmpeg), with OpenCV as a fallback |
| Classical CV | Fixed-interval PTS sampling, optional HSV-histogram / frame-difference change detection, 64-bit DCT perceptual-hash dedup |
| Storage | SQLite (WAL) and ChromaDB 0.6.3 (`hnsw:space=cosine`) |
| Backend / frontend | FastAPI + Uvicorn / React 19, Vite 8, Tailwind 4 |

## Quick start (Windows)

For the Windows setup workflow, use Python 3.11 via uv and Node.js 22.12+ for the frontend. Put the runtime, build cache, models and library on a drive with sufficient free space. The verified demo environment is Windows with an RTX 4050 Laptop GPU and PyTorch 2.5.1+cu121. [Demo startup and hardware](docs/DEMO_GUIDE.md)

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
```

```powershell
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Open
```

Then open http://127.0.0.1:8765. You can also double-click `scripts\start.bat`.

- CPU-only setup and inference have not been verified. Use a separate data directory when changing the embedding preprocessing profile.
- `-Root D:\VisionVault` (the default when D: exists) holds the environment, model cache (`hf-cache`) and app data (`data`). Set `VV_DATA_DIR` to put the library elsewhere.
- Health checks: `GET /api/health` (process up) and `GET /api/ready` (model loaded). For example:

```powershell
Invoke-RestMethod http://127.0.0.1:8765/api/health
```

### Library indexing settings

Select files, choose indexing settings, then choose **Upload and index**. For an existing video, **Re-index** opens the active settings when available. The card shows its actual sampling strategy, interval, deduplication, model and frame count. Legacy metadata gaps appear as unavailable.

| Preset | Strategy | Interval | pHash deduplication |
|---|---|---:|---|
| Balanced (default) | Fixed | 1 s | On |
| High Detail | Fixed | 0.5 s | Off |
| Storage Efficient | Fixed | 5 s | On |
| Adaptive | Adaptive | 2 s maximum gap | On |

The dialog offers 0.5, 1, 2 and 5 s. The API accepts 0.5–10 s and uses `hybrid` for Adaptive. Adaptive can keep additional frames when the scene changes. Shorter intervals and turning pHash off can require more time and storage. These presets are starting points for different footage and storage budgets.

Re-indexing leaves the old generation searchable until the replacement is verified and published. Success keeps the previous vectors and thumbnails on disk. Failure leaves the previous configuration active and shows the job error. Uploading identical footage keeps its existing index. Choose **Re-index** to apply different settings to it.

`POST /api/videos/{id}/index` accepts `{"sampling":{"strategy":"fixed","interval_s":0.5,"dedup":false}}`. For `POST /api/videos`, send the same inner object as JSON text in the multipart `sampling` field. Omitting settings uses the server default.

### Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `VV_MODEL` | `siglip2-base-p16-224` | One of `siglip2-base-p16-224`, `clip-vit-b32`, `openclip-vit-b32-laion2b`. Each model has its own index. |
| `VV_DEVICE` | `auto` | `auto`, `cuda` or `cpu` |
| `VV_PREPROCESS` | `gpu` | GPU resize/normalization or `native` processor. Keep the indexing profile consistent within a library. |
| `VV_BATCH` | `32` | Frames per inference batch |
| `VV_DATA_DIR` | `<root>\data` | Library, vectors, thumbnails |
| `VV_MAX_UPLOAD_MB` | `2048` | Upload size limit |
| `VV_PRELOAD` | `1` | Load the model at startup |

### Docker (not verified)

A `Dockerfile` and `docker-compose.yml` are provided. They publish the port on `127.0.0.1` only, and the GPU needs the NVIDIA Container Toolkit. Docker was **not available on the development machine, so the container build has not been tested**. Models are downloaded into the `vv-models` volume on first run with `HF_HUB_OFFLINE=0`:

```powershell
docker compose build
```

```powershell
$env:HF_HUB_OFFLINE="0"; docker compose up
```

### CLI

```powershell
$env:PYTHONPATH="backend"; D:\VisionVault\envs\v2\Scripts\python.exe -m vision_vault index "path\to\video.mp4"
```

```powershell
$env:PYTHONPATH="backend"; D:\VisionVault\envs\v2\Scripts\python.exe -m vision_vault search "a dog running on the beach"
```

## Historical QVHighlights results

The benchmark used 121 YouTube clips (5 h), split by source video. These measurements describe the frozen QVHighlights configuration before the local Ranked Search and indexing-settings changes. Analytics displays the historical tables alongside live library counters. [QVHighlights report](benchmarks/reports/REPORT.md) · [Separate local retrieval regression](docs/RETRIEVAL_REGRESSION_REPORT.md)

Test split, text queries:

| Metric | Original v1 | Vision Vault v2 |
|---|---|---|
| Segment Hit@5 (tIoU ≥ 0.5) | 0.014 | **0.507** |
| Segment mAP (tIoU ≥ 0.5) | 0.002 | **0.402** |
| Video Hit@1 | 0.535 | **0.718** |
| False-match rate on verified no-match queries | 1.000 | **0.000** |
| Search latency p50 | 3,311 ms | **117 ms** |
| Indexing speed | 60× real time | **98×** real time |
| Peak VRAM while indexing | 313 MB | 886 MB |

In the same pipeline on the test split, SigLIP 2 beat CLIP ViT-B/32 and OpenCLIP ViT-B/32 on segment mAP (0.447 vs 0.393 / 0.404) and video Hit@1 (0.747 vs 0.549 / 0.648). It was also the only model with zero false matches at its dev-tuned threshold.

Temporal grouping matters more than any other single change. Scoring the same frames as fixed ±1 s windows gives Segment Hit@5 0.02.

Change-triggered (hybrid) sampling did not beat fixed 1 s sampling on this footage. pHash dedup cut embeddings by 14% with no loss in quality.

## Testing

```powershell
D:\VisionVault\envs\v2\Scripts\python.exe -m pytest -q
```

```powershell
cd frontend; $env:PLAYWRIGHT_BROWSERS_PATH="D:\VisionVault\pw-browsers"; npx playwright test
```

Set `VV_ROOT` to the configured runtime directory and `VV_E2E_VIDEO` to an authorized H.264 fixture, such as a short clip with an escalator. The Playwright suite starts its own backend on port 8799 with an isolated data dir. It runs the full workflow: upload → index → progress → text search → play segment → image search → filters → analytics → re-index → delete. It covers both a desktop and a mobile viewport.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Environment not found` | Run `scripts\setup.ps1` first. |
| `/api/ready` returns 503 for a while | The model is still loading (SigLIP 2 takes about 20 s on first load). |
| The model fails to load offline | The weights aren't in the cache. Run `setup.ps1` once with network access. |
| CUDA out of memory | Set `VV_BATCH=8`, or use `VV_MODEL=clip-vit-b32` (about 0.6 GB VRAM). |
| An upload is rejected (422) | The file couldn't be decoded or has an unsupported extension (`.mp4 .mov .mkv .avi .webm .m4v`). |
| No confident match | Strict Search found no segment above the cutoff. Switch to Ranked to inspect weaker candidates. |

## Privacy and scope

Vision Vault processes video locally and never uploads footage. There is no face recognition, identity matching, person tracking, or live-camera processing. Only process footage you own or have permission to use. Videos, frames, databases and model weights are excluded from Git.

## Limitations

- Retrieval works on sampled frames. Temporal grouping merges frame evidence, but it does not understand actions or temporal order.
- Thresholds are tuned on one public dataset (YouTube vlogs). Footage from other domains, such as CCTV, may need a different threshold. The UI lets you adjust it.
- Change-triggered (hybrid) sampling is implemented, but it did not beat fixed 1 s sampling on the benchmark, so it is off by default.

## Original prototype (v1)

Legacy v1 screenshots: [Overview](assets/vision-vault-studio-overview.png) · [Search](assets/vision-vault-studio-search.png) · [Indexing](assets/vision-vault-studio-indexing.png).

The original scripts (`indexer.py`, `searcher.py`, `app.py`) and `requirements.txt` remain available as the legacy prototype. The legacy data is provided separately by its owner. Their documentation is in [docs/legacy/README_v1.md](docs/legacy/README_v1.md), and their measured baseline is benchmark B01.

## License

The application is MIT-licensed. [Project license](LICENSE) · [Google SigLIP 2 model card](https://huggingface.co/google/siglip2-base-patch16-224) · [QVHighlights and Moment-DETR](https://github.com/jayleicn/moment_detr)\n\nSigLIP 2 weights and QVHighlights annotations are distributed by their respective upstream projects. This repository includes benchmark code and aggregate results.
