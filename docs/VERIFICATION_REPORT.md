# Verification Report

The [December 14 release follow-up](#release-follow-up--2026-12-14) records the current RTX 4050 verification. The sections immediately below record the December 13 historical checks on the original RTX 3060 development machine.

## Environment

| Check | Result |
|---|---|
| Git state at start | `main` @ `5184f27`, no tracked modifications |
| GPU | `nvidia-smi`: RTX 3060 Laptop, 6144 MiB, driver 581.95 |
| System Python / ffmpeg / Docker | None installed. Python 3.11.18 is provisioned by uv under `D:\VisionVault`. Docker is **not available**. |
| Disk | C: 2.4 GB free, so all heavy artifacts are on D: |

## Original system (baseline)

| Check | Result |
|---|---|
| Original CLI (`indexer.py`, `searcher.py`) on the mall clips, `baseline` env | PASS: 30 frames indexed. Search ran and returned 0 matches at the 0.80 gate. |
| Original Streamlit app | PASS: `/_stcore/health` returned 200 and the page rendered |
| Original code with `HF_HUB_OFFLINE=1` | **FAIL**: transformers 4.48.3 with `use_safetensors` queries the Hub API. B01 was therefore run online. |
| B01 dev / test (unmodified scripts, isolated run dirs) | PASS. See `benchmarks/reports/B01_{dev,test}.json` |
| Legacy files untouched | `git diff` shows no change to any tracked legacy file. `security_db/`, `db_images/`, `search_results/` and `rtx_search_results/` are untouched. Mall clip SHA-256 prefixes at the end: `70484cc29c00…`, `d7c077b1a84e…`, `42f51b25f39e…` |

## Automated tests

| Suite | Command | Result |
|---|---|---|
| Python unit + integration (models, normalization, scoring, sampling, dedup, timestamps, grouping and hysteresis, GPU preprocessing, lifecycle, index consistency, search, negatives, file validation, API, jobs, errors) | `D:\VisionVault\envs\v2\Scripts\python.exe -m pytest -q` | **42 passed** |
| Frontend type-check and build | `npx tsc -b && npx vite build` | PASS |
| Playwright e2e against the real backend and SigLIP 2 model, isolated data dir. Flow: upload → index → progress → text search → no-match → play segment → timeline seek → image search with video and time filters → analytics → re-index → delete | `npx playwright test` | **2 passed** (full workflow plus phone-viewport layout) |

Earlier e2e runs found two issues, both fixed and re-run:
- A selector hit a hidden responsive duplicate. Fixed in the test.
- Chart colors were missing from the built CSS. Tailwind drops unused theme variables, so they were moved to `:root`.

Screenshots were inspected visually: Library, Search, Explorer, Analytics, and mobile.

## Benchmarks

All results come from the harness outputs. The protocol is in `benchmarks/README.md` and the tables are in `benchmarks/reports/REPORT.md`.

| Experiment | Output |
|---|---|
| B03 model comparison (dev, tuning) | `D:/VisionVault/bench/results/b03_rank_dev.json` |
| B10 model comparison (test, frozen) | `D:/VisionVault/bench/results/b10_models_test.json` |
| B04/B05 sampling and dedup (dev) | `b04_sampling_dev.json` |
| B06 batch size and preprocessing (dev) | `B06_siglip2-base-p16-224.json`, `b06_preprocess_dev.json` |
| B07 grouping (dev) | `b07_grouping_dev.json` |
| B09 final application pipeline (test, offline) | `benchmarks/reports/B09_test.json` |

Headline results (test split, text queries) for B09 vs the original B01:

| Metric | B09 | B01 |
|---|---|---|
| Segment Hit@5 at tIoU 0.5 | 0.507 | 0.014 |
| Video Hit@1 | 0.718 | 0.535 |
| False-match rate on verified no-match queries | 0.000 | 1.000 |
| Search p50 | 117 ms | 3,311 ms |
| Indexing speed | 98× real time | 60× |

## Deployment

| Check | Result |
|---|---|
| `scripts\start.ps1` (native, default settings) | PASS: `/api/ready` returned 200 after about 10 s (SigLIP 2 loaded). `/api/health` returned `{"status":"ok"}` and `/` served the UI. |
| Bind address | PASS: `netstat` shows `127.0.0.1:8765` only. `serve --host 0.0.0.0` is refused (exit 2). |
| Offline inference | PASS: B09, the e2e test and `start.ps1` all ran with `HF_HUB_OFFLINE=1`. The CLIP offline-load defect was fixed; offline embeddings are identical to the online load (cosine 1.0). |
| `scripts\setup.ps1` from scratch | **Not re-run end to end.** Its steps (uv, venv, `requirements-v2.txt`, npm build, model download) were each executed manually during development. |
| Docker (`Dockerfile`, `docker-compose.yml`) | **NOT VERIFIED**: Docker is not installed on this machine. |
| CPU-only inference | **Not verified end to end.** The pytest suite runs on CPU with a fake encoder. Real models were only exercised on CUDA. |
## Release follow-up · 2026-12-14

**Ready for the verified local CUDA demo and integration review.** Python passed **51 tests** with the existing Starlette TestClient deprecation warning. Vite and TypeScript built successfully using the pinned frontend lockfile. Chrome passed **two Playwright tests** against isolated storage with real RTX 4050 inference. They covered Balanced defaults, preset selection, interval editing, pHash off and on, upload, job progress, saved settings, re-indexing, previous-generation retention, text and image search, filters, playback, the timeline, and the desktop and mobile settings layouts. The test's delete action applies only to its disposable uploaded copy.

The installed-library browser smoke check passed after restarting the final build. All four videos kept their active generation IDs and exact sampling metadata, and each still has a superseded generation. Ranked `green shirt` searched four sources and returned all three malls in its top five. Mall 3 with a 4–12 s filter peaked at 6 s. The app verified Strict no-match for `an elephant in a forest`, reference-image retrieval, video/time filters, grouping, keyboard seeking, HTTP range playback and Analytics. It remains on [localhost:8766](http://127.0.0.1:8766).

The release changes corrected transient configuration loss in queued jobs, failure visibility on indexed cards, generation cleanup that removed rollback data, and the gap between publishing an index and marking its job complete. New incompatible preprocessing/checkpoint metadata is rejected when an active index for that model uses a different configuration. The additive SQLite migration preserves generation metadata, including missing legacy values. Setup now keeps temporary/cache files under the selected runtime and uses `npm ci` without an unlocked fallback.

The approved SigLIP 2 revision remains `75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2`. The search algorithm and thresholds are unchanged by this release. Docker, CPU-only inference and clean-machine installation remain unverified. Retained generations use disk space. Actual footage coverage still depends on sampling, and Ranked may show weak matches. The old benchmark metrics below are historical. The separate [local regression report](RETRIEVAL_REGRESSION_REPORT.md) documents the intervening retrieval experiments.

Local browser logs and screenshots are under `runtime/temp/vv-release/`. See the [demo guide](DEMO_GUIDE.md) and [repository integration plan](REPOSITORY_INTEGRATION_PLAN.md).

---
