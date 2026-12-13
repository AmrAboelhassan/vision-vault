# Execution Status

_Last updated: 2026-12-14_

## Current phase

**The indexing-settings and release-readiness follow-up is complete for the verified Windows/CUDA environment.** The rebuilt application runs on localhost in the verified environment. All four installed videos kept the same active generations and saved sampling profiles across restart. Verification passed 51 Python tests, two GPU-backed Playwright tests, and the installed-library smoke check. Local integration is staged for review. Commit and publication require separate authorization. [Verification report](VERIFICATION_REPORT.md) · [Demo guide](DEMO_GUIDE.md) · [Integration plan](REPOSITORY_INTEGRATION_PLAN.md)

The earlier [local retrieval regression](RETRIEVAL_REGRESSION_REPORT.md) produced the current installed generations. The historical QVHighlights results were not rerun for this release.

**The historical phases (0–11) are complete, except the externally blocked items listed below.** No changes have been committed.

## Phase table

| Phase | Status | Evidence |
|---|---|---|
| 0 Audit | PASS | Below |
| 1 Tech / prior art | PASS | DECISION_LOG |
| 2 Evaluation design | PASS | `benchmarks/datasets/qvh_subset.json`. All 44 negatives verified by inspection; 3 excluded with reasons. |
| 3 Baseline | PASS | `benchmarks/reports/B01_{dev,test}.json` |
| 4 Core fixes | PASS | 42 pytest tests |
| 5 Model selection | PASS | SigLIP 2 (B03 dev; confirmed on test B10) |
| 6 Video processing | PASS | B04/B05/B06/B07 |
| 7 Retrieval | PASS | Hysteresis grouping, dev-tuned per-mode thresholds |
| 8 Backend | PASS | API tests, e2e |
| 9 Frontend | PASS | Playwright: 2 passed; screenshots reviewed |
| 10 Deployment | PASS (native) / NOT VERIFIED (Docker) | `start.ps1` verified; Docker is not installed |
| 11 Final eval | PASS | `B09_test.json`, `reports/summary.json`, `reports/REPORT.md` |

## Remaining / blocked

- Docker build is untested because Docker is not installed.
- CPU-only inference with real models is untested.
- `setup.ps1` has not been run from scratch on a clean machine.
- The custom-footage dataset (privately recorded clips with annotations) needs human recording; the QVHighlights subset was used instead.

## Environment (all heavy artifacts on D:)

- `D:\VisionVault\tools\uv\uv.exe` (uv 0.13.15)
- uv-managed CPython 3.11.18 in `D:\VisionVault\python`
- `D:\VisionVault\envs\baseline`: exact original `requirements.txt` (torch 2.5.1+cu121, transformers 4.48.3, chromadb 0.6.3)
- `D:\VisionVault\envs\v2`: `requirements-v2.txt`, adding transformers 4.53.3, open_clip 3.2.0, av 16.1.0 and fastapi
- `HF_HOME=D:\VisionVault\hf-cache`
- Datasets: `D:\VisionVault\datasets\qvh` (121 clips, 5.0 h, plus annotations)
- Harness work dir: `D:\VisionVault\bench`
- Raw runs: `D:\VisionVault\runs`

## Phase 0 audit (2026-12-13)

- Repo `main` @ `5184f27`, with no tracked modifications at the start. The planning docs are untracked.
- Hardware: i7-12700H, 15.7 GB RAM, RTX 3060 Laptop 6 GB, CUDA 13.0 driver.
- Free space at the start: C: 2.4 GB, D: 140 GB.
- No system Python, ffmpeg or Docker.
- Protected and untouched: `security_db/`, `db_images/` (2,157 frames), `search_results/`, `rtx_search_results/`, `mall *.mp4`, and the legacy scripts.

## Local startup and evaluation

Run `powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start.ps1 -Root 'D:\VisionVault' -Device cuda -Port 8766` from the v2 project directory. The [local regression benchmark](../benchmarks/retrieval_regression/README.md) reproduces the new experiments. `python benchmarks/make_summary.py` remains the historical report generator.
