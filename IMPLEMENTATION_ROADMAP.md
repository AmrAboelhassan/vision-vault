# Vision Vault v2.0 — Implementation Roadmap

**Version:** 1.0 | **Date:** 2026-12-11\
**Status:** Planning baseline. No implementation or runtime benchmark completed by this document.

## Execution rules

Follow `AGENTS.md`, `PROJECT_SPEC.md` and `BENCHMARK_PLAN.md`. Execute one bounded task at a time. Capture evidence before changing the baseline. Do not start a subsequent phase until its prerequisites pass or the owner explicitly approves an exception. Optional experiments must not delay a working course-project release. No paper deliverable.

Status vocabulary: `PLANNED`, `PARTIAL`, `PASS`, `BLOCKED`, `DEFERRED`. A planning review is not a runtime PASS. Record each completed gate with commit/reference, command, actual result, artifacts and limitations; do not update status without evidence.

## Master phases

| Phase | Workstream | Starting status | Exit gate |
|---|---|---|---|
| 0 | Repository audit | PARTIAL — static review done | Confirm current local state, baseline identity, legacy inventory and risks. |
| 1 | Technology and prior art | PARTIAL — discovery done | Record bounded candidates, license/compatibility checks for chosen dependencies. |
| 2 | Scope and evaluation design | PARTIAL — design documented | Owner confirms scope; freeze feasible evaluation protocol and data plan. |
| 3 | Baseline environment and measurement | PLANNED | Original CLI/UI runs in isolated workspace; B01 evidence or explicit blocker. |
| 4 | Core engineering fixes | PLANNED | Identity, index integrity, timestamps, scoring and regression tests pass; B02 recorded. |
| 5 | Model selection | PLANNED | B03 measured; choose compatible checkpoint and document trade-offs. |
| 6 | Video processing optimization | PLANNED | B04–B06 measured; selected sampling, dedup and batching integrated. |
| 7 | Advanced retrieval | PLANNED | Text/image search, ranking, segment grouping and no-match verified; B07, optional B08. |
| 8 | Backend and API | PLANNED | Local end-to-end ingest/search/playback/jobs API passes integration tests. |
| 9 | Frontend | PLANNED | Four product views work through real APIs; browser smoke tests pass. |
| 10 | Deployment and QA | PLANNED | Repeatable local deployment and clean restart tested; Docker disposition documented. |
| 11 | Final evaluation and demo | PLANNED | B09 held-out report, documented limits and successful demonstration. |

## Phase 3 — Baseline environment and measurement (first execution phase)

1. Check repository status, current commit and remote. Inventory local-only scripts and protected data. Do not clean or reset the working tree.
2. Record Windows/Python versions, CPU/RAM, GPU/VRAM, NVIDIA driver, CUDA availability, installed dependencies, disk space and model-cache state. Run read-only diagnostics first.
3. Establish an isolated baseline data directory/collection. Use original code, exact model revision if identifiable, declared CLI or UI defaults and a small approved fixture. No overwriting existing `security_db` or generated frames.
4. Confirm indexing/search/Streamlit behavior, CPU or CUDA path, persistence after restart and failure cases. Record errors without silently patching baseline.
5. Acquire authorized data and annotations; freeze the development and held-out manifests. If public media is unavailable or not authorized, document substitution using an approved custom set. Capture B01 with reproducible commands and raw outputs. If original code cannot run, record failure and request approval for a separately labeled compatibility-only variant.

**Gate:** reproducible baseline and data manifest, or specific unresolved blocker; no new engine implementation yet.

## Phase 4 — Core engineering

- Establish a minimal shared config/model contract; stable video IDs and fingerprints, fractional timestamps, explicit model/index schema and cosine metric.
- Isolate generations, prevent stale frames after re-index, verify writes, handle collisions, invalid inputs and incomplete jobs. Never mutate the old baseline collection.
- Replace misleading confidence semantics; deterministic similarity ranking and configurable dev-tuned acceptance. Remove redundant verification only when B02 shows the effect; keep the original as a comparison arm.
- Tighten `.gitignore` for generated data, ensure real tests are tracked; preserve local legacy scripts safely. Add targeted pytest coverage for collisions, timestamps, incompatible model IDs, failed indexing and ranking.

**Gate:** tests pass and B02 baseline comparison documented; no claim of accuracy gain without measurements.

## Phase 5 — Model selection

Implement only the adapter functionality needed for the three primary candidates. Pin exact weight revisions and preprocessing. Verify CPU/CUDA compatibility and peak memory, then compare with B03 on the same development data. Select one default based on quality, latency and hardware feasibility. Re-index separately per model; never reuse incompatible embeddings. Optional video models are deferred to Phase 7/B08.

**Gate:** model choice and measured trade-offs recorded. If a candidate cannot run, report the reason and keep the working option.

## Phase 6 — Smart video processing

Implement bounded batch inference, fixed and hybrid sampling, optional scene changes/visual-change signals and conservative duplicate detection. Preserve temporal coverage and exact source provenance even when embeddings are reused. Benchmark B04–B06 separately. Use FFmpeg/PyAV/PySceneDetect only after confirming compatibility and applicable licenses; retain working OpenCV path if sufficient.

**Gate:** compare retrieval quality, short-event misses, time, memory and storage; adopt settings meeting development quality/resource gates. Verify final batch, empty/invalid input and interrupted indexing.

## Phase 7 — Retrieval engine

Add text and image query adapters, per-video/time filters, explicit score semantics and no-match results. Group adjacent hits by video with bounded temporal gaps and validated interval bounds. Add deterministic ordering and playback-ready IDs/timestamps. Evaluate B07; distinguish approximate frame-based intervals from true action understanding. Optionally run B08 for native-video embeddings or specialized moment localization only if the hardware and schedule allow.

**Gate:** text/image search works across multiple registered videos, including negatives; temporal grouping evaluated with tIoU. Optional features may be deferred without blocking core release.

## Phase 8 — Backend and library

Build FastAPI around the verified engine; SQLite metadata/job persistence and bounded local indexing worker. Provide endpoints for video registration/list/details, indexing progress/retry, safe delete/re-index, text/image search, media/thumbnail access and analytics. Use explicit input/output schemas; handle invalid requests, duplicate files, failures and restart recovery. Restrict media access to registered files and validate all paths. Use supported video codecs and HTTP range behavior where applicable.

**Gate:** API integration tests using approved fixtures; successful full workflow from upload to playback, no stale results, loopback-only default.

## Phase 9 — Frontend

Build React/TypeScript/Tailwind views: Library, Visual Search, Video Explorer, Analytics. Use real API data, progress, failure/empty states and consistent score labels. Provide a video player that seeks to the selected interval, interactive timeline, filters and text/image search. No fake benchmark statistics. Use accessible controls and responsive layout. Keep original Streamlit baseline until replacement verified.

**Gate:** Playwright or equivalent real-browser checks for add/index/search/seek/delete, failure states and responsive layout. Record actual screenshots only from working UI with authorized media.

## Phase 10 — Deployment and QA

Document environment setup, CPU/CUDA requirements, weight download, one documented local startup procedure, shutdown, data paths, cleanup and restart. Test a fresh environment or explicitly record what could not be tested. Attempt Docker only if compatible with the target Windows/GPU setup; if blocked, document native deployment as the supported release and record Docker limitation. LAN access is deferred pending explicit approval and safeguards.

**Gate:** local reproducible deployment, offline inference after setup, full relevant regression suite, resource checks and safe data handling.

## Phase 11 — Final evaluation and demo

Run B09 with frozen held-out settings and compare original vs final using the same eligible test queries. Publish actual quality/performance numbers and limitations. Prepare authorized demo videos, representative positive and no-match queries, UI walkthrough, course-topic mapping and a short technical explanation. No paper or unsupported novelty claims.

**Gate:** required features F01–F10 verified; real evaluation report; stable demo and known limitations; owner signs off on remaining exceptions.

## Team workstreams (proposal, not assigned)

For 4–6 members: CV/model evaluation; video processing; retrieval/data; backend; frontend; QA/deployment. Combine roles for smaller teams. Freeze shared interfaces and avoid parallel edits to the same engine files without coordination. Actual assignments and deadline remain owner decisions.

## Handoff to the next coding session

Read the four planning documents. Start Phase 3 only (read-only environment and repository verification first). Return actual commands/results and a bounded baseline run plan. Do not implement the new frontend, change dependencies, download weights, commit or push unless the owner specifically authorizes that action.
