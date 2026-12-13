# Repository integration plan

The original local checkout is on branch `main`, HEAD `5184f27` (`Add Vision Vault Studio demo screenshots`). Its configured remote is [AmrAboelhassan/vision-vault](https://github.com/AmrAboelhassan/vision-vault). The local integration is prepared for review. Creating a commit, merging and publishing require separate authorization.

## Local inventory and conflicts

- Tracked root files are `.gitattributes`, `.gitignore`, `LICENSE`, `README.md`, `app.py`, `indexer.py`, `searcher.py`, and `requirements.txt`. Three `assets/vision-vault-studio-*.png` screenshots are tracked.
- The tracked application prototype, dependency manifest, license, attributes and screenshot bytes match the v2 copies. Preserve those original files in place. Update the root `README.md` and merge the ignore rules in `.gitignore`. Preserve the original README text at `docs/legacy/README_v1.md`.
- Explicit untracked originals are `20260529-050038.png`, `20260529-050048.png`, `20260529-050056.jpg`, `AGENTS.md`, `BENCHMARK_PLAN.md`, `IMPLEMENTATION_ROADMAP.md`, and `PROJECT_SPEC.md`. The four Markdown paths collide with v2 planning files. Compare and reconcile them with the owner's approval before choosing one version. Keep the three loose images and all ignored legacy experiments and data local.
- The v2 checkout has no `.git` directory. It is a source to integrate into the original history.

## Source allowlist

Stage only the reviewed paths below. Directory patterns are restricted by extension and named exceptions.

| Action | Allowlisted paths |
|---|---|
| Update | `README.md`, `.gitignore` |
| Add deployment/build | `.dockerignore`, `Dockerfile`, `docker-compose.yml`, `pyproject.toml`, `requirements-v2.in`, `requirements-v2.txt`, `scripts/setup.ps1`, `scripts/start.ps1`, `scripts/start.bat` |
| Add application | `backend/vision_vault/**/*.py`, `frontend/src/**/*.ts`, `frontend/src/**/*.tsx`, `frontend/src/**/*.css`, `frontend/index.html`, `frontend/package.json`, `frontend/package-lock.json`, `frontend/tsconfig.json`, `frontend/vite.config.ts` |
| Add tests | `tests/*.py`, `frontend/playwright.config.ts`, `frontend/e2e/*.spec.ts` |
| Add docs | `docs/ARCHITECTURE.md`, `docs/DECISION_LOG.md`, `docs/EXECUTION_STATUS.md`, `docs/VERIFICATION_REPORT.md`, `docs/RETRIEVAL_REGRESSION_REPORT.md`, `docs/DEMO_GUIDE.md`, `docs/REPOSITORY_INTEGRATION_PLAN.md`, `docs/legacy/README_v1.md` |
| Add historical benchmark evidence | `benchmarks/README.md`, `benchmarks/vvbench.py`, `benchmarks/make_summary.py`, `benchmarks/experiments/*.py`, `benchmarks/datasets/*.py`, `benchmarks/reports/REPORT.md`, `benchmarks/reports/{thresholds_dev,summary,B09_test,B01_test,B01_dev}.json` |
| Add local regression methods and summaries | `benchmarks/retrieval_regression/*.py`, `benchmarks/retrieval_regression/live_browser.cjs`, `benchmarks/retrieval_regression/README.md`, `benchmarks/retrieval_regression/controlled_summary.json` |
| Reconcile with untracked originals first | `AGENTS.md`, `PROJECT_SPEC.md`, `IMPLEMENTATION_ROADMAP.md`, `BENCHMARK_PLAN.md` |

Exclude the sibling runtime, datasets and videos, private evidence images/screenshots, installed-library raw snapshots, the machine-specific re-index manifest, databases and SQLite sidecars, Chroma vectors, thumbnails, model caches and weights, virtual environments, temporary artifacts, logs, secrets, `node_modules`, `frontend/dist`, and Playwright output. Use the checked-in lockfiles to build release artifacts locally. Review all labels and aggregate evidence before public staging. Existing repository screenshots remain tracked and unchanged.

## Procedure after authorization

1. Recheck original branch, HEAD, tracked modifications and untracked planning files. Read the remote state with authorization. Prepare a review branch and an isolated checkout from the original repository so its history and current working files remain intact.
2. Copy only allowlisted source files into that checkout. Reconcile the four untracked Markdown collisions manually. Review `git status --short`, `git check-ignore`, tracked sizes, secret scan output and the complete diff. Check that private report links are marked as local artifacts and that public docs work without those files.
3. Build from the frontend lockfile and run Python and Playwright tests with temporary storage. Smoke-test CUDA and offline startup using the already verified runtime and a separate fixture library. Confirm package paths are relative or configured. Record clean-machine and Docker tests separately if executed.
4. Stage the exact allowlist after review, inspect the staged file names and sizes, and confirm the v1 code and existing Git history are intact. Obtain the user's approval before committing or pushing.

## Public integration notes

All four planning documents matched byte for byte. The public checkout omits the historical dataset and verdict JSON, the private local labels, the per-query B09 records, the local HSV frame-linked outputs, and the one-off re-index helper tied to the private library. The historical aggregate metrics and evaluation code remain available. Source annotations and private evidence remain in the original v2 workspace. Archive contact sheets are required only for reproducing the original local visual review.
