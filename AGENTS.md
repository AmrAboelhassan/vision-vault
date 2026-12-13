# AGENTS.md — Vision Vault

## Mission and authority

Vision Vault v2.0 is a university Computer Vision project, not an enterprise platform or a research-paper project. Deliver a reliable, local-first visual video search application with a strong Computer Vision core, measurable performance, a polished interface and reproducible deployment.

Read `PROJECT_SPEC.md`, `IMPLEMENTATION_ROADMAP.md` and `BENCHMARK_PLAN.md` before changing code. The owner's latest explicit instructions take precedence. The spec defines scope; the roadmap defines sequence and gates; the benchmark plan defines evidence. Raise conflicts instead of silently expanding scope. Treat technical candidates as hypotheses, not approved dependencies.

## Working method

1. Start with `git status --short`, `git branch --show-current`, `git log -1 --oneline`, and inspect the relevant files. Do not assume the working tree matches the uploaded snapshot.
2. Identify the requested phase, existing behavior, risks and smallest useful change. For nontrivial tasks, give a short plan before editing.
3. Work only on the requested phase or explicitly approved subset. Reuse existing code where correct. Do not introduce generic abstractions or a new framework without a concrete need.
4. Use the existing CLI and Streamlit app as the original baseline until baseline evidence has been captured. Do not break or delete them prematurely. Inspect legacy scripts for reusable batching/processing patterns; do not run camera or recording experiments automatically.
5. Add focused tests for new logic and regressions. Use synthetic or explicitly authorized media. Verify the actual files, commands and outcomes; distinguish tests passed, failed, skipped and not run.
6. Report changed files, exact checks and results, remaining risks, any deviations and the next recommended task. Stop at the requested boundary. Do not automatically start the next phase.

## Hard constraints

- No paper preparation, publication objective, foundation-model training, LLM chatbot, agents, microservices or Kubernetes.
- No face recognition, identity matching, person tracking across cameras, or automated security decisions. Use authorized media and non-identifying object/scene queries. Live camera processing is outside the current implementation scope.
- Inference remains local. Model downloads may need internet during setup; no external AI inference APIs or automatic uploads of footage, frames, queries or embeddings.
- Default to loopback binding and single-user operation. Do not expose local file paths or unrestricted server-path input to remote clients. LAN/public access is not authorized by this plan.
- Never commit credentials, private footage, model weights, generated frames, vector databases, uploads or caches. Inspect `.gitignore` (including `test*.py`, which can hide real tests) and staged files. Do not assume ignored files are backed up or tracked.
- Preserve local legacy scripts and existing data. No destructive migrations, database deletion, `git reset --hard`, `git clean`, force push, or overwriting local work. Use isolated stores for experiments and incompatible indexes.
- Do not commit, push, install large model weights or change the runtime environment without owner authorization. Small dependency changes in an approved implementation task must be explicit and documented; pin reproducible versions after compatibility checks.
- Review the license, model weights terms, data rights and actual maintenance/compatibility of external code before adoption. Prefer reusable patterns or mature libraries over copying entire projects.

## Engineering invariants

- Keep video identity independent of filename; use stable IDs and content fingerprints. Re-indexing must not mix stale and new records. An unsuccessful indexing run must not be advertised as searchable.
- Record the model ID/revision, preprocessing, vector dimension, normalization, metric and sampling/index version. Never mix incompatible embedding spaces. Rebuild into an isolated index when necessary.
- Use source presentation timestamps where supported and preserve fractional seconds. Store start/end bounds and validate against video duration. Display relevance scores, not uncalibrated probabilities of correctness.
- Search must support no-match results and deterministic ranking. Do not hide failures behind empty results or show stale results as current.
- A shared model runtime should reuse loaded models safely; bound work and concurrency to available RAM/VRAM. Keep CPU fallback and CUDA paths explicit.
- Keep media access scoped to registered videos; validate file types, decoded media and paths. Avoid traversal, unsafe filenames and unsafe shell invocation. Serve only allowed assets.
- Do not label grouping of similar frames as verified understanding of temporal actions. Native video understanding and reranking require separate evidence.

## Evidence and completion

- Compare against the frozen baseline before claiming improvement. Use the same declared dataset, query IDs, device and relevant settings; disclose differences and failures.
- Tune thresholds and parameters on development data only. Do not optimize against the held-out test set.
- For every task, provide real evidence (test summary, commands, exit codes, logs or benchmark artifact paths). No invented metrics, screenshots, success claims or progress percentages.
- A phase is complete only when its roadmap gate is met or an explicit owner-approved exception is recorded. Documentation and implementation status must agree.
