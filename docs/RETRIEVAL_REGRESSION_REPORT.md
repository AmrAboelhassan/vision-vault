# Vision Vault v2 retrieval regression

The installed library now has **Ranked** text search for exploration and **Strict** search for threshold-based acceptance. Ranked recovered visible mall clothing, clear color regions and a physical computer monitor in the first five results. All four previously registered videos were verified and re-indexed. Strict continues to reject weak candidates, including all four reviewed absent-object/scene queries.

## Root causes

- **The threshold did not transfer to short, local queries.** The original 0.1266 text cutoff rejected all seven reported searches. The actual mall-only maximum for `green shirt` was 0.03227. A blanket cutoff of 0.070 would accept `elephant in a forest`, `snow-covered ski slope` and `sailboat on the ocean` while still rejecting that mall clothing query.
- **A single global candidate pool hid short videos.** The 69:47 clip supplied all 300 candidates for `green shirt`, `red shirt` and both descriptive clothing queries. In exact NumPy cosine order, the first mall frame was at rank 1,614 for `green shirt`, 472 for `red shirt`, 1,683 for the long green-shirt phrasing and 1,113 for the long red-shirt phrasing. Higher global limits alone delay those clips until far below the displayed results.
- **The global semantic ordering confused clothing with similar context.** Old v2 put dark jackets, a red hat and screen overlays ahead of verified clothing. The original verifier also accepted green office supplies as `green shirt` and a dark uniform as `red shirt`. Its softmax asks whether the requested prompt beats five generic distractors and supplies weak evidence for a specific color–object association.
- **Grayscale hash removed useful timestamp evidence.** Of 58 one-second mall samples, 38 survived pHash. Mall 3 retained 8 of 21. In the controlled mall verification queries, raw GPU Hit@1 was 4/5 with dedup and 5/5 without it. Identical tops can still be found in some kept frames. The evidence supports a sampling contribution alongside the larger threshold and candidate-pool problems.

## Comparison on the installed library

Original v1 ran the original `search_matches`, including the raw CLIP query, L2 nearest-100, `a photo of …`, five distractors and 0.80 verification. Its migrated Chroma storage was opened through a compatibility copy on D: and frame paths were remapped to the original JPEGs. The original repository and databases were left read-only. Original counts are accepted frames. Both v2 Strict columns are counts of segments. The last column is visual inspection of corrected Ranked segment peaks using all four videos.

| Query | v1 frames | Old v2 Strict | New v2 Strict | First useful new Ranked result |
|---|---:|---:|---:|---|
| `red` | 0 | 0 | 0 | #2, mall 1 at 3s, red signs and clothing |
| `green` | 18 | 0 | 0 | #1, long clip at 33:59, bright yellow-green folder. Mall 1 follows at 1s with teal-green clothing and greenery |
| `blue` | 0 | 0 | 0 | #1, long clip at 31:23, visibly blue image. Mall 1 follows with blue rails |
| `green shirt` | 10 | 0 | 0 | #2, mall 1 at 1s, teal-green top. Mall 3 at 6s shows a distinct green top |
| `red shirt` | 3 | 0 | 0 | #2, mall 2 at 15s, red top on the escalator |
| `a person wearing a green shirt` | 2 | 0 | 0 | #2, mall 2 at 14s, green top near the red-shirted passengers |
| `a person wearing a red shirt` | 14 | 0 | 0 | #2, mall 2 at 14s, red shirt on the escalator |
| `monitor` / `computer monitor` | 70 / 74 | 0 / 0 | 0 / 0 | #3 for both, long clip at 33:59, physical monitor on a desk. Desktop windows rank ahead |
| `a computer screen` | 84 | 20 | 20 | #1, long clip at 33:19, visible computer window |
| `people walking` | 76 | 0 | 0 | #1, long clip at 20:31, moving pedestrians. Mall clips also surface |
| `a crowded shopping mall` / `escalator` | 31 / 19 | 4 / 1 | 4 / 1 | #1 for both, mall 1 at 19s and mall 2 at 14s respectively |

On the first nine query rows, each has a visually useful corrected candidate within five results. With the mall filter, the verified green and red clothing examples move to first place for the short phrases. A monitor-specific search restricted to those mall clips produces weak candidates in Ranked and an explicit no-match in Strict. Across the four reviewed negatives, Strict returned 0/4 false matches and Ranked returned candidates for 4/4, as designed. The green desktop example includes a real keyboard at 33:59, so `computer keyboard` was moved to the positive object set.

Contact sheets, source annotations and installed-library snapshots are retained privately. [Public aggregate results](../benchmarks/retrieval_regression/controlled_summary.json)

## Controlled results and rejected hypotheses

Identical frames for A–D. The browser and installed-index comparisons use the complete library. The controlled matrix uses 58 one-second mall frames and 51 reviewed samples from the long video, including four additional confirmed computer-view timestamps. The half-second arm adds 57 mall samples. Development and verification query groups are recorded in the label file. Their paraphrases share scenes, so four videos cannot establish a statistically independent held-out result. Hit rates use verified positives, precision@5 averages the judged positions per query, and recall is measured against annotated frames and timestamp runs. Colors or apparel too distant to judge stay unjudged.

| Controlled verification, all four sources | Hit@1 | Hit@5 | Judged P@5 | Frame recall@5 | Segment recall@5 |
|---|---:|---:|---:|---:|---:|
| A SigLIP 2 native, no dedup | 4/8 | 6/8 | 0.550 | 0.265 | 0.377 |
| B SigLIP 2 GPU, no dedup | 4/8 | 6/8 | 0.550 | 0.265 | 0.377 |
| C SigLIP 2 GPU, pHash dedup | 4/8 | 6/8 | 0.550 | 0.263 | 0.377 |
| D Original CLIP native, no dedup | 6/8 | 8/8 | 0.600 | 0.245 | 0.402 |
| B with caption-style SigLIP 2 query | 4/8 | 6/8 | 0.550 | 0.265 | 0.395 |

- **Tokenization and prompt.** SigLIP 2 correctly applies lowercase input, fixed 64-token padding and truncation. The caption template increased mall development Hit@1 from 4/5 to 5/5 and mall verification segment recall@5 from 0.540 to 0.647. Global Hit@5 stayed the same. HF CLIP uses CLIP's byte-pair tokenizer and attention mask with dynamic padding and truncation, matching the original for the short inputs. OpenCLIP uses its checkpoint tokenizer and native transform, with context padding and truncation in that tokenizer. The extra model was not needed for the comparison. [SigLIP 2 processor documentation](https://huggingface.co/docs/transformers/v4.50.0/en/model_doc/siglip2)
- **Native vs GPU and intermediate resizing.** PyAV supplies RGB and GPU resizes with antialiasing, uint8 rounding and checkpoint normalization. SigLIP 2 stretches the frame to a square. Original CLIP preserves aspect ratio during resize, then center crops. JPEG thumbnails are generated after embedding. Native and GPU SigLIP 2 had matching aggregate Hit@1/5 locally, with mean paired cosine 0.999745 and minimum 0.997433. Feeding the full source resolution directly or trying three square regions plus the full frame did not improve mixed verification Hit@5. Native CLIP was more sensitive to the intermediate 448-pixel resize. The matrix used FP16 on CUDA. Batch-related score shifts after re-index were below 0.001 in the suspect queries, and a full FP32 rerun was unnecessary for the diagnosed margins.
- **Sampling and classical color.** The original sampled about every two seconds using frame number; current fixed sampling uses real presentation timestamps at one-second intervals. Half-second and two-second control arms gave no consistent gain over one second. A whole-frame HSV trial recovered green at mall 1, 1s, and blue in the long clip at 19:30. Its top red frame was dominated by warm courtroom surfaces. HSV coverage cannot distinguish clothing from props or foliage. It was not adopted.
- **Vector correctness.** The active collection used `hnsw:space=cosine`, unit-length 768D vectors and similarity `1 - distance`. Norms were 0.99999982–1.00000012. Max score error against exact normalized NumPy cosine was 1.35×10⁻⁷. ANN included the exact top five for 19/20 full-library queries and 3/5 for the remaining one. Exact ranking reproduced the large-video dominance. The vector writer verified counts for all four staged generations. Searches filter active generation, video and bounds before temporal grouping.
- **Model choice.** CLIP was stronger on controlled mixed-source frame ranking and comparable on the mall positives. Its frozen v1 exports still failed the actual clothing relevance checks. SigLIP 2 with source coverage and caption-style Ranked retrieval recovered the target passages on the full library and preserves the deployed image embedding space. Keep it as the default. CLIP was tested with the official conversion snapshot `eaee4c876b93e66f7fac584b529025a96d71ad66` of `openai/clip-vit-base-patch32`. [CLIP conversion discussion](https://huggingface.co/openai/clip-vit-base-patch32/discussions/59)

## Implementation, costs and index status

- Ranked encodes SigLIP 2 text as a short caption, retrieves candidates per active video, groups nearby samples into bounded segments and gives each source's best moments a chance to surface. Up to three strong peaks are ordered first using the existing support floor as an ordering signal. Ranked has no acceptance cutoff and labels results as candidates. Strict retains raw queries, its original thresholds, hysteresis and explicit no-match. The API and CLI default to Strict for existing clients. The web app starts text search in Ranked and image search in Strict.
- The search interface exposes both modes and opens playback at the peak timestamp with the segment highlighted. The sidebar brand is anchored near the top and the desktop footer spans the sidebar width. The launcher binds the Hugging Face cache to the selected runtime root. CUDA loads the model in a single device-and-dtype transfer, avoiding the transient GPU FP32 copy that caused a load failure during investigation.
- On the RTX 4050, controlled encoding of 166 frames took 0.507 s GPU versus 0.964 s native for SigLIP 2, 1.376 s for native CLIP and 1.419 s for three additional SigLIP views. Peak allocated CUDA memory was about 799 MiB for SigLIP 2 and 338 MiB for CLIP in those warm 16-frame batches. Full-library median/p95 wall time was approximately 26/30 ms for old Strict and 37/39 ms for corrected Ranked. The v1 nearest-100 plus per-frame verification took approximately 2.18/2.67 s. These are local measurements, inclusive of query execution and exclusive of initial model load.
- The active model is `google/siglip2-base-patch16-224` at `75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2`, 768D, FP16 CUDA, GPU preprocessing from 448px RGB and cosine storage. The three staged mall generations use one-second sampling without hash dedup and contain 21, 16 and 21 vectors. The long clip retains its one-second pHash setup with 1,925 vectors. Indexing took approximately 28 s excluding model load. Previous generation rows, vectors, thumbnails, library data and videos remain on disk. The staging manifest records the previous IDs for rollback. New app jobs retain the existing default sampling profile.
- The largest remaining quality gap is global first place for small clothing details. Weak candidates remain common across dissimilar videos. A video filter improves specificity. Scores are within-model similarities. They do not express confidence in a label or the percentage of pixels with a color.

## Verification and restart

The full Python suite passed with **44 tests** and one existing Starlette TestClient deprecation warning. `npm run build` passed. Chrome exercised the isolated upload/index workflow and verified live text and image search, video/time filters, segment playback, seeking, strict no-match, analytics and desktop/mobile layout against the installed library.

Run the existing launcher from `the repository root`. Port 8766 was chosen because 8765 answered with the previous API contract.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start.ps1 -Root 'D:\VisionVault' -Device cuda -Port 8766
```

Open [Vision Vault](http://127.0.0.1:8766). [Benchmark scripts, command sequence and artifacts](../benchmarks/retrieval_regression/README.md)
