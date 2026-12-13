# Local retrieval regression benchmark

This directory contains the December 13, 2026 local-library experiment. The QVHighlights benchmark and its files under `benchmarks/reports/` are historical evidence.

The local `labels.json` input contains reviewed queries and timestamps. Supply it with `VV_REGRESSION_LABELS` for the assessment scripts. The local annotations, frames, and installed-index snapshots are kept outside this repository. `controlled_summary.json` contains aggregate same-frame metrics. `installed_before.json` records the original installed-index scores and exact/ANN checks. `installed_staged.json` records the verified replacement generations, Strict and Ranked responses. `reindex_manifest.json` records new and previous generation IDs. HTML, raw score matrices, videos' extracted evidence, and temporary Chroma data are kept under the D: runtime, away from the source tree.

From the v2 project directory, run this with the existing Python and downloaded checkpoint snapshots. `$Legacy` resolves to the read-only original source directory. `compare.py` copies the old Chroma data and translates its HNSW metadata to the format understood by the installed Chroma release inside the evidence directory.

```powershell
$Runtime = (Resolve-Path ..\runtime).Path
$Legacy = '<authorized original source directory>'
$env:VV_REGRESSION_LABELS = '<local labels.json path>'
$Py = Join-Path $Runtime 'envs\v2\Scripts\python.exe'
$Evidence = Join-Path $Runtime 'temp\retrieval-regression'
$env:PYTHONPATH = (Resolve-Path backend).Path
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:HF_HOME = Join-Path $Runtime 'hf-cache'
$env:HF_HUB_CACHE = Join-Path $env:HF_HOME 'hub'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:TEMP = Join-Path $Runtime 'temp'
$env:TMP = $env:TEMP
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$Bench = 'benchmarks\retrieval_regression'
& $Py "$Bench\footage.py" $Legacy "$Evidence\footage"
& $Py "$Bench\compare.py" $Legacy "$Evidence\controlled"
& $Py "$Bench\assess.py" "$Evidence\controlled" --copy-summary "$Evidence\controlled-summary.json"
& $Py "$Bench\installed.py" "$Runtime\data" "$Evidence\active-check.json" --corrected
& $Py "$Bench\review.py" "$Runtime\data" "$Evidence\controlled" "$Evidence\installed_before.json" "$Evidence\active-check.json"
```

To repeat the installed browser check with the original four authorized demo videos after launching the app, run `node benchmarks/retrieval_regression/live_browser.cjs http://127.0.0.1:8766 "$Evidence/browser"`. It uses the existing installed Chrome, and its only writes to the app are normal search history entries. The test screenshots and runtime paths stay local.

`reindex.py` supports staging without activation and publishing a verified manifest. The one-off staging script and its published manifest remain in the original local workspace and are excluded from the public checkout. The `previous` IDs can restore active SQLite pointers using `MetaDB.publish_generation`. The `installed_before.json` snapshot preserves the old threshold and candidate behavior.
