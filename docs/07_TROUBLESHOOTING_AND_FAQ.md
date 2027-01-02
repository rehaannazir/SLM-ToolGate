# 07 · Troubleshooting and FAQ

## Installation and launch

### `streamlit` is not recognized

Use the module form or install requirements:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

### `ModuleNotFoundError: slm_toolgate` or `gate`

Run commands from the project root (`SLM-ToolGate`) with `app.py` in that directory. The application and scripts insert `src/` into `sys.path` themselves; running from another working directory can still break relative path assumptions.

### Port 8501 is already in use

Use another port:

```powershell
streamlit run app.py --server.port 8502
```

### Data/model files are missing after a Git clone

The `data/`, `models/`, and `results/` directories are intentionally ignored in Git because benchmark-derived artifacts may be restricted. Restore the authorized local frozen artifacts delivered with the project. Do not regenerate/retrain them for the ToolGuard deliverable.

## Integrity and inference

### “Model hash mismatch” / “Phase 4 manifest hash mismatch”

This means a frozen artifact changed or is missing. Do **not** edit hashes or thresholds to make the error disappear. Restore the original artifact from your local backup (`SLM-ToolGate_backup_20261230_pre_restructure.zip` or authorized source) and rerun:

```powershell
python scripts\verify_fresh_inference.py
python scripts\check_repository.py
```

### Why does the app verify so many hashes?

`RiskGate.from_artifacts()` and the click-time integrity check call the existing frozen verification in `src/gate/gate_config.py`. This proves the demo uses the exact frozen model, calibrator, CRC table, cohort, and split.

### Fresh inference doesn't match frozen Phase 4

That should not happen for the frozen artifacts. Check:

1. Run `python scripts\verify_fresh_inference.py`.
2. Run `python scripts\verify_artifacts.py`.
3. Ensure no notebook/script modified frozen CSVs, joblib files, or thresholds.
4. Confirm Python dependencies match `requirements.txt`; especially joblib/LightGBM/scikit-learn versions.

### Why is the label hidden before inference?

To make the live demo an honest evaluation. `get_public_record()` excludes labels/ground truth; the UI preset cache strips `y_loss`; and `reveal_ground_truth()` is called only after inference through the explicit **REVEAL RECORDED OUTCOME** action. Switching records clears the inference result and revealed outcome so the next record's label is hidden again.

### Why can't I type an arbitrary prompt?

The seven **offline research destinations** evaluate recorded benchmark feature vectors from the locked test; they do not call Qwen, parse new text, or generate new features. To type arbitrary text, use the eighth destination, **Live Playground**, which is an explicit opt-in live route requiring a CUDA GPU with pinned local Qwen/MiniLM weights and an explicit **LOAD PINNED QWEN MODEL** action. It fails closed on CPU-only hosts and has no CPU fallback. See [Live Playground Guide](LIVE_PLAYGROUND_GUIDE.md).

### Does ToolGuard execute tools?

The seven **offline research destinations** do not: `EXECUTE` and `ABSTAIN` are policy decisions displayed for a recorded call, and no external tool, shell action, or network call is triggered. **Live Playground** has an explicit execution toggle and can run only allowlisted pure handlers in a fresh worker subprocess after the frozen `RiskGate` returns `EXECUTE` and ToolGuard validation passes. It never runs arbitrary code, shipped runtime profiles remain execution-disabled, and process isolation is not a full OS/container sandbox. It is not a per-call safety guarantee.

### Is the archived T4 evidence also evidence for Live Playground?

No. The archived `results/live_demo/` evidence and the `957e6243...`-hash archive are from notebook/kernel Route B (`live-demo-A-797c3fe80d`) only. Local checks validate the Playground server, UI wiring, and deterministic test-adapter paths; browser Colab iframe rendering and live GPU Playground execution were not independently verified in this workspace. Record fresh evidence before claiming Playground GPU success.

## Evidence and scope questions

### Does CRC guarantee safety in deployment?

No. The locked-test evaluation is a single frozen split and descriptive. CRC targets expected bounded joint/group-level execution-failure loss under stated exchangeability assumptions; it does not prove deployment safety.

### Why is conditional failure rate 0.0686 > alpha 0.05 if CRC passed?

CRC does not control the conditional failure rate among executed calls; it targets joint/group-level bounded loss. On the locked test, empirical joint risk is 0.0395 (< 0.05) and group bounded loss is 0.0415, while the conditional rate can still exceed alpha. Do not describe CRC as conditional-rate control.

### Is Phase 5A actual Qwen schema-drift re-inference?

No. It is a deterministic synthetic feature-level perturbation: parameter identifiers in frozen tool schemas were renamed; only schema-matching features were recomputed. Token/log-probability/uncertainty features were held unchanged and never fabricated.

### Where are the Llama results?

There are none. Phase 5C historical record is `BLOCKED`; V3 Stage 5 Llama cross-model is `DEFERRED — Single-model research scope selected for this release.` Zero predictions/features were generated and no Llama code, download, or run was performed. The app and reports state this explicitly.

### Was the Phase 3 repeated-split 500–1,000 split experiment completed?

Yes, in V3. The isolated Stage 3 audit ran 1,000 group-disjoint splits of the 1,216 frozen out-of-sample rows with frozen LightGBM C and Platt probabilities and fresh per-split group CRC selection. Outputs are in `results/v3/stage3_repeated_splits/` and `reports/REPEATED_SPLIT_ANALYSIS_REPORT.md`. It does not alter frozen Phase 3/4 evidence, and Phase 5B window recalibration remains a separate exploratory diagnostic.

### Why are Qwen schema-drift results still blocked, and what about Llama?

The local machine has no Qwen weight files (tokenizer/config only, 0 weight bytes) and a CPU-only torch installation, so Stage 4 live Qwen schema-drift re-inference records `BLOCKED` with zero predictions rather than fabricating outputs. Stage 5 Llama cross-model inference is `DEFERRED — Single-model research scope selected for this release.` with zero predictions. The separate Live Playground/GPU notebooks 03/04 live demo path is not the Stage 4 schema-drift experiment; its archived T4 evidence is Route B notebook-only and does not rewrite the Stage 4 `BLOCKED` status. See `reports/v3/QWEN_SCHEMA_DRIFT_RESULTS.md` and `reports/v3/STAGE5_LLAMA_CROSS_MODEL.md`.

### Can I enter human adjudication labels in the app?

Yes. Open **Research Experiments → V3 – Adjudication review**, enter your own reviewer ID, inspect the blank 40-item pilot template, and fill only rows you actually adjudicate. Nothing saves until **SAVE REVIEW**. Labels go to `adjudication/labels/<reviewer_id>.csv`; no labels are pre-filled or fabricated. Agreement can be regenerated with `python scripts/adjudication_agreement.py`.

### Can I show the raw benchmark data in a public upload?

Do not redistribute raw or derived benchmark records without confirming upstream BFCL/Gorilla licensing and institutional policy. See [DATA_CARD.md](../DATA_CARD.md). Reports/figures may be shared separately subject to policy.

## Tests, notebooks, and manifest

### Tests fail with missing artifact errors in a lightweight environment

Those tests require the authorized frozen artifacts. The GitHub workflow runs lightweight structure/config/docs tests unconditionally and clearly skips artifact-dependent checks when artifacts are absent. Locally, ensure `data/`, `models/`, and `results/` are present.

### `verify_artifacts.py` reports mismatches after I edited a doc

Docs/code are listed in `artifacts/manifest.json`; after intentional deliverable edits, rebuild:

```powershell
python scripts\build_artifact_manifest.py
python scripts\verify_artifacts.py
```

Never rebuild to conceal a frozen artifact mismatch.

### Notebook execution fails

Check that dependencies include `nbformat`, `nbclient`, `nbconvert` (in `requirements.txt`), and run:

```powershell
python scripts\run_notebooks.py
```

By default this executes only offline notebooks 01/02. Notebooks 03/04 require
CUDA and pinned weights; include them only in a provisioned GPU runtime with
`--include-live` (do not run them on a CPU-only host).

### Windows encoding issues

Set UTF-8 before running:

```powershell
$env:PYTHONIOENCODING = "utf-8"
```

### How do I see the EDA PDF text if my viewer cannot open it?

Use the preserved PDF `docs/references/EDA_Original_Report.pdf` and the extracted text `docs/references/EDA_Extracted_Text.txt`; see [05_EDA_REPORT.md](../reports/05_EDA_REPORT.md) for source caveats.

## Still stuck?

Run these and inspect the first failing check:

```powershell
python scripts\check_repository.py
python scripts\verify_artifacts.py
python scripts\verify_fresh_inference.py
python scripts\run_tests.py
python scripts\smoke_test_streamlit.py
```

The V3 historical validation record is in [reports/FINAL_V3_EXECUTION_REPORT.md](../reports/FINAL_V3_EXECUTION_REPORT.md) and [reports/FINAL_COMPLETION_AUDIT.md](../reports/FINAL_COMPLETION_AUDIT.md); the V4 release-candidate gates and current verification boundary are in [Release and Versioning](RELEASE_AND_VERSIONING.md).
