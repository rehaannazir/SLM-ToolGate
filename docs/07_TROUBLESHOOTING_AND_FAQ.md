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

ToolGuard evaluates **recorded benchmark feature vectors** from the locked test. It does not call Qwen, parse new text, or generate new features. Arbitrary prompt evaluation would require the model runtime and feature-extraction pipeline, which are outside this local deliverable.

### Does ToolGuard execute tools?

No. `EXECUTE` and `ABSTAIN` are policy decisions displayed for a recorded call. No external tool, shell action, or network call is triggered.

## Evidence and scope questions

### Does CRC guarantee safety in deployment?

No. The locked-test evaluation is a single frozen split and descriptive. CRC targets expected bounded joint/group-level execution-failure loss under stated exchangeability assumptions; it does not prove deployment safety.

### Why is conditional failure rate 0.0686 > alpha 0.05 if CRC passed?

CRC does not control the conditional failure rate among executed calls; it targets joint/group-level bounded loss. On the locked test, empirical joint risk is 0.0395 (< 0.05) and group bounded loss is 0.0415, while the conditional rate can still exceed alpha. Do not describe CRC as conditional-rate control.

### Is Phase 5A actual Qwen schema-drift re-inference?

No. It is a deterministic synthetic feature-level perturbation: parameter identifiers in frozen tool schemas were renamed; only schema-matching features were recomputed. Token/log-probability/uncertainty features were held unchanged and never fabricated.

### Where are the Llama results?

There are none. Phase 5C is **blocked** due to CPU-only environment, no cached Llama weights/runtime, and unreachable local Ollama. Zero predictions/features were generated. The app and reports state this explicitly.

### Was the Phase 3 repeated-split 500–1,000 split experiment completed?

No. It remains a documented deferred evidence gap. Phase 5B window recalibration is a separate exploratory diagnostic and does not replace it.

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

The final local validation record is in [reports/FINAL_EXECUTION_REPORT.md](../reports/FINAL_EXECUTION_REPORT.md).
