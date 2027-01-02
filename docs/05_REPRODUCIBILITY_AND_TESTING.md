# 05 · Reproducibility and Testing Guide

This guide lists the local commands that verify ToolGuard, the frozen artifacts, documentation, notebooks, and the Streamlit application. All commands run from the project root and require no network.

## 1. Environment setup

```powershell
cd "path\to\SLM-ToolGate"
$env:PYTHONIOENCODING = "utf-8"
python -m pip install -r requirements.txt
```

If you only have a source checkout, provision the authorized local artifacts first using [Artifacts and Data Setup](ARTIFACTS_AND_DATA_SETUP.md).

See [01 · Installation Guide](01_INSTALLATION_GUIDE.md) for virtual environment details.

## 2. Primary validation commands

| Command | What it checks |
|---|---|
| `python scripts\run_tests.py` | Full pytest suite (frozen research tests + ToolGuard service/architecture/UI/redesign/docs tests) |
| `python scripts\check_repository.py` | Required structure, forbidden frameworks, docs links, UI/service architecture boundary, secrets, config consistency, frozen integrity, artifact manifest |
| `python scripts\verify_artifacts.py` | Every entry in `artifacts/manifest.json` matches SHA-256 and size |
| `python scripts\verify_fresh_inference.py` | Fresh RiskGate inference on all 608 locked-test records vs frozen Phase 4 (expects 0 mismatches) |
| `python scripts\smoke_test_streamlit.py` | Starts real Streamlit server headless, checks `/_stcore/health = ok` and root HTTP 200, then stops it |
| `python scripts\run_notebooks.py` | Executes offline notebooks 01/02 in temporary copies with `nbclient` and confirms no cell errors (`--include-live` opts into GPU notebooks 03/04) |
| `python -m compileall -q app.py src\slm_toolgate scripts` | Syntax/compile check |

## 3. Manifest workflow

`artifacts/manifest.json` records hashes and sizes for frozen Phase 1–4 outputs, Weeks 7–8/Phase 5 outputs, existing reports/figures, the preserved EDA PDF/text, app/config/docs/notebooks/scripts/tests, and repository metadata.

> One non-deterministic Phase 5A file, `results/phase5/schema_drift/schema_drift_summary.json`, is intentionally excluded from the manifest: the frozen script embeds host-specific `disk_free_gb` there and the existing reproducibility test rewrites that field. Deterministic Phase 5A outputs remain covered; the original summary is restored byte-for-byte after validation. Frozen Phase 1–4 snapshot verification (119 files) remains authoritative.

Rebuild only when deliverable files intentionally change:

```powershell
python scripts\build_artifact_manifest.py
python scripts\verify_artifacts.py
```

**Do not** rebuild the manifest to hide an unintended change to frozen artifacts. If a frozen artifact hash mismatches, investigate and restore it; the frozen verification in `src/gate/gate_config.py` is authoritative.

## 4. Fresh inference verification details

`python scripts\verify_fresh_inference.py`:
- verifies frozen integrity once before inference;
- iterates all 608 locked-test IDs in frozen order;
- calls `slm_toolgate.services.inference_service.run_fresh_inference()` (also re-exported by the `slm_toolgate.model` compatibility shim) which delegates to `RiskGate.from_artifacts()` / `RiskGate.evaluate()`;
- compares raw probability, calibrated probability (tolerance `1e-6`; current results are exact), and decision with `results/phase4/test_evaluation_predictions.csv`;
- exits nonzero if any mismatch or integrity failure occurs.

This same verification is available in the app under **System Diagnostics → Full 608-row verification** via the **VERIFY COMPLETE LOCKED TEST** button.

## 5. Artifact preservation rules

- Frozen Phase 1–4 files: 119 files verified unchanged by `verify_all_frozen_artifacts()`.
- Frozen key hashes:
  - cohort `8c9a838c3c285e4ce99ff858ceb1e52536a172e09a4b4cd3eb0c9c17a0fb86abd`
  - split `787086867b9ff8f9ae34cb68d6a6416472c63e5741cc48bffd3fc5a83ddd25a1`
  - LightGBM C `53f178c177df94aae1e47a4bbe087394f058639d492f25e5787d8506930d88b5`
  - Platt `922024cc6138979e9d6c06cc24cdabd288d383ccb0e0860e0d1b11749bd70829`
  - Phase 3 manifest `22cfe7b4af588e14ed60a4465a861eb9f177b11a34ec77f94bb26c3d420d69fb`
  - Phase 4 manifest `bb2fe211685fc664b4ec5ca4cf4efbc73d25d2d206a989e159172a0481416876`
  - CRC results `5768a655df58c834975ff2c0891e0a4d7616d7bfa41777c7e35ff6197e7e2426`
- No script in ToolGuard retrains models, refits calibrators, changes thresholds, regenerates splits, or edits frozen datasets/results.

## 6. Existing research reproduction commands

These are preserved from the frozen project (see [REPRODUCIBILITY.md](../REPRODUCIBILITY.md)):

```powershell
python -m pytest -q
python src\run_project_pipeline.py
python src\run_phase5_pipeline.py
```

ToolGuard validation does **not** require re-running Phase 5 generation; it reads the frozen outputs.

## 7. Notebooks

- `notebooks/01_toolguard_walkthrough.ipynb` — loads services, verifies config/integrity, demonstrates one fresh inference and compares it with frozen Phase 4.
- `notebooks/02_evaluation_evidence_review.ipynb` — reviews model/calibration/CRC/locked-test/Phase 5 summary tables without modifying artifacts.
- `notebooks/03_SLM-ToolGate_Qwen25_3B_Runtime_Preflight.ipynb` — GPU runtime preflight plus one pinned Qwen smoke generation; no RiskGate scoring or tool execution.
- `notebooks/04_SLM-ToolGate_Live_Qwen_Demo.ipynb` — GPU end-to-end live demo with mutually exclusive Route A (Streamlit Playground server owns Qwen) and Route B (notebook kernel owns Qwen) paths, scenarios A/B/C, and evidence export.

Execute and validate the offline notebooks with:

```powershell
python scripts\run_notebooks.py
```

Notebooks 03/04 require CUDA and pinned weights, so they are not executed by
default on the CPU host. On a provisioned GPU runtime, run
`python scripts\run_notebooks.py --include-live` only for a preflight/demo
session that is explicitly intended to load the pinned model.

## 8. CI workflow (honest scope)

`.github/workflows/python-tests.yml` runs CPU-only checks with no secrets and no live Qwen/Llama inference. Because benchmark-derived `data/`, `models/`, and `results/` are ignored by default for licensing caution:

- Lightweight structural/config/docs/static tests run in all cases.
- Frozen-artifact tests and 608-row inference verification run only when authorized local artifacts are present in the checkout; otherwise the workflow prints an explicit skip notice.
- The workflow never pretends that missing artifact integration tests passed live inference.

## 9. Determinism notes

- Frozen split/CV seeds and model/calibrator artifacts are fixed.
- Phase 5A seed `20261230`; Phase 5B seeds `20261230 + 10000*k + 2*repeat + stream`; details in `REPRODUCIBILITY.md`.
- Fresh inference in ToolGuard is deterministic: repeated clicks produce identical probabilities/decisions; only measured latency varies slightly.

## 10. Definition of done for local release

1. Full pytest suite passes (294 tests at the V4 release candidate: research
   phase tests, ToolGuard app/service/architecture/static tests, V3 operational
   tests, and deterministic live/Playground integration tests).
2. `check_repository.py`, `verify_artifacts.py`, `verify_fresh_inference.py`,
   `smoke_test_streamlit.py`, `validate_project.py`, compile/import checks, and
   offline notebook execution pass.
3. All frozen hashes still match (119 frozen Phase 1–4 files unchanged).
4. Documentation links, index, release metadata, and validation evidence are
   complete and honest about local, GPU, browser, and licensing boundaries.

## 11. V3 reproduction and validation commands

```powershell
# Stage 3 repeated-split audit (writes only to isolated V3 paths)
python src\run_repeated_split_analysis.py

# Stage 4/5 feasibility status (Stage 4 BLOCKED without Qwen weights/GPU; Stage 5 DEFERRED)
python src\run_qwen_schema_drift.py
python src\run_llama_cross_model.py

# Build immutable frozen model registry
python scripts\build_v3_registry.py

# Adjudication template/register and agreement report
python scripts\init_adjudication_templates.py
python scripts\adjudication_agreement.py

# Full-row feature verification against the frozen raw master (read-only;
# writes only results/v3/feature_verification/feature_verification_summary.json)
python scripts\verify_v3_features.py --cosine-limit 0

# Integrated validation (compile, imports, repo checks, registry, Stage 3,
# adjudication, feature extractor, profiles, Docker syntax, 608-row inference)
python scripts\validate_project.py
```

V3 validation evidence, exact pass/fail/skip counts, and blockers are recorded
in `reports/FINAL_COMPLETION_AUDIT.md`, `reports/FINAL_V3_EXECUTION_REPORT.md`,
and `reports/V3_PRODUCTION_READINESS_MATRIX.md`. Docker assets are
syntax-validated; the image build is unverified on this host because the Docker
daemon is unavailable. The Phase 5A non-deterministic summary exclusion note
above still applies.

## 12. V4 live/Playground validation boundary

The V4 release candidate adds deterministic local tests for the live parser,
adapter contracts, feature/gate/execution/audit pipeline, Playground orchestration
and UI wiring, launcher flags, and server diagnostics. Those tests use fake
model/tokenizer tensors where applicable and do not prove live Qwen inference.
The archived T4 evidence under `results/live_demo/` is for notebook/kernel
Route B only (`live-demo-A-797c3fe80d`); browser Colab iframe rendering and live
GPU Playground execution were not independently verified in this workspace. See
[`LIVE_PLAYGROUND_GUIDE.md`](LIVE_PLAYGROUND_GUIDE.md) and
[`RELEASE_AND_VERSIONING.md`](RELEASE_AND_VERSIONING.md) for the exact boundary.
Always build any new source bundle to a new path; do not overwrite the archived
`results/live_demo/live_demo_bundle.zip` or `presentation_bundle.zip`.
