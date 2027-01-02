# Reproducibility Guide

**Project:** SLM-ToolGate / ToolGuard  \
**Mode:** Local-only, CPU-only, offline for the seven offline research destinations, frozen research verification, and validation scripts. No GitHub authentication, remote Git operation, cloud service, or network access is required for those paths. The optional eighth **Live Playground** route and GPU notebooks 03/04 require CUDA and pinned local model weights; they fail closed on CPU-only hosts.

## 1. Environment

- OS tested: Windows (PowerShell), Python 3.13.
- No GPU/CUDA was available (`torch 2.9.1+cpu`); all training/calibration/inference artifacts are frozen, so reproduction does not train models.
- Pin dependencies with `python -m pip install -r requirements.txt` (requires Python 3.11–3.13 per `pyproject.toml`).
- Set UTF-8 output on Windows: `$env:PYTHONIOENCODING = "utf-8"`.
- Pinned key versions: pandas 2.3.3, NumPy 2.3.4, scikit-learn 1.8.0, LightGBM 4.7.0, joblib 1.5.3, matplotlib 3.10.8, SciPy 1.16.3, Streamlit 1.52.2, Plotly 6.5.0, PyYAML 6.0.3, pytest 9.1.0, requests 2.32.5, nbformat 5.10.4, nbclient 0.10.2, nbconvert 7.16.6. Optional PyMuPDF 1.26.7 is only needed to re-extract text from the preserved EDA PDF.

## 2. Launch ToolGuard locally

```powershell
streamlit run app.py
```

The seven offline destinations perform fresh inference on recorded benchmark feature vectors through the existing `src/gate/risk_gate.py` `RiskGate.evaluate()`. They do not call Qwen, generate new responses for arbitrary prompts, or execute external tools. The separate **Live Playground** destination is an explicit opt-in live route using the pinned `Qwen/Qwen2.5-3B-Instruct` adapter on CUDA FP16 (no CPU fallback); it fails closed on CPU-only hosts, requires explicit model loading, and is not a per-call safety guarantee. See `docs/01_INSTALLATION_GUIDE.md`, `docs/02_TOOLGUARD_USER_GUIDE.md`, and `docs/LIVE_PLAYGROUND_GUIDE.md`.

## 3. Commands

### 3.1 ToolGuard and deliverable validation

```powershell
$env:PYTHONIOENCODING = "utf-8"

python scripts\run_tests.py                  # full pytest suite (frozen + ToolGuard tests)
python scripts\check_repository.py           # structure, links, frameworks, configs, integrity, manifest
python scripts\verify_artifacts.py           # SHA-256 + size for every artifacts/manifest.json entry
python scripts\verify_fresh_inference.py     # fresh RiskGate inference on all 608 locked-test rows
python scripts\smoke_test_streamlit.py       # real headless Streamlit server + HTTP health check
python scripts\run_notebooks.py              # execute offline notebooks 01/02 in temporary copies
                                              # (--include-live adds GPU notebooks 03/04 only in a GPU runtime)
python -m compileall -q app.py src\slm_toolgate scripts
```

### 3.2 Existing research reproduction commands

Run the full test suite (frozen + Phase 5):

```powershell
python -m pytest -q
```

Regenerate and verify Weeks 7–8 outputs (preserves frozen artifacts):

```powershell
python src\run_project_pipeline.py
```

Regenerate all Phase 5 exploratory outputs, comparison figures, and the final report:

```powershell
python src\run_phase5_pipeline.py
```

Individual Phase 5 scripts (in order):

```powershell
python src\run_schema_drift_experiment.py
python src\run_window_recalibration.py
python src\run_cross_model_experiment.py
python src\build_phase5_comparison.py
python src\build_final_project_report.py
```

**ToolGuard does not require regenerating Phase 5 outputs**; it reads the frozen outputs read-only. Do not rerun regeneration scripts merely to reproduce the app.

## 4. Artifact manifest workflow

`artifacts/manifest.json` records SHA-256 and byte size for:

- frozen Phase 1–4 artifacts (the authoritative set from `src/gate/gate_config.py`);
- Weeks 7–8 replay/comparison and Phase 5 outputs;
- existing and new reports/figures;
- preserved EDA PDF and extracted text;
- `app.py`, `src/slm_toolgate/`, `src/gate/`, configs, docs, notebooks, scripts, tests, and repository metadata.

Rebuild only after intentional deliverable edits:

```powershell
python scripts\build_artifact_manifest.py
python scripts\verify_artifacts.py
```

**Never** rebuild the manifest to hide an unintended change to frozen artifacts. If `verify_artifacts.py` or `check_repository.py` reports a frozen hash mismatch, restore the original artifact from the authorized source or maintainer-held backup and investigate. See [docs/ARTIFACTS_AND_DATA_SETUP.md](docs/ARTIFACTS_AND_DATA_SETUP.md) for the excluded-artifact inventory and recovery procedure.

## 5. Determinism

| Procedure | Seed / rule |
|---|---|
| Phase 2 grouped split and CV | `random_state = 42`, frozen split manifest and fold assignments |
| Phase 5A parameter selection | `seed = 20261230`; sorted unique test parameter names shuffled with `random.Random`; first `round(0.20*n)` selected |
| Phase 5A rename targets | deterministic `__drift_<rank:04d>__<old>` with collision suffix and global collision checks |
| Phase 5A label mapping / schema features | deterministic rule; no randomness |
| Phase 5B windows | `seed = 20261230 + 10000*k + 2*repeat + stream`; `stream=0` calibration sample, `stream=1` evaluation sample; `np.random.default_rng(seed).choice(..., replace=False)` over sorted group IDs; 250 repeats per k for k in 50, 100, 200, 400 |
| Figures/tables | deterministic ordering and formatting from frozen/Phase 5 outputs |
| ToolGuard fresh inference | deterministic for fixed record and artifacts; repeated inference gives identical probabilities/decisions (only measured latency varies) |

## 6. Frozen-artifact integrity

Before and after every generation step, scripts call frozen verification in `src/gate/gate_config.py`:

- Official AST cohort SHA-256 `8c9a838c3c285e4ce99ff858ceb1e52536a172e09a4b4cd3eb0c9c17a0fb86abd`
- Frozen split SHA-256 `787086867b9ff8f9ae34cb68d6a6416472c63e5741cc48bffd3fc5a83ddd25a1`
- LightGBM C SHA-256 `53f178c177df94aae1e47a4bbe087394f058639d492f25e5787d8506930d88b5`
- Platt calibrator SHA-256 `922024cc6138979e9d6c06cc24cdabd288d383ccb0e0860e0d1b11749bd70829`
- Phase 3 manifest `22cfe7b4af588e14ed60a4465a861eb9f177b11a34ec77f94bb26c3d420d69fb`
- Phase 4 manifest `bb2fe211685fc664b4ec5ca4cf4efbc73d25d2d206a989e159172a0481416876`
- Phase 3 CRC results `5768a655df58c834975ff2c0891e0a4d7616d7bfa41777c7e35ff6197e7e2426`
- Frozen snapshot: 119 files checked; no changes allowed.

Any mismatch aborts generation. No script retrains models, refits calibrators, changes frozen thresholds, or regenerates frozen datasets/splits. `validate_config_consistency()` checks `configs/*.yaml` against `src/gate/gate_config.py` at app runtime and in repository checks.

## 7. ToolGuard inference verification evidence

- `scripts/verify_fresh_inference.py` runs fresh inference through `RiskGate.evaluate()` for all 608 locked-test records and compares raw probability, calibrated probability (tolerance `1e-6`; observed exact match), and decision with `results/phase4/test_evaluation_predictions.csv`.
- The same verification is available in the app under **System Diagnostics → Full 608-row verification** via **VERIFY COMPLETE LOCKED TEST**.
- Verified presets: `java_10` EXECUTE (raw 0.150114, calibrated 0.067227, `y_loss = 0`); `java_14` ABSTAIN (calibrated 0.346912, `y_loss = 1`); `live_multiple_226-100-0` ABSTAIN (calibrated 0.321954, `y_loss = 1`, approved structural missingness imputed). Ground truth is displayed only after a separate explicit **REVEAL RECORDED OUTCOME** action.
- Earlier validation history remains in `reports/FINAL_REDESIGN_EXECUTION_REPORT.md` and `reports/FINAL_EXECUTION_REPORT.md`; V3 evidence is in `reports/FINAL_COMPLETION_AUDIT.md` and `reports/FINAL_V3_EXECUTION_REPORT.md`. V4 release-candidate scope, validation gates, and current evidence are summarized in `docs/RELEASE_AND_VERSIONING.md`.

## 8. Expected evidence scopes and outputs

- **Grouped CV:** training-only model/calibration comparison (`results/phase2/`, `results/phase3/`).
- **Calibration-stage CRC:** threshold selection and corrected bounds on the 608-row calibration partition only.
- **Locked-test evaluation:** descriptive single-split metrics (`results/phase4/`).
- **Weeks 7–8:** offline gate replay (`results/gate/`) and comparative tables/figures (`results/comparison/`, `reports/figures/`).
- **Phase 5A:** `results/phase5/schema_drift/`, `reports/phase5/SCHEMA_DRIFT_REPORT.md`.
- **Phase 5B:** `results/phase5/window_recalibration/`, `reports/phase5/WINDOW_RECALIBRATION_REPORT.md`.
- **Phase 5C:** `results/phase5/cross_model/`, `reports/phase5/CROSS_MODEL_REPORT.md` (blocked status when Llama unavailable).
- **Consolidated Phase 5:** `results/phase5/phase5_comparison.csv`, `results/phase5/phase5_comparison_summary.json`, four figures under `reports/phase5/figures/`.
- **Final research report:** `reports/FINAL_PROJECT_REPORT.md` (18 sections).
- **Application/service evidence:** `app.py`, `src/slm_toolgate/{ui,pages via ui/pages,services,analytics,config,data,domain,utils}`, `configs/`, `notebooks/`, `scripts/`, `artifacts/manifest.json`, `reports/UI_AND_ARCHITECTURE_AUDIT.md`, `reports/UI_REDESIGN_AND_QA.md`, `reports/FINAL_REDESIGN_EXECUTION_REPORT.md`.
- **EDA source/report:** `docs/references/EDA_Original_Report.pdf`, `reports/05_EDA_REPORT.md`.

## 9. Notebooks

```powershell
python scripts\run_notebooks.py
```

- `notebooks/01_toolguard_walkthrough.ipynb` — services, config/integrity, presets, fresh inference vs frozen Phase 4, full 608-row verification.
- `notebooks/02_evaluation_evidence_review.ipynb` — read-only review of model selection, calibration, locked-test policy metrics, Phase 5A/5B, replay, and blocked Phase 5C.
- `notebooks/03_SLM-ToolGate_Qwen25_3B_Runtime_Preflight.ipynb` — GPU runtime preflight plus one pinned Qwen smoke generation; no RiskGate/tool execution.
- `notebooks/04_SLM-ToolGate_Live_Qwen_Demo.ipynb` — GPU live demo with mutually exclusive Route A (Streamlit server owns Qwen) / Route B (notebook kernel owns Qwen) paths, scenarios A/B/C, and evidence export.

Notebooks 01/02 are shipped executed (stored outputs) and are re-executed in temporary copies by `scripts\run_notebooks.py` so the repository notebooks are not mutated. By default the runner executes only these offline notebooks; notebooks 03/04 require CUDA and pinned weights and are included only with `--include-live` in a GPU runtime.

## 10. CI (GitHub Actions workflow file)

`.github/workflows/python-tests.yml` defines CPU-only checks with no secrets and no live Qwen/Llama inference. Because `data/`, `models/`, and `results/` are intentionally ignored by default for licensing caution:

- Lightweight structural/config/docs/static tests run unconditionally.
- Artifact-dependent tests and the 608-row inference verification run only when authorized local artifacts are present in the checkout; otherwise the workflow prints an explicit skip notice.
- The workflow never disguises unavailable integration tests as passing live inference.

No workflow was executed remotely for this local-only deliverable.

## 11. Known limitations for reproduction

- Actual Qwen schema-drift re-inference is not reproduced: no local Qwen weights and no GPU. Phase 5A carries frozen token/log-probability features unchanged and recomputes only exact schema-matching features; it is explicitly a synthetic feature-level diagnostic.
- Llama cross-model inference is blocked locally; Phase 5C records the blocker and generates no features/predictions.
- V3 completes the Phase 3 repeated-split realized-risk audit in an isolated path: 1,000 group-disjoint splits on the 1,216 frozen out-of-sample rows using frozen Platt probabilities and frozen group CRC (`results/v3/stage3_repeated_splits/`, `reports/REPEATED_SPLIT_ANALYSIS_REPORT.md`). Phase 5B window recalibration remains a separate experiment and does not replace it.
- V3 live Qwen schema-drift re-inference remains `BLOCKED` locally (no local Qwen weight files, CPU-only host) with zero predictions; Stage 5 Llama cross-model is `DEFERRED — Single-model research scope selected for this release.` with zero predictions and no Llama code. V3 human adjudication infrastructure is implemented, but real reviewer labels/agreement remain `BLOCKED` pending authorized reviewers. All 18 Configuration C feature definitions are `COMPLETE` and verified against the frozen raw master (exact V5.2 notebook provenance; see `reports/v3/COMPLETE_FEATURE_VERIFICATION.md`). The final audit evidence is in `reports/FINAL_COMPLETION_AUDIT.md`.
- V4 **Live Playground** and GPU notebooks 03/04 add an explicit opt-in live path but do not change the local CPU-only boundary: the local workstation has no CUDA GPU or pinned Qwen weights, so live Playground inference fails closed there. Local tests use deterministic fake tensors; the archived T4 evidence under `results/live_demo/` is for notebook Route B only (`live-demo-A-797c3fe80d`). Browser Colab iframe rendering and live GPU Playground execution were not independently verified in this workspace. Controlled execution uses a fresh worker subprocess with bounded timeout/output; that is process isolation, not a full OS/container sandbox, and shipped runtime profiles remain execution-disabled. Do not treat the release candidate as a production certification or a per-call safety guarantee.
- Raw benchmark data are potentially restricted; reproducibility assumes authorized access to the supplied local files (or restoring them from the local backup).
- The supplied EDA PDF charts are not reproduced in the report; numeric claims were extracted via PyMuPDF and cross-checked against the frozen cohort where possible.
- No API keys or credentials are required. Do not add secrets to the repository.
