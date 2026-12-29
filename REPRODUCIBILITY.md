# Reproducibility Guide

## 1. Environment

- OS tested: Windows (PowerShell), Python 3.13.
- No GPU/CUDA was available (`torch 2.9.1+cpu`); all training/calibration/inference artifacts are frozen, so reproduction does not train models.
- Pin dependencies with `python -m pip install -r requirements.txt`.
- Set UTF-8 output on Windows: `$env:PYTHONIOENCODING = "utf-8"`.

## 2. Commands

Run the full test suite (frozen + Phase 5):

```powershell
python -m pytest -q
```

Regenerate and verify Weeks 7-8 outputs (preserves frozen artifacts):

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

## 3. Determinism

| Procedure | Seed / rule |
|---|---|
| Phase 2 grouped split and CV | `random_state = 42`, frozen split manifest and fold assignments |
| Phase 5A parameter selection | `seed = 20261230`; sorted unique test parameter names shuffled with `random.Random`; first `round(0.20*n)` selected |
| Phase 5A rename targets | deterministic `__drift_<rank:04d>__<old>` with collision suffix and global collision checks |
| Phase 5A label mapping / schema features | deterministic rule; no randomness |
| Phase 5B windows | `seed = 20261230 + 10000*k + 2*repeat + stream`; `stream=0` calibration sample, `stream=1` evaluation sample; `np.random.default_rng(seed).choice(..., replace=False)` over sorted group IDs; 250 repeats per k for k in 50, 100, 200, 400 |
| Figures/tables | deterministic ordering and formatting from frozen/Phase 5 outputs |

## 4. Frozen-artifact integrity

Before and after every generation step, scripts call frozen verification in `src/gate/gate_config.py`:

- Official AST cohort SHA-256 `8c9a838c3c285e4ce9ff858ceb1e52536a172e09a4b4cd3eb0c9c17a0fb86abd`
- Frozen split SHA-256 `787086867b9ff8f9ae34cb68d6a6416472c63e5741cc48bffd3fc5a83ddd25a1`
- LightGBM C SHA-256 `53f178c177df94aae1e47a4bbe087394f058639d492f25e5787d8506930d88b5`
- Platt calibrator SHA-256 `922024cc6138979e9d6c06cc24cdabd288d383ccb0e0860e0d1b11749bd70829`
- Phase 3 manifest `22cfe7b4af588e14ed60a4465a861eb9f177b11a34ec77f94bb26c3d420d69fb`
- Phase 4 manifest `bb2fe211685fc664b4ec5ca4cf4efbc73d25d2d206a989e159172a0481416876`
- Frozen snapshot: 119 files checked; no changes allowed.

Any mismatch aborts generation. No script retrains models, refits calibrators, changes frozen thresholds, or regenerates frozen datasets/splits.

## 5. Expected evidence scopes and outputs

- **Grouped CV:** training-only model/calibration comparison (`results/phase2/`, `results/phase3/`).
- **Calibration-stage CRC:** threshold selection and corrected bounds on the 608-row calibration partition only.
- **Locked-test evaluation:** descriptive single-split metrics (`results/phase4/`).
- **Weeks 7-8:** offline gate replay (`results/gate/`) and comparative tables/figures (`results/comparison/`, `reports/figures/`).
- **Phase 5A:** `results/phase5/schema_drift/`, `reports/phase5/SCHEMA_DRIFT_REPORT.md`.
- **Phase 5B:** `results/phase5/window_recalibration/`, `reports/phase5/WINDOW_RECALIBRATION_REPORT.md`.
- **Phase 5C:** `results/phase5/cross_model/`, `reports/phase5/CROSS_MODEL_REPORT.md` (blocked status when Llama unavailable).
- **Consolidated Phase 5:** `results/phase5/phase5_comparison.csv`, `results/phase5/phase5_comparison_summary.json`, four figures under `reports/phase5/figures/`.
- **Final report:** `reports/FINAL_PROJECT_REPORT.md` (18 sections).

## 6. Known limitations for reproduction

- Actual Qwen schema-drift re-inference is not reproduced: no local Qwen weights and no GPU. Phase 5A carries frozen token/log-probability features unchanged and recomputes only exact schema-matching features; it is explicitly a synthetic feature-level diagnostic.
- Llama cross-model inference is blocked locally; Phase 5C records the blocker and generates no features/predictions.
- The Phase 3 500-1,000 repeated-split realized-risk audit was not completed and is documented as deferred, not simulated.
- Raw benchmark data are potentially restricted; reproducibility assumes authorized access to the supplied local files.
- No API keys or credentials are required. Do not add secrets to the repository.
