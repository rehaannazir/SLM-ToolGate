# SLM-ToolGate · ToolGuard

**Distribution-free conformal risk control for selective tool execution in small language model agents.**

This repository contains the frozen Phase 1–5 research project **SLM-ToolGate** and its local, read-only Streamlit application **ToolGuard** (`app.py`). ToolGuard estimates tool-call failure risk with a frozen LightGBM Configuration C model, maps scores to calibrated failure probabilities with a frozen Platt calibrator, and applies a frozen group-level conformal risk control (CRC) threshold to decide `EXECUTE` or `ABSTAIN`.

> **Local-only, offline project.** No GitHub authentication, remote Git operation, cloud service, API key, or network access is required. ToolGuard performs fresh inference on **recorded benchmark feature vectors** from the locked test split. It does **not** generate new Qwen responses for arbitrary prompts and does **not** execute external tools.

**Frozen primary policy:** `LightGBM C` → `Platt` → group CRC on `group_id_near_0.9` groups, `alpha = 0.05`, `lambda = 0.17501723653727247`, loss unit `near_duplicate_groups`; **execute iff calibrated `p_fail <= lambda`**. The threshold, model, calibrator, dataset, split, and Phase 1–4 artifacts are frozen and verified by SHA-256.

> **Scope and non-claims.** Grouped CV, calibration-partition CRC, locked-test evaluation, Weeks 7–8 replay/comparison, and Phase 5 exploratory diagnostics are distinct evidence scopes. A single frozen locked test split and the Phase 5 diagnostics do not prove a distribution-free deployment guarantee. CRC controls bounded joint/group-level execution-failure loss under exchangeability assumptions; it does **not** control the conditional failure rate among executed calls.

## Quick start: run ToolGuard

```powershell
# From the SLM-ToolGate project root
$env:PYTHONIOENCODING = "utf-8"
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the printed local URL (normally `http://localhost:8501`). Go to **Live Risk Assessment**, choose a verified preset such as `java_10`, and click **Run fresh inference**.

See the beginner-friendly [Installation Guide](docs/01_INSTALLATION_GUIDE.md) and the [Documentation Index](docs/00_DOCUMENTATION_INDEX.md) for all guides.

## ToolGuard pages

| Page | What it shows |
|---|---|
| **System Overview** | Headline locked-test results, frozen policy, pipeline, evidence-scope warning |
| **Live Risk Assessment** | Select a real locked-test record, inspect fields and 18 exact features, run fresh inference, compare with frozen Phase 4, and reveal ground truth only after inference |
| **Model Performance** | Frozen model/calibration comparison, selected policy metrics, category diagnostics, existing figures |
| **Dataset Explorer** | Cohort/split summaries, category explorer, missingness/feature explorer, EDA figures |
| **How the System Works** | Plain-language and technical explanation of schema, calibration, CRC rule, and limitations |
| **Research Experiments** | Phase 5A synthetic schema drift, Phase 5B window recalibration, Phase 5C blocked Llama check, consolidated comparison |
| **System Information** | Live frozen-artifact integrity checks, runtime/policy details, full 608-row fresh inference verification, documentation map |

### Verified live presets

| Record ID | Expected decision | Frozen calibrated `p_fail` | Revealed label (after inference) |
|---|---|---:|---|
| `java_10` | EXECUTE | 0.067227 | `y_loss = 0` (success) |
| `java_14` | ABSTAIN | 0.346912 | `y_loss = 1` (failure) |
| `live_multiple_226-100-0` | ABSTAIN | 0.321954 | `y_loss = 1` (failure; approved structural missingness handled by frozen median imputer) |

The application calls the existing `src/gate/risk_gate.py` `RiskGate.evaluate()` directly for every click. It never duplicates or mocks prediction, calibration, or policy logic.

## Key results (descriptive frozen evidence)

- **Dataset:** 2,431 official-AST rows / 2,296 near-duplicate groups across 10 categories; 593 failures (24.39%). Group-disjoint split: 1,215 train / 608 calibration / 608 locked test with zero group overlap.
- **Model selection (training grouped CV):** LightGBM C selected with mean AP 0.6857 (marginal edge over Random Forest C 0.6821 and Logistic Regression C 0.6700; no superiority claim).
- **Calibration selection (training grouped CV):** Platt scaling Brier 0.1243, ECE 0.0187; fitted on training OOF predictions only and frozen.
- **Locked-test probability metrics (descriptive):** calibrated Brier 0.1071, ECE 0.0499, AP 0.7723, ROC-AUC 0.8790.
- **Frozen primary policy on locked test (descriptive):** 350/608 executed (coverage 0.5757), 24 executed failures, empirical joint risk 0.0395, group mean bounded loss 0.0415, conditional failure rate 0.0686 (> alpha; not controlled by CRC).
- **All-execute baseline:** 608 executed, 148 failures, joint risk 0.2434; the frozen policy avoids 124 executed failures (83.78% of baseline failures) at a coverage cost of 42.4 percentage points.
- **Weeks 7–8 offline replay:** 608 records, 0 decision mismatches with Phase 4.
- **Phase 5A synthetic schema drift** (seed `20261230`, 20% parameter rename; feature-level synthetic only, not actual Qwen re-inference): coverage fell to 0.3865, joint risk rose to 0.0609, group loss rose to 0.0606. Token/log-probability features were not fabricated.
- **Phase 5B window recalibration** at k = 50/100/200/400 groups (250 deterministic windows each, seed base `20261230`): finite-sample variability was large at small k; no conditional-rate control or new guarantee is claimed.
- **Phase 5C optional Llama check:** blocked (CPU-only environment, no local Llama weights/runtime, no reachable Ollama Llama service); zero predictions were generated.

Full evidence, formulas, and caveats: [`reports/FINAL_PROJECT_REPORT.md`](reports/FINAL_PROJECT_REPORT.md) and [`reports/06_MODEL_PERFORMANCE_AND_VALIDATION.md`](reports/06_MODEL_PERFORMANCE_AND_VALIDATION.md).

## Validation commands

Run from the project root:

```powershell
$env:PYTHONIOENCODING = "utf-8"

# Complete pytest suite (existing 158 research tests + new ToolGuard tests)
python scripts/run_tests.py

# Repository structure, links, forbidden-framework, config, integrity, manifest checks
python scripts/check_repository.py

# Verify every artifact in artifacts/manifest.json
python scripts/verify_artifacts.py

# Fresh RiskGate inference for all 608 locked-test rows vs frozen Phase 4
python scripts/verify_fresh_inference.py

# Launch the real Streamlit server briefly and check HTTP health
python scripts/smoke_test_streamlit.py

# Execute both analysis notebooks in temporary copies
python scripts/run_notebooks.py
```

Existing research reproduction commands are preserved (see [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md)):

```powershell
python -m pytest -q
python src/run_project_pipeline.py
python src/run_phase5_pipeline.py
```

## Repository layout

```text
SLM-ToolGate/
├── app.py                      # ToolGuard Streamlit application (7 pages)
├── configs/                    # YAML configs mirrored to frozen gate constants
├── src/
│   ├── gate/                   # Frozen RiskGate implementation (unchanged)
│   ├── slm_toolgate/           # New read-only application service layer
│   └── ...                     # Existing Phase 1–5 scripts (unchanged)
├── data/                       # Frozen local data (ignored by Git; licensing caution)
├── models/                     # Frozen local model/calibrator (ignored by Git)
├── results/                    # Frozen local research results (ignored by Git)
├── reports/                    # Existing research reports + new audit/EDA/execution reports
├── docs/                       # Numbered guides + preserved EDA PDF/reference text
├── notebooks/                  # Executed walkthrough + evidence review notebooks
├── scripts/                    # Test, manifest, repository, notebook, smoke-test scripts
├── artifacts/manifest.json     # SHA-256 + byte size manifest of deliverables
├── tests/                      # Existing 158-test suite + new ToolGuard tests
├── .github/workflows/          # CPU-only honest CI checks
├── .streamlit/config.toml      # Local Streamlit theme/server config
├── README.md                   # This file
├── DATA_CARD.md                # Data provenance, labels, splits, governance
├── REPRODUCIBILITY.md          # Deterministic seeds, commands, hashes
└── LICENSE                     # MIT for original code/docs; data excluded
```

## Documentation map

Start at [`docs/00_DOCUMENTATION_INDEX.md`](docs/00_DOCUMENTATION_INDEX.md).

- [`docs/01_INSTALLATION_GUIDE.md`](docs/01_INSTALLATION_GUIDE.md) — installation, launch, first-run checklist.
- [`docs/02_TOOLGUARD_USER_GUIDE.md`](docs/02_TOOLGUARD_USER_GUIDE.md) — every ToolGuard page and live demo walkthrough.
- [`docs/03_SYSTEM_GUIDE.md`](docs/03_SYSTEM_GUIDE.md) — architecture, inference flow, validation, calibration, CRC.
- [`docs/04_DATA_AND_FEATURES.md`](docs/04_DATA_AND_FEATURES.md) — dataset, splits, 18-feature schema, missingness, governance.
- [`docs/05_REPRODUCIBILITY_AND_TESTING.md`](docs/05_REPRODUCIBILITY_AND_TESTING.md) — scripts, tests, manifest, notebooks, CI.
- [`docs/06_PRESENTATION_GUIDE.md`](docs/06_PRESENTATION_GUIDE.md) — 12-section presentation and live demo script.
- [`docs/07_TROUBLESHOOTING_AND_FAQ.md`](docs/07_TROUBLESHOOTING_AND_FAQ.md) — common errors and honest scope answers.
- [`reports/00_REPOSITORY_AUDIT.md`](reports/00_REPOSITORY_AUDIT.md) — pre-restructuring audit.
- [`reports/05_EDA_REPORT.md`](reports/05_EDA_REPORT.md) — EDA report from the supplied PDF and frozen cohort.
- [`reports/06_MODEL_PERFORMANCE_AND_VALIDATION.md`](reports/06_MODEL_PERFORMANCE_AND_VALIDATION.md) — consolidated model/CRC/Phase 5 evidence.
- [`reports/RESTRUCTURING_CHANGELOG.md`](reports/RESTRUCTURING_CHANGELOG.md) — what changed and what stayed frozen.
- [`reports/FINAL_PROJECT_REPORT.md`](reports/FINAL_PROJECT_REPORT.md) — authoritative 18-section Phase 1–5 research report.
- [`reports/FINAL_PRESENTATION_OUTLINE.md`](reports/FINAL_PRESENTATION_OUTLINE.md) — existing 12-section research outline.
- [`reports/FINAL_EXECUTION_REPORT.md`](reports/FINAL_EXECUTION_REPORT.md) — final local validation and execution report.
- [`reports/phase5/PHASE5_EXECUTION_SUMMARY.md`](reports/phase5/PHASE5_EXECUTION_SUMMARY.md) — Phase 5 A–K summary and outstanding issues.
- [`DATA_CARD.md`](DATA_CARD.md) — dataset composition, labels, splits, licensing status.
- [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) — commands, pinned environment, hashes, deterministic behavior.
- [`requirements.txt`](requirements.txt) — pinned Python dependencies.

## Project architecture

```text
Streamlit UI (app.py)
  └── src/slm_toolgate services (read-only wrappers)
        ├── config.py     YAML + consistency check against frozen gate constants
        ├── data.py       frozen cohort/split/raw/predictions; label redaction
        ├── model.py      exact 18 features → RiskGate.evaluate(); frozen comparison
        ├── metrics.py    reads frozen evidence tables/JSON/figures
        ├── integrity.py  frozen gate verification + artifact manifest verification
        └── paths.py      repository path resolution
              │
              ▼
Existing frozen src/gate/ (unchanged)
  ├── gate_config.py    hashes, feature list, policy constants, verification
  ├── risk_gate.py      validation + LightGBM + Platt + CRC decision
  └── schemas.py        GateConfig / GateResult
```

## Frozen artifact integrity

Key SHA-256 values (also verified programmatically by `scripts/check_repository.py` and inside the app):

| Artifact | SHA-256 |
|---|---|
| Official AST cohort | `8c9a838c3c285e4ce99ff858ceb1e52536a172e09a4b4cd3eb0c9c17a0fb86abd` |
| Frozen split | `787086867b9ff8f9ae34cb68d6a6416472c63e5741cc48bffd3fc5a83ddd25a1` |
| LightGBM C model | `53f178c177df94aae1e47a4bbe087394f058639d492f25e5787d8506930d88b5` |
| Platt calibrator | `922024cc6138979e9d6c06cc24cdabd288d383ccb0e0860e0d1b11749bd70829` |
| Phase 3 manifest | `22cfe7b4af588e14ed60a4465a861eb9f177b11a34ec77f94bb26c3d420d69fb` |
| Phase 4 manifest | `bb2fe211685fc664b4ec5ca4cf4efbc73d25d2d206a989e159172a0481416876` |
| Phase 3 CRC results | `5768a655df58c834975ff2c0891e0a4d7616d7bfa41777c7e35ff6197e7e2426` |

All 119 frozen Phase 1–4 files are verified unchanged by `verify_all_frozen_artifacts()`. `artifacts/manifest.json` additionally tracks supporting outputs, reports, docs, and app/script/test files; verify with `python scripts/verify_artifacts.py`.

## Preserved EDA source

The supplied 6-page EDA PDF is preserved unmodified at [`docs/references/EDA_Original_Report.pdf`](docs/references/EDA_Original_Report.pdf) (SHA-256 `ad3f148451e44dd3cbab32e1b1615168f5d78cc8506e52c994563474bb28cd22`). Extracted text is available at [`docs/references/EDA_Extracted_Text.txt`](docs/references/EDA_Extracted_Text.txt). Interpretation, cross-checks, and material caveats are in [`reports/05_EDA_REPORT.md`](reports/05_EDA_REPORT.md).

## Data, licensing, and security

- **License:** Original project code, documentation, and figures are released under the [MIT License](LICENSE). **Third-party benchmark-derived data, model artifacts, and derived result files are not relicensed**; see [`DATA_CARD.md`](DATA_CARD.md).
- **Ignored by Git by default:** `data/`, `models/`, and `results/` are listed in `.gitignore` because benchmark-derived material may be restricted. Restore authorized local artifacts before running the full app/tests.
- **No secrets:** No credentials, API keys, private user data, or secrets are required or stored. Scripts and the app are offline; the optional Phase 5C probe only checks a local Ollama endpoint and generated no data.
- **Do not** publicly redistribute raw benchmark files, processed tables containing raw schemas/queries/ground truth/model outputs, model artifacts, or derived result tables without confirming upstream BFCL/Gorilla licensing and institutional policy.

## Known limitations (explicit non-claims)

- ToolGuard runs fresh inference only on frozen recorded benchmark feature vectors; it does not call Qwen2.5 to generate responses for arbitrary prompts and does not execute tools.
- Locked-test results are descriptive for one frozen split; exchangeability and deployment safety are not proved.
- CRC does not control the conditional failure rate among executed calls (`0.0686 > alpha = 0.05` on the locked test).
- Phase 5A schema drift is a synthetic **feature-level** perturbation; token/log-probability features were held fixed and never fabricated. It is not actual Qwen re-inference.
- Phase 5C Llama cross-model inference is blocked locally; zero Llama predictions/features were produced.
- The Phase 3 repeated-split realized-risk audit (500–1,000 splits) remains deferred; Phase 5B window diagnostics are separate and do not replace it.
- Upstream BFCL source JSON was not supplied; benchmark licensing/provenance and human label adjudication remain unresolved.
- Configuration C retains schema-alignment/context features that may act as benchmark proxies; they are not established as deployment-safe.

## Citation

This is a local research project. Author/project metadata is in [`pyproject.toml`](pyproject.toml) (`SLM-ToolGate contributors`). If you share reports externally, cite the repository title, frozen policy identifier `group_crc_alpha_0.05`, and the supplied `reports/FINAL_PROJECT_REPORT.md`; do not redistribute restricted benchmark data alongside it.
