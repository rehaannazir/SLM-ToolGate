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

Open the printed local URL (normally `http://localhost:8501`). Go to **Risk Assessment**, choose a verified preset such as `java_10`, click **RUN RISK ASSESSMENT**, inspect the frozen Phase 4 comparison, and use **REVEAL RECORDED OUTCOME** only when you want to display the recorded label.

See the beginner-friendly [Installation Guide](docs/01_INSTALLATION_GUIDE.md) and the [Documentation Index](docs/00_DOCUMENTATION_INDEX.md) for all guides.

## Interface and visual system

ToolGuard uses a single restrained dark research-console design: deep slate surfaces (`#0A0F14`, `#0E151D`, `#121C26`, `#17232E`), translucent borders, high-legibility text (`#EAF2F5`, `#99ABB6`, `#6F8290`), and semantic accents for actions and evidence states (`#67E3D0` teal, `#80A7FF` blue, `#65D6A5` green, `#F0BC72` amber, `#F07D85` rose). A custom sidebar shell replaces the default Streamlit radio navigation, shared Plotly templates keep charts visually consistent, and reusable HTML/CSS components keep cards, callouts, tables, and headings consistent across pages. CSS and theme tokens live in `src/slm_toolgate/ui/theme.py`; page logic lives in `src/slm_toolgate/ui/pages/`.

## ToolGuard destinations

| Destination | What it shows |
|---|---|
| **Overview** | Headline locked-test results, risk–coverage and decision-footprint charts, frozen policy, decision flow, evidence-scope warning and preset summary |
| **Risk Assessment** | Select any of the 608 locked-test records or a verified preset, inspect label-safe context and the grouped 18-feature Configuration C vector, run fresh `RiskGate` inference on explicit click, compare with frozen Phase 4, and reveal the recorded outcome only after a separate explicit action |
| **Model Performance** | Frozen model/calibration comparison charts and tables, selected policy metrics, category diagnostics, and existing figures with scope captions |
| **Dataset Explorer** | Cohort/split charts and summaries, category explorer, approved structural missingness, interactive feature summaries, and EDA figures |
| **Methodology** | Seven-stage evidence pipeline, end-to-end decision path, exact 18-feature schema, calibration formula, CRC rule, evidence scopes, and explicit limitations |
| **Research Experiments** | Offline replay cards; Phase 5A synthetic schema drift, Phase 5B window recalibration, Phase 5C blocked Llama check, and consolidated comparison |
| **System Diagnostics** | Actual artifact availability, dependency, configuration, schema, hash, manifest and runtime checks; on-demand **VERIFY COMPLETE LOCKED TEST** across all 608 records; documentation map and limitations |

### Verified live presets

| Record ID | Expected decision | Frozen calibrated `p_fail` | Revealed label (only after explicit reveal) |
|---|---|---:|---|
| `java_10` | EXECUTE | 0.067227 | `y_loss = 0` (success) |
| `java_14` | ABSTAIN | 0.346912 | `y_loss = 1` (failure) |
| `live_multiple_226-100-0` | ABSTAIN | 0.321954 | `y_loss = 1` (failure; all three approved structural-missing features imputed by the frozen median imputer) |

Preset decisions are verified against frozen Phase 4 predictions at load time. The application calls the existing `src/gate/risk_gate.py` `RiskGate.from_artifacts()` / `RiskGate.evaluate()` implementation for every click through `src/slm_toolgate/services/inference_service.py`. It never duplicates or mocks prediction, calibration, or policy logic. Before inference and reveal, ground-truth values and label fields are absent from the UI and session state; UI preset metadata has `y_loss` stripped.

## Screenshots (browser visual QA)

Captured at 1440×900 from the real Streamlit server and reviewed for layout, contrast, labels, and state behavior (details in [`reports/UI_REDESIGN_AND_QA.md`](reports/UI_REDESIGN_AND_QA.md)).

| Destination / state | Screenshot |
|---|---|
| Overview | [`01_overview.png`](docs/screenshots/01_overview.png) |
| Risk Assessment — pre-inference (label hidden) | [`02_risk_assessment_pre_inference.png`](docs/screenshots/02_risk_assessment_pre_inference.png) |
| Risk Assessment — EXECUTE result | [`03_risk_assessment_execute.png`](docs/screenshots/03_risk_assessment_execute.png) |
| Risk Assessment — ABSTAIN result | [`04_risk_assessment_abstain.png`](docs/screenshots/04_risk_assessment_abstain.png) |
| Risk Assessment — revealed recorded outcome | [`05_risk_assessment_revealed.png`](docs/screenshots/05_risk_assessment_revealed.png) |
| Model Performance | [`06_model_performance.png`](docs/screenshots/06_model_performance.png) |
| Dataset Explorer | [`07_dataset_explorer.png`](docs/screenshots/07_dataset_explorer.png) |
| Methodology | [`08_methodology.png`](docs/screenshots/08_methodology.png) |
| Research Experiments | [`09_research_experiments.png`](docs/screenshots/09_research_experiments.png) |
| System Diagnostics | [`10_system_diagnostics.png`](docs/screenshots/10_system_diagnostics.png) |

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

# Complete pytest suite (existing research tests + ToolGuard tests)
python scripts/run_tests.py

# Repository structure, links, forbidden-framework, architecture boundary, config, integrity, manifest checks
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

## Repository layout (actual)

```text
SLM-ToolGate/
├── app.py                              # Thin Streamlit router (custom navigation + page dispatch)
├── .streamlit/config.toml              # Dark theme + headless server config
├── configs/                            # project/model/features/crc YAML mirrored to frozen gate
├── src/
│   ├── gate/                           # Frozen RiskGate implementation (unchanged)
│   ├── slm_toolgate/
│   │   ├── config/                     # __init__.py (exports) + settings.py (YAML + validation)
│   │   ├── data/                       # __init__.py (exports) + data_repository.py (frozen reads, redaction)
│   │   ├── domain/                     # __init__.py + schemas.py (InferenceOutcome, IntegrityCheck)
│   │   ├── services/                   # dataset/evaluation/inference/integrity/system services
│   │   ├── analytics/                  # metrics.py transforms + visualizations.py (shared dark Plotly)
│   │   ├── ui/
│   │   │   ├── theme.py                # Palette, tones, global CSS
│   │   │   ├── navigation.py           # Custom sidebar shell + destination metadata
│   │   │   ├── state.py                # Navigation, label-safe inference/reveal state
│   │   │   ├── cache.py                # Cached config/data/metrics/figures/RiskGate resources
│   │   │   ├── components/             # layout, features (grouped 18), figures, result
│   │   │   └── pages/                  # Seven destination page modules
│   │   ├── utils/                      # paths.py + formatting.py
│   │   ├── model.py / metrics.py / integrity.py / paths.py   # Compatibility re-export shims
│   │   └── __init__.py
│   └── ...                             # Existing Phase 1–5 scripts (unchanged)
├── data/                               # Frozen local data (ignored by Git; licensing caution)
├── models/                             # Frozen local model/calibrator (ignored by Git)
├── results/                            # Frozen local research results (ignored by Git)
├── reports/                            # Research reports + audit/QA/redesign/execution reports
├── docs/                               # Numbered guides, references/, screenshots/
├── notebooks/                          # Executed walkthrough + evidence review notebooks
├── scripts/                            # Test, manifest, repository, notebook, smoke-test scripts
├── artifacts/manifest.json             # SHA-256 + byte size manifest of deliverables
├── tests/                              # Existing research tests + ToolGuard test modules
├── .github/workflows/                  # CPU-only honest CI checks
├── README.md / DATA_CARD.md / REPRODUCIBILITY.md / LICENSE
```

## Project architecture

```mermaid
flowchart TD
    A[app.py thin router] --> B[ui/navigation.py sidebar shell]
    B --> C[ui/pages/* seven destinations]
    C --> D[ui/components/* layout, features, figures, result]
    C --> E[ui/cache.py cached read-only services]
    C --> F[ui/state.py label-safe session transitions]
    E --> G[services/* dataset, evaluation, integrity, system]
    E --> H[services/inference_service.py]
    F --> I[data/data_repository.py reveal_ground_truth]
    H --> J[get_feature_vector - exact 18 features]
    H --> K[gate/RiskGate.from_artifacts]
    K --> L[gate/RiskGate.evaluate]
    H --> M[compare with frozen Phase 4]
    G --> N[config/settings.py + utils/paths.py]
    G --> O[frozen data/results artifacts]
    I --> O
```

```text
Streamlit UI layer (app.py + src/slm_toolgate/ui)
  ├── theme.py / navigation.py / state.py / cache.py
  ├── components/ (layout, features, figures, result)
  └── pages/ (overview, risk_assessment, model_performance, dataset_explorer,
              methodology, research_experiments, system_diagnostics)
        │
        ▼
Service layer (src/slm_toolgate/services + domain + analytics + config + data)
  ├── inference_service.py     exact 18 features → RiskGate.evaluate(); frozen comparison
  ├── dataset_service.py       frozen summaries, presets
  ├── evaluation_service.py    frozen evidence tables/JSON/figures
  ├── integrity_service.py     frozen gate verification + manifest verification
  ├── system_service.py        availability, config, schema, environment, dependencies
  └── compatibility shims      model.py / metrics.py / integrity.py / paths.py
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

## Documentation map

Start at [`docs/00_DOCUMENTATION_INDEX.md`](docs/00_DOCUMENTATION_INDEX.md).

- [`docs/01_INSTALLATION_GUIDE.md`](docs/01_INSTALLATION_GUIDE.md) — installation, launch, first-run checklist.
- [`docs/02_TOOLGUARD_USER_GUIDE.md`](docs/02_TOOLGUARD_USER_GUIDE.md) — redesigned destinations and live demo walkthrough.
- [`docs/03_SYSTEM_GUIDE.md`](docs/03_SYSTEM_GUIDE.md) — architecture, module map, inference flow, validation, calibration, CRC.
- [`docs/04_DATA_AND_FEATURES.md`](docs/04_DATA_AND_FEATURES.md) — dataset, splits, 18-feature schema, missingness, governance.
- [`docs/05_REPRODUCIBILITY_AND_TESTING.md`](docs/05_REPRODUCIBILITY_AND_TESTING.md) — scripts, tests, manifest, notebooks, CI.
- [`docs/06_PRESENTATION_GUIDE.md`](docs/06_PRESENTATION_GUIDE.md) — 12-section presentation and live demo script.
- [`docs/07_TROUBLESHOOTING_AND_FAQ.md`](docs/07_TROUBLESHOOTING_AND_FAQ.md) — common errors and honest scope answers.
- [`reports/UI_AND_ARCHITECTURE_AUDIT.md`](reports/UI_AND_ARCHITECTURE_AUDIT.md) — pre-redesign audit of the 19 requested areas.
- [`reports/UI_REDESIGN_AND_QA.md`](reports/UI_REDESIGN_AND_QA.md) — visual redesign verification and real browser QA log.
- [`reports/RESTRUCTURING_CHANGELOG.md`](reports/RESTRUCTURING_CHANGELOG.md) — what changed, moved, or was cleaned and why.
- [`reports/FINAL_REDESIGN_EXECUTION_REPORT.md`](reports/FINAL_REDESIGN_EXECUTION_REPORT.md) — final redesign validation and delivery report.
- [`reports/FINAL_PROJECT_REPORT.md`](reports/FINAL_PROJECT_REPORT.md) — authoritative 18-section Phase 1–5 research report.
- [`reports/FINAL_EXECUTION_REPORT.md`](reports/FINAL_EXECUTION_REPORT.md) — prior restructuring validation and execution report.
- [`reports/phase5/PHASE5_EXECUTION_SUMMARY.md`](reports/phase5/PHASE5_EXECUTION_SUMMARY.md) — Phase 5 A–K summary and outstanding issues.
- [`DATA_CARD.md`](DATA_CARD.md) — dataset composition, labels, splits, licensing status.
- [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) — commands, pinned environment, hashes, deterministic behavior.
- [`requirements.txt`](requirements.txt) — pinned Python dependencies.

## Citation

This is a local research project. Author/project metadata is in [`pyproject.toml`](pyproject.toml) (`SLM-ToolGate contributors`). If you share reports externally, cite the repository title, frozen policy identifier `group_crc_alpha_0.05`, and the supplied `reports/FINAL_PROJECT_REPORT.md`; do not redistribute restricted benchmark data alongside it.
