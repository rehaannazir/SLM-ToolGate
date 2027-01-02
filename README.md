# SLM-ToolGate · ToolGuard

**Distribution-free conformal risk control for selective tool execution in small language model agents.**

[![Python](https://img.shields.io/badge/Python-3.11%E2%80%933.13-blue.svg)](#quick-start)
[![Release](https://img.shields.io/badge/release-v4.0.0--rc.1-teal.svg)](CHANGELOG.md)
[![License](https://img.shields.io/badge/license-MIT%20(original%20work)-green.svg)](LICENSE)

SLM-ToolGate is a frozen Phase 1–5 research project with a local Streamlit
application, **ToolGuard**, for risk assessment of recorded tool calls and an
explicit opt-in **Live Playground** route. Given an 18-feature vector from the
locked test split, ToolGuard estimates tool-call failure risk with a frozen
**LightGBM Configuration C** model, maps the raw score to a calibrated failure
probability with a frozen **Platt** calibrator, and applies a frozen **group
conformal risk control (CRC)** threshold to decide `EXECUTE` or `ABSTAIN`.

> **Scope.** Each of the seven offline research destinations of ToolGuard performs fresh inference on **recorded benchmark feature
> vectors** from the locked test split. Each offline destination does **not** generate new Qwen responses for arbitrary prompts and does **not** execute external tools.
> Those offline pages require no API keys, cloud service, or GPU.
>
> The eighth destination, **Live Playground**, is a separate explicit live route:
> it loads the pinned `Qwen/Qwen2.5-3B-Instruct` model FP16 on CUDA (no CPU
> fallback), extracts the 18 frozen features, calls the unchanged frozen
> RiskGate, enforces ToolGuard allowlist/argument policy, may run allowlisted
> pure tools in a fresh worker subprocess only on `EXECUTE`, and writes real
> monitoring/JSONL audit events. It fails closed on CPU-only hosts, requires an
> explicit **LOAD PINNED QWEN MODEL** click, and is not a per-call safety
> guarantee. See [`docs/LIVE_PLAYGROUND_GUIDE.md`](docs/LIVE_PLAYGROUND_GUIDE.md).

**Frozen primary policy:** `LightGBM C` → `Platt` → `group_crc_alpha_0.05`
on `group_id_near_0.9` groups, `alpha = 0.05`,
`lambda = 0.17501723653727247`, loss unit `near_duplicate_groups`;
**execute iff calibrated `p_fail <= lambda`**.

> **Source-only checkout notice.** `data/`, `models/`, and `results/` are
> excluded from Git because benchmark-derived material is not cleared for
> redistribution. A GitHub clone alone is **not fully runnable** for ToolGuard,
> fresh inference, or the full research suite. See
> [`docs/ARTIFACTS_AND_DATA_SETUP.md`](docs/ARTIFACTS_AND_DATA_SETUP.md) for the
> inventory, hashes, and authorized provisioning steps.

## Research objective and problem

Small language model agents can call external tools with malformed names,
incorrect arguments, or unsupported parameters. Executing every predicted tool
call propagates failures; rejecting every call destroys utility. This project
studies **selective tool execution**: estimate the probability that a proposed
call will fail, calibrate that probability, and apply a risk-controlled
abstention policy on held-out near-duplicate groups.

The scientific contribution is a frozen, auditable pipeline over a 2,431-row
official AST cohort derived from a Qwen2.5-3B-Instruct run over BFCL V5.2
tasks:

- **Cohort:** 2,431 rows / 2,296 near-duplicate groups / 10 categories; 593
  failures (24.39%).
- **Group-disjoint split:** 1,215 train / 608 calibration / 608 locked test,
  zero group overlap.
- **Model:** Configuration C (18 features), LightGBM selected on training
  grouped CV.
- **Calibration:** Platt scaling fitted on training out-of-fold predictions and
  frozen.
- **Policy:** group-level CRC (`alpha = 0.05`) yielding frozen
  `lambda = 0.17501723653727247`.

## ML pipeline

```mermaid
flowchart LR
    A["Recorded locked-test<br/>18-feature vector"] --> B["Frozen LightGBM<br/>Configuration C"]
    B --> C["Raw failure score"]
    C --> D["Frozen Platt<br/>calibrator"]
    D --> E["Calibrated p_fail"]
    F["Frozen group CRC<br/>alpha = 0.05<br/>lambda = 0.17501723653727247"] --> G{"p_fail <= lambda ?"}
    E --> G
    G -->|Yes| H["EXECUTE"]
    G -->|No| I["ABSTAIN / escalate"]
    H --> J["Recorded outcome only<br/>after explicit reveal"]
    I --> J
```

Training grouped CV and calibration-partition CRC selection are kept strictly
separate from locked-test evaluation. Phase 5 diagnostics are exploratory and
do not replace a deployment guarantee.

## Version history

| Release | Focus | Key engineering/application content | Detailed docs |
|---|---|---|---|
| **V1.0.0** (`v1.0.0`) | Research foundation | Frozen Phase 1–5 research, first single-file ToolGuard app, service layer, notebooks, tests, manifest, validation reports | [`V1 overview`](docs/version-1/V1_OVERVIEW.md) · [`V1 release notes`](docs/releases/V1_RELEASE_NOTES.md) |
| **V2.0.0** (`v2.0.0`) | Engineering and ToolGuard refinement | Thin router + modular packages, seven final destinations, dark UI, label-safe explicit reveal, real diagnostics, browser QA, screenshots, expanded tests | [`V2 overview`](docs/version-2/V2_OVERVIEW.md) · [`V2 release notes`](docs/releases/V2_RELEASE_NOTES.md) |
| **V3.0.0** (historical commit `48d17d4`; annotated tag planned) | Operational ML system on frozen research | Stage 3 repeated-split audit, exact 18-feature extraction (all 18 `COMPLETE`), local-only Qwen adapter, adjudication infrastructure, process-isolated allowlisted execution, model registry, monitoring, drift detection, security profiles, production inference service, Docker assets, expanded tests | [`Research completion status`](RESEARCH_COMPLETION_STATUS.md) · [`Final V3 execution report`](reports/FINAL_V3_EXECUTION_REPORT.md) |
| **V4.0.0-rc.1** (release candidate; tag pending owner approval) | Live Playground + release documentation audit | Eighth Streamlit destination for the explicit opt-in live Qwen route (pinned FP16 CUDA, fail-closed), Colab launcher/diagnostics, notebooks 03/04, live-demo CLI/bundles, five new engineering/release docs, encoding and consistency repairs, expanded tests | [`Release and versioning`](docs/RELEASE_AND_VERSIONING.md) · [`Live Playground guide`](docs/LIVE_PLAYGROUND_GUIDE.md) |

Full lineage and tag policy are in [`VERSION_HISTORY.md`](VERSION_HISTORY.md);
release-by-release changes are in [`CHANGELOG.md`](CHANGELOG.md). V2 preserves
all frozen research and does **not** add live Qwen generation or external tool
execution. V4 adds an explicit opt-in Live Playground route while keeping the
seven offline destinations offline and all frozen research unchanged.

## V4 release candidate: Live Playground and release audit

V4 adds an explicit live path without changing any frozen model, calibrator,
threshold, split, label, feature definition, or original result:

- **Eighth Streamlit destination, Live Playground.** Accepts arbitrary user
  text, loads the pinned `Qwen/Qwen2.5-3B-Instruct` FP16 model on CUDA only
  (no CPU fallback), parses with the strict V5.2 parser, extracts all 18 frozen
  features fail-closed, calls the unchanged frozen `RiskGate`, enforces the
  ToolGuard allowlist/argument policy, can execute allowlisted pure handlers in
  a fresh worker process only on `EXECUTE`, and writes real monitoring/JSONL
  audit events. It fails closed on CPU-only hosts and requires explicit
  **LOAD PINNED QWEN MODEL** confirmation.
- **Live demo tooling.** Notebooks 03 (GPU runtime preflight) and 04 (live GPU
  demo with mutually exclusive Route A Streamlit / Route B notebook paths),
  bundle builder, Colab launcher, diagnostics, and a `--status-only` readiness
  probe. See [`docs/LIVE_PLAYGROUND_GUIDE.md`](docs/LIVE_PLAYGROUND_GUIDE.md),
  [`docs/LIVE_QWEN_INTEGRATION.md`](docs/LIVE_QWEN_INTEGRATION.md), and
  [`docs/RELEASE_AND_VERSIONING.md`](docs/RELEASE_AND_VERSIONING.md).
- **Documentation and reproducibility repair.** Added the Developer Onboarding
  Guide, Project Architecture, File Reference, Installation and Reproducibility
  guide, and Release and Versioning guide; fixed encoding artifacts and stale
  scope statements; made `scripts/run_notebooks.py` execute offline notebooks
  01/02 by default (`--include-live` opts into GPU notebooks 03/04); refreshed
  the excluded-artifact inventory and deterministic manifest.
- **Verification boundary.** Local CPU checks and deterministic fake-tensor
  tests do not prove live Qwen inference. The archived T4 evidence under
  `results/live_demo/` is for the notebook/kernel Route B path only. Browser
  Colab iframe rendering and live GPU Playground inference were not
  independently verified in this workspace; the candidate designation
  `v4.0.0-rc.1` records that boundary honestly.

## V3 operational upgrade (historical, frozen research preserved)

V3 adds an integrated operational ML layer on top of the unchanged V2 research.
No model, calibrator, threshold, split, label, or frozen Phase 1–4 artifact was
retrained, refit, relabeled, or rewritten.

- **Research completion:** a 1,000-split group-disjoint repeated-split audit
  with frozen model/calibrator/group CRC (`results/v3/stage3_repeated_splits/`,
  `reports/REPEATED_SPLIT_ANALYSIS_REPORT.md`); Stage 4 live Qwen schema drift
  is honestly `BLOCKED` with zero fabricated predictions (no local weights,
  CPU-only host); Stage 5 Llama cross-model is `DEFERRED — Single-model
  research scope selected for this release.` (zero predictions, no Llama code).
- **Feature extraction:** exact 18-feature extractor with all 18/18 features
  `COMPLETE`. The recovered original V5.2 notebook supplies exact formulas for
  `arg_grounding_frac` (3,175/3,175 present values exact, 0 missing-pattern
  mismatches) and `query_tool_cosine` (3,134/3,134 within `1e-6`, MAE `8.05e-8`,
  max abs error `5.30e-7`, 0 missing-pattern mismatches). Live extraction stays
  **fail-closed**: any non-`COMPLETE` status blocks the frozen `RiskGate` with
  `partial_or_unverified_features_blocked` with no score, monitoring event, or
  execution. The frozen 608-row precomputed-vector replay path remains exact.
- **Adapters and inference:** local-only single-model Qwen Transformers adapter
  (no silent downloads; cache availability requires real weight files) and a
  production inference service that combines extraction, the frozen `RiskGate`,
  monitoring, and optional controlled execution.
- **Operations:** append-only frozen model registry, privacy-preserving
  monitoring store, PSI/KS/schema-signature drift detection, process-isolated
  allowlist-only controlled tool execution with redacted audit logs, runtime
  security profiles, request validation/rate limiting/API-key checks.
- **Adjudication:** human review schemas, blank pilot template/register,
  rubric, reviewer instructions, and Cohen kappa / Krippendorff alpha tooling.
  No labels are invented; real reviewer results remain `BLOCKED`.
- **Delivery:** `Dockerfile`, `docker-compose.yml`, `.dockerignore`,
  `scripts/healthcheck.py`, `scripts/validate_project.py`, expanded tests, and
  updated docs/reports.

V3 remains **local-only by default**: the offline research pages do not generate
live Qwen responses in this CPU environment (pinned weights absent), and
controlled execution is disabled in every shipped runtime profile. The
separate **Live Playground** destination is an explicit opt-in live route
using the same production services; it fails closed on CPU-only hosts, has
its own explicit Playground execution toggle, and changes no shipped profile.
No new web framework or second inference stack was added. See [`RESEARCH_COMPLETION_STATUS.md`](RESEARCH_COMPLETION_STATUS.md)
and [`reports/FINAL_V3_EXECUTION_REPORT.md`](reports/FINAL_V3_EXECUTION_REPORT.md)
for the six-status readiness matrix and exact validation evidence. Final
evidence is in [`reports/FINAL_COMPLETION_AUDIT.md`](reports/FINAL_COMPLETION_AUDIT.md),
[`reports/V3_FINAL_GAP_AUDIT.md`](reports/V3_FINAL_GAP_AUDIT.md), and the
verification reports under [`reports/v3/`](reports/v3/).

## V2 ToolGuard features

- **Thin entry point and modular architecture:** `app.py` is a router over
  `src/slm_toolgate/{config,data,domain,services,analytics,ui,utils}`. Legacy
  imports remain supported through compatibility shims (`model.py`,
  `metrics.py`, `integrity.py`, `paths.py`).
- **Enforced service boundary:** the UI never imports `gate`, `joblib`, or
  `lightgbm`; only `services/inference_service.py` calls
  `RiskGate.from_artifacts()` and `gate.evaluate(feature_vector)`.
- **Dark research-console design system:** shared theme tokens in
  `ui/theme.py`, reusable layout/result/feature/figure components, custom
  grouped sidebar navigation, and shared Plotly styling.
- **Label-safe assessment:** ground-truth fields are redacted from public
  record views and labels remain hidden until fresh inference finishes and the
  user explicitly clicks **REVEAL RECORDED OUTCOME**. Switching records clears
  prior results and re-hides labels.
- **Three verified presets:** `java_10` (EXECUTE), `java_14` (ABSTAIN), and
  `live_multiple_226-100-0` (ABSTAIN with three approved structurally missing
  features imputed by the frozen pipeline).
- **Real diagnostics:** artifact availability, dependency, configuration,
  schema, hash, and manifest checks, plus on-demand verification of all 608
  locked-test records (**VERIFY COMPLETE LOCKED TEST**).

### Architecture

```mermaid
flowchart TD
    A[app.py thin router] --> B[ui/navigation.py sidebar shell]
    B --> C[ui/pages/* eight destinations]
    C --> D[ui/components/* layout, features, figures, result]
    C --> E[ui/cache.py cached read-only services + single Playground runtime]
    C --> F[ui/state.py label-safe session transitions]
    E --> G[services/* dataset, evaluation, integrity, system]
    E --> H[services/inference_service.py]
    E --> P[services/live_playground.py + stage_events.py]
    P --> Q[pinned LocalHFAdapter + ProductionInferenceService]
    Q --> H
    Q --> R[ControlledExecutor + MonitoringStore + JsonlAuditLog]
    F --> I[data/data_repository.py reveal_ground_truth]
    H --> J[exact 18-feature vector]
    H --> K[gate/RiskGate.from_artifacts]
    K --> L[gate/RiskGate.evaluate]
    H --> M[compare with frozen Phase 4]
    G --> N[config/settings.py + utils/paths.py]
    G --> O[frozen data/results artifacts]
    I --> O
```

### ToolGuard destinations

| Destination | What it shows |
|---|---|
| **Overview** | Locked-test results, risk–coverage and decision-footprint charts, frozen policy, decision flow, evidence-scope warning, verified preset summary |
| **Live Playground** | Explicit opt-in live route: real pinned Qwen FP16 CUDA generation from arbitrary user text, strict parser, fail-closed 18-feature extraction, frozen LightGBM/Platt/CRC RiskGate, ToolGuard controlled execution, monitoring/audit JSONL, full inspectors, session history, and separately labelled Scenario B manual security test and Scenario C frozen benchmark replay; fails closed without CUDA/pinned weights |
| **Risk Assessment** | Record selection, label-safe context, grouped 18-feature Configuration C inspector, explicit fresh `RiskGate` inference, frozen Phase 4 comparison, explicit outcome reveal |
| **Model Performance** | Frozen model/calibration comparison tables and charts, selected policy metrics, category diagnostics, evidence-scope captions |
| **Dataset Explorer** | Cohort/split summaries, category explorer, approved structural missingness, feature summaries, provenance/licensing callout, EDA figures |
| **Methodology** | Seven-stage evidence pipeline, decision path, exact 18-feature schema, calibration formula, CRC rule, scope warnings, limitations |
| **Research Experiments** | Weeks 7–8 replay, Phase 5A synthetic schema drift, Phase 5B window recalibration, Phase 5C blocked Llama check, consolidated comparison |
| **System Diagnostics** | Real artifact, dependency, config, schema, hash, manifest, and runtime checks; on-demand 608-row verification; documentation map and limitations |

## Screenshots

Real browser captures from the running ToolGuard Streamlit server (1440×900,
headless Chrome). All ten images are in [`docs/screenshots/`](docs/screenshots/);
QA evidence is in [`reports/UI_REDESIGN_AND_QA.md`](reports/UI_REDESIGN_AND_QA.md).

![ToolGuard Overview](docs/screenshots/01_overview.png)

| Risk Assessment — EXECUTE result | Risk Assessment — ABSTAIN result |
|---|---|
| ![Risk Assessment EXECUTE](docs/screenshots/03_risk_assessment_execute.png) | ![Risk Assessment ABSTAIN](docs/screenshots/04_risk_assessment_abstain.png) |

| Model Performance | System Diagnostics |
|---|---|
| ![Model Performance](docs/screenshots/06_model_performance.png) | ![System Diagnostics](docs/screenshots/10_system_diagnostics.png) |

Full resolution set: [`01_overview.png`](docs/screenshots/01_overview.png),
[`02_risk_assessment_pre_inference.png`](docs/screenshots/02_risk_assessment_pre_inference.png),
[`03_risk_assessment_execute.png`](docs/screenshots/03_risk_assessment_execute.png),
[`04_risk_assessment_abstain.png`](docs/screenshots/04_risk_assessment_abstain.png),
[`05_risk_assessment_revealed.png`](docs/screenshots/05_risk_assessment_revealed.png),
[`06_model_performance.png`](docs/screenshots/06_model_performance.png),
[`07_dataset_explorer.png`](docs/screenshots/07_dataset_explorer.png),
[`08_methodology.png`](docs/screenshots/08_methodology.png),
[`09_research_experiments.png`](docs/screenshots/09_research_experiments.png),
[`10_system_diagnostics.png`](docs/screenshots/10_system_diagnostics.png).

## Verified results

All figures below are descriptive frozen evidence, not a new guarantee.

- **Model selection (training grouped CV):** LightGBM C mean AP **0.6857**
  (Random Forest C 0.6821; Logistic Regression C 0.6700; modest edge, no
  superiority claim). Mean CV ROC-AUC 0.8319.
- **Calibration selection (training grouped CV):** Platt Brier **0.1243**,
  ECE **0.0187**; fitted on training OOF predictions only and frozen.
- **Locked-test probability metrics (descriptive):** calibrated Brier
  **0.1071**, ECE **0.0499**, AP **0.7723**, ROC-AUC **0.8790**; raw Brier
  0.1335, raw ECE 0.1504.
- **Frozen primary policy on locked test:** 350/608 executed (coverage
  **0.5757**), 24 executed failures, empirical joint risk **0.0395**, group
  mean bounded loss **0.0415**, conditional failure rate **0.0686** (not
  controlled by CRC).
- **All-execute baseline:** 608 executed, 148 failures, joint risk 0.2434. The
  policy avoids 124 executed failures (83.78% of baseline failures) at a
  coverage cost of 42.4 percentage points.
- **Weeks 7–8 offline replay:** 608 records, 0 decision mismatches with Phase 4.
- **Phase 5A synthetic schema drift (seed 20261230, 20% parameter rename,
  feature-level synthetic only):** coverage fell from 0.5757 to **0.3865**,
  joint risk rose from 0.0395 to **0.0609**, group loss rose to **0.0606**.
  Token/log-probability features were held fixed, never fabricated.
- **Phase 5B window recalibration:** k = 50/100/200/400 groups, 250
  deterministic windows each; finite-sample variability was large at small k and
  no conditional-rate control or new guarantee is claimed.
- **Phase 5C optional Llama check:** **blocked** (CPU-only environment, no
  Llama weights/runtime, no reachable Ollama Llama service); zero predictions
  generated.

Full evidence, tables, formulas, and caveats:
[`reports/FINAL_PROJECT_REPORT.md`](reports/FINAL_PROJECT_REPORT.md),
[`reports/06_MODEL_PERFORMANCE_AND_VALIDATION.md`](reports/06_MODEL_PERFORMANCE_AND_VALIDATION.md),
and [`reports/phase5/PHASE5_EXECUTION_SUMMARY.md`](reports/phase5/PHASE5_EXECUTION_SUMMARY.md).

## Quick start

### Prerequisites

- Python **3.11–3.13** (validated with Python 3.13.5).
- CPU-only is sufficient; no GPU, API key, or network service is used at run
  time after dependencies are installed.
- Authorized local `data/`, `models/`, and `results/` artifacts for the full app
  and research checks. Without them, only lightweight static checks work.

### Install and launch

```powershell
# 1. Clone the repository
git clone https://github.com/rehaannazir/SLM-ToolGate.git
cd SLM-ToolGate

# 2. Install pinned dependencies
$env:PYTHONIOENCODING = "utf-8"
python -m pip install -r requirements.txt

# 3. Provision authorized local artifacts (see docs/ARTIFACTS_AND_DATA_SETUP.md)

# 4. Verify the frozen setup
python scripts\verify_artifacts.py
python scripts\verify_fresh_inference.py

# 5. Launch ToolGuard
streamlit run app.py
```

Open the local URL printed by Streamlit (normally
`http://localhost:8501`). In **Risk Assessment**, choose a verified preset such
as `java_10`, click **RUN RISK ASSESSMENT**, inspect the frozen Phase 4
comparison, and use **REVEAL RECORDED OUTCOME** only when you want to display
the recorded label.

Without authorized artifacts, run the honest static path instead:

```powershell
python scripts\check_repository.py --skip-artifact-checks
python -m pytest -q tests/test_toolguard_repository_static.py
```

See the [Installation Guide](docs/01_INSTALLATION_GUIDE.md) and
[Artifacts and Data Setup](docs/ARTIFACTS_AND_DATA_SETUP.md) for step-by-step
instructions and provisioning rules.

## Repository structure

```text
SLM-ToolGate/
├── app.py                              # Thin Streamlit router
├── .streamlit/config.toml              # Dark theme + headless server defaults
├── configs/                            # project/model/features/crc YAML mirrored to frozen gate
├── src/
│   ├── gate/                           # Frozen RiskGate implementation (unchanged)
│   ├── slm_toolgate/
│   │   ├── config/                     # YAML settings + frozen-gate consistency checks
│   │   ├── data/                       # Read-only data access, redaction, explicit reveal
│   │   ├── domain/                     # Shared dataclasses/contracts
│   │   ├── services/                   # dataset, evaluation, inference, integrity, system
│   │   ├── analytics/                  # Metrics transforms + shared Plotly visualizations
│   │   ├── ui/                         # Theme, navigation, state, cache, components, pages
│   │   ├── utils/                      # Formatting + canonical paths
│   │   └── model.py / metrics.py / integrity.py / paths.py  # Compatibility shims
│   └── ...                             # Frozen Phase 1–5 scripts
├── data/                               # Excluded local benchmark data (licensing caution)
├── models/                             # Excluded frozen model/calibrator artifacts
├── results/                            # Excluded frozen research outputs
├── reports/                            # Research, audit, QA, redesign, and publication reports
├── docs/                               # Guides, version overviews, release notes, screenshots
├── notebooks/                          # ToolGuard walkthrough + evidence review notebooks
├── scripts/                            # Validation, manifest, notebook, smoke-test helpers
├── tests/                              # Existing research tests + ToolGuard tests
├── artifacts/manifest.json             # SHA-256 + size manifest for deliverables
├── VERSION_HISTORY.md / CHANGELOG.md   # Version lineage + release change log
├── README.md / DATA_CARD.md / REPRODUCIBILITY.md / LICENSE
└── .github/workflows/python-tests.yml  # CPU-only CI with honest artifact checks
```

## Artifacts, data, and licensing

- **Excluded by design:** `data/` (74 files), `models/` (13 files), and
  `results/` (150 deterministic files) are intentionally ignored by Git (237
  files / 171,739,802 bytes total). The complete excluded inventory with sizes
  and SHA-256 hashes is
  [`docs/EXCLUDED_ARTIFACTS_INVENTORY.csv`](docs/EXCLUDED_ARTIFACTS_INVENTORY.csv);
  provisioning and verification steps are in
  [`docs/ARTIFACTS_AND_DATA_SETUP.md`](docs/ARTIFACTS_AND_DATA_SETUP.md).
- **License:** original project code, documentation, and original figures are
  released under the [MIT License](LICENSE). **Third-party benchmark-derived
  data, model artifacts, and derived result files are not relicensed** and are
  **not cleared for public redistribution**; see [`DATA_CARD.md`](DATA_CARD.md).
- **Supplied reference PDF:** `docs/references/EDA_Original_Report.pdf` was
  supplied externally for the project and is not covered by the MIT license
  for original project material. Confirm its terms before changing repository
  visibility.
- **No credentials:** No credentials, API keys, private user data, or secrets are
  required or tracked. The app and validation scripts run offline.
- **Do not** force-add raw benchmark data, processed tables containing raw
  schemas/queries/ground truth/model outputs, trained model files, or derived
  result files without verified upstream BFCL/Gorilla permission and
  institutional policy approval.

## Reproducibility and tests

Run from the repository root with authorized artifacts present:

```powershell
$env:PYTHONIOENCODING = "utf-8"

# Full pytest suite (preserved research tests + ToolGuard tests)
python scripts\run_tests.py

# Repository structure, markdown links, secrets, architecture boundary, configs, frozen integrity, manifest
python scripts\check_repository.py

# Verify every entry in artifacts/manifest.json (SHA-256 + byte size)
python scripts\verify_artifacts.py

# Fresh RiskGate inference for all 608 locked-test rows vs frozen Phase 4
python scripts\verify_fresh_inference.py

# Real headless Streamlit server health check
python scripts\smoke_test_streamlit.py

# Execute offline ToolGuard notebooks 01/02 in temporary copies
# (add --include-live only in a GPU runtime for notebooks 03/04)
python scripts\run_notebooks.py

# Compile check
python -m compileall -q app.py src\slm_toolgate tests scripts
```

Existing research reproduction commands are preserved in
[`REPRODUCIBILITY.md`](REPRODUCIBILITY.md):

```powershell
python -m pytest -q
python src\run_project_pipeline.py
python src\run_phase5_pipeline.py
```

**Current V4 release-candidate validation (2027-01-02):** local QA passed
**294 tests**; **8/8 repository checks** (structure, forbidden-framework,
documentation links, secret check, UI architecture boundary, config consistency,
119 frozen Phase 1–4 files, and **409/409 manifest entries** on the current branch, 408 on the tagged release commit); **11/11 integrated
validation checks** (compile/imports, registry, Stage 3, adjudication
infrastructure, feature extractor, runtime profiles, Docker asset syntax with
image build unverified on this host, packaging metadata, and **608/608 fresh
inference records with 0 decision/probability mismatches**); and **237/237
excluded-inventory entries** checked with 0 missing/mismatched (171,739,802
bytes). Offline notebooks 01/02 executed with 0 errors; notebooks 03/04 passed
JSON/AST validation without GPU execution; Streamlit health smoke passed; the
secret scan returned 0 hits; and `git diff --check` is clean. V3 validation
evidence remains preserved in
[`reports/FINAL_V3_EXECUTION_REPORT.md`](reports/FINAL_V3_EXECUTION_REPORT.md)
and [`reports/FINAL_COMPLETION_AUDIT.md`](reports/FINAL_COMPLETION_AUDIT.md).
The V2 publication validation record remains in
[`reports/GITHUB_PUBLICATION_REPORT.md`](reports/GITHUB_PUBLICATION_REPORT.md).
The frozen baseline and archived live-demo bundle hashes remain unchanged.

## Documentation index

Start at [`docs/00_DOCUMENTATION_INDEX.md`](docs/00_DOCUMENTATION_INDEX.md).

- [`VERSION_HISTORY.md`](VERSION_HISTORY.md) – V1–V4 lineage, existing/planned tags, package version policy.
- [`RESEARCH_COMPLETION_STATUS.md`](RESEARCH_COMPLETION_STATUS.md) – V3 six-status research completion summary plus V4 addendum.
- [`reports/V3_PRODUCTION_READINESS_MATRIX.md`](reports/V3_PRODUCTION_READINESS_MATRIX.md) – V3 production-readiness classification and gates.
- [`reports/FINAL_COMPLETION_AUDIT.md`](reports/FINAL_COMPLETION_AUDIT.md) – final completion audit with measured QA evidence and classifications.
- [`reports/FINAL_V3_EXECUTION_REPORT.md`](reports/FINAL_V3_EXECUTION_REPORT.md) – V3 integrated validation and execution report.
- [`CHANGELOG.md`](CHANGELOG.md) — release notes by version.
- [`docs/version-1/V1_OVERVIEW.md`](docs/version-1/V1_OVERVIEW.md) — V1 research foundation.
- [`docs/version-2/V2_OVERVIEW.md`](docs/version-2/V2_OVERVIEW.md) — V2 engineering refinement.
- [`docs/releases/V1_RELEASE_NOTES.md`](docs/releases/V1_RELEASE_NOTES.md) — GitHub release description for V1.
- [`docs/releases/V2_RELEASE_NOTES.md`](docs/releases/V2_RELEASE_NOTES.md) — GitHub release description for V2.
- [`docs/ARTIFACTS_AND_DATA_SETUP.md`](docs/ARTIFACTS_AND_DATA_SETUP.md) — excluded artifacts, hashes, provisioning.
- [`docs/EXCLUDED_ARTIFACTS_INVENTORY.csv`](docs/EXCLUDED_ARTIFACTS_INVENTORY.csv) — full excluded file inventory.
- [`docs/01_INSTALLATION_GUIDE.md`](docs/01_INSTALLATION_GUIDE.md) — installation, launch, first-run checklist.
- [`docs/02_TOOLGUARD_USER_GUIDE.md`](docs/02_TOOLGUARD_USER_GUIDE.md) — destination-by-destination app guide.
- [`docs/03_SYSTEM_GUIDE.md`](docs/03_SYSTEM_GUIDE.md) — architecture, modules, inference, calibration, CRC.
- [`docs/04_DATA_AND_FEATURES.md`](docs/04_DATA_AND_FEATURES.md) — dataset, splits, 18 features, missingness, governance.
- [`docs/05_REPRODUCIBILITY_AND_TESTING.md`](docs/05_REPRODUCIBILITY_AND_TESTING.md) — validation scripts, manifest, notebooks, CI.
- [`docs/06_PRESENTATION_GUIDE.md`](docs/06_PRESENTATION_GUIDE.md) — 12-section presentation and demo script.
- [`docs/07_TROUBLESHOOTING_AND_FAQ.md`](docs/07_TROUBLESHOOTING_AND_FAQ.md) — common errors and honest scope answers.
- [`docs/PROJECT_ARCHITECTURE.md`](docs/PROJECT_ARCHITECTURE.md) — system layers, module boundaries, data/evidence flow, invariants.
- [`docs/DEVELOPER_ONBOARDING_GUIDE.md`](docs/DEVELOPER_ONBOARDING_GUIDE.md) — contributor setup, rules, commands, debugging.
- [`docs/FILE_REFERENCE.md`](docs/FILE_REFERENCE.md) — per-directory and per-file responsibilities.
- [`docs/INSTALLATION_AND_REPRODUCIBILITY.md`](docs/INSTALLATION_AND_REPRODUCIBILITY.md) — complete installation, artifact provisioning, bundle, and QA protocol.
- [`docs/RELEASE_AND_VERSIONING.md`](docs/RELEASE_AND_VERSIONING.md) — version lineage, tag policy, release gates, publication boundary.
- [`docs/LIVE_PLAYGROUND_GUIDE.md`](docs/LIVE_PLAYGROUND_GUIDE.md) - Live Playground runtime requirements, tabs, fail-closed statuses, safety and privacy.
- [`docs/LIVE_PLAYGROUND_PRESENTATION_RUNBOOK.md`](docs/LIVE_PLAYGROUND_PRESENTATION_RUNBOOK.md) - professor demo walkthrough and T4 Streamlit launch route.
- [`docs/LIVE_QWEN_INTEGRATION.md`](docs/LIVE_QWEN_INTEGRATION.md) - pinned live Qwen integration details.
- [`docs/PRESENTATION_DEMO_RUNBOOK.md`](docs/PRESENTATION_DEMO_RUNBOOK.md) - notebook live GPU demo runbook.
- [`docs/KNOWN_LIMITATIONS.md`](docs/KNOWN_LIMITATIONS.md) - live-demo limitations and claim boundaries.
- [`DATA_CARD.md`](DATA_CARD.md) — dataset composition, provenance, licensing, labels, splits.
- [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) — frozen commands, seeds, hashes, deterministic protocol.
- [`reports/GITHUB_RELEASE_AUDIT.md`](reports/GITHUB_RELEASE_AUDIT.md) — Git/remote/content/secret/licensing release audit.
- [`reports/GITHUB_PUBLICATION_REPORT.md`](reports/GITHUB_PUBLICATION_REPORT.md) — 16-item publication status.
- [`reports/FINAL_REDESIGN_EXECUTION_REPORT.md`](reports/FINAL_REDESIGN_EXECUTION_REPORT.md) — V2 validation/QA report.
- [`reports/UI_AND_ARCHITECTURE_AUDIT.md`](reports/UI_AND_ARCHITECTURE_AUDIT.md) — pre-redesign 19-area audit.
- [`reports/UI_REDESIGN_AND_QA.md`](reports/UI_REDESIGN_AND_QA.md) — real-browser QA record.
- [`reports/RESTRUCTURING_CHANGELOG.md`](reports/RESTRUCTURING_CHANGELOG.md) — restructuring and redesign log.
- [`reports/FINAL_PROJECT_REPORT.md`](reports/FINAL_PROJECT_REPORT.md) — authoritative Phase 1–5 research report.

## Known limitations and non-claims

- **Offline research pages are not a live SLM or tool executor:** they score
  recorded benchmark feature vectors and do not generate new Qwen responses or
  execute tools. **Live Playground** is the explicit live route over the real
  pinned Qwen adapter, frozen RiskGate, and controlled executor; it requires a
  compatible CUDA GPU with pinned weights and fails closed otherwise. Its
  process isolation is not a full OS sandbox, and at the time of this writing
  the new Streamlit Playground browser/GPU route has not been independently
  executed and archived here (the archived T4 evidence is for the notebook
  kernel path only).
- **Single frozen split:** locked-test results are descriptive on one split.
  Exchangeability and deployment safety are not proved.
- **CRC scope:** group CRC controls expected bounded joint/group-level
  execution-failure loss under stated assumptions; it does **not** control the conditional failure rate among executed calls (`0.0686 > alpha = 0.05` on the locked test).
- **Phase 5A:** synthetic feature-level schema perturbation only; token and
  log-probability features were held fixed and never fabricated. It is not
  actual Qwen re-inference.
- **Phase 5C:** blocked locally; zero Llama predictions/features were generated.
- **V3 repeated-split audit:** the Phase 3 repeated-split study is complete as
  an isolated 1,000-split audit under `results/v3/stage3_repeated_splits/`
  (`reports/REPEATED_SPLIT_ANALYSIS_REPORT.md`); it does not alter frozen
  Phase 3/4 evidence, and Phase 5B window diagnostics remain a separate
  experiment.
- **Live Qwen / deferred Llama:** actual Qwen schema-drift re-inference remains
  `BLOCKED` locally (missing local weights, CPU-only host; 0 live predictions);
  Llama cross-model work is `DEFERRED` for this single-model release. Zero
  predictions were fabricated.

- **Provenance/labels:** upstream BFCL source JSON provenance and licensing,
  plus real human label adjudication results, remain unresolved; adjudication
  infrastructure and a local review UI are implemented, but no labels were
  invented.
- **Feature risk:** Configuration C retains schema-alignment/context features
  that may act as benchmark proxies; they are not established deployment-safe.

## Citation and license

This repository accompanies the project report
[`reports/FINAL_PROJECT_REPORT.md`](reports/FINAL_PROJECT_REPORT.md) and the
frozen policy identifier `group_crc_alpha_0.05`. Project metadata is in
[`pyproject.toml`](pyproject.toml). If you cite or share this work, reference
**SLM-ToolGate / ToolGuard**, the exact release tag (`v1.0.0`, `v2.0.0`,
`v3.0.0`, or `v4.0.0-rc.1` once tags are published), and the frozen report; do
not redistribute restricted benchmark-derived artifacts alongside it.

Original code, documentation, and original figures are available under the
[MIT License](LICENSE). Third-party benchmark-derived data and artifacts are
excluded and not relicensed; see [`DATA_CARD.md`](DATA_CARD.md) and
[`docs/ARTIFACTS_AND_DATA_SETUP.md`](docs/ARTIFACTS_AND_DATA_SETUP.md).
