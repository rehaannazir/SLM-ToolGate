# 00 · ToolGuard Documentation Index

Welcome to **SLM-ToolGate / ToolGuard**. This index is the starting point for running, understanding, demonstrating, and auditing the project.

> **Offline execution.** The seven offline research destinations, verification scripts, and tests run locally without API keys, cloud services, or network access. The optional **Live Playground** destination runs the real pinned Qwen model on CUDA when launched in a GPU runtime (see [Live Playground Guide](LIVE_PLAYGROUND_GUIDE.md)) and fails closed on CPU-only hosts; it is not required for the offline pages or frozen verification. Benchmark-derived `data/`, `models/`, and `results/` files are excluded from Git for licensing caution; see [Artifacts and Data Setup](ARTIFACTS_AND_DATA_SETUP.md) before running the full app or tests from a source-only checkout.

## Start here depending on your goal

| I want to… | Read this first |
|---|---|
| Install and run ToolGuard on my machine | [01 · Installation Guide](01_INSTALLATION_GUIDE.md) |
| Use the app and understand all eight destinations | [02 · ToolGuard User Guide](02_TOOLGUARD_USER_GUIDE.md) |
| Understand the module architecture, inference, calibration, and CRC | [03 · System Guide](03_SYSTEM_GUIDE.md) |
| Understand the data, splits, features, and licensing | [04 · Data and Features](04_DATA_AND_FEATURES.md) |
| Reproduce results, run tests, or verify artifacts | [05 · Reproducibility and Testing](05_REPRODUCIBILITY_AND_TESTING.md) |
| Present the project in 12 sections | [06 · Presentation Guide](06_PRESENTATION_GUIDE.md) |
| Fix a common error or answer a scope question | [07 · Troubleshooting and FAQ](07_TROUBLESHOOTING_AND_FAQ.md) |
| Provision excluded data/model/result artifacts and verify hashes | [Artifacts and Data Setup](ARTIFACTS_AND_DATA_SETUP.md) |
| Review V1/V2 history, tags, and release notes | [VERSION_HISTORY.md](../VERSION_HISTORY.md) · [CHANGELOG.md](../CHANGELOG.md) · [V1 overview](version-1/V1_OVERVIEW.md) · [V2 overview](version-2/V2_OVERVIEW.md) |
| Read the prepared GitHub release descriptions | [V1 release notes](releases/V1_RELEASE_NOTES.md) · [V2 release notes](releases/V2_RELEASE_NOTES.md) |
| Review V3 research completion and production readiness | [RESEARCH_COMPLETION_STATUS.md](../RESEARCH_COMPLETION_STATUS.md) · [V3 readiness matrix](../reports/V3_PRODUCTION_READINESS_MATRIX.md) · [Final V3 execution report](../reports/FINAL_V3_EXECUTION_REPORT.md) |
| Review V3 research evidence | [Repeated-split analysis](../reports/REPEATED_SPLIT_ANALYSIS_REPORT.md) · [Stage 4 Qwen schema drift](../reports/v3/QWEN_SCHEMA_DRIFT_RESULTS.md) · [Stage 5 Llama (deferred)](../reports/v3/STAGE5_LLAMA_CROSS_MODEL.md) · [Adjudication status](../reports/v3/ADJUDICATION_STATUS.md) · [Final completion audit](../reports/FINAL_COMPLETION_AUDIT.md) |
| Run or present the live Qwen GPU demo | [Live Qwen Integration](LIVE_QWEN_INTEGRATION.md) · [Presentation Demo Runbook](PRESENTATION_DEMO_RUNBOOK.md) · [Known Limitations](KNOWN_LIMITATIONS.md) |
| Run the interactive Live Playground / professor demo | [Live Playground Guide](LIVE_PLAYGROUND_GUIDE.md) · [Live Playground Presentation Runbook](LIVE_PLAYGROUND_PRESENTATION_RUNBOOK.md) |
| Review the V3 final audit and verification reports | [Final completion audit](../reports/FINAL_COMPLETION_AUDIT.md) · [Final gap audit](../reports/V3_FINAL_GAP_AUDIT.md) · [Complete feature verification](../reports/v3/COMPLETE_FEATURE_VERIFICATION.md) · [Qwen runtime](../reports/v3/QWEN_RUNTIME_VERIFICATION.md) · [End-to-end pipeline](../reports/v3/END_TO_END_PIPELINE_VERIFICATION.md) · [Tool execution and security](../reports/v3/TOOL_EXECUTION_AND_SECURITY.md) · [Qwen schema-drift results](../reports/v3/QWEN_SCHEMA_DRIFT_RESULTS.md) · [Human adjudication](../reports/v3/HUMAN_ADJUDICATION_COMPLETION.md) · [Data and model provenance](../reports/v3/DATA_AND_MODEL_PROVENANCE.md) · [Monitoring and drift](../reports/v3/MONITORING_AND_DRIFT_VERIFICATION.md) · [Model registry](../reports/v3/MODEL_REGISTRY_VERIFICATION.md) · [Security configuration](../reports/v3/SECURITY_CONFIGURATION_AUDIT.md) · [ToolGuard UI](../reports/v3/TOOLGUARD_UI_VERIFICATION.md) · [Packaging and deployment](../reports/v3/PACKAGING_AND_DEPLOYMENT_VERIFICATION.md) |

## Project-level documents

- [docs/PROJECT_ARCHITECTURE.md](PROJECT_ARCHITECTURE.md) — system layers, module boundaries, data/evidence flow, and frozen invariants.
- [docs/DEVELOPER_ONBOARDING_GUIDE.md](DEVELOPER_ONBOARDING_GUIDE.md) — contributor setup, development rules, commands, and debugging playbook.
- [docs/FILE_REFERENCE.md](FILE_REFERENCE.md) — per-directory and per-file responsibilities and frozen/excluded boundaries.
- [docs/INSTALLATION_AND_REPRODUCIBILITY.md](INSTALLATION_AND_REPRODUCIBILITY.md) — complete installation, artifact provisioning, bundle, and QA protocol.
- [docs/RELEASE_AND_VERSIONING.md](RELEASE_AND_VERSIONING.md) — version lineage, tag policy, release gates, and publication boundary.
- [docs/LIVE_PLAYGROUND_GUIDE.md](LIVE_PLAYGROUND_GUIDE.md) - Live Playground runtime requirements, tabs, fail-closed statuses, safety, and privacy.
- [docs/LIVE_PLAYGROUND_PRESENTATION_RUNBOOK.md](LIVE_PLAYGROUND_PRESENTATION_RUNBOOK.md) - professor demo walkthrough and T4 Streamlit launch route.
- [docs/LIVE_QWEN_INTEGRATION.md](LIVE_QWEN_INTEGRATION.md) - pinned live Qwen integration details.
- [docs/PRESENTATION_DEMO_RUNBOOK.md](PRESENTATION_DEMO_RUNBOOK.md) - notebook live GPU demo runbook.
- [docs/KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md) - live-demo limitations and claim boundaries.
- [README.md](../README.md) — project overview, quick start, destinations, headline results, architecture, screenshots, version history, limitations.
- [VERSION_HISTORY.md](../VERSION_HISTORY.md) — V1–V4 lineage, existing/planned tags, commit lineage, and package version policy.
- [CHANGELOG.md](../CHANGELOG.md) — release-by-release changes and preserved frozen invariants.
- [docs/ARTIFACTS_AND_DATA_SETUP.md](ARTIFACTS_AND_DATA_SETUP.md) — excluded artifact inventory, expected paths/SHA-256, provisioning, and source-only limitations.
- [docs/EXCLUDED_ARTIFACTS_INVENTORY.csv](EXCLUDED_ARTIFACTS_INVENTORY.csv) — complete excluded-file hash/size inventory.
- [DATA_CARD.md](../DATA_CARD.md) — dataset composition, provenance, licensing status, labels, splits, intended/out-of-scope uses.
- [REPRODUCIBILITY.md](../REPRODUCIBILITY.md) — frozen commands, seeds, hashes, and deterministic protocol.
- [reports/00_REPOSITORY_AUDIT.md](../reports/00_REPOSITORY_AUDIT.md) — pre-restructuring audit.
- [reports/UI_AND_ARCHITECTURE_AUDIT.md](../reports/UI_AND_ARCHITECTURE_AUDIT.md) — 19-area pre-redesign UI and architecture audit.
- [reports/UI_REDESIGN_AND_QA.md](../reports/UI_REDESIGN_AND_QA.md) — visual redesign verification and real browser QA log.
- [reports/05_EDA_REPORT.md](../reports/05_EDA_REPORT.md) — EDA report based on the supplied PDF and frozen cohort.
- [reports/06_MODEL_PERFORMANCE_AND_VALIDATION.md](../reports/06_MODEL_PERFORMANCE_AND_VALIDATION.md) — models, calibration, CRC, locked-test metrics, and diagnostic scope.
- [reports/RESTRUCTURING_CHANGELOG.md](../reports/RESTRUCTURING_CHANGELOG.md) — what changed, moved, or was cleaned and what stayed frozen.
- [reports/FINAL_PROJECT_REPORT.md](../reports/FINAL_PROJECT_REPORT.md) — authoritative 18-section Phase 1–5 research report.
- [reports/FINAL_PRESENTATION_OUTLINE.md](../reports/FINAL_PRESENTATION_OUTLINE.md) — existing 12-section research presentation outline.
- [reports/FINAL_EXECUTION_REPORT.md](../reports/FINAL_EXECUTION_REPORT.md) — prior restructuring validation and execution report.
- [reports/FINAL_REDESIGN_EXECUTION_REPORT.md](../reports/FINAL_REDESIGN_EXECUTION_REPORT.md) — final redesign validation and delivery report.
- [reports/GITHUB_RELEASE_AUDIT.md](../reports/GITHUB_RELEASE_AUDIT.md) — local/remote Git, content, secret, binary, and licensing release audit.
- [reports/GITHUB_PUBLICATION_REPORT.md](../reports/GITHUB_PUBLICATION_REPORT.md) — 16-item publication checklist and completed/blocked status.
- [reports/ADVANCEMENT_BASELINE_AUDIT.md](../reports/ADVANCEMENT_BASELINE_AUDIT.md) — V3 Stage Zero baseline, blockers, and six-status vocabulary.
- [reports/REPEATED_SPLIT_ANALYSIS_REPORT.md](../reports/REPEATED_SPLIT_ANALYSIS_REPORT.md) — V3 Stage 3 1,000-split audit.
- [reports/V3_PRODUCTION_READINESS_MATRIX.md](../reports/V3_PRODUCTION_READINESS_MATRIX.md) — V3 production-readiness classification and blockers.
- [reports/FINAL_COMPLETION_AUDIT.md](../reports/FINAL_COMPLETION_AUDIT.md) — final measured completion audit, QA evidence, and classifications.
- [reports/FINAL_V3_EXECUTION_REPORT.md](../reports/FINAL_V3_EXECUTION_REPORT.md) — V3 integrated execution and validation report.
- [reports/V3_FINAL_GAP_AUDIT.md](../reports/V3_FINAL_GAP_AUDIT.md) — final V3 gap audit, fixes, blockers, and distinct classifications.
- [reports/v3/COMPLETE_FEATURE_VERIFICATION.md](../reports/v3/COMPLETE_FEATURE_VERIFICATION.md) — all 18 features `COMPLETE` with exact V5.2 notebook provenance.
- [reports/v3/QWEN_RUNTIME_VERIFICATION.md](../reports/v3/QWEN_RUNTIME_VERIFICATION.md) — single-model Qwen adapter, resource evidence, and Stage 4 blocker.
- [reports/v3/END_TO_END_PIPELINE_VERIFICATION.md](../reports/v3/END_TO_END_PIPELINE_VERIFICATION.md) — local integration chain and fail-closed live path.
- [reports/v3/TOOL_EXECUTION_AND_SECURITY.md](../reports/v3/TOOL_EXECUTION_AND_SECURITY.md) — process-isolated allowlisted execution and security controls.
- [reports/v3/QWEN_SCHEMA_DRIFT_RESULTS.md](../reports/v3/QWEN_SCHEMA_DRIFT_RESULTS.md) — Stage 4 `BLOCKED`, 0 predictions.
- [reports/v3/HUMAN_ADJUDICATION_COMPLETION.md](../reports/v3/HUMAN_ADJUDICATION_COMPLETION.md) — infrastructure `COMPLETE`; labels `BLOCKED`.
- [reports/v3/DATA_AND_MODEL_PROVENANCE.md](../reports/v3/DATA_AND_MODEL_PROVENANCE.md) — frozen hashes, notebook provenance, licensing boundary.
- [reports/v3/MONITORING_AND_DRIFT_VERIFICATION.md](../reports/v3/MONITORING_AND_DRIFT_VERIFICATION.md) — privacy-preserving monitoring and drift detection.
- [reports/v3/MODEL_REGISTRY_VERIFICATION.md](../reports/v3/MODEL_REGISTRY_VERIFICATION.md) — immutable registry verification.
- [reports/v3/SECURITY_CONFIGURATION_AUDIT.md](../reports/v3/SECURITY_CONFIGURATION_AUDIT.md) — security profiles, guards, hygiene, container flags.
- [reports/v3/TOOLGUARD_UI_VERIFICATION.md](../reports/v3/TOOLGUARD_UI_VERIFICATION.md) — UI tabs, label-safe flow, smoke evidence.
- [reports/v3/PACKAGING_AND_DEPLOYMENT_VERIFICATION.md](../reports/v3/PACKAGING_AND_DEPLOYMENT_VERIFICATION.md) — wheel/clean-install, Docker static validation, daemon blocker.
- [reports/v3/FEATURE_EXTRACTION_VERIFICATION.md](../reports/v3/FEATURE_EXTRACTION_VERIFICATION.md) — compatibility summary pointing to complete feature verification.
- [reports/v3/END_TO_END_INTEGRATION.md](../reports/v3/END_TO_END_INTEGRATION.md) — compatibility summary pointing to pipeline verification.
- [reports/v3/SLM_RUNTIME_VERIFICATION.md](../reports/v3/SLM_RUNTIME_VERIFICATION.md) — compatibility summary pointing to Qwen runtime verification.
- [reports/v3/TOOL_EXECUTION_SECURITY_VERIFICATION.md](../reports/v3/TOOL_EXECUTION_SECURITY_VERIFICATION.md) — compatibility summary pointing to execution/security report.
- [reports/v3/RESEARCH_COMPLETION_AUDIT.md](../reports/v3/RESEARCH_COMPLETION_AUDIT.md) — Stage 3–7 research, adjudication, and licensing audit.
- [reports/v3/PRODUCTION_ENGINEERING_VERIFICATION.md](../reports/v3/PRODUCTION_ENGINEERING_VERIFICATION.md) — registry, monitoring, drift, profiles, Docker, packaging, and QA.
- [RESEARCH_COMPLETION_STATUS.md](../RESEARCH_COMPLETION_STATUS.md) – six-status summary of outstanding research tasks and feature-extraction verification statuses.
- [adjudication/README.md](../adjudication/README.md) — human adjudication workflow and rubric.
- [docs/references/EDA_Original_Report.pdf](references/EDA_Original_Report.pdf) — preserved supplied EDA PDF.
- [docs/screenshots/](screenshots/) — browser-captured visual QA screenshots for all destinations.

## One-minute quick start

```powershell
# From the SLM-ToolGate project root
$env:PYTHONIOENCODING = "utf-8"
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit (normally `http://localhost:8501`). Go to **Risk Assessment**, choose a verified preset such as `java_10`, click **RUN RISK ASSESSMENT**, and use **REVEAL RECORDED OUTCOME** only when you want to display the recorded label.

## ToolGuard destinations

| Destination | Purpose |
|---|---|
| Overview | Headline locked-test evidence, risk–coverage and footprint charts, decision flow, and preset summary |
| Live Playground | Explicit opt-in live route over pinned Qwen FP16 CUDA, parser, fail-closed 18 features, frozen RiskGate, ToolGuard controlled execution, monitoring/audit JSONL, inspectors, session history, and separately labelled Scenario B/C; fails closed without GPU/weights |
| Risk Assessment | Label-safe record inspection, grouped 18-feature inspector, explicit fresh `RiskGate` inference, frozen Phase 4 comparison, explicit outcome reveal |
| Model Performance | Frozen model/calibration/CRC evidence, locked-test policies, category diagnostics, and figures |
| Dataset Explorer | Frozen cohort/split summary, category and feature exploration, approved missingness, EDA figures |
| Methodology | Seven-stage evidence pipeline, exact 18-feature schema, calibration/CRC rule, evidence scopes, limitations |
| Research Experiments | Weeks 7–8 replay card, Phase 5A/5B/5C exploratory diagnostics, V3 research completion status (Stage 3 complete; Stage 4 Qwen blocked; Stage 5 Llama deferred by single-model scope; adjudication infrastructure status; all 18 feature statuses `COMPLETE`), and V3 adjudication review tab (explicit local reviewer labels only) |
| System Diagnostics | Actual artifact/dependency/config/schema/hash/manifest/runtime checks, on-demand 608-row verification, and V3 operations (runtime profile, registry, monitoring, controlled-execution posture) |

## Frozen policy in one line

`LightGBM Configuration C` → `Platt calibrator` → `group_crc_alpha_0.05` with `alpha = 0.05`, `lambda = 0.17501723653727247`, loss unit `near_duplicate_groups`; execute iff calibrated `p_fail <= lambda`; otherwise abstain/escalate.

## What ToolGuard is not

- The seven offline research destinations are **not** live Qwen response generators or tool executors; they score recorded benchmark feature vectors and never execute external tools. **Live Playground** is the separate explicit live route requiring CUDA and pinned weights; it still never guarantees per-call safety and its worker process isolation is not a full OS sandbox.
- It is **not** a deployment guarantee; locked-test and Phase 5 results are descriptive/exploratory with stated limitations.
- It is **not** a mock dashboard or a duplicate model implementation; it calls the frozen `RiskGate` model, calibrator, and validation directly.

## Documentation map by directory

```text
README.md                         Project entry point
VERSION_HISTORY.md                V1–V4 lineage, tags, and release policy
CHANGELOG.md                      Release-by-release change log
DATA_CARD.md                      Dataset and governance card
REPRODUCIBILITY.md                Research reproduction protocol
LICENSE                           MIT license for original code/docs; data excluded

docs/
  00_DOCUMENTATION_INDEX.md       This file
  01_INSTALLATION_GUIDE.md        Setup and first launch
  02_TOOLGUARD_USER_GUIDE.md      Destination-by-destination app guide
  03_SYSTEM_GUIDE.md              Architecture, modules, validation, calibration, CRC
  04_DATA_AND_FEATURES.md         Data, splits, features, missingness, governance
  05_REPRODUCIBILITY_AND_TESTING.md  Scripts, tests, manifest, notebooks, CI
  06_PRESENTATION_GUIDE.md        12-section presentation + live demo script
  07_TROUBLESHOOTING_AND_FAQ.md   Common problems and honest answers
  PROJECT_ARCHITECTURE.md         System layers, module boundaries, flows, invariants
  DEVELOPER_ONBOARDING_GUIDE.md   Contributor setup, rules, commands, debugging
  FILE_REFERENCE.md               File-by-file responsibilities and boundaries
  INSTALLATION_AND_REPRODUCIBILITY.md  Complete setup, provisioning, bundle, QA protocol
  RELEASE_AND_VERSIONING.md       Version lineage, tag policy, gates, publication
  LIVE_QWEN_INTEGRATION.md        Pinned live Qwen integration + Colab path
  LIVE_PLAYGROUND_GUIDE.md       Live Playground runtime, UI, safety, and Colab route
  LIVE_PLAYGROUND_PRESENTATION_RUNBOOK.md  Professor demo walkthrough and T4 Streamlit launcher
  PRESENTATION_DEMO_RUNBOOK.md    Live GPU demo runbook and Q&A guardrails
  KNOWN_LIMITATIONS.md            Live-demo limitations and claim boundaries
  ARTIFACTS_AND_DATA_SETUP.md     Excluded artifacts, hashes, provisioning
  EXCLUDED_ARTIFACTS_INVENTORY.csv  Full excluded-file size/SHA-256 inventory
  version-1/V1_OVERVIEW.md        V1 research foundation overview
  version-2/V2_OVERVIEW.md        V2 engineering refinement overview
  releases/V1_RELEASE_NOTES.md    Prepared GitHub release notes for V1
  releases/V2_RELEASE_NOTES.md    Prepared GitHub release notes for V2
  references/                     Preserved EDA PDF and extracted text
  screenshots/                    Real browser visual QA captures

reports/
  00_REPOSITORY_AUDIT.md
  UI_AND_ARCHITECTURE_AUDIT.md
  UI_REDESIGN_AND_QA.md
  05_EDA_REPORT.md
  06_MODEL_PERFORMANCE_AND_VALIDATION.md
  RESTRUCTURING_CHANGELOG.md
  FINAL_PROJECT_REPORT.md         Frozen existing research report
  FINAL_PRESENTATION_OUTLINE.md   Frozen existing presentation outline
  FINAL_EXECUTION_REPORT.md       Prior local validation report
  FINAL_REDESIGN_EXECUTION_REPORT.md  Final redesign validation report
  GITHUB_RELEASE_AUDIT.md         Local/remote/content/licensing audit
  GITHUB_PUBLICATION_REPORT.md    Publication status checklist
  ADVANCEMENT_BASELINE_AUDIT.md   V3 Stage Zero baseline and blockers
  REPEATED_SPLIT_ANALYSIS_REPORT.md  V3 Stage 3 1,000-split audit
  V3_PRODUCTION_READINESS_MATRIX.md  V3 readiness classification
  FINAL_V3_EXECUTION_REPORT.md    V3 integrated validation report
  V3_FINAL_GAP_AUDIT.md           Final V3 gap audit and fix statuses
  v3/                             Stage 4/5, adjudication, and final verification reports
  phase2/, phase3/, phase4/, phase5/, figures/   Existing research outputs
```
