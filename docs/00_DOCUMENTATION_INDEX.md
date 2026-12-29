# 00 · ToolGuard Documentation Index

Welcome to **SLM-ToolGate / ToolGuard**. This index is the starting point for running, understanding, demonstrating, and auditing the project locally.

> **Local-only mode.** This repository is prepared for local execution and manual review. ToolGuard and all verification scripts are offline; no GitHub authentication, remote Git operation, API key, or network service is required.

## Start here depending on your goal

| I want to… | Read this first |
|---|---|
| Install and run ToolGuard on my machine | [01 · Installation Guide](01_INSTALLATION_GUIDE.md) |
| Use the app and understand every page | [02 · ToolGuard User Guide](02_TOOLGUARD_USER_GUIDE.md) |
| Understand how inference, calibration, and CRC work | [03 · System Guide](03_SYSTEM_GUIDE.md) |
| Understand the data, splits, features, and licensing | [04 · Data and Features](04_DATA_AND_FEATURES.md) |
| Reproduce results, run tests, or verify artifacts | [05 · Reproducibility and Testing](05_REPRODUCIBILITY_AND_TESTING.md) |
| Present the project in 12 sections | [06 · Presentation Guide](06_PRESENTATION_GUIDE.md) |
| Fix a common error or answer a scope question | [07 · Troubleshooting and FAQ](07_TROUBLESHOOTING_AND_FAQ.md) |

## Project-level documents

- [README.md](../README.md) — project overview, quick start, headline results, architecture, limitations.
- [DATA_CARD.md](../DATA_CARD.md) — dataset composition, provenance, licensing status, labels, splits, and intended/out-of-scope uses.
- [REPRODUCIBILITY.md](../REPRODUCIBILITY.md) — frozen commands, seeds, hashes, and deterministic protocol.
- [reports/00_REPOSITORY_AUDIT.md](../reports/00_REPOSITORY_AUDIT.md) — pre-restructuring audit.
- [reports/05_EDA_REPORT.md](../reports/05_EDA_REPORT.md) — EDA report based on the supplied PDF and frozen cohort.
- [reports/06_MODEL_PERFORMANCE_AND_VALIDATION.md](../reports/06_MODEL_PERFORMANCE_AND_VALIDATION.md) — models, calibration, CRC, locked-test metrics, and diagnostic scope.
- [reports/RESTRUCTURING_CHANGELOG.md](../reports/RESTRUCTURING_CHANGELOG.md) — what changed and what stayed frozen.
- [reports/FINAL_PROJECT_REPORT.md](../reports/FINAL_PROJECT_REPORT.md) — authoritative 18-section Phase 1–5 research report.
- [reports/FINAL_PRESENTATION_OUTLINE.md](../reports/FINAL_PRESENTATION_OUTLINE.md) — existing 12-section research presentation outline.
- [reports/FINAL_EXECUTION_REPORT.md](../reports/FINAL_EXECUTION_REPORT.md) — final local validation and execution report.
- [docs/references/EDA_Original_Report.pdf](references/EDA_Original_Report.pdf) — preserved supplied EDA PDF.

## One-minute quick start

```powershell
# From the SLM-ToolGate project root
$env:PYTHONIOENCODING = "utf-8"
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit (normally `http://localhost:8501`). Go to **Live Risk Assessment**, choose a verified preset such as `java_10`, and click **Run fresh inference**.

## Frozen policy in one line

`LightGBM Configuration C` → `Platt calibrator` → `group_crc_alpha_0.05` with `alpha = 0.05`, `lambda = 0.17501723653727247`, loss unit `near_duplicate_groups`; execute iff calibrated `p_fail <= lambda`; otherwise abstain/escalate.

## What ToolGuard is not

- It is **not** a live Qwen response generator; it scores recorded benchmark feature vectors.
- It is **not** a tool-execution sandbox; no external tools are called.
- It is **not** a deployment guarantee; locked-test and Phase 5 results are descriptive/exploratory with stated limitations.
- It is **not** a mock dashboard or a duplicate model implementation; it calls the frozen `RiskGate` model, calibrator, and validation directly.

## Documentation map by directory

```text
README.md                         Project entry point
DATA_CARD.md                      Dataset and governance card
REPRODUCIBILITY.md                Research reproduction protocol
LICENSE                           MIT license for original code/docs; data excluded

docs/
  00_DOCUMENTATION_INDEX.md       This file
  01_INSTALLATION_GUIDE.md        Setup and first launch
  02_TOOLGUARD_USER_GUIDE.md      Page-by-page app guide
  03_SYSTEM_GUIDE.md              Architecture, validation, calibration, CRC
  04_DATA_AND_FEATURES.md         Data, splits, features, missingness, governance
  05_REPRODUCIBILITY_AND_TESTING.md  Scripts, tests, manifest, notebooks, CI
  06_PRESENTATION_GUIDE.md        12-section presentation + live demo script
  07_TROUBLESHOOTING_AND_FAQ.md   Common problems and honest answers
  references/
    EDA_Original_Report.pdf       Preserved source PDF
    EDA_Extracted_Text.txt        Extracted text for search/accessibility

reports/
  00_REPOSITORY_AUDIT.md
  05_EDA_REPORT.md
  06_MODEL_PERFORMANCE_AND_VALIDATION.md
  RESTRUCTURING_CHANGELOG.md
  FINAL_PROJECT_REPORT.md         Frozen existing research report
  FINAL_PRESENTATION_OUTLINE.md   Frozen existing presentation outline
  FINAL_EXECUTION_REPORT.md       Final local validation report
  phase2/, phase3/, phase4/, phase5/, figures/   Existing research outputs
```
