# SLM-ToolGate V2 — Engineering and ToolGuard Refinement

**Tag:** `v2.0.0`  
**Release focus:** Engineering, architecture, interface, interaction safety,
diagnostics, and documentation refinement over the frozen V1 research
foundation.

> **Important scope statement:** V2 improves engineering and application quality
> over frozen research. It does **not** add live Qwen generation, does **not**
> execute external tools, and does **not** retrain, refit, relabel, or alter any
> frozen dataset, model, calibrator, threshold, split, result, or evidence.

## Highlights

- **Thin router + modular packages:** `app.py` routes into
  `src/slm_toolgate/{config,data,domain,services,analytics,ui,utils}`;
  compatibility shims preserve legacy imports. UI/service boundary is enforced
  by static checks; only `inference_service.py` loads `RiskGate`.
- **Seven final destinations:** Overview, Risk Assessment, Model Performance,
  Dataset Explorer, Methodology, Research Experiments, and System Diagnostics.
- **Dark research-console UI:** shared theme tokens, reusable components,
  custom grouped sidebar navigation, and consistent Plotly chart styling.
- **Label-safe Risk Assessment workflow:** public record redaction, explicit
  **RUN RISK ASSESSMENT** fresh inference through frozen `RiskGate`, frozen
  Phase 4 comparison, and separate **REVEAL RECORDED OUTCOME** action.
  Switching records clears prior results and re-hides labels.
- **Real System Diagnostics:** artifact/dependency/config/schema/hash/manifest/
  runtime checks plus on-demand **VERIFY COMPLETE LOCKED TEST** across all 608
  locked-test records.
- **Browser QA and screenshots:** headless Chrome QA covering desktop and laptop
  sizes; ten real screenshots in `docs/screenshots/`; documented defects fixed
  before release.
- **Expanded validation:** 200 passing tests, 8/8 repository checks, 291/291
  artifact manifest entries verified at the V2 candidate, 608/608 fresh
  inference records with zero mismatches, Streamlit smoke test, both notebooks,
  and compilation check.

## Publication packaging note

The annotated `v2.0.0` tag marks the validated V2 candidate commit. During the
publication audit, the unanchored `data/` ignore rule was found to have hidden
`src/slm_toolgate/data/` from that candidate; the publication branch anchors
the ignore rules to `/data/`, `/models/`, and `/results/` and adds the two
missing source files. Use the release branch/`main` for the complete runnable
source tree. No frozen research artifact is added or changed.

## Preserved frozen research

- Primary policy unchanged: `LightGBM Configuration C` → `Platt` →
  `group_crc_alpha_0.05`; `alpha = 0.05`;
  `lambda = 0.17501723653727247`; execute iff calibrated
  `p_fail <= lambda`.
- All 119 frozen Phase 1–4 files verified unchanged; `src/gate/` and `configs/`
  have zero changes between V1 and V2.
- Frozen locked-test evidence unchanged: 350/608 executed, coverage 0.575658,
  24 executed failures, joint risk 0.039474, conditional failure rate 0.068571
  (not controlled by CRC); calibrated Brier 0.107116, ECE 0.049859,
  ROC-AUC 0.879039.

## What is not included

- No live Qwen model calls, response generation, or schema-drift re-inference.
- No external tool execution sandbox or middleware runtime.
- Phase 5C remains blocked with zero Llama predictions; Phase 5A remains a
  synthetic feature-level diagnostic; Phase 3 repeated-split audit, upstream
  BFCL licensing/provenance, and human label adjudication remain unresolved.

## Licensing and artifact setup

- Original project code, documentation, and original figures: MIT license.
- Third-party benchmark-derived data, model artifacts, and derived result tables
  are **not** relicensed and remain excluded from Git pending verified
  permission (`data/`, `models/`, `results/`).
- A source-only checkout is **not fully runnable** without authorized artifact
  provisioning. Follow
  [`docs/ARTIFACTS_AND_DATA_SETUP.md`](../ARTIFACTS_AND_DATA_SETUP.md) before
  running full tests, inference verification, or the live app.

## Documentation

- [`README.md`](../../README.md) — entry point, architecture, screenshots, results, quick start.
- [`VERSION_HISTORY.md`](../../VERSION_HISTORY.md) — V1/V2 lineage and tag policy.
- [`CHANGELOG.md`](../../CHANGELOG.md) — release change log.
- [`docs/version-1/V1_OVERVIEW.md`](../version-1/V1_OVERVIEW.md) — V1 research foundation.
- [`docs/version-2/V2_OVERVIEW.md`](../version-2/V2_OVERVIEW.md) — V2 engineering refinement.
- [`reports/FINAL_REDESIGN_EXECUTION_REPORT.md`](../../reports/FINAL_REDESIGN_EXECUTION_REPORT.md) — V2 validation and QA.
