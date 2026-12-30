# SLM-ToolGate V2.0.0 — Engineering and ToolGuard Refinement

**Tag:** `v2.0.0` → `bf304f3` (`bf304f3459b956eddd368ab7584287604f7a1e0a`)  
**Role:** Engineering and application refinement over the frozen V1 research
foundation.  
**Companion:** [`VERSION_HISTORY.md`](../../VERSION_HISTORY.md) ·
[`CHANGELOG.md`](../../CHANGELOG.md) ·
[`V1_OVERVIEW.md`](../version-1/V1_OVERVIEW.md)

> **Scope statement.** V2 improves the architecture, interface, interaction
> safety, diagnostics, testing, and documentation of ToolGuard. It **does not
> add live Qwen generation or external tool execution**, and it does not
> retrain, refit, relabel, or alter any frozen research artifact.

## 1. Engineering changes in V2

- **Thin router:** `app.py` only configures the page, injects theme, renders the
  sidebar, and dispatches to a page module.
- **Modular packages:** `src/slm_toolgate/` now separates
  `config/`, `data/`, `domain/`, `services/`, `analytics/`, `ui/`, and `utils/`.
- **Compatibility shims:** `model.py`, `metrics.py`, `integrity.py`, and
  `paths.py` remain thin re-export modules for legacy tests and notebooks; flat
  `config.py` and `data.py` were replaced by packages.
- **Enforced boundary:** repository checks use AST inspection to ensure the UI
  and `app.py` never import `gate`, `joblib`, or `lightgbm`, and only
  `services/inference_service.py` calls `RiskGate.from_artifacts()` and
  `gate.evaluate(feature_vector)`.
- **Configuration consistency:** four YAML configs mirror frozen gate constants
  and fail loudly on drift.
- **Label-safe state:** public record redaction and UI-level label stripping
  keep ground truth hidden until fresh inference completes and the user clicks
  **REVEAL RECORDED OUTCOME**; changing records clears prior inference/reveal.

## 2. ToolGuard interface

The app uses a single dark research-console visual system with shared theme
tokens, reusable layout/result/feature/figure components, and shared Plotly
chart styling. The seven final destinations are:

| Destination | V2 capability |
|---|---|
| **Overview** | Headline locked-test results, risk–coverage and decision-footprint charts, frozen policy, decision flow, evidence-scope warning, verified preset summary |
| **Risk Assessment** | Label-safe record selection, grouped 18-feature vector inspector, explicit fresh `RiskGate` inference, frozen Phase 4 comparison, explicit outcome reveal, approved missingness display |
| **Model Performance** | Frozen model/calibration comparisons, selected policy metrics, category diagnostics, and evidence-scope captions |
| **Dataset Explorer** | Cohort/split summaries, category explorer, approved structural missingness, feature summaries, provenance/licensing callout, EDA figures |
| **Methodology** | Seven-stage evidence pipeline, exact 18-feature schema, calibration formula, CRC rule, evidence scopes, limitations |
| **Research Experiments** | Offline replay, Phase 5A synthetic schema drift, Phase 5B window recalibration, Phase 5C blocked Llama check, consolidated comparison |
| **System Diagnostics** | Actual artifact/dependency/config/schema/hash/manifest/runtime checks and on-demand **VERIFY COMPLETE LOCKED TEST** across all 608 records |

Ten real browser-captured screenshots live in
[`docs/screenshots/`](../screenshots/). Browser QA is documented in
[`reports/UI_REDESIGN_AND_QA.md`](../../reports/UI_REDESIGN_AND_QA.md) and the
pre-redesign baseline audit in
[`reports/UI_AND_ARCHITECTURE_AUDIT.md`](../../reports/UI_AND_ARCHITECTURE_AUDIT.md).

## 3. Verified V2 evidence

| Check | V2 candidate result |
|---|---|
| Full pytest suite | **200 passed** |
| Repository checks | **8/8 passed** (including architecture boundary, docs links, no secrets, configs, frozen integrity, manifest) |
| Artifact manifest at V2 candidate | **291/291** entries verified |
| Fresh inference | **608/608** records, 0 decision mismatches, 0 probability mismatches, max diff `0.000e+00` |
| Frozen integrity | **119** Phase 1–4 files unchanged |
| Streamlit smoke test | Real headless server health `ok`, HTTP 200 |
| Notebooks | Both ToolGuard notebooks executed in temporary copies without cell errors |
| Browser QA | 25 desktop + 7 laptop checks; 0 exceptions, 0 console/runtime errors, 0 horizontal overflow; 10 screenshots |
| Compile check | `compileall` passed |

Publication commits after the V2 tag rebuild the artifact manifest for the
final main tree and correct a packaging omission discovered during the release
audit: the candidate's unanchored `data/` ignore rule also excluded
`src/slm_toolgate/data/`, so the two source files in that package are added on
the publication branch and `.gitignore` is anchored to `/data/`, `/models/`,
and `/results/`. The V2 candidate's validation snapshot remains preserved in
[`reports/FINAL_REDESIGN_EXECUTION_REPORT.md`](../../reports/FINAL_REDESIGN_EXECUTION_REPORT.md);
see [`reports/GITHUB_RELEASE_AUDIT.md`](../../reports/GITHUB_RELEASE_AUDIT.md)
for the final audit record.

## 4. Frozen research unchanged

- Policy: `LightGBM Configuration C` → `Platt` →
  `group_crc_alpha_0.05`; `alpha = 0.05`;
  `lambda = 0.17501723653727247`; execute iff calibrated
  `p_fail <= lambda`.
- `src/gate/` and `configs/` have zero changes between V1 and V2.
- 119 frozen Phase 1–4 files remain byte-for-byte unchanged.
- V1 research reports, results, notebooks, scripts, and tests remain in place.
- `data/`, `models/`, and `results/` remain excluded from Git; see
  [`docs/ARTIFACTS_AND_DATA_SETUP.md`](../ARTIFACTS_AND_DATA_SETUP.md).

## 5. What V2 deliberately does not change

- No live Qwen response generation and no external tool execution.
- No model retraining, calibrator refitting, threshold change, split change, or
  label change.
- No resolution of upstream BFCL licensing/provenance or human label
  adjudication.
- No completion of the deferred Phase 3 repeated-split audit, actual Qwen
  schema-drift re-inference, or blocked Phase 5C Llama experiment.
- Conditional failure rate (`0.0686 > alpha = 0.05` on locked test) remains
  uncontrolled by CRC; locked-test results remain descriptive for one split.
