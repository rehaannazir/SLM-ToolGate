# 02 · ToolGuard User Guide

ToolGuard is the local Streamlit application for **SLM-ToolGate**. It demonstrates the frozen selective-execution policy on real locked-test records and explains the frozen research evidence.

**Launch command**

```powershell
streamlit run app.py
```

> **Fundamental scope:** the seven offline research destinations of ToolGuard perform fresh inference on **recorded benchmark feature vectors** and are a transparent evaluation/demo interface over the frozen model, calibrator, and CRC policy; they do not generate new Qwen responses for arbitrary prompts and do not execute external tools.
>
> The eighth destination, **Live Playground**, is the separate explicit live route. It sends arbitrary user text to the real pinned local Qwen adapter on CUDA FP16 (no CPU fallback), then runs the strict parser, fail-closed 18-feature extractor, unchanged frozen RiskGate, ToolGuard policy/allowlist, controlled worker execution only on `EXECUTE`, monitoring, and JSONL audit. It fails closed without a compatible GPU and pinned weights, and requires an explicit **LOAD PINNED QWEN MODEL** action. See [Live Playground Guide](LIVE_PLAYGROUND_GUIDE.md).

## Sidebar

The custom sidebar shell groups the eight destinations under **Workspace**, **Research**, and **System**:

- **Workspace:** Overview, Live Playground, Risk Assessment, Model Performance, Dataset Explorer
- **Research:** Methodology, Research Experiments
- **System:** System Diagnostics

The active destination is highlighted with the teal primary button style. Below navigation, the sidebar shows the frozen primary policy and configuration consistency status:

- `group_crc_alpha_0.05`
- `alpha = 0.05`
- `lambda = 0.175017`
- execute iff calibrated `p_fail <= lambda`

## 1. Overview

What you see:

- Project title, scope banner, and policy chips.
- Four headline cards from frozen locked-test results: coverage `57.6%`, empirical joint risk `0.0395`, 124 failures avoided vs all-execute, and calibrated test ECE `0.0499`.
- Risk–coverage decision-surface chart and execution-footprint chart, both using the shared dark Plotly theme.
- Explanation of what ToolGuard does and the five-stage decision flow.
- Evaluation-at-a-glance evidence snapshot with separate scopes.
- Verified demonstration preset summary with navigation to **Risk Assessment**.

Use it as the landing page for demos and presentations.

## 2. Live Playground

This is the only live route in the app. It uses arbitrary user text (not a
hard-coded scenario) and delegates to the existing production services.

1. On first visit the banner is derived from real checks and normally reads
   `MODEL NOT LOADED` on a healthy GPU (it never shows `SYSTEM READY` just
   because the page loaded). CPU-only hosts show `GPU UNAVAILABLE` and
   `LIVE INFERENCE BLOCKED — CUDA UNAVAILABLE`; no CPU fallback exists.
2. Click **LOAD PINNED QWEN MODEL** to load `Qwen/Qwen2.5-3B-Instruct`
   revision `aa8e72537993ba99e69dfaafa59ed015b17504d1` in FP16 on CUDA. The
   Streamlit server process owns one cached runtime (`st.cache_resource`); do
   not run a second Qwen instance in another process.
3. Leave the explicit allowlisted execution toggle enabled for the demo
   (`default_execution_policy()`: allowlist `add_numbers`, `echo_text`,
   `risk_band`; shipped runtime profiles stay execution-disabled). Unchecking
   it produces `EXECUTION DISABLED` while still allowing generation/scoring.
4. Enter any query, for example `Please add 17 and 25 using the add_numbers
   tool.`, and click **RUN LIVE INFERENCE**.
5. Inspect the six tabs:
   - **Live Inference** — final report distinguishing model prediction, CRC
     decision, ToolGuard rejection, and worker result; session history/counts
     (EXECUTE, ABSTAIN, ToolGuard rejections, failed executions, live runs).
   - **Pipeline Inspector** — ordered stages with actual statuses, timestamps,
     durations, and stop-on-failure behavior; exact query, pinned model/revision
     /device/dtype, raw response, parsed calls, token counts, finish reason,
     EOS flags, retry count, token-stat source, and parser/schema diagnostics.
   - **Risk Analysis** — full 18-feature table (values, extraction statuses,
     completeness, bounds, out-of-range flags); LightGBM raw probability;
     Platt raw → calibrated probability; separate `alpha = 0.05` and
     `lambda = 0.17501723653727247`; calibration/decision gauge; CRC caveat.
   - **Execution & Security** — ToolGuard authorization, registered tools,
     allowlist, per-call argument validation, policy limits, final status;
     isolated worker handler/args/duration/return code/output/error/timeout,
     process-isolation note (not a full OS sandbox), and no arbitrary code
     execution.
   - **Audit & Monitoring** — actual monitoring and audit JSONL events read back
     for the latest request ID.
   - **Recorded Scenarios** — separate manual Scenario B security test
     (`SECURITY TEST — NOT LIVE QWEN INFERENCE`) and frozen Scenario C
     benchmark replay (`FROZEN BENCHMARK REPLAY — NOT LIVE QWEN INFERENCE`);
     neither consumes Qwen generation nor overwrites live records/history.

See [Live Playground Guide](LIVE_PLAYGROUND_GUIDE.md) and
[Live Playground Presentation Runbook](LIVE_PLAYGROUND_PRESENTATION_RUNBOOK.md).

## 3. Risk Assessment

This is the main interactive destination.

### Step-by-step

1. **Choose a verified preset or any of the 608 locked-test records.**
   - Presets:
     - `Load EXECUTE · java_10` — verified **EXECUTE** example; recorded outcome revealed only after explicit action (`y_loss = 0`, success).
     - `Load ABSTAIN · java_14` — verified **ABSTAIN** example; recorded failure (`y_loss = 1`).
     - `Load ABSTAIN · live_multiple_226-100-0` — additional verified **ABSTAIN** example with approved structural missingness; recorded failure (`y_loss = 1`).
2. **Inspect the record before inference.**
   - Record ID, category, near-duplicate group, and public raw-field count.
   - User request, offered tool schema JSON, recorded candidate call(s), and raw response.
   - Public field inventory where sensitive label/ground-truth fields are excluded and marked protected.
   - Exact 18-feature Configuration C vector, grouped meaningfully (length/uncertainty, schema alignment, grounding/overlap, task context), with formatted values and missingness status.
   - Ground-truth label and outcome are **hidden** at this stage; the page says “Ground truth hidden until inference”.
3. **Click “RUN RISK ASSESSMENT”.**
   - ToolGuard re-verifies frozen artifact integrity.
   - It calls the existing `RiskGate.evaluate()` with the exact feature vector.
   - It measures inference latency.
   - It displays raw LightGBM probability, calibrated `p_fail`, frozen `lambda`, decision, timing, integrity status, and policy reason.
   - It compares fresh output with the frozen Phase 4 prediction (raw probability, calibrated probability, decision).
   - Ground truth is **still not fetched**. A warning states that the recorded outcome remains hidden until the explicit reveal step.
4. **Click “REVEAL RECORDED OUTCOME” only if you want the label.**
   - This separate explicit action fetches the recorded label, AST error type, and policy-outcome interpretation (e.g., failure avoided vs over-abstention).
   - Switching records or changing the selection clears both the inference result and any revealed outcome, and hides labels again.

### What the numbers mean

- **Raw probability:** LightGBM C's uncalibrated output.
- **Calibrated `p_fail`:** Platt-calibrated failure probability used by the policy.
- **Frozen threshold `λ`:** `0.17501723653727247`; the policy executes when `p_fail <= λ`.
- **Decision:** `EXECUTE` (green) or `ABSTAIN` (amber).
- **Inference duration:** wall-clock time for validation + model + calibrator + decision on the local CPU.
- **Integrity:** hash/manifest verification status.
- **Fresh vs frozen:** comparison confirms the app runs the real frozen system rather than a cached/mock output.

### Expected preset values (rounded)

| Record | Decision | Raw probability | Calibrated `p_fail` | Revealed outcome (after explicit reveal) |
|---|---|---:|---:|---|
| `java_10` | EXECUTE | 0.150114 | 0.067227 | `y_loss = 0` (success) |
| `java_14` | ABSTAIN | 0.586894 | 0.346912 | `y_loss = 1` (failure) |
| `live_multiple_226-100-0` | ABSTAIN | 0.558250 | 0.321954 | `y_loss = 1` (failure) |

`live_multiple_226-100-0` also demonstrates approved structural missingness: the frozen pipeline's fitted median imputer handles `schema_complexity`, `argument_count_ratio`, and `query_tool_cosine`. Any other missing feature is rejected.

### Important notes

- Switching records clears the current inference result and revealed outcome so labels remain hidden until you run inference and reveal on the new record.
- The outcome panel is descriptive: one executed failure is possible even when overall joint risk is controlled; one abstention of a successful call is a coverage cost.
- CRC does **not** guarantee a low conditional failure rate among executed calls.

## 4. Model Performance

Tabs:

1. **Locked-test evaluation**
   - Headline cards for coverage, executed failures, joint risk, group bounded loss, and conditional failure rate.
   - Model metrics table (AP, ROC-AUC, Brier, log loss, ECE, precision, recall, F1, accuracy at fixed 0.5 threshold — secondary view only).
   - Selective-execution policy table comparing frozen group CRC with the all-execute baseline.
   - Calibration metrics and confusion matrices at the 0.5 threshold.
2. **Model & calibration selection**
   - Training grouped 5-fold CV table for 9 model/configuration combinations.
   - Calibration method comparison table (raw, Platt, isotonic) with CV and retrospective locked-test columns clearly separated.
   - Existing figures `model_comparison.png` and `calibration_comparison.png`.
   - Frozen CRC threshold comparator table.
3. **Category diagnostics**
   - Per-category locked-test counts, coverage, failures, joint risk, conditional rate, and suppression flags.
   - Sparse/small-sample categories are suppressed rather than over-interpreted.
4. **Evidence figures**
   - Risk–coverage curves, reliability diagrams, precision-recall, ROC, and probability distributions.

Remember: training CV, calibration-stage CRC, locked-test evaluation, and Phase 5 diagnostics are distinct evidence scopes.

## 5. Dataset Explorer

Tabs:

1. **Cohort & split overview** — cohort size, failure rate, groups, categories, zero group overlap, split summary table, split metadata/audit values, and data-governance callout.
2. **Category explorer** — category counts/failure rates table, interactive category filter, failure-rate bar chart, descriptive locked-test coverage by category, and existing category figures.
3. **Feature & missingness explorer** — approved structural missingness table, feature selector with pass/fail statistics and distribution summary, approximate decile chart, and EDA figures.
4. **EDA figures** — duplicate group sizes, leakage rules, feature-target association, and missingness.

The explorer is read-only. It never edits the frozen cohort or split.

## 6. Methodology

A plain-language and technical explanation of:

- the seven-stage evidence pipeline;
- end-to-end decision path through the frozen gate;
- exact 18-feature input schema and grouped families;
- validation contract (exact names, finite bounds, approved missingness, no label leakage);
- calibration formula and `EXECUTE`/`ABSTAIN` rule with what CRC does and does not control;
- evidence-scopes table;
- explicit limitations (offline destinations do not generate new Qwen responses or execute tools; Live Playground is the explicit opt-in live route requiring CUDA/pinned weights; shipped execution profiles remain execution-disabled; Stage 5 Llama deferred for single-model scope; synthetic drift scope; V3 isolated repeated-split audit; trace-aggregate verification boundary; and data-governance issues).

## 7. Research Experiments

Tabs for:

- **Phase 5A · Schema drift** — synthetic feature-level parameter renaming; frozen baseline vs drifted policy metrics; explicit warning that this is not actual Qwen re-inference.
- **Phase 5B · Window recalibration** — 250 deterministic windows for each of k = 50, 100, 200, 400; coverage, risk, violation rates, threshold stability; explicit finite-sample and non-guarantee warnings.
- **Phase 5C · Cross-model check** — `BLOCKED` status, blockers, zero Llama predictions generated.
- **Consolidated comparison** — Phase 5 comparison table.

- **V3 – Research completion** — Stage 3 repeated-split summary (1,000
  group-disjoint splits), Stage 4 Qwen schema-drift `BLOCKED` status and
  blockers, Stage 5 Llama `DEFERRED` status (single-model scope), adjudication infrastructure status
  (no invented labels), and the 18-feature extraction verification table.
- **V3 – Adjudication review** — local review of the 40-item blank pilot
  template with rubric/instructions, reviewer ID entry, editable label
  columns, and explicit **SAVE REVIEW** action. Blank rows are ignored; labeled
  rows are saved only under `adjudication/labels/<reviewer_id>.csv`; no labels
  are generated or pre-filled.

Weeks 7–8 replay metrics show 608 records and 0 decision mismatches with Phase 4.

## 8. System Diagnostics

Tabs:

1. **Integrity & artifacts** — live checks for frozen artifact integrity, artifact manifest verification, core artifact availability, and key SHA-256 hashes.
2. **Environment & policy** — actual dependency availability, runtime environment versions, frozen policy constants, artifact paths.
3. **Full 608-row verification** — button **VERIFY COMPLETE LOCKED TEST** runs fresh inference on all 608 locked-test records and compares with Phase 4. Result should show 0 decision and 0 probability mismatches.
4. **Documentation map** — links to docs, reports, screenshots, and honest limitations summary.
5. **V3 operations** — active runtime profile, verified frozen model-registry
   entry, local monitoring event count/path, controlled-execution posture
   (disabled by default), and feature-extraction verification statuses.

### V3 operational layer

The Streamlit app retains the seven offline research destinations and adds the explicit **Live Playground** destination (eight total). V3 adds
local modules and service entry points under `src/slm_toolgate/`: exact
18-feature extraction, local-only HF adapter (blocked without weights), human
adjudication infrastructure, allowlist-only controlled execution, immutable
model registry, privacy-preserving monitoring, drift detection, security
profiles, and a production inference service. The shipped runtime profiles keep
network access, model downloads, and uncontrolled execution disabled. See
`RESEARCH_COMPLETION_STATUS.md` and `reports/V3_PRODUCTION_READINESS_MATRIX.md`.

## Interpreting decisions responsibly

| App output | Correct interpretation |
|---|---|
| `EXECUTE` + revealed `y_loss = 0` | Correctly executed success on this record |
| `EXECUTE` + revealed `y_loss = 1` | Executed failure; expected to happen occasionally under a risk bound |
| `ABSTAIN` + revealed `y_loss = 1` | Failure avoided / escalated for review |
| `ABSTAIN` + revealed `y_loss = 0` | Over-abstention / coverage cost; not a safety failure |
| `Integrity verified` | Frozen hashes/manifests match; not a deployment certification |
| `Fresh matches frozen Phase 4` | Real model/calibrator/CRC reproduces the recorded prediction |

For conceptual details see [03 · System Guide](03_SYSTEM_GUIDE.md); for questions see [07 · Troubleshooting and FAQ](07_TROUBLESHOOTING_AND_FAQ.md).
