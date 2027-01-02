# 06 · Presentation Guide (12 Sections)

Use this guide plus the existing [12-section outline](../reports/FINAL_PRESENTATION_OUTLINE.md) to present SLM-ToolGate and demonstrate ToolGuard. The aim is a clear, honest 10–15 minute presentation.

## Evidence discipline before you start

Always name the evidence scope when quoting a number:

- **Training grouped CV** — model/calibrator selection only.
- **Calibration partition** — CRC threshold selection and corrected bound.
- **Locked test** — single-split descriptive evaluation, not a deployment guarantee.
- **Weeks 7–8 replay** — exact reproduction of Phase 4 decisions.
- **Phase 5 exploratory** — synthetic feature-level drift, window diagnostics, blocked Llama check; no new guarantee.

Never claim CRC controls the conditional failure rate. Never present Phase 5A as actual Qwen re-inference or Phase 5C as a completed Llama result. Do not redistribute raw benchmark content without licensing review.

## 1. Title and scope

**Message:** Selective tool execution for small language model agents: predict failure risk, calibrate the probability, and apply a frozen conformal risk control threshold.

- Show title, frozen policy line: `LightGBM C → Platt → group CRC`, `alpha = 0.05`, `lambda = 0.17501723653727247`; execute iff calibrated `p_fail <= lambda`.
- State local demo scope: the seven offline research pages evaluate recorded benchmark feature vectors only; they do not generate new Qwen responses or execute tools. The eighth **Live Playground** page is an explicit opt-in live route over pinned Qwen FP16 CUDA, frozen RiskGate, and controlled allowlisted execution; it fails closed on CPU-only hosts. Do not claim live Playground browser/GPU execution unless actually observed and recorded.
- Optional visual: ToolGuard **Overview** screenshot (`docs/screenshots/01_overview.png`) or live app.

## 2. Problem and motivation

**Message:** Executing every predicted call propagates mistakes; abstaining reduces risk at a coverage cost.

- All-execute baseline on locked test: 608/608 executed, 148 failures (24.34%).
- Explain two losses: joint/group risk vs conditional failure rate among executed calls.
- Clarify CRC target: expected bounded joint/group-level execution-failure loss under exchangeability; it does not control conditional failure rate.

## 3. Data and provenance

**Message:** 2,431 official-AST rows from Qwen2.5-3B BFCL V5.2 tasks, with explicit exclusions and governance gaps.

- Rows/groups/categories: 2,431 rows, 2,296 near-duplicate groups, 10 categories, 593 failures (24.39%).
- Group-disjoint split: 1,215 train / 608 calibration / 608 locked test; zero group overlap.
- Known limitations: upstream source JSON not supplied; BFCL licensing/redistribution unverified; human label adjudication incomplete.
- Link [DATA_CARD.md](../DATA_CARD.md) and [05_EDA_REPORT.md](../reports/05_EDA_REPORT.md).
- Optional visual: **Dataset Explorer** screenshot (`docs/screenshots/07_dataset_explorer.png`).

## 4. Features and validation

**Message:** Exact 18-feature Configuration C contract, with narrow structural missingness and leakage rejection.

- List feature families: length, uncertainty, schema alignment, grounding, task context/similarity.
- Only `schema_complexity`, `argument_count_ratio`, `query_tool_cosine` may be missing (6 rows, 18 cells); all other missing/invalid values rejected.
- Prohibited inputs include IDs, labels, group IDs, raw text/responses, ground truth.
- Caveat: Configuration C retains schema-alignment features that may be benchmark proxies; not established as deployment-safe.
- Optional visual: **Methodology** screenshot (`docs/screenshots/08_methodology.png`).

## 5. Model selection (training grouped CV)

**Message:** LightGBM C was selected on training grouped 5-fold CV with only a marginal AP advantage.

- Table: Logistic Regression C AP 0.670017 / ROC-AUC 0.829081; Random Forest C 0.682078 / 0.834609; LightGBM C 0.685749 / 0.831904.
- State no superiority claim; selection metric mean grouped-CV AP.
- Visual: `reports/figures/model_comparison.png`.

## 6. Probability calibration (training grouped CV)

**Message:** Platt scaling gave the best CV calibration and was frozen.

- CV pooled Brier/ECE: raw 0.149307 / 0.136935; Platt 0.124344 / 0.018652; isotonic 0.127363 / 0.021617.
- Selected Platt; fitted on training OOF only; no refit afterward.
- Visual: `reports/figures/calibration_comparison.png`.

## 7. Calibration-stage CRC and frozen threshold

**Message:** Threshold selection happened on the calibration partition, not on locked-test performance.

- Policy `group_crc_alpha_0.05`, loss unit `near_duplicate_groups`, alpha 0.05, lambda 0.17501723653727247.
- Calibration partition: 608 rows / 573 groups / 158 failures; corrected bound ≈ 0.04965.
- Emphasize threshold frozen before test evaluation.

## 8. Locked-test descriptive results

**Message:** The frozen policy trades coverage for lower empirical joint/group risk.

- Executed 350/608 (coverage 0.575658), abstained 258, executed failures 24.
- Empirical joint risk 0.039474; group bounded loss 0.041522; conditional failure rate 0.068571 (> alpha).
- All-execute baseline: joint risk 0.243421; 124 executed failures avoided vs baseline (83.78% of failures).
- Calibrated test metrics: Brier 0.107116, log loss 0.354387, ECE 0.049859, AP 0.772272, ROC-AUC 0.879039.
- Visuals: `reports/figures/risk_coverage_curves.png`, `reports/phase4/figures/calibrated_reliability_diagram.png`; or **Model Performance** screenshot (`docs/screenshots/06_model_performance.png`).

## 9. Category diagnostics and fairness cautions

**Message:** Failure rates vary sharply by category; sparse-category metrics are suppressed.

- `java` 69.5% failure / 28 test rows; `javascript` 67.4% / 43 cohort rows; `simple` 5.0%.
- Locked-test category table shows execution coverage/joint risk; `javascript`/sparse categories suppressed where unstable.
- `live_simple` flagged for localized category composition shift (SMD 0.222); no category-specific guarantee.
- Visuals: `reports/figures/category_failure_rates.png`, `category_execution_coverage.png`.

## 10. ToolGuard live demonstration

**Message:** The app runs the real frozen gate live and reproduces Phase 4 exactly.

Suggested demo sequence (2–3 minutes):

1. Open **Overview**; point out the frozen policy badge, scope warning, and risk–coverage chart.
2. Go to **Risk Assessment**; click the preset `Load EXECUTE · java_10`; show the hidden-label banner and grouped 18-feature inspector.
3. Click **RUN RISK ASSESSMENT**; show raw `0.150114`, calibrated `0.067227`, lambda `0.175017`, decision **EXECUTE**, integrity verified, and fresh-vs-frozen match. Note the label is still hidden.
4. Click **REVEAL RECORDED OUTCOME**; show the revealed success (`y_loss = 0`).
5. Click `Load ABSTAIN · java_14` (label resets hidden); run inference; show ABSTAIN with calibrated `0.346912`; reveal the recorded failure (`y_loss = 1`).
6. Optionally click `Load ABSTAIN · live_multiple_226-100-0`; show approved missing-feature imputation note and ABSTAIN; reveal the recorded failure.
7. Go to **System Diagnostics**; show integrity checks pass; if time, click **VERIFY COMPLETE LOCKED TEST** and show 0 mismatches across 608 rows.
8. Open **Research Experiments** to show honest Phase 5 scope and blocked Llama status.

Optional screenshots for slides: `docs/screenshots/02_risk_assessment_pre_inference.png`, `03_risk_assessment_execute.png`, `04_risk_assessment_abstain.png`, `05_risk_assessment_revealed.png`, `10_system_diagnostics.png`, `09_research_experiments.png`.

**Optional Live Playground segment (only in a provisioned GPU runtime):** open the eighth destination, confirm fail-closed status, click **LOAD PINNED QWEN MODEL**, run a query, and show the six tabs. State honestly that local CPU/Playground server checks do not prove browser iframe rendering or live GPU Playground execution; the archived T4 evidence under `results/live_demo/` is for the notebook kernel Route B path only. Never substitute a different model, quantized checkpoint, or CPU fallback, and never run Route A and Route B simultaneously on one GPU runtime. See `LIVE_PLAYGROUND_GUIDE.md` and `LIVE_PLAYGROUND_PRESENTATION_RUNBOOK.md`.

## 11. Robustness and stress diagnostics (Phase 5)

**Message:** Exploratory diagnostics show schema drift can hurt; small-window CRC is unstable; Llama check is blocked.

- **Phase 5A synthetic schema drift:** 199/997 parameter IDs renamed (20% target); 198 newly schema-invalid rows; frozen gate coverage drops 0.5757 → 0.3865, joint risk rises 0.0395 → 0.0609, group loss 0.0415 → 0.0606. Feature-level synthetic only; token/log-prob features held fixed, never fabricated.
- **Phase 5B windows:** 1,000 deterministic windows across k = 50/100/200/400. At k=50 frozen→window coverage 0.5730→0.4431, joint risk 0.0357→0.0253, violation rate 0.300→0.192; at k=400 coverage 0.5751→0.5685, joint risk 0.0392→0.0385. No conditional-rate control or new guarantee.
- **Phase 5C Llama:** blocked (CPU-only, no cached weights/runtime, unreachable local Ollama); zero predictions generated.
- Visuals: `reports/phase5/figures/schema_drift_comparison.png`, `window_recalibration_comparison.png`, `coverage_risk_comparison.png`, `calibration_drift_comparison.png`.

## 12. Limitations, roadmap, and conclusion

**Message:** A reproducible, honest offline research system — with clear gaps before any deployment claim.

- Single frozen test split is descriptive; exchangeability unproved.
- CRC does not control conditional failure rate; Phase 5B is not a substitute guarantee.
- V3 completes the Phase 3 repeated-split audit in an isolated path (`results/v3/stage3_repeated_splits/`, 1,000 group-disjoint splits); it does not alter frozen Phase 3/4 evidence and Phase 5B remains separate.
- Actual Qwen schema-drift re-inference remains `BLOCKED` locally (missing Qwen weights, CPU-only host; 0 live predictions); Llama cross-model inference is `DEFERRED` for this single-model release; zero predictions were fabricated.
- V3 adds local operational infrastructure (exact 18-feature extraction all `COMPLETE`, single-model local-only Qwen adapter, process-isolated controlled execution disabled by default, model registry, monitoring, drift detection, security profiles, production inference service) and a local adjudication review UI.
- Benchmark licensing/provenance and real human label adjudication results remain unresolved; no labels were invented.
- Conclusion: ToolGuard wraps the frozen LightGBM C → Platt → CRC gate faithfully, reproduces all 608 Phase 4 predictions with zero mismatches, and makes limitations visible. The V4 release candidate adds an explicit opt-in Live Playground route while retaining the offline evidence boundary and honest GPU/browser verification limits.

## Backup slide candidates

- Exact hashes and 119-file frozen snapshot.
- EDA PDF source hash and category table.
- Feature schema and validation rules.
- Phase 5B threshold stability table (`1/(k+1)` floors, lambda quantiles).
- Artifact manifest summary and reproduction commands.
