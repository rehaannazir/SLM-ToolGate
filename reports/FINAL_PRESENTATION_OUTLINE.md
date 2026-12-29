# Final Presentation Outline (12 Sections)

**Project:** Distribution-Free Conformal Risk Control for Selective Tool Execution and Hallucination Mitigation in Small Language Model Agents  
**Deck goal:** Present the frozen offline RiskGate and Phase 5 exploratory diagnostics with clear evidence-scope separation and honest limitations.

| # | Section | Key message | Visuals / tables to show |
|---:|---|---|---|
| 1 | Title and Scope | Selective tool execution: predict call failure, calibrate probability, apply frozen CRC threshold (`alpha = 0.05`, `lambda = 0.17501723653727247`); clearly state single-split descriptive scope and non-claims. | Title slide; frozen-policy callout; evidence-scope diagram (CV vs calibration vs locked test vs Phase 5). |
| 2 | Problem and Motivation | Executing every predicted call risks propagating malformed names/arguments; abstaining/elevating reduces risk but lowers coverage. CRC controls bounded joint/group loss, not conditional failure rate. | Simple execute/abstain diagram; row/group risk equations; all-execute baseline (148 failures / 608 = 0.2434). |
| 3 | Data and Provenance | 2,431 official-AST rows / 2,296 near-duplicate groups; Qwen2.5-3B BFCL V5.2 revision; exclusions and known provenance/licensing gaps. | Dataset table (rows, failures, groups, partitions); license/redistribution caution; known gaps list. |
| 4 | Frozen Split and Feature Set | Group-disjoint 1,215/608/608 split with zero group overlap; 18-feature Configuration C; three approved structural-missing features; 42 forbidden columns. | Split table; feature-family table; missingness table; category composition summary (`live_simple` SMD 0.2219). |
| 5 | Modeling and Calibration (Grouped CV) | LightGBM C selected by mean CV AP 0.6857; Platt selected by grouped-CV Brier 0.1243 and ECE 0.0187; no test labels used. | `reports/figures/model_comparison.png`; `reports/figures/calibration_comparison.png`; 9-model and 3-calibration tables. |
| 6 | Calibration-Stage CRC and Frozen Threshold | Group-level CRC selected `lambda = 0.175017` at `alpha = 0.05` with calibration bound 0.0497; thresholds are not test performance. | Group/row CRC threshold table; bound formula; calibration-stage vs locked-test scope label. |
| 7 | Locked-Test Results (Descriptive) | Primary policy executed 350/608 (coverage 0.5757) with 24 failures: joint risk 0.0395, group loss 0.0415, conditional rate 0.0686. All-execute joint risk 0.2434. | `reports/figures/risk_coverage_curves.png`; selective-execution metrics table; coverage/risk tradeoff. |
| 8 | Category Diagnostics and Limitations | Ten categories retained; sparse-category metrics suppressed; `java` high failure and `live_simple` composition shift flagged; no category-specific guarantee. | `category_failure_rates.png`; `category_execution_coverage.png`; suppression notes. |
| 9 | Offline RiskGate and Replay (Weeks 7-8) | `src/gate/` validates exact 18-feature input, runs frozen model/Platt/CRC offline; 608-row replay reproduced Phase 4 with 0 mismatches; 119 frozen files unchanged. | Gate architecture diagram; replay verification table; example EXECUTE/ABSTAIN/missingness cases. |
| 10 | Phase 5A Schema-Drift Stress Test | Actual Qwen re-inference infeasible locally; synthetic feature-level diagnostic renames 199/997 parameter identifiers (20% target); frozen gate coverage drops to 0.3865 and joint risk rises to 0.0609; token features never fabricated. | `reports/phase5/figures/schema_drift_comparison.png`; drift metrics table; label-transition counts (198 new schema-invalid rows). |
| 11 | Phase 5B Window Recalibration and Phase 5C Cross-Model Check | 250 deterministic group-disjoint windows per k; small windows (k=50) are unstable and sacrifice coverage; k=400 approaches frozen policy; no conditional-rate control. Llama check blocked (no weights/runtime/GPU/Ollama); no cross-model result claimed. | `window_recalibration_comparison.png`; `coverage_risk_comparison.png`; window table; cross-model blocker slide. |
| 12 | Limitations, Roadmap Audit, and Conclusions | Single test split and exchangeability unproved; Phase 3 500-1,000 repeated-split audit deferred, not backfilled; Phase 5 diagnostics are exploratory; finish with frozen deliverable summary and submission actions. | Limitations/non-claims checklist; outstanding submission issues; reproducibility commands; references. |

## Speaker notes for evidence discipline

- Always label the evidence scope when showing a number: **training grouped CV**, **calibration partition**, **locked test (descriptive)**, **Weeks 7-8 replay**, or **Phase 5 exploratory**.
- Never state that CRC guarantees the conditional failure rate; point to the primary test conditional rate 0.0686 > alpha 0.05 while joint risk 0.0395 < alpha.
- State explicitly that Phase 5A is a **synthetic feature-level** diagnostic, not end-to-end Qwen re-inference, and that Phase 5B is a separate window diagnostic, not the missing Phase 3 repeated-split experiment.
- Do not display or redistribute raw restricted benchmark data in slides without confirming upstream licensing; use aggregate tables/figures.

## Backup slide candidates

- Exact frozen hashes and 119-file preservation snapshot.
- Full Phase 5A mapping table excerpt (deterministic collision-free renaming).
- Phase 5B threshold stability table (`1/(k+1)` floors and lambda quantiles).
- Data card summary and artifact/reproduction map.
