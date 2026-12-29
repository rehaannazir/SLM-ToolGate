"""Generate the final 18-section project report.

The existing Phase 4 / Weeks 7-8 draft is preserved and extended rather than
discarded: the builder extracts its frozen sections and adds Phase 5 findings,
explicit evidence-scope separation, roadmap audit, and final non-claims.
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gate.gate_config import compare_snapshots, snapshot_frozen_artifacts, verify_all_frozen_artifacts  # noqa: E402
from phase2_common import sha256_file  # noqa: E402
from phase5_common import (  # noqa: E402
    CROSS_MODEL_DIR,
    PHASE5_COMPARISON_CSV,
    SCHEMA_DRIFT_DIR,
    WINDOW_DIR,
    read_json_file,
    write_text_file,
)

DRAFT_PATH = ROOT / "reports" / "PROJECT_REPORT_DRAFT.md"
FINAL_REPORT_PATH = ROOT / "reports" / "FINAL_PROJECT_REPORT.md"
SCHEMA_DRIFT_SUMMARY_JSON = SCHEMA_DRIFT_DIR / "schema_drift_summary.json"
SCHEMA_DRIFT_METRICS_CSV = SCHEMA_DRIFT_DIR / "schema_drift_metrics.csv"
WINDOW_SUMMARY_JSON = WINDOW_DIR / "window_recalibration_summary.json"
WINDOW_SUMMARY_CSV = WINDOW_DIR / "window_recalibration_summary.csv"
WINDOW_STABILITY_CSV = WINDOW_DIR / "window_threshold_stability.csv"
CROSS_MODEL_FEASIBILITY_JSON = CROSS_MODEL_DIR / "cross_model_feasibility.json"


def fmt(value: Any, digits: int = 4) -> str:
    try:
        if value is None or pd.isna(value):
            return "n/a"
        return f"{float(value):.{digits}f}"
    except Exception:
        return str(value)


def extract_h2_section(draft: str, number: int) -> str:
    pattern = rf"(?ms)^## {number}\. .*?(?=^## \d+\. |\Z)"
    match = re.search(pattern, draft)
    if not match:
        raise ValueError(f"Draft section {number} not found")
    return match.group(0).strip()


def extract_h3_section(section: str, prefix: str) -> str:
    pattern = rf"(?ms)^### {re.escape(prefix)} .*?(?=^### |\Z)"
    match = re.search(pattern, section)
    if not match:
        raise ValueError(f"Draft subsection {prefix} not found")
    return match.group(0).strip()


def _strip_heading(text: str, prefix: str) -> str:
    lines = text.splitlines()
    if lines and lines[0].startswith(prefix):
        lines = lines[1:]
    return "\n".join(lines).strip()


def build_metrics_table(metrics: pd.DataFrame) -> str:
    rows = [
        "| Scenario | n rows | n groups | Executed | Coverage | Executed failures | Joint risk | Conditional failure rate | Group mean bounded loss | Evaluation corrected bound |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    display = {
        "frozen_gate_baseline": "Frozen gate baseline (original features + original labels)",
        "frozen_gate_schema_drift": "Frozen gate under schema drift (drifted features + drift labels)",
        "all_execute_baseline_original_labels": "All-execute baseline (original labels)",
        "all_execute_baseline_drift_labels": "All-execute baseline (drift labels)",
    }
    for scenario, label in display.items():
        row = metrics[metrics["scenario"].eq(scenario)].iloc[0]
        rows.append(
            f"| {label} | {int(row['n_eval_rows'])} | {int(row['n_eval_groups'])} | "
            f"{int(row['executed_calls'])} | {fmt(row['execution_coverage'])} | "
            f"{int(row['executed_failures'])} | {fmt(row['empirical_joint_risk'], 6)} | "
            f"{fmt(row['conditional_failure_rate'])} | {fmt(row['group_mean_bounded_loss'], 6)} | "
            f"{fmt(row['evaluation_corrected_bound'], 6)} |"
        )
    return "\n".join(rows)


def build_window_table(summary: pd.DataFrame) -> str:
    rows = [
        "| k | Policy | Windows | Mean coverage | Mean joint risk | Median conditional rate | Mean group loss | Mean corrected bound | Group-risk violation rate | Bound violation rate | Conditional>alpha rate | lambda mean | lambda std |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in summary.iterrows():
        rows.append(
            f"| {int(row['k'])} | {row['policy']} | {int(row['n_windows'])} | "
            f"{fmt(row['execution_coverage_mean'])} | {fmt(row['empirical_joint_risk_mean'], 6)} | "
            f"{fmt(row['conditional_failure_rate_median'])} | {fmt(row['group_mean_bounded_loss_mean'], 6)} | "
            f"{fmt(row['evaluation_corrected_bound_mean'], 6)} | {fmt(row['realized_group_risk_violation_rate'])} | "
            f"{fmt(row['evaluation_bound_violation_rate'])} | {fmt(row['conditional_rate_exceeds_alpha_rate'])} | "
            f"{fmt(row['lambda_mean'], 6)} | {fmt(row['lambda_std'], 6)} |"
        )
    return "\n".join(rows)


def build_stability_table(stability: pd.DataFrame) -> str:
    rows = [
        "| k | 1/(k+1) floor | lambda p05 | lambda median | lambda p95 | lambda min | lambda max | Unique lambda values | Zero fallbacks |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in stability.iterrows():
        rows.append(
            f"| {int(row['k'])} | {fmt(row['min_achievable_positive_coverage_bound_floor_1_over_k_plus_1'], 6)} | "
            f"{fmt(row['lambda_p05'], 6)} | {fmt(row['lambda_median'], 6)} | {fmt(row['lambda_p95'], 6)} | "
            f"{fmt(row['lambda_min'], 6)} | {fmt(row['lambda_max'], 6)} | {int(row['lambda_unique_values'])} | "
            f"{int(row['zero_fallback_count'])}/{int(row['n_windows'])} |"
        )
    return "\n".join(rows)


def build_final_report_markdown() -> str:
    draft = DRAFT_PATH.read_text(encoding="utf-8")
    drift_summary = read_json_file(SCHEMA_DRIFT_SUMMARY_JSON)
    drift_metrics = pd.read_csv(SCHEMA_DRIFT_METRICS_CSV, float_precision="round_trip")
    window_summary = read_json_file(WINDOW_SUMMARY_JSON)
    window_df = pd.read_csv(WINDOW_SUMMARY_CSV, float_precision="round_trip")
    stability_df = pd.read_csv(WINDOW_STABILITY_CSV, float_precision="round_trip")
    cross_summary = read_json_file(CROSS_MODEL_FEASIBILITY_JSON)

    draft_1 = _strip_heading(extract_h2_section(draft, 1), "## 1.")
    draft_2 = _strip_heading(extract_h2_section(draft, 2), "## 2.")
    draft_3 = _strip_heading(extract_h2_section(draft, 3), "## 3.")
    draft_4 = extract_h2_section(draft, 4)
    draft_5 = extract_h2_section(draft, 5)
    draft_6 = _strip_heading(extract_h2_section(draft, 6), "## 6.")
    draft_7 = _strip_heading(extract_h2_section(draft, 7), "## 7.")
    draft_8 = _strip_heading(extract_h2_section(draft, 8), "## 8.")

    m_41 = _strip_heading(extract_h3_section(draft_4, "4.1"), "### 4.1")
    m_42 = _strip_heading(extract_h3_section(draft_4, "4.2"), "### 4.2")
    m_43 = _strip_heading(extract_h3_section(draft_4, "4.3"), "### 4.3")
    m_44 = _strip_heading(extract_h3_section(draft_4, "4.4"), "### 4.4")
    m_45 = _strip_heading(extract_h3_section(draft_4, "4.5"), "### 4.5")
    m_46 = _strip_heading(extract_h3_section(draft_4, "4.6"), "### 4.6")
    r_51 = _strip_heading(extract_h3_section(draft_5, "5.1"), "### 5.1")
    r_52 = _strip_heading(extract_h3_section(draft_5, "5.2"), "### 5.2")
    r_53 = _strip_heading(extract_h3_section(draft_5, "5.3"), "### 5.3")
    r_54 = _strip_heading(extract_h3_section(draft_5, "5.4"), "### 5.4")
    r_55 = _strip_heading(extract_h3_section(draft_5, "5.5"), "### 5.5")
    r_56 = _strip_heading(extract_h3_section(draft_5, "5.6"), "### 5.6")

    drift_base = drift_summary["metrics"]["frozen_gate_baseline"]
    drift_after = drift_summary["metrics"]["frozen_gate_schema_drift"]
    drift_ae0 = drift_summary["metrics"]["all_execute_baseline_original_labels"]
    drift_ae1 = drift_summary["metrics"]["all_execute_baseline_drift_labels"]
    drift_map = drift_summary["parameter_rename_mapping"]
    drift_trans = drift_summary["label_mapping_evaluator"]["transition_counts"]
    drift_changes = drift_summary["schema_feature_transformation"]["change_counts"]
    drift_feas = drift_summary["actual_qwen_reinference"]
    blockers = "; ".join(cross_summary["blockers"])

    wf = window_df[window_df["policy"].eq("frozen_policy")].set_index("k")
    ww = window_df[window_df["policy"].eq("window_policy")].set_index("k")

    # Remove the obsolete Phase 5-not-started limitation and replace below.
    draft_6_clean = draft_6.replace(
        "9. **Phase 5 not started.** No drift, distribution-shift, or online-monitoring experiments were performed; no claims about post-deployment drift are made.",
        "",
    ).strip()

    sections: List[str] = []
    sections.append(
        "# Final Project Report: Offline RiskGate, Conformal Risk Control, and Phase 5 Exploratory Stress Diagnostics\n\n"
        "**Project:** Distribution-Free Conformal Risk Control for Selective Tool Execution and Hallucination Mitigation in Small Language Model Agents  \n"
        "**Report status:** Final consolidated report (Phases 1-4, Weeks 7-8, and Phase 5 exploratory Weeks 9-10).  \n"
        "**Frozen primary policy:** `group_crc_alpha_0.05`, loss unit `near_duplicate_groups`, `alpha = 0.05`, frozen `lambda = 0.17501723653727247`; execute iff calibrated `p_fail <= lambda`, otherwise abstain/escalate.  \n"
        "**Reproducibility:** Frozen Phase 1-4 inputs are hash-verified and unchanged. Phase 5 outputs are generated by Phase 5 scripts and this report is generated by `python src/build_final_project_report.py`. No model was retrained, no calibrator was refit, no frozen threshold was changed, and no frozen dataset/split was regenerated.\n\n"
        "> **Evidence-scope discipline.** Training grouped CV, calibration-partition CRC, locked-test descriptive evaluation, Weeks 7-8 offline replay/comparison, and Phase 5 exploratory diagnostics are separate evidence scopes. Locked-test and Phase 5 results are descriptive on frozen data and do not prove a distribution-free deployment guarantee. CRC controls the bounded joint/group-level execution-failure estimand under stated exchangeability assumptions; it does **not** control the conditional failure rate among executed calls."
    )

    sections.append(
        "## 1. Executive Summary\n\n"
        "This project studies selective execution of small-language-model tool calls: a frozen 18-feature LightGBM Configuration C classifier estimates raw call-failure probability, a frozen Platt calibrator maps it to `p_fail`, and a frozen group-level conformal-risk-control (CRC) threshold (`alpha = 0.05`, `lambda = 0.17501723653727247`) decides EXECUTE versus ABSTAIN. The frozen dataset contains 2,431 official-AST rows in 2,296 near-duplicate groups, split group-disjointly into 1,215 train / 608 calibration / 608 locked-test rows.\n\n"
        "**Frozen evidence.** On training grouped CV, LightGBM C achieved mean AP 0.6857 and ROC-AUC 0.8319. Platt scaling reduced grouped-CV Brier from 0.1493 to 0.1243 and ECE from 0.1369 to 0.0187. On the single frozen locked test, Platt gave Brier 0.1071, log loss 0.3544, ECE 0.0499, AP 0.7723, ROC-AUC 0.8790. The frozen primary group-CRC policy executed 350/608 calls (coverage 0.5757) with 24 executed failures: empirical joint risk 0.0395, group mean bounded loss 0.0415, and conditional failure rate 0.0686. The all-execute baseline executed 608 calls with 148 failures (joint risk 0.2434). The conditional rate exceeding alpha while joint risk is below alpha illustrates that CRC does not control conditional failure rate.\n\n"
        "**Weeks 7-8.** The offline `RiskGate` wrapper reproduced all 608 frozen Phase 4 primary decisions with zero probability/decision mismatches; consolidated comparison tables and five required figures were generated while preserving 119 frozen files.\n\n"
        "**Phase 5 exploratory findings.**\n\n"
        f"- **Experiment A (schema-drift stress test):** actual Qwen re-inference was infeasible locally (CPU-only environment, no cached model weights); the experiment is an explicitly labeled synthetic feature-level paired diagnostic. A deterministic collision-free rename of {drift_map['n_selected_parameter_identifiers']}/{drift_map['n_eligible_parameter_identifiers']} ({drift_map['selected_fraction']:.1%}) eligible parameter identifiers on the 608 reused locked-test schemas increased drift-mapped failures from 148 to 346 (198 original-success rows became schema-invalid). With the frozen gate unchanged, coverage fell from 0.5757 to 0.3865, executed failures rose from 24 to 37, joint risk rose from 0.0395 to 0.0609, and group mean bounded loss rose from 0.0415 to 0.0606. Token/log-probability features were carried over unchanged, never fabricated.\n"
        f"- **Experiment B (window recalibration):** across 250 deterministic group-disjoint windows per k, window-recalibrated thresholds at k=50 sacrificed coverage (0.5730 -> 0.4431) and had lower mean joint risk (0.0357 -> 0.0253) but still 19.2% realized group-risk violation windows; by k=400 both policies were close (coverage 0.5751 vs 0.5685, joint risk 0.0392 vs 0.0385, corrected-bound violation 8.0% vs 8.4%). Small windows showed coarse/discrete threshold behavior and high finite-sample variability; no conditional-rate control or deployment guarantee is claimed.\n"
        f"- **Experiment C (optional Llama cross-model):** status `{cross_summary['status']}`; no Llama features or predictions were generated. Blockers: {blockers}.\n\n"
        "**Roadmap audit.** The Phase 3 requirement for 500-1,000 repeated random splits and realized-risk violation rates was not completed and is recorded as a deferred evidence gap, not retroactively claimed. Phase 5 Experiment B is a distinct exploratory window diagnostic and does not replace it.\n\n"
        "**Open submission issues.** The upstream BFCL source JSON/provenance, human label adjudication/correction register, and a controlled cross-model/Llama run remain limitations to address before any stronger external claim. Full reproducibility commands and artifact locations are in Section 18."
    )

    sections.append("## 2. Introduction and Problem Statement\n\n" + draft_1)
    sections.append("## 3. Background and Related Work\n\n" + draft_2)
    sections.append("## 4. Dataset Preparation and EDA\n\n" + draft_3)

    sections.append(
        "## 5. Methodology and System Architecture\n\n"
        "The project follows a staged, frozen-artifact methodology: Phase 1 audits data/labels/leakage; Phase 2 freezes group-disjoint splits and compares models on training grouped CV; Phase 3 selects a probability calibrator on training OOF predictions and computes CRC thresholds on the calibration partition only; Phase 4 evaluates the frozen primary policy once on the locked test; Weeks 7-8 wrap the frozen model/calibrator/threshold in an offline gate and build reproducible comparison outputs; Phase 5 performs explicitly exploratory diagnostics without modifying any frozen artifact. Detailed frozen methodology appears in Sections 7-10 and 12; Phase 5 protocols appear in Sections 14-17. No experimental threshold or policy was selected using locked-test labels, and no model retraining or calibrator refitting occurred at any stage."
    )

    sections.append(
        "## 6. Phase 1 Audit and Dataset Governance\n\n"
        "Phase 1 was an audit-only stage: no model was trained, no calibrator/CRC was fit, and no original data were overwritten. It identified 24 deterministic AST gate rules, 42 forbidden predictor names, label-definition issues (including the `simple_363` conflict and 33 integrity-guard rows), missing EXECUTION/SQL evaluators, and incomplete upstream source provenance. The primary official-AST cohort excludes the 33 guard rows and unresolved `simple_363` row; guard sensitivity files remain separate. Frozen raw/processed inputs are unchanged, and manual label-audit fields that were not completed by a human reviewer are never represented as completed. The label policy and known audit gaps remain limitations for external claims."
    )

    sections.append(
        "## 7. Phase 2 Modeling and Grouped Cross-Validation\n\n"
        "The models were compared only on the 1,215 training rows using grouped 5-fold CV over whole `group_id_near_0.9` groups. Selection used mean CV Average Precision; calibration and test labels were never used for model selection.\n\n"
        + m_41
        + "\n\n"
        + r_52
    )

    sections.append(
        "## 8. Phase 3 Probability Calibration\n\n"
        + m_42
        + "\n\n"
        + r_53
    )

    sections.append(
        "## 9. Phase 3 Conformal Risk Control Thresholds\n\n"
        + m_43
        + "\n\n"
        "The frozen thresholds above are calibration-stage quantities. They are distinct from the locked-test descriptive policy metrics in Section 10 and must not be read as test performance."
    )

    sections.append(
        "## 10. Phase 4 Locked-Test Evaluation\n\n"
        + r_51
        + "\n\n"
        + r_54
    )

    sections.append("## 11. Phase 4 Category Diagnostics\n\n" + r_55)

    sections.append(
        "## 12. Weeks 7-8 Offline RiskGate, Replay, and Comparative Verification\n\n"
        + m_44
        + "\n\n"
        + m_45
        + "\n\n"
        + m_46
        + "\n\n"
        + r_56
    )

    sections.append(
        "## 13. Weeks 7-8 Consolidated Comparative Analysis\n\n"
        "The comparative builder generated `results/comparison/model_comparison.csv` (9 algorithm/configuration rows), `calibration_comparison.csv` (3 calibration methods), `crc_comparison.csv` (10 row/group CRC and baseline policies), `category_comparison.csv` (all 10 benchmark categories), and five figures under `reports/figures/`. Results remain separated by scope: model and calibration method selection evidence is grouped CV on training data; CRC thresholds are calibration-partition only; model/calibration/category performance on the locked test is descriptive; offline replay verifies exact reproduction of frozen Phase 4 decisions. The master Weeks 7-8 pipeline verified all 119 frozen files before and after generation."
    )

    sections.append(
        "## 14. Phase 5 Readiness, Environment, and Roadmap Audit\n\n"
        "Preflight verified frozen hashes for the cohort, split, LightGBM C model, Platt/isotonic artifacts, Phase 3/4 manifests, and CRC results; Phase 2 snapshot (71 files), Phase 3 manifest (28 artifacts), and Phase 4 manifest (18 artifacts) all matched. Baseline suite before Phase 5 was 135 passed. Frozen policy values (`alpha = 0.05`, `lambda = 0.17501723653727247`) and the frozen dataset/split were unchanged.\n\n"
        "**Qwen inference feasibility.** `torch 2.9.1+cpu`, CUDA unavailable, and the local Hugging Face cache for Qwen2.5-3B-Instruct contains tokenizer/config files only (no model weights). Actual Qwen re-inference under drifted schemas was therefore not feasible and is not claimed; Experiment A is a synthetic feature-level diagnostic.\n\n"
        "**Roadmap audit finding.** The Phase 3 requirement for 500-1,000 repeated random splits and realized-risk violation rates was not completed. Phase 3 reports/artifacts contain grouped-CV resampling and calibration-stage CRC bounds, but no such repeated-split experiment. This is recorded as a deferred evidence gap requiring a separately versioned, group-aware repeated-split design; it is not silently backfilled. Phase 5B is an explicitly separate exploratory window diagnostic and does not satisfy or replace that requirement. See `reports/phase5/PHASE5_READINESS_REPORT.md`."
    )

    sections.append(
        "## 15. Phase 5 Experiment A: Schema-Drift Stress Test\n\n"
        "**Scope:** Paired exploratory reuse of the 608 frozen locked-test rows (578 groups). This is a synthetic feature-level diagnostic, not actual Qwen re-inference.\n\n"
        "**Drift construction.** The sorted unique parameter identifiers across frozen test schemas were randomly ordered with seed `20261230`, and `round(0.20 * n)` were selected: "
        f"**{drift_map['n_selected_parameter_identifiers']}/{drift_map['n_eligible_parameter_identifiers']}** ({drift_map['selected_fraction']:.4f}). Each selected identifier was mapped to a deterministic `__drift_<rank:04d>__<old>` name checked against all original identifiers and prior targets. Recursive schema transformation renames nested `properties` keys and corresponding `required` entries with duplicate-key checks; random parsed calls are preserved and evaluated under the transformed schema. The full mapping is in `results/phase5/schema_drift/parameter_rename_mapping.csv`.\n\n"
        "**Label mapping/evaluator.** `y_drift = 1` if the original frozen label is 1; otherwise it is 1 if any parsed call is schema-inconsistent under the transformed schema (call name absent, malformed arguments, unknown argument key, or missing required key), else 0. The mapping is monotone: original failures remain failures. It is a documented deterministic schema-validity evaluator, not a new official BFCL checker run. Transitions: "
        f"0->1 = {drift_trans['original_0_to_drift_1']}, 0->0 = {drift_trans['original_0_to_drift_0']}, 1->1 = {drift_trans['original_1_to_drift_1']}, 1->0 = {drift_trans['original_1_to_drift_0']}; schema-mismatch rows = {drift_trans['mismatch_rows']}; rows whose predicted call touched a renamed parameter = {drift_trans['renamed_parameter_touched_rows']}.\n\n"
        "**Feature treatment.** Token/log-probability/uncertainty features were never fabricated; they are carried unchanged from frozen original Qwen inference. Only exact schema-matching features `required_coverage` and `unknown_param_frac` were recomputed from transformed schemas and frozen parsed calls; `name_in_schema_frac` was verified unchanged because tool names were not renamed. Recompute changes occurred on "
        f"{drift_changes['required_coverage_changed_rows']} rows (`required_coverage`) and {drift_changes['unknown_param_frac_changed_rows']} rows (`unknown_param_frac`); any recomputed schema feature changed on {drift_changes['any_recomputed_schema_feature_changed_rows']} rows.\n\n"
        + build_metrics_table(drift_metrics)
        + "\n\n"
        + f"The frozen baseline gate reproduced frozen Phase 4 predictions exactly (probability mismatches = {drift_summary['gate_baseline_verification']['baseline_probability_mismatches']}, decision mismatches = {drift_summary['gate_baseline_verification']['baseline_decision_mismatches']}). Under drift, the same untuned gate raised conditional failure rate to {fmt(drift_after['conditional_failure_rate'])} and group loss above alpha ({fmt(drift_after['group_mean_bounded_loss'], 6)}); this is descriptive evidence of degradation under a synthetic schema shift, not a deployment guarantee. All-execute baseline on drift labels had joint risk {fmt(drift_ae1['empirical_joint_risk'], 6)}.\n\n"
        "![Schema drift comparison](phase5/figures/schema_drift_comparison.png)\n\n"
        "Caveats: token features were not regenerated; the drift label evaluator is not an official BFCL run; reusing locked-test rows is paired exploratory stress testing; frozen artifacts were verified unchanged before and after. Detailed report: `reports/phase5/SCHEMA_DRIFT_REPORT.md`."
    )

    sections.append(
        "## 16. Phase 5 Experiment B: Window Recalibration\n\n"
        "**Scope:** Exploratory deterministic repeated-window calibration diagnostic using the frozen calibration partition (608 rows / 573 groups) for threshold selection and disjoint frozen locked-test groups (608 rows / 578 groups) for evaluation. No retraining, calibrator refit, threshold tuning on test labels, or replacement of the frozen policy occurred.\n\n"
        f"**Protocol.** k = {list(window_summary['config']['k_values'])} groups per calibration window and per evaluation window, {window_summary['config']['n_windows_per_k']} deterministic windows per k (total {window_summary['config']['total_windows']}). Denote the frozen group-CRC selector on each calibration window; evaluation labels are used only to score the final paired evaluation window. Seeds follow `seed = 20261230 + k*10000 + repeat*2 + stream` over sorted group IDs, sampling without replacement. Calibration and evaluation pools are group-disjoint by split and verified disjoint per window. Threshold selection uses only calibration-window scores and labels. The frozen threshold comparator is applied to the identical evaluation subset.\n\n"
        + build_window_table(window_df)
        + "\n\n"
        "**Threshold stability.**\n\n"
        + build_stability_table(stability_df)
        + "\n\n"
        "![Window recalibration comparison](phase5/figures/window_recalibration_comparison.png)\n\n"
        "![Coverage-risk comparison](phase5/figures/coverage_risk_comparison.png)\n\n"
        f"**Interpretation and finite-sample limits.** At k=50, window recalibration had lower mean joint risk ({fmt(ww.loc[50, 'empirical_joint_risk_mean'], 6)}) than the frozen comparator ({fmt(wf.loc[50, 'empirical_joint_risk_mean'], 6)}) but also much lower coverage ({fmt(ww.loc[50, 'execution_coverage_mean'])} vs {fmt(wf.loc[50, 'execution_coverage_mean'])}) and still {fmt(ww.loc[50, 'realized_group_risk_violation_rate'])} realized group-risk violation windows. At k=400, both policies were close (coverage {fmt(ww.loc[400, 'execution_coverage_mean'])} vs {fmt(wf.loc[400, 'execution_coverage_mean'])}; joint risk {fmt(ww.loc[400, 'empirical_joint_risk_mean'], 6)} vs {fmt(wf.loc[400, 'empirical_joint_risk_mean'], 6)}; corrected-bound violation {fmt(ww.loc[400, 'evaluation_bound_violation_rate'])} vs {fmt(wf.loc[400, 'evaluation_bound_violation_rate'])}). The minimum positive corrected-bound floor is 1/(k+1): 0.0196 at k=50 versus 0.0025 at k=400. Small windows have coarse observed-score thresholds, discrete coverage jumps, high variability (k=50 lambda std {fmt(ww.loc[50, 'lambda_std'], 6)}), and noisy evaluation bounds. Evaluation-window bound violation rates reflect finite evaluation-window noise as well as policy behavior; violation rates across repeated windows are empirical frequencies, not a new distribution-free guarantee. The conditional failure-rate exceedance rate remains high across policies (for example 0.440 at k=50 window policy) and is reported only descriptively because CRC does not control conditional failure rate. Detailed report: `reports/phase5/WINDOW_RECALIBRATION_REPORT.md`."
    )

    sections.append(
        "## 17. Phase 5 Experiment C: Optional Cross-Model Diagnostic\n\n"
        f"**Status:** `{cross_summary['status']}`. Experiment executed: `{cross_summary['experiment_executed']}`. No Llama inference was run, no Llama calls/features were generated, and no cross-model performance is claimed.\n\n"
        f"**Blockers:** {blockers}. The local environment is CPU-only with no cached Llama weights, no optimized Llama runtime (`vllm`/`llama_cpp`), and no reachable local Ollama service exposing a Llama model. The primary Qwen-based evidence is unchanged. If resources become available, a separately versioned run would generate Llama calls and the same 18 features under the frozen protocol and apply the frozen Qwen-trained model/calibrator/gate without retraining; it would be reported separately. Detailed report: `reports/phase5/CROSS_MODEL_REPORT.md`."
    )

    sections.append(
        "## 18. Limitations, Threats to Validity, Reproducibility, and References\n\n"
        "### 18.1 Limitations, Non-Claims, and Submission Issues\n\n"
        + draft_6_clean
        + "\n10. **Phase 5 drift diagnostic is synthetic and feature-level.** Experiment A did not run Qwen under drifted prompts/schemas; token/log-probability features were carried unchanged and drift labels come from a deterministic schema-invalidity evaluator, not an official BFCL checker run. It is optimistic relative to true end-to-end drift and cannot establish post-deployment risk control.\n"
        "11. **Phase 5 window results are exploratory and finite-sample-limited.** Small k windows have coarse candidate thresholds and noisy evaluation bounds; repeated-window violation frequencies do not prove exchangeability or a new guarantee, and conditional failure rate is not controlled. The windows reuse frozen partitions and do not replace the deferred Phase 3 500-1,000 repeated-split requirement.\n"
        "12. **Optional cross-model evidence missing.** Llama resources were unavailable, so no cross-model generalization claim is made. The frozen system has not been tested on another model family.\n"
        "13. **Outstanding submission issues.** (i) Upstream BFCL source JSON/checker provenance is not supplied; (ii) the human label-adjudication sample/correction register remains incomplete or external to this repository; (iii) the Phase 3 repeated-split realized-risk audit is deferred; (iv) actual schema-drift Qwen re-inference and optional Llama evaluation require external compute/weights/APIs. These are disclosed rather than simulated or fabricated.\n\n"
        "### 18.2 Generated Artifacts and Reproducibility\n\n"
        "- Frozen pipeline and Phase 2-4 artifacts remain read-only and hash-verified by `src/gate/gate_config.py`; 119 frozen files are checked. No model/calibrator/threshold refit occurred.\n"
        "- Weeks 7-8 runner: `python src/run_project_pipeline.py` verifies frozen artifacts and regenerates `results/gate/`, `results/comparison/`, `reports/figures/`, and `reports/PROJECT_REPORT_DRAFT.md`.\n"
        "- Phase 5 scripts: `src/run_schema_drift_experiment.py`, `src/run_window_recalibration.py`, `src/run_cross_model_experiment.py`, `src/build_phase5_comparison.py`, `src/build_final_project_report.py`, and master runner `python src/run_phase5_pipeline.py`.\n"
        "- Phase 5 outputs: `results/phase5/schema_drift/` (mapping CSV/JSON, transformed schemas JSONL, row/prediction/metrics CSVs, summary JSON); `results/phase5/window_recalibration/` (per-window CSV, summary CSV, stability CSV, summary JSON); `results/phase5/cross_model/` (feasibility JSON, status CSV); `results/phase5/phase5_comparison.csv` and summary JSON; figures under `reports/phase5/figures/`: `schema_drift_comparison.png`, `window_recalibration_comparison.png`, `coverage_risk_comparison.png`, `calibration_drift_comparison.png`.\n"
        "- Phase 5 reports: `reports/phase5/PHASE5_READINESS_REPORT.md`, `SCHEMA_DRIFT_REPORT.md`, `WINDOW_RECALIBRATION_REPORT.md`, `CROSS_MODEL_REPORT.md`; this final report; repository docs `README.md`, `DATA_CARD.md`, `REPRODUCIBILITY.md`, `requirements.txt`; presentation outline `reports/FINAL_PRESENTATION_OUTLINE.md`.\n"
        "- Phase 5 tests are in `tests/test_phase5_*.py`; prior tests remain intact. The full suite runs with `python -m pytest -q`.\n\n"
        "### 18.3 References\n\n"
        + draft_7
    )

    return "\n\n".join(sections).strip() + "\n"


def write_final_project_report() -> Dict[str, Any]:
    before = snapshot_frozen_artifacts()
    verification = verify_all_frozen_artifacts()
    markdown = build_final_report_markdown()
    write_text_file(FINAL_REPORT_PATH, markdown)
    after = snapshot_frozen_artifacts()
    preservation = compare_snapshots(before, after)
    if not preservation["unchanged"]:
        raise RuntimeError("Frozen artifacts changed while building final report")
    verify_all_frozen_artifacts()
    return {
        "report": str(FINAL_REPORT_PATH.relative_to(ROOT)).replace("\\", "/"),
        "sha256": sha256_file(FINAL_REPORT_PATH),
        "size_bytes": FINAL_REPORT_PATH.stat().st_size,
        "section_count": len(re.findall(r"^## \d+\. ", markdown, flags=re.MULTILINE)),
        "frozen_preservation": preservation,
        "frozen_verification": verification,
    }


def main() -> None:
    info = write_final_project_report()
    print(
        f"Final project report generated: {info['report']}, "
        f"sections={info['section_count']}, frozen unchanged={info['frozen_preservation']['unchanged']}"
    )


if __name__ == "__main__":
    main()
