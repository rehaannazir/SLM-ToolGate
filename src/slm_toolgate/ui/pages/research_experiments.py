"""Research Experiments destination: Phase 5 diagnostics and offset replay."""
from __future__ import annotations

import streamlit as st

from ...utils.formatting import num, pct
from ..cache import (
    cached_cross_model_feasibility,
    cached_offline_replay_summary,
    cached_phase5_comparison,
    cached_schema_drift_metrics,
    cached_window_recalibration_summary,
    cached_window_threshold_stability,
)
from ..components.figures import render_figure
from ..components.layout import (
    badge,
    dataframe,
    page_header,
    render_callout,
    render_metric_grid,
    section_header,
)


def render() -> None:
    page_header(
        "RESEARCH / EXPLORATORY STRESS DIAGNOSTICS",
        "Research Experiments",
        (
            "Frozen Phase 5 exploratory diagnostics and Weeks 7–8 offline replay verification. "
            "These experiments are read-only consumers of the frozen model, calibrator, split, "
            "and test probabilities; they do not retrain or refit anything."
        ),
        chips=[
            ("Phase 5A · synthetic schema drift", "warn"),
            ("Phase 5B · 1,000 windows", "info"),
            ("Phase 5C · blocked, 0 predictions", "neutral"),
        ],
    )

    replay = cached_offline_replay_summary()
    render_metric_grid(
        [
            (
                "Replay records",
                str(replay["metrics"]["n_test_observations"]),
                "Locked-test rows replayed",
                "info",
            ),
            (
                "Replay decision mismatches",
                str(replay["decision_mismatch_count"]),
                "Exact reproduction of frozen Phase 4",
                "execute",
            ),
            (
                "Frozen files checked",
                str(replay["frozen_verification"]["frozen_files_snapshot_count"]),
                "Unchanged before and after replay",
                "execute",
            ),
            (
                "Phase 5C cross-model",
                "BLOCKED",
                "Zero Llama predictions generated",
                "warn",
            ),
        ]
    )
    st.caption(
        "Weeks 7–8 offline replay verified all 608 locked-test decisions and outcomes with zero "
        "mismatches. Phase 5 outputs are exploratory and do not alter the frozen policy."
    )

    tabs = st.tabs(
        [
            "Phase 5A · Schema drift",
            "Phase 5B · Window recalibration",
            "Phase 5C · Cross-model check",
            "Consolidated comparison",
        ]
    )

    # ------------------------------------------------------------------
    # Phase 5A
    # ------------------------------------------------------------------
    with tabs[0]:
        section_header("Synthetic feature-level schema-drift stress test")
        render_callout(
            "What this experiment is:",
            "A deterministic synthetic diagnostic on the 608 frozen locked-test rows. "
            "199/997 eligible parameter identifiers (target 20%) were renamed in the tool schema; "
            "schema-matching features were recomputed and mapped labels applied. Token/log-probability/"
            "uncertainty features were held unchanged and never fabricated. This is "
            "<strong>not actual Qwen re-inference</strong>.",
            "warn",
        )
        drift = cached_schema_drift_metrics()
        show_cols = [
            "scenario",
            "feature_source",
            "label_source",
            "executed_calls",
            "execution_coverage",
            "executed_failures",
            "empirical_joint_risk",
            "conditional_failure_rate",
            "group_mean_bounded_loss",
            "average_precision",
            "roc_auc",
            "brier_score",
            "ece_10bin",
        ]
        dataframe(
            drift[[col for col in show_cols if col in drift.columns]],
            height=170,
        )
        baseline = drift.loc[drift["scenario"].eq("frozen_gate_baseline")].iloc[0]
        drifted = drift.loc[drift["scenario"].eq("frozen_gate_schema_drift")].iloc[0]
        render_metric_grid(
            [
                (
                    "Coverage change",
                    f"{pct(baseline['execution_coverage'])} → {pct(drifted['execution_coverage'])}",
                    "Frozen gate under synthetic drift",
                    "warn",
                ),
                (
                    "Joint risk change",
                    f"{num(baseline['empirical_joint_risk'])} → {num(drifted['empirical_joint_risk'])}",
                    "α = 0.05 reference",
                    "warn",
                ),
                (
                    "Executed failures",
                    f"{int(baseline['executed_failures'])} → {int(drifted['executed_failures'])}",
                    "Shifted labels increase failures",
                    "fail",
                ),
            ]
        )
        render_figure("schema_drift")
        st.caption(
            "Details: `reports/phase5/SCHEMA_DRIFT_REPORT.md`. This diagnostic shows that schema "
            "drift can degrade frozen-policy risk; it does not establish deployment behavior."
        )

    # ------------------------------------------------------------------
    # Phase 5B
    # ------------------------------------------------------------------
    with tabs[1]:
        section_header("Window recalibration diagnostic")
        render_callout(
            "Design:",
            "Deterministic group-disjoint windows at <strong>k = 50, 100, 200, 400 groups</strong>, "
            "<strong>250 windows per k</strong> (1,000 total). Each window selects a calibration sample "
            "and a disjoint evaluation sample, selects a fresh CRC threshold on calibration labels only, "
            "and applies both the frozen and window-recalibrated policy to the same evaluation rows. "
            "Evaluation labels are used only for paired scoring.",
            "info",
        )
        summary = cached_window_recalibration_summary()
        display_cols = [
            "k",
            "policy",
            "n_windows",
            "execution_coverage_mean",
            "execution_coverage_std",
            "empirical_joint_risk_mean",
            "empirical_joint_risk_std",
            "conditional_failure_rate_mean",
            "group_mean_bounded_loss_mean",
            "realized_group_risk_violation_rate",
            "evaluation_bound_violation_rate",
            "lambda_mean",
            "lambda_std",
            "zero_fallback_rate",
        ]
        dataframe(summary[[col for col in display_cols if col in summary.columns]], height=320)

        section_header("Threshold stability")
        stability = cached_window_threshold_stability()
        stability_cols = [
            "k",
            "n_windows",
            "alpha",
            "min_achievable_positive_coverage_bound_floor_1_over_k_plus_1",
            "lambda_mean",
            "lambda_std",
            "lambda_min",
            "lambda_median",
            "lambda_max",
            "zero_fallback_rate",
        ]
        dataframe(stability[[col for col in stability_cols if col in stability.columns]])

        render_callout(
            "Finite-sample warning:",
            "Small windows are unstable and sacrifice coverage; at k=400 the window policy approaches "
            "the frozen policy. Conditional-rate exceedance remains high and is not controlled by CRC. "
            "No new distribution-free or deployment guarantee is claimed, and this is not the deferred "
            "Phase 3 repeated-split experiment.",
            "warn",
        )
        render_figure("window_recalibration")
        render_figure("coverage_risk_comparison")

    # ------------------------------------------------------------------
    # Phase 5C
    # ------------------------------------------------------------------
    with tabs[2]:
        section_header("Optional Llama cross-model diagnostic")
        feasibility = cached_cross_model_feasibility()
        st.markdown(
            badge("BLOCKED", "warn") + " " + badge("0 predictions generated", "neutral"),
            unsafe_allow_html=True,
        )
        st.markdown(f"**Decision:** {feasibility.get('decision', 'blocked')}")
        st.markdown("**Recorded blockers**")
        for blocker in feasibility.get("blockers", []):
            st.markdown(f"- {blocker}")
        render_callout(
            "Why this is an honest blocker:",
            "The local environment has CPU-only torch, no cached Llama weights, no optimized Llama "
            "runtime, and no reachable local Ollama service exposing Llama. No Llama features or "
            "predictions were generated or simulated. The experiment requires external compute/weights "
            "and is outside the local-only scope of this deliverable.",
            "warn",
        )
        render_figure("coverage_risk_comparison")
        render_figure("calibration_drift_comparison")
        st.caption("Detailed blocker log: `reports/phase5/CROSS_MODEL_REPORT.md`.")

    # ------------------------------------------------------------------
    # Consolidated comparison
    # ------------------------------------------------------------------
    with tabs[3]:
        section_header(
            "Consolidated Phase 5 comparison table",
            "13 rows: 4 Phase 5A schema-drift scenarios, 8 Phase 5B window-recalibration comparators, and 1 blocked Phase 5C cross-model row.",
        )
        dataframe(cached_phase5_comparison(), height=420)
        st.caption(
            "See `reports/phase5/PHASE5_EXECUTION_SUMMARY.md` for the full audit."
        )
