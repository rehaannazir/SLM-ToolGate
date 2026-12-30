"""Research Experiments destination: Phase 5 diagnostics and offset replay."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from ...utils.formatting import num, pct
from ..cache import (
    cached_cross_model_feasibility,
    cached_offline_replay_summary,
    cached_phase5_comparison,
    cached_schema_drift_metrics,
    cached_v3_adjudication_template,
    cached_v3_research_status,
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
            "V3 - Research completion",
            "V3 - Adjudication review",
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

    # ------------------------------------------------------------------
    # V3 research completion
    # ------------------------------------------------------------------
    with tabs[4]:
        section_header(
            "V3 research completion status",
            "Isolated V3 artifacts: repeated-split audit, feasibility-checked runners, and adjudication infrastructure.",
        )
        v3 = cached_v3_research_status()
        stage3 = v3["stage3_repeated_splits"]
        stage4 = v3["stage4_qwen_schema_drift"]
        stage5 = v3["stage5_llama_cross_model"]
        st.markdown(
            " ".join(
                [
                    badge(str(stage3["status"]), "pass" if stage3["status"] == "COMPLETE" else "warn"),
                    badge(str(stage4["status"]), "warn" if stage4["status"] == "BLOCKED" else "pass"),
                    badge(
                        str(stage5["status"]),
                        "warn" if stage5["status"] in {"BLOCKED", "DEFERRED"} else "pass",
                    ),
                ]
            ),
            unsafe_allow_html=True,
        )
        render_metric_grid(
            [
                (
                    "Stage 3 repeated splits",
                    str(stage3["n_splits"]),
                    "Group-disjoint splits, frozen model/calibrator",
                    "info",
                ),
                (
                    "Mean selected lambda",
                    f"{stage3['mean_lambda']:.6f}"
                    if stage3.get("mean_lambda") is not None
                    else "n/a",
                    "Fresh CRC selection per split on calibration arm",
                    "info",
                ),
                (
                    "Mean held-out coverage",
                    f"{stage3['mean_coverage']:.4f}"
                    if stage3.get("mean_coverage") is not None
                    else "n/a",
                    "Frozen primary lambda reference remains 0.175017",
                    "execute",
                ),
                (
                    "Live SLM predictions",
                    f"{int(stage4.get('n_predictions_generated', 0)) + int(stage5.get('n_predictions_generated', 0))}",
                    "Stage 4 blocked (weights/GPU absent); Stage 5 deferred (single-model scope); none fabricated",
                    "warn",
                ),
            ]
        )
        st.markdown(
            f"**Stage 4 (Qwen schema drift):** {stage4['status']} - {stage4['decision']}"
        )
        for blocker in stage4.get("blockers", []):
            st.markdown(f"- {blocker}")
        st.markdown(
            f"**Stage 5 (Llama cross-model):** {stage5['status']} - {stage5['decision']}"
        )
        adjudication = v3.get("adjudication", {})
        st.markdown(
            f"**Adjudication infrastructure:** {adjudication.get('status', 'UNKNOWN')} "
            f"({adjudication.get('n_label_rows', 0)} human label rows; none are invented)."
        )
        st.markdown("**18-feature extraction status**")
        status_rows = [
            {"feature": name, "status": status}
            for name, status in sorted(v3.get("feature_extraction_status", {}).items())
        ]
        dataframe(pd.DataFrame(status_rows), height=280)
        st.caption(
            "Details: reports/REPEATED_SPLIT_ANALYSIS_REPORT.md, "
            "reports/v3/QWEN_SCHEMA_DRIFT_RESULTS.md, reports/v3/STAGE5_LLAMA_CROSS_MODEL.md, "
            "reports/v3/COMPLETE_FEATURE_VERIFICATION.md, and adjudication/."
        )

    # ------------------------------------------------------------------
    # V3 human adjudication review
    # ------------------------------------------------------------------
    with tabs[5]:
        from ...services import v3_service

        section_header(
            "V3 human adjudication review",
            "Enter your own independent labels for the 40-item pilot template. Nothing is saved until you explicitly click SAVE REVIEW; blank rows are ignored and no labels are fabricated.",
        )
        st.caption(
            "Rubric and instructions: `adjudication/RUBRIC.md` and "
            "`adjudication/REVIEW_INSTRUCTIONS.md`. Labels are isolated under "
            "`adjudication/labels/<reviewer_id>.csv`; frozen benchmark labels are never modified."
        )
        template_rows = cached_v3_adjudication_template()
        if not template_rows:
            render_callout(
                "Template unavailable:",
                "Run `python scripts/init_adjudication_templates.py` locally to generate the blank pilot template from authorized local artifacts.",
                "warn",
            )
        else:
            reviewer_id = st.text_input(
                "Reviewer ID (required to save)",
                key="v3_adjudication_reviewer_id",
                help="Use your own stable reviewer identity; files are stored per reviewer.",
            )
            edited = st.data_editor(
                pd.DataFrame(template_rows),
                key="v3_adjudication_editor",
                hide_index=True,
                width="stretch",
                disabled=[
                    "item_id",
                    "model_id",
                    "category_short",
                    "question_preview",
                    "tool_names",
                ],
                column_config={
                    "overall_label": st.column_config.SelectboxColumn(
                        "overall_label",
                        options=["", "CORRECT", "INCORRECT", "UNCERTAIN", "ABSTAIN"],
                        help="Required for a row to be saved.",
                    ),
                    "schema_name_correct": st.column_config.SelectboxColumn(
                        "schema_name_correct", options=["", "true", "false"]
                    ),
                    "arguments_grounded": st.column_config.SelectboxColumn(
                        "arguments_grounded", options=["", "true", "false"]
                    ),
                    "is_executable": st.column_config.SelectboxColumn(
                        "is_executable", options=["", "true", "false"]
                    ),
                    "confidence": st.column_config.NumberColumn(
                        "confidence", min_value=0.0, max_value=1.0, step=0.05
                    ),
                    "notes": st.column_config.TextColumn("notes", max_chars=500),
                },
            )
            save_clicked = st.button(
                "SAVE REVIEW",
                key="v3_adjudication_save_button",
                type="primary",
                width="stretch",
            )
            if save_clicked:
                try:
                    saved = v3_service.save_adjudication_review(
                        reviewer_id, edited.to_dict(orient="records")
                    )
                    cached_v3_research_status.clear()
                    st.success(
                        f"Saved {saved['saved_rows']} human-labeled rows for reviewer "
                        f"`{saved['reviewer_id']}` to `{saved['path']}`."
                    )
                    st.json(saved["agreement"])
                except Exception as exc:
                    st.error(f"Review was not saved: {type(exc).__name__}: {exc}")
            st.caption(
                "No reviewer labels exist until real reviewers enter them. The agreement report can "
                "be regenerated with `python scripts/adjudication_agreement.py`."
            )
