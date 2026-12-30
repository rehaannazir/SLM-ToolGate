"""Model Performance destination: frozen evaluation evidence by scope."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from ...analytics.metrics import calibration_comparison_frame, model_comparison_frame
from ...analytics.visualizations import (
    calibration_comparison_figure,
    model_comparison_figure,
)
from ...utils.formatting import num, pct
from ..cache import (
    cached_all_execute_metrics,
    cached_calibration_comparison,
    cached_category_diagnostics,
    cached_crc_comparison,
    cached_key_findings,
    cached_model_comparison,
    cached_primary_policy_metrics,
    cached_test_calibration_metrics,
    cached_test_confusion_matrix,
    cached_test_model_metrics,
)
from ..components.figures import render_figure
from ..components.layout import (
    dataframe,
    html_table,
    page_header,
    render_callout,
    render_metric_grid,
    section_header,
)

PLOTLY_CONFIG = {"displayModeBar": False}


def render() -> None:
    page_header(
        "WORKSPACE / FROZEN EVIDENCE",
        "Model Performance",
        (
            "Frozen evidence from training grouped cross-validation, calibration-partition CRC, "
            "and the descriptive single-split locked-test evaluation. Every value below is read "
            "from frozen Phase 2–5 result files; nothing is recomputed or refitted."
        ),
        chips=[
            ("Training grouped 5-fold CV", "neutral"),
            ("Locked test · n = 608", "info"),
            ("Single split · descriptive", "warn"),
        ],
    )

    findings = cached_key_findings()
    primary = cached_primary_policy_metrics()
    baseline = cached_all_execute_metrics()

    tabs = st.tabs(
        [
            "Locked-test evaluation",
            "Model & calibration selection",
            "Category diagnostics",
            "Evidence figures",
        ]
    )

    # ------------------------------------------------------------------
    # Tab 1: Locked-test evaluation
    # ------------------------------------------------------------------
    with tabs[0]:
        render_metric_grid(
            [
                (
                    "Executed / total",
                    f"{findings['executed']} / {findings['n_test']}",
                    f"Execution coverage {pct(findings['coverage'])}",
                    "info",
                ),
                (
                    "Executed failures",
                    str(findings["executed_failures"]),
                    f"All-execute baseline: {findings['all_execute_failures']} failures",
                    "execute",
                ),
                (
                    "Empirical joint risk",
                    num(findings["joint_risk"]),
                    "α = 0.05 · target reference",
                    "execute",
                ),
                (
                    "Group bounded loss",
                    num(findings["group_loss"]),
                    "Mean across 578 near-duplicate groups",
                    "neutral",
                ),
                (
                    "Conditional failure rate",
                    num(findings["conditional_failure_rate"]),
                    "Not controlled by CRC",
                    "warn",
                ),
            ]
        )
        render_callout(
            "Evidence scope:",
            "Locked test, single frozen split, 608 rows / 578 groups. These are descriptive results "
            "from one evaluation split, not a deployment guarantee. CRC bounds expected bounded "
            "joint/group loss under exchangeability, not the conditional failure rate among executed calls.",
            "warn",
        )

        section_header(
            "Probability model metrics (locked test)",
            "Raw LightGBM and calibrated Platt probabilities compared at a fixed 0.5 threshold only; the deployed decision uses λ = 0.175017 on calibrated p_fail.",
        )
        model_df = cached_test_model_metrics()[
            [
                "probability_source",
                "n",
                "average_precision",
                "roc_auc",
                "brier_score",
                "log_loss",
                "ece_10_bin",
                "precision_at_threshold",
                "recall_at_threshold",
                "f1_at_threshold",
                "accuracy_at_threshold",
            ]
        ].rename(
            columns={
                "probability_source": "Probability source",
                "n": "N",
                "average_precision": "AP",
                "roc_auc": "ROC-AUC",
                "brier_score": "Brier",
                "log_loss": "Log loss",
                "ece_10_bin": "ECE (10 bins)",
                "precision_at_threshold": "Precision @0.5",
                "recall_at_threshold": "Recall @0.5",
                "f1_at_threshold": "F1 @0.5",
                "accuracy_at_threshold": "Accuracy @0.5",
            }
        )
        dataframe(model_df)

        section_header(
            "Selective-execution policies (locked test)",
            "Frozen group-CRC policy versus the all-execute baseline on the same 608 records.",
        )
        policy_rows = [
            [
                "Frozen group CRC α=0.05",
                f"{float(primary['lambda_selected']):.6f}",
                str(int(primary["executed_calls"])),
                str(int(primary["abstained_calls"])),
                pct(primary["execution_coverage"]),
                str(int(primary["executed_failures"])),
                num(primary["empirical_joint_risk"]),
                num(primary["group_level_mean_bounded_loss"]),
                num(primary["conditional_failure_rate"]),
            ],
            [
                "All-execute baseline",
                "1.000000",
                str(int(primary["n_test_observations"])),
                "0",
                "100.0%",
                str(int(baseline["executed_failures"])),
                num(baseline["empirical_joint_risk"]),
                num(baseline["group_level_mean_bounded_loss"]),
                num(baseline["conditional_failure_rate"]),
            ],
        ]
        st.markdown(
            html_table(
                [
                    "Policy",
                    "λ",
                    "Executed",
                    "Abstained",
                    "Coverage",
                    "Executed failures",
                    "Joint risk",
                    "Group loss",
                    "Conditional rate",
                ],
                policy_rows,
                numeric_columns=[1, 2, 3, 4, 5, 6, 7, 8],
            ),
            unsafe_allow_html=True,
        )

        section_header(
            "Calibration metrics at fixed 0.5 decision threshold",
            "Secondary fixed-threshold view. The frozen selective policy does not use a 0.5 cutoff.",
        )
        cal_df = cached_test_calibration_metrics()[
            [
                "probability_source",
                "brier_score",
                "log_loss",
                "ece_10_bin",
                "mean_predicted_probability",
                "observed_failure_rate",
            ]
        ].rename(
            columns={
                "probability_source": "Probability source",
                "brier_score": "Brier score",
                "log_loss": "Log loss",
                "ece_10_bin": "ECE (10 bins)",
                "mean_predicted_probability": "Mean predicted p",
                "observed_failure_rate": "Observed failure rate",
            }
        )
        dataframe(cal_df)

        section_header(
            "Confusion matrices at 0.5",
            "Secondary fixed-threshold confusion matrices kept for completeness; not the deployed CRC policy.",
        )
        dataframe(cached_test_confusion_matrix())

    # ------------------------------------------------------------------
    # Tab 2: Model & calibration selection
    # ------------------------------------------------------------------
    with tabs[1]:
        section_header(
            "Training grouped 5-fold CV: model comparison",
            "Evidence scope: training partition only. Used to select the frozen model before test lock. Error bars show fold standard deviation.",
        )
        model_cmp = cached_model_comparison()
        st.plotly_chart(
            model_comparison_figure(model_comparison_frame(model_cmp)),
            width="stretch",
            config=PLOTLY_CONFIG,
        )
        display_cols = [
            "algorithm",
            "config",
            "n_features",
            "selected_frozen_model",
            "mean_average_precision",
            "std_average_precision",
            "mean_roc_auc",
            "std_roc_auc",
            "mean_f1",
            "mean_log_loss",
            "mean_brier_score",
        ]
        dataframe(model_cmp[display_cols])

        section_header(
            "Calibration method comparison",
            "Selection uses training grouped-CV metrics only. Locked-test columns are descriptive retrospective views and did not drive selection.",
        )
        cal = cached_calibration_comparison()
        st.plotly_chart(
            calibration_comparison_figure(calibration_comparison_frame(cal)),
            width="stretch",
            config=PLOTLY_CONFIG,
        )
        dataframe(
            cal[
                [
                    "method",
                    "selected_frozen_calibrator",
                    "cv_pooled_brier_score",
                    "cv_pooled_log_loss",
                    "cv_pooled_ece",
                    "locked_test_brier_score",
                    "locked_test_log_loss",
                    "locked_test_ece",
                    "locked_test_average_precision",
                    "locked_test_roc_auc",
                ]
            ]
        )

        section_header(
            "Frozen CRC thresholds in the Phase 4 comparison",
            "Frozen comparison table read from results/phase4; thresholds are not re-selected here.",
        )
        crc_df = cached_crc_comparison()
        show_cols = [
            col
            for col in [
                "policy_id",
                "alpha",
                "lambda_selected",
                "execution_coverage",
                "executed_failures",
                "empirical_joint_risk",
                "group_level_mean_bounded_loss",
            ]
            if col in crc_df.columns
        ]
        dataframe(crc_df[show_cols])

    # ------------------------------------------------------------------
    # Tab 3: Category diagnostics
    # ------------------------------------------------------------------
    with tabs[2]:
        section_header(
            "Category diagnostics (locked test, descriptive)",
            "Small or sparse categories suppress unstable metrics instead of fabricating precision. No category-specific CRC guarantee is claimed.",
        )
        diag = cached_category_diagnostics()
        diag_cols = [
            "category",
            "n",
            "y_loss_1",
            "failure_rate",
            "executed_calls",
            "abstained_calls",
            "execution_coverage",
            "executed_failures",
            "joint_risk",
            "conditional_failure_rate",
            "sparse_category_flag",
            "few_executed_observations_flag",
            "diagnostic_suppression_reason",
        ]
        dataframe(diag[diag_cols])
        render_callout(
            "Category caution:",
            "<code>live_simple</code> was flagged for category composition shift in the split audit. "
            "Category-level values are descriptive and do not carry a CRC guarantee.",
            "warn",
        )
        fig_left, fig_right = st.columns(2, gap="medium")
        with fig_left:
            render_figure("category_failure_rates")
        with fig_right:
            render_figure("category_execution_coverage")

    # ------------------------------------------------------------------
    # Tab 4: Evidence figures
    # ------------------------------------------------------------------
    with tabs[3]:
        section_header(
            "Existing frozen figures",
            "Every figure below is an existing project output. Captions state its evidence scope to avoid mixing training CV, calibration, locked-test, and exploratory Phase 5 views.",
        )
        keys = [
            "risk_coverage_curves",
            "calibrated_reliability",
            "raw_reliability",
            "precision_recall",
            "roc_curve",
            "probability_distributions",
        ]
        for index in range(0, len(keys), 2):
            pair = st.columns(2, gap="medium")
            for col, key in zip(pair, keys[index : index + 2]):
                with col:
                    render_figure(key)
