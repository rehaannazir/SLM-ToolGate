"""Dataset Explorer destination: frozen cohort, split, and feature views."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from ...analytics.metrics import (
    category_execution_frame,
    category_failure_frame,
    feature_decile_frame,
    split_distribution_frame,
)
from ...analytics.visualizations import (
    category_execution_figure,
    category_failure_figure,
    feature_decile_figure,
    feature_histogram_figure,
    split_distribution_figure,
)
from ...utils.formatting import pct
from ..cache import (
    cached_category_diagnostics,
    cached_category_summary,
    cached_cohort,
    cached_dataset_overview,
    cached_feature_missingness,
    cached_features_config,
    cached_split_distribution_audit,
    cached_split_metadata,
    cached_split_summary,
)
from ..components.figures import render_figure
from ..components.layout import (
    dataframe,
    page_header,
    render_callout,
    render_metric_grid,
    section_header,
)
from ...analytics.metrics import feature_order_from_config

PLOTLY_CONFIG = {"displayModeBar": False}


def render() -> None:
    page_header(
        "WORKSPACE / FROZEN COHORT",
        "Dataset Explorer",
        (
            "Explore the frozen official-AST cohort, group-disjoint split, category composition, "
            "approved structural missingness, and feature distributions. This page reads the frozen "
            "processed cohort only; it never modifies data or re-splits records."
        ),
        chips=[
            ("2,431 rows · 10 categories", "info"),
            ("2,296 near-duplicate groups", "neutral"),
            ("Official AST evaluation", "neutral"),
        ],
    )

    overview = cached_dataset_overview()
    render_metric_grid(
        [
            (
                "Cohort rows",
                f"{overview['rows']:,}",
                f"{overview['columns']} columns · {overview['duplicate_rows']} duplicate rows · {overview['duplicate_ids']} duplicate IDs",
                "info",
            ),
            (
                "Failure rate",
                pct(overview["failure_rate"]),
                f"{overview['failures']} failures / {overview['non_failures']} non-failures",
                "warn",
            ),
            (
                "Near-duplicate groups",
                f"{overview['groups']:,}",
                f"{overview['split_group_overlap']} groups cross split boundaries",
                "execute",
            ),
            (
                "Categories",
                str(overview["categories"]),
                "BFCL-derived AST task categories",
                "neutral",
            ),
            (
                "Split rows",
                f"{overview['split_rows']:,}",
                "1,215 train / 608 calibration / 608 locked test",
                "neutral",
            ),
        ]
    )
    render_callout(
        "Data provenance & licensing:",
        "Derived from Qwen2.5-3B-Instruct outputs on BFCL V5.2 tasks. Raw and processed "
        "benchmark-derived records are treated as potentially restricted third-party material; "
        "do not redistribute them publicly without confirming upstream terms. Upstream BFCL "
        "source JSON was not supplied; prepared source files and pinned revision metadata are present.",
        "warn",
    )

    tabs = st.tabs(
        [
            "Cohort & split overview",
            "Category explorer",
            "Feature & missingness explorer",
            "EDA figures",
        ]
    )

    # ------------------------------------------------------------------
    # Tab 1: Cohort & split overview
    # ------------------------------------------------------------------
    with tabs[0]:
        section_header(
            "Frozen grouped split",
            "Group-disjoint partitions: no near-duplicate group appears in more than one split.",
        )
        split = cached_split_summary()
        st.plotly_chart(
            split_distribution_figure(split_distribution_frame(split)),
            width="stretch",
            config=PLOTLY_CONFIG,
        )
        dataframe(
            split,
            rename={
                "split": "Split",
                "rows": "Rows",
                "groups": "Groups",
                "failures_y_loss_1": "Failures (y_loss = 1)",
                "non_failures_y_loss_0": "Non-failures (y_loss = 0)",
                "failure_rate": "Failure rate",
                "categories_present": "Categories",
            },
        )
        meta = cached_split_metadata()
        audit = cached_split_distribution_audit()
        info_rows = []
        if meta:
            info_rows.extend(
                [
                    ["Split random state", str(meta.get("random_state", "—"))],
                    ["Target split ratios", str(meta.get("target_ratios", "—"))],
                    ["Groups crossing splits", str(meta.get("groups_crossing_splits", "—"))],
                    ["Pairwise group overlap", str(meta.get("pairwise_group_overlap", "—"))],
                ]
            )
        if audit:
            info_rows.extend(
                [
                    [
                        "Category chi-square p",
                        str(
                            audit.get(
                                "chi_square_p_value",
                                audit.get("category_chi_square_p_value", "—"),
                            )
                        ),
                    ],
                    ["Cramer's V", str(audit.get("cramers_v", "—"))],
                ]
            )
        if info_rows:
            dataframe(
                pd.DataFrame(info_rows, columns=["Split audit field", "Value"]),
                height=235,
            )
        st.caption(
            "Frozen split hash: 787086867b9ff8f9ae34cb68d6a6416472c63e5741cc48bffd3fc5a83ddd25a1 · "
            "Frozen cohort hash: 8c9a838c3c285e4ce99ff858ceb1e52536a172e09a4b4cd3eb0c9c17a0fb86abd"
        )

        section_header("Cohort structure")
        st.markdown(
            """
            - **Primary target:** `y_loss = 1` means the recorded call failed official AST evaluation.
            - **Excluded from primary cohort:** 33 research-defined integrity-guard rows and the unresolved `simple_363` row.
            - **Grouping key:** `group_id_near_0.9` (near-duplicate normalized questions); every group lives wholly in one split.
            - **Known provenance gap:** upstream BFCL source JSON was not supplied; prepared source files and pinned revision metadata are present.
            """
        )

    # ------------------------------------------------------------------
    # Tab 2: Category explorer
    # ------------------------------------------------------------------
    with tabs[1]:
        section_header(
            "Category composition and failure rate",
            "Cohort descriptive counts and failure rates. Small categories have wide uncertainty.",
        )
        cat = cached_category_summary()
        selected_categories = st.multiselect(
            "Filter categories",
            options=cat["category_short"].tolist(),
            default=cat["category_short"].tolist(),
            key="explorer_categories",
        )
        if not selected_categories:
            st.info("Select at least one category to view the chart.")
            filtered_cat = pd.DataFrame()
        else:
            filtered_cat = category_failure_frame(cat, selected_categories)
            st.plotly_chart(
                category_failure_figure(filtered_cat),
                width="stretch",
                config=PLOTLY_CONFIG,
            )
        dataframe(
            cat[
                [
                    "category_short",
                    "rows",
                    "failures",
                    "successes",
                    "groups",
                    "failure_rate",
                    "failure_rate_pct",
                ]
            ],
            rename={
                "category_short": "Category",
                "rows": "Rows",
                "failures": "Failures",
                "successes": "Successes",
                "groups": "Groups",
                "failure_rate": "Failure rate (fraction)",
                "failure_rate_pct": "Failure rate (%)",
            },
        )
        st.caption(
            "`java` and `javascript` have the highest historical failure rates; `simple` is the "
            "largest low-failure category. Small categories have wide uncertainty."
        )
        section_header(
            "Descriptive locked-test coverage by category",
            "Frozen primary CRC policy on the 608-record locked test; descriptive only, no category-specific CRC guarantee.",
        )
        diag = cached_category_diagnostics()
        st.plotly_chart(
            category_execution_figure(category_execution_frame(diag)),
            width="stretch",
            config=PLOTLY_CONFIG,
        )
        fig_left, fig_right = st.columns(2, gap="medium")
        with fig_left:
            render_figure("category_failure_rates")
        with fig_right:
            render_figure("category_execution_coverage")

    # ------------------------------------------------------------------
    # Tab 3: Feature & missingness explorer
    # ------------------------------------------------------------------
    with tabs[2]:
        section_header(
            "Approved structural missingness",
            "Only schema_complexity, argument_count_ratio, and query_tool_cosine may be missing. Any other missing feature is rejected by RiskGate.",
        )
        missing = cached_feature_missingness()
        dataframe(
            missing,
            rename={
                "feature": "Feature",
                "missing_rows": "Missing rows",
                "pct_of_cohort": "Share of cohort (%)",
                "approved_structural_missing": "Approved structural missing",
            },
        )
        st.caption(
            "The 6 missing cohort rows had a wrong function name in the original AST evaluation and "
            "all failed. Only the three approved fields may be median-imputed by the frozen gate; "
            "any other missing or invalid value is rejected."
        )

        section_header(
            "Interactive feature summary",
            "Descriptive frozen-cohort distributions by recorded y_loss label. Distributions are exploratory, not causal.",
        )
        cohort = cached_cohort()
        feature_options = feature_order_from_config(cached_features_config())
        feature = st.selectbox("Feature", feature_options, key="explorer_feature")
        summary = (
            cohort.groupby("y_loss")[feature]
            .agg(["count", "mean", "median", "std", "min", "max"])
            .reset_index()
            .rename(columns={"y_loss": "y_loss (0=pass, 1=fail)"})
        )
        dataframe(summary)
        histogram_col, decile_col = st.columns(2, gap="medium")
        with histogram_col:
            st.plotly_chart(
                feature_histogram_figure(cohort, feature),
                width="stretch",
                config=PLOTLY_CONFIG,
            )
        with decile_col:
            decile_frame = feature_decile_frame(cohort, feature)
            if decile_frame.empty:
                st.info("No non-missing values are available for this feature.")
            else:
                st.plotly_chart(
                    feature_decile_figure(decile_frame, feature),
                    width="stretch",
                    config=PLOTLY_CONFIG,
                )
        fig_left, fig_right = st.columns(2, gap="medium")
        with fig_left:
            render_figure("feature_correlation")
        with fig_right:
            render_figure("feature_missingness")

    # ------------------------------------------------------------------
    # Tab 4: EDA figures
    # ------------------------------------------------------------------
    with tabs[3]:
        section_header(
            "Frozen exploratory data analysis figures",
            "Existing project outputs illustrating grouped structure, leakage gate rules, feature correlations, and missingness.",
        )
        for index, key in enumerate(
            [
                "duplicate_group_sizes",
                "leakage_gate_rules",
                "feature_correlation",
                "feature_missingness",
            ]
        ):
            render_figure(key)
            if index < 3:
                st.write("")
