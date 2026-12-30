"""Chart-data transforms derived only from frozen result tables.

These helpers never recalculate model metrics or alter frozen evidence; they
reshape existing tables into display-friendly frames for the UI.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List

import numpy as np
import pandas as pd


def risk_coverage_frame(crc_df: pd.DataFrame) -> pd.DataFrame:
    """Return frozen group-CRC policies plus the all-execute reference."""
    group = crc_df.loc[crc_df["policy_type"].eq("frozen_group_crc")].copy()
    baseline = crc_df.loc[crc_df["policy_id"].eq("all_execute_baseline")].copy()
    frame = pd.concat([group, baseline], ignore_index=True)
    frame["coverage_pct"] = frame["execution_coverage"].astype(float) * 100.0
    frame["joint_risk_pct"] = frame["empirical_joint_risk"].astype(float) * 100.0
    frame["group_loss_pct"] = frame["group_level_mean_bounded_loss"].astype(float) * 100.0
    frame["label"] = frame.apply(
        lambda row: (
            "All-execute baseline"
            if row["policy_id"] == "all_execute_baseline"
            else f"Group CRC α={float(row['alpha']):g}"
        ),
        axis=1,
    )
    frame["is_primary"] = frame["policy_id"].eq("group_crc_alpha_0.05")
    return frame.sort_values(["policy_type", "alpha"], ascending=[True, True]).reset_index(drop=True)


def model_comparison_frame(model_df: pd.DataFrame) -> pd.DataFrame:
    """Return one compact row per model/config candidate for the CV scatter."""
    frame = model_df.copy()
    frame["label"] = frame["algorithm"].astype(str) + " · " + frame["config"].astype(str)
    frame["selected"] = frame["selected_frozen_model"].astype(bool)
    return frame


def calibration_comparison_frame(cal_df: pd.DataFrame) -> pd.DataFrame:
    """Return CV and locked-test Brier/ECE values by calibration method."""
    frame = cal_df.copy()
    frame["method_label"] = frame["method_display"].astype(str)
    return frame


def category_failure_frame(
    cat_df: pd.DataFrame, selected_categories: Iterable[str] | None = None
) -> pd.DataFrame:
    """Filter and sort cohort category summaries for charting."""
    frame = cat_df.copy()
    if selected_categories is not None:
        selected = set(selected_categories)
        frame = frame.loc[frame["category_short"].isin(selected)].copy()
    frame = frame.sort_values("failure_rate", ascending=True).reset_index(drop=True)
    frame["failure_pct"] = frame["failure_rate"].astype(float) * 100.0
    return frame


def split_distribution_frame(split_df: pd.DataFrame) -> pd.DataFrame:
    """Return display-ready split rows for stacked count charts."""
    frame = split_df.copy()
    frame["split_order"] = frame["split"].map(
        {"train": 0, "calibration": 1, "locked test": 2}
    ).fillna(9)
    return frame.sort_values("split_order").reset_index(drop=True)


def category_execution_frame(diag_df: pd.DataFrame) -> pd.DataFrame:
    """Return locked-test category coverage/risk rows for charting."""
    frame = diag_df.copy()
    frame["coverage_pct"] = frame["execution_coverage"].astype(float) * 100.0
    frame = frame.sort_values("coverage_pct", ascending=True).reset_index(drop=True)
    return frame


def feature_summary_by_label(cohort: pd.DataFrame, feature: str) -> pd.DataFrame:
    """Return descriptive summary of one feature grouped by the frozen label."""
    summary = (
        cohort.groupby("y_loss")[feature]
        .agg(["count", "mean", "median", "std", "min", "max"])
        .reset_index()
        .rename(columns={"y_loss": "y_loss (0=pass, 1=fail)"})
    )
    return summary


def feature_decile_frame(cohort: pd.DataFrame, feature: str, max_bins: int = 10) -> pd.DataFrame:
    """Bin a feature into approximate deciles and summarize frozen failure rates."""
    valid = cohort[["y_loss", feature]].dropna().copy()
    if valid.empty:
        return pd.DataFrame(
            columns=["decile", "rows", "failure_rate", "failure_pct", "feature_mean"]
        )
    bins = pd.qcut(
        valid[feature].rank(method="first"),
        q=min(max_bins, len(valid)),
        duplicates="drop",
    )
    grouped = (
        valid.groupby(bins, observed=True)
        .agg(
            rows=("y_loss", "size"),
            failure_rate=("y_loss", "mean"),
            feature_mean=(feature, "mean"),
        )
        .reset_index(drop=True)
    )
    grouped["decile"] = [f"D{index + 1}" for index in range(len(grouped))]
    grouped["failure_pct"] = grouped["failure_rate"].astype(float) * 100.0
    return grouped


def baseline_failure_avoidance(primary: Dict[str, Any], baseline: Dict[str, Any]) -> Dict[str, Any]:
    """Summarize failure avoidance from existing frozen policy rows only."""
    executed_failures = int(primary["executed_failures"])
    baseline_failures = int(baseline["executed_failures"])
    return {
        "failures_avoided": baseline_failures - executed_failures,
        "executed_failures": executed_failures,
        "baseline_failures": baseline_failures,
        "reduction_fraction": (
            (baseline_failures - executed_failures) / baseline_failures
            if baseline_failures
            else float("nan")
        ),
    }


def feature_order_from_config(features_config: Dict[str, Any]) -> List[str]:
    """Return the exact configured feature order."""
    return [str(item["name"]) for item in features_config["features"]]


def finite_or_none(value: Any) -> float | None:
    """Return a float or None for non-finite values (used for chart hovers)."""
    if value is None:
        return None
    number = float(value)
    return number if np.isfinite(number) else None
