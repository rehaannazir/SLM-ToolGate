"""Read-only dataset summaries, public presets, and category metadata."""
from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd

from ..config.settings import load_project_config
from ..data.data_repository import (
    load_cohort,
    load_split,
    load_test_predictions,
)


def get_presets() -> List[Dict[str, Any]]:
    """Return verified demonstration presets from configuration and frozen data."""
    project = load_project_config()
    predictions = load_test_predictions().set_index("id")
    presets = []
    for preset in project["demo"]["default_presets"]:
        record_id = str(preset["id"])
        if record_id not in predictions.index:
            raise ValueError(f"Preset {record_id!r} is missing from frozen test predictions")
        row = predictions.loc[record_id]
        execute = int(row["primary_group_crc_execute"]) == 1
        actual_decision = "EXECUTE" if execute else "ABSTAIN"
        expected = str(preset["expected_decision"])
        if actual_decision != expected:
            raise ValueError(
                f"Preset {record_id!r} expected {expected} but frozen policy says {actual_decision}"
            )
        presets.append(
            {
                "id": record_id,
                "label": preset["label"],
                "expected_decision": expected,
                "actual_decision": actual_decision,
                "category_short": str(row["category_short"]),
                "frozen_calibrated_probability": float(row["calibrated_probability"]),
                "y_loss": int(row["y_loss"]),
                "verified": True,
            }
        )
    return presets


def locked_test_categories() -> Dict[str, str]:
    """Map the 608 locked-test identifiers to display category labels."""
    ids = load_test_predictions()["id"].astype(str).tolist()
    cohort = load_cohort().set_index("id")
    return {
        record_id: str(cohort.loc[record_id, "category_short"])
        for record_id in ids
        if record_id in cohort.index
    }


def split_summary_table() -> pd.DataFrame:
    """Return rows/groups/failures for each frozen split with readable names."""
    split = load_split().merge(
        load_cohort()[["id", "y_loss", "category_short"]],
        on="id",
        how="left",
        validate="one_to_one",
    )
    split["split_display"] = split["split"].map(
        {"train": "train", "validation": "calibration", "test": "locked test"}
    ).fillna(split["split"])
    rows = []
    for split_name in ["train", "validation", "test"]:
        subset = split.loc[split["split"].eq(split_name)]
        rows.append(
            {
                "split": subset["split_display"].iloc[0] if len(subset) else split_name,
                "rows": int(len(subset)),
                "groups": int(subset["group_id_near_0.9"].nunique()),
                "failures_y_loss_1": int(subset["y_loss"].sum()),
                "non_failures_y_loss_0": int((subset["y_loss"] == 0).sum()),
                "failure_rate": float(subset["y_loss"].mean()) if len(subset) else float("nan"),
                "categories_present": int(subset["category_short"].nunique()),
            }
        )
    return pd.DataFrame(rows)


def dataset_overview() -> Dict[str, Any]:
    """Compute basic descriptive overview from the frozen cohort and split."""
    cohort = load_cohort()
    split = load_split()
    missing = {
        str(column): int(count)
        for column, count in cohort.isna().sum().items()
        if int(count) > 0
    }
    return {
        "rows": int(len(cohort)),
        "columns": int(cohort.shape[1]),
        "failures": int((cohort["y_loss"] == 1).sum()),
        "non_failures": int((cohort["y_loss"] == 0).sum()),
        "failure_rate": float(cohort["y_loss"].mean()),
        "groups": int(cohort["group_id_near_0.9"].nunique()),
        "categories": int(cohort["category_short"].nunique()),
        "duplicate_ids": int(cohort["id"].duplicated().sum()),
        "duplicate_rows": int(cohort.duplicated().sum()),
        "missing_counts": missing,
        "split_rows": int(len(split)),
        "split_group_overlap": int(
            split.groupby("group_id_near_0.9")["split"].nunique().gt(1).sum()
        ),
        "split_summary": split_summary_table().to_dict(orient="records"),
    }


def category_summary() -> pd.DataFrame:
    """Return per-category cohort counts and failure rates."""
    cohort = load_cohort()
    grouped = (
        cohort.groupby("category_short", as_index=False)
        .agg(
            rows=("id", "count"),
            failures=("y_loss", "sum"),
            groups=("group_id_near_0.9", "nunique"),
        )
        .sort_values("rows", ascending=False)
    )
    grouped["successes"] = grouped["rows"] - grouped["failures"]
    grouped["failure_rate"] = grouped["failures"] / grouped["rows"]
    grouped["failure_rate_pct"] = grouped["failure_rate"] * 100.0
    return grouped


def feature_missingness_table() -> pd.DataFrame:
    """Return non-zero feature missingness counts for the frozen cohort."""
    from gate.gate_config import APPROVED_MISSING_FEATURES, FEATURE_NAMES

    cohort = load_cohort()
    rows = []
    for feature in FEATURE_NAMES:
        count = int(cohort[feature].isna().sum())
        if count > 0:
            rows.append(
                {
                    "feature": feature,
                    "missing_rows": count,
                    "pct_of_cohort": count / len(cohort) * 100.0,
                    "approved_structural_missing": feature in APPROVED_MISSING_FEATURES,
                }
            )
    return pd.DataFrame(rows)
