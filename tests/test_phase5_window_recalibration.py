"""Phase 5 window recalibration tests."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import run_window_recalibration as rwr  # noqa: E402
from phase3_conformal_risk_control import select_group_level_crc_threshold  # noqa: E402
from phase5_common import (  # noqa: E402
    GROUP_COL,
    PRIMARY_ALPHA,
    PRIMARY_LAMBDA,
    WINDOW_K_VALUES,
    WINDOW_REPEATS,
    WINDOW_SEED_BASE,
    compute_group_policy_metrics,
    load_split_with_cohort,
)


def test_01_group_separation_in_frozen_split_and_window_pools() -> None:
    split = load_split_with_cohort()
    roles = {
        role: set(split.loc[split["split"].eq(role), GROUP_COL].astype(str))
        for role in ("train", "validation", "test")
    }
    assert len(roles["train"]) == 1145
    assert len(roles["validation"]) == 573
    assert len(roles["test"]) == 578
    assert roles["train"].isdisjoint(roles["validation"])
    assert roles["train"].isdisjoint(roles["test"])
    assert roles["validation"].isdisjoint(roles["test"])

    cal, test = rwr.load_window_pools()
    assert len(cal) == 608 and len(test) == 608
    assert cal[GROUP_COL].nunique() == 573
    assert test[GROUP_COL].nunique() == 578
    assert set(cal[GROUP_COL].astype(str)).isdisjoint(set(test[GROUP_COL].astype(str)))
    assert set(cal["id"].astype(str)).isdisjoint(set(test["id"].astype(str)))


def test_02_deterministic_seed_rule_and_group_sampling() -> None:
    groups = [f"g{i:04d}" for i in range(1000)]
    a = rwr.select_groups_deterministic(groups, 50, WINDOW_SEED_BASE + 50 * 10000 + 0)
    b = rwr.select_groups_deterministic(groups, 50, WINDOW_SEED_BASE + 50 * 10000 + 0)
    c = rwr.select_groups_deterministic(groups, 50, WINDOW_SEED_BASE + 50 * 10000 + 2)
    assert a == b
    assert a != c
    assert a == sorted(a) and len(a) == 50 == len(set(a))
    assert set(a) <= set(groups)

    # Deterministic seed formula streams are distinct and k/repeat dependent.
    assert rwr.derive_window_seed(50, 0, 0) == WINDOW_SEED_BASE + 50 * 10000
    assert rwr.derive_window_seed(50, 0, 1) == WINDOW_SEED_BASE + 50 * 10000 + 1
    assert rwr.derive_window_seed(100, 3, 0) == WINDOW_SEED_BASE + 100 * 10000 + 6
    with pytest.raises(ValueError):
        rwr.derive_window_seed(50, 0, 2)
    with pytest.raises(ValueError):
        rwr.select_groups_deterministic(groups, 0, 1)
    with pytest.raises(ValueError):
        rwr.select_groups_deterministic(groups, 1001, 1)


def test_03_crc_selector_matches_frozen_implementation_and_handles_ties_fallback() -> None:
    scores = np.array([0.1, 0.2, 0.2, 0.5, 0.8])
    groups = np.array(["g1", "g1", "g2", "g3", "g4"])
    y = np.array([1, 0, 0, 1, 0])
    for alpha in (0.01, 0.05, 0.1, 0.25, 0.5):
        exact = select_group_level_crc_threshold(scores, y, groups, alpha)
        fast = rwr.select_group_crc_threshold_fast(scores, y, groups, alpha)
        if exact["lambda_selected"] is None:
            assert fast["zero_coverage_fallback"] is True
            assert fast["lambda_selected"] is None
        else:
            assert fast["zero_coverage_fallback"] is False
            assert abs(fast["lambda_selected"] - exact["lambda_selected"]) < 1e-15
            assert abs(fast["unit_loss_sum"] - exact["unit_loss_sum"]) < 1e-12
            assert abs(fast["crc_corrected_risk_bound"] - exact["crc_corrected_risk_bound"]) < 1e-12

    # Tiny group count with alpha below the zero-coverage floor triggers fallback.
    fallback = rwr.select_group_crc_threshold_fast(
        np.array([0.1, 0.9]), np.array([0, 0]), np.array(["g1", "g2"]), alpha=0.2
    )
    assert fallback["zero_coverage_fallback"] is True
    assert fallback["lambda_selected"] is None
    assert abs(fallback["crc_corrected_risk_bound"] - 1 / 3) < 1e-15

    # Full frozen calibration partition must reproduce the frozen primary lambda.
    cal, _ = rwr.load_window_pools()
    fast_full = rwr.select_group_crc_threshold_fast(
        cal["calibrated_probability"].to_numpy(),
        cal["y_loss"].astype(int).to_numpy(),
        cal[GROUP_COL].astype(str).to_numpy(),
        PRIMARY_ALPHA,
    )
    assert abs(fast_full["lambda_selected"] - PRIMARY_LAMBDA) < 1e-15
    assert abs(fast_full["crc_corrected_risk_bound"] - 0.04965156794425087) < 1e-12


def test_04_group_policy_metrics_formulas_and_ranges() -> None:
    y = [1, 0, 1, 0]
    groups = ["g1", "g1", "g2", "g3"]
    execute = [True, True, False, True]
    m = compute_group_policy_metrics(
        y_loss=y, group_ids=groups, execute_mask=execute, alpha=0.05
    )
    assert m["n_eval_rows"] == 4 and m["n_eval_groups"] == 3
    assert m["executed_calls"] == 3 and m["executed_failures"] == 1
    assert abs(m["execution_coverage"] - 0.75) < 1e-15
    assert abs(m["empirical_joint_risk"] - 0.25) < 1e-15
    assert abs(m["conditional_failure_rate"] - 1 / 3) < 1e-15
    # Group losses: g1=(1+0)/2=0.5, g2=0, g3=0; corrected bound=(1+0.5)/4=0.375.
    assert abs(m["group_mean_bounded_loss"] - 0.5 / 3) < 1e-15
    assert abs(m["evaluation_corrected_bound"] - 0.375) < 1e-15
    assert m["groups_with_executed_calls"] == 2
    assert m["groups_with_executed_failures"] == 1
    for key in (
        "execution_coverage",
        "empirical_joint_risk",
        "conditional_failure_rate",
        "group_mean_bounded_loss",
        "evaluation_corrected_bound",
    ):
        assert 0.0 <= float(m[key]) <= 1.0
    assert bool(m["group_realized_risk_violation"]) is True
    assert bool(m["row_joint_risk_violation"]) is True
    assert bool(m["evaluation_bound_violation"]) is True
    assert bool(m["conditional_rate_exceeds_alpha"]) is True

    # Zero-execution conditional rate is NaN and never counted as controlled.
    m0 = compute_group_policy_metrics(
        y_loss=y, group_ids=groups, execute_mask=[False] * 4, alpha=0.05
    )
    assert m0["executed_calls"] == 0
    assert math.isnan(m0["conditional_failure_rate"])
    assert m0["conditional_rate_exceeds_alpha"] is False
    assert m0["evaluation_corrected_bound"] == pytest.approx(1 / 4)


def test_05_window_artifacts_counts_and_summary_invariants() -> None:
    runs = pd.read_csv(rwr.WINDOW_RUNS_CSV, float_precision="round_trip")
    summary_df = pd.read_csv(rwr.WINDOW_SUMMARY_CSV, float_precision="round_trip")
    stability = pd.read_csv(rwr.WINDOW_STABILITY_CSV, float_precision="round_trip")
    summary = json.loads(rwr.WINDOW_SUMMARY_JSON.read_text(encoding="utf-8"))
    assert len(runs) == len(WINDOW_K_VALUES) * WINDOW_REPEATS == 1000
    assert set(runs["k"].astype(int)) == set(WINDOW_K_VALUES)
    assert runs.groupby("k").size().to_dict() == {k: WINDOW_REPEATS for k in WINDOW_K_VALUES}
    assert (runs["calibration_groups"].astype(int) == runs["k"].astype(int)).all()
    assert (runs["evaluation_groups"].astype(int) == runs["k"].astype(int)).all()
    assert (runs["calibration_groups_sha256"] != runs["evaluation_groups_sha256"]).all()
    assert runs["repeat"].groupby(runs["k"]).max().to_dict() == {
        k: WINDOW_REPEATS - 1 for k in WINDOW_K_VALUES
    }
    assert runs[["k", "repeat"]].duplicated().sum() == 0

    assert len(summary_df) == 8
    assert set(summary_df["policy"]) == {"frozen_policy", "window_policy"}
    assert len(stability) == 4
    assert summary["status"] == "passed"
    assert summary["preservation"]["unchanged"] is True
    assert summary["config"]["calibration_evaluation_groups_disjoint"] is True
    assert summary["config"]["evaluation_labels_used_for_threshold_selection"] is False
    assert summary["prohibitions"]["no_claim_of_conditional_rate_control"] is True
    assert summary["prohibitions"]["no_claim_of_distribution_free_guarantee_from_windows"] is True
    assert summary["config"]["total_windows"] == 1000

    for _, row in summary_df.iterrows():
        for col in (
            "execution_coverage_mean",
            "empirical_joint_risk_mean",
            "group_mean_bounded_loss_mean",
            "evaluation_corrected_bound_mean",
            "realized_group_risk_violation_rate",
            "evaluation_bound_violation_rate",
            "conditional_rate_exceeds_alpha_rate",
        ):
            assert 0.0 <= float(row[col]) <= 1.0, (row["k"], row["policy"], col)
        assert int(row["n_windows"]) == WINDOW_REPEATS
    for _, row in stability.iterrows():
        revision = 1.0 / (int(row["k"]) + 1.0)
        assert abs(float(row["min_achievable_positive_coverage_bound_floor_1_over_k_plus_1"]) - revision) < 1e-15
        # Observed lambda quantiles must be ordered.
        assert float(row["lambda_min"]) <= float(row["lambda_p05"]) <= float(row["lambda_median"])
        assert float(row["lambda_median"]) <= float(row["lambda_p95"]) <= float(row["lambda_max"])


def test_06_threshold_selection_uses_calibration_only_no_future_labels_and_reproducible() -> None:
    runs = pd.read_csv(rwr.WINDOW_RUNS_CSV, float_precision="round_trip")
    cal_pool, _ = rwr.load_window_pools()
    cal_groups_sorted = sorted(cal_pool[GROUP_COL].astype(str).unique().tolist())
    # Check a deterministic sample across every k against a fresh calibration-only recomputation.
    for k in WINDOW_K_VALUES:
        subset = runs[runs["k"].astype(int).eq(k)].sort_values("repeat").head(3)
        for _, row in subset.iterrows():
            repeat = int(row["repeat"])
            seed_cal = rwr.derive_window_seed(k, repeat, 0)
            seed_eval = rwr.derive_window_seed(k, repeat, 1)
            assert int(row["seed_calibration"]) == seed_cal
            assert int(row["seed_evaluation"]) == seed_eval
            cal_groups = rwr.select_groups_deterministic(cal_groups_sorted, k, seed_cal)
            cal_sub = cal_pool[cal_pool[GROUP_COL].astype(str).isin(set(cal_groups))]
            assert len(cal_sub) == int(row["calibration_rows"])
            selected = rwr.select_group_crc_threshold_fast(
                cal_sub["calibrated_probability"].to_numpy(),
                cal_sub["y_loss"].astype(int).to_numpy(),
                cal_sub[GROUP_COL].astype(str).to_numpy(),
                PRIMARY_ALPHA,
            )
            stored_lambda = float(row["window_lambda"])
            if selected["lambda_selected"] is None:
                assert math.isnan(stored_lambda)
            else:
                assert abs(float(selected["lambda_selected"]) - stored_lambda) < 1e-15
            # Applying the stored threshold to calibration rows must satisfy the calibration bound.
            cal_exec = (
                np.zeros(len(cal_sub), dtype=bool)
                if selected["lambda_selected"] is None
                else cal_sub["calibrated_probability"].astype(float).to_numpy()
                <= float(selected["lambda_selected"])
            )
            cal_metrics = compute_group_policy_metrics(
                y_loss=cal_sub["y_loss"].astype(int).to_numpy(),
                group_ids=cal_sub[GROUP_COL].astype(str).to_numpy(),
                execute_mask=cal_exec,
                alpha=PRIMARY_ALPHA,
            )
            assert cal_metrics["evaluation_corrected_bound"] <= PRIMARY_ALPHA + 1e-12

    summary = json.loads(rwr.WINDOW_SUMMARY_JSON.read_text(encoding="utf-8"))
    assert summary["definitions"]["small_window_note"].startswith("With k calibration groups")
    report = rwr.WINDOW_REPORT_MD.read_text(encoding="utf-8")
    assert "not** controlled by the CRC bound" in report
    assert "Threshold selection uses **only calibration-window scores and labels**" in report
    assert "not proof of a distribution-free guarantee" in report


def test_07_window_feature_scores_and_labels_match_frozen_inputs() -> None:
    cal, test = rwr.load_window_pools()
    phase4 = pd.read_csv(
        ROOT / "results" / "phase4" / "test_evaluation_predictions.csv",
        float_precision="round_trip",
    )
    assert test["id"].astype(str).tolist() == phase4["id"].astype(str).tolist()
    assert np.array_equal(
        test["calibrated_probability"].astype(float).to_numpy(),
        phase4["calibrated_probability"].astype(float).to_numpy(),
    )
    assert np.array_equal(
        test["y_loss"].astype(int).to_numpy(),
        phase4["y_loss"].astype(int).to_numpy(),
    )
    phase3 = pd.read_csv(
        ROOT / "results" / "phase3" / "calibrated_calibration_predictions.csv",
        float_precision="round_trip",
    )
    split = load_split_with_cohort()
    cal_split = split[split["split"].eq("validation")].reset_index(drop=True)
    assert cal["id"].astype(str).tolist() == cal_split["id"].astype(str).tolist()
    assert np.array_equal(
        cal["calibrated_probability"].astype(float).to_numpy(),
        phase3["calibrated_probability"].astype(float).to_numpy(),
    )
    assert np.array_equal(
        cal["y_loss"].astype(int).to_numpy(),
        cal_split["y_loss"].astype(int).to_numpy(),
    )
