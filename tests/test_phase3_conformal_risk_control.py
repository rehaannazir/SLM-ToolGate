"""Tests for Phase 3 Conformal Risk Control and diagnostic artifacts.

Covers the bounded non-decreasing row loss, exact threshold tie handling and no
rounding, finite-sample correction, largest-admissible threshold selection,
zero-coverage fallback, group-level bounded-loss alternative, artifact
recomputation across all alpha values, score distributions, category
diagnostic suppression, manifest/hash integrity, Phase 2 preservation, and the
strict prohibition on loading locked-test labels or computing test metrics.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from phase3_common import (  # noqa: E402
    ALPHA_VALUES,
    CALIBRATION_PARTITION_GROUPS,
    CALIBRATION_PARTITION_ROWS,
    FINAL_REPORT,
    GROUP_AUDIT_JSON,
    GROUP_COLUMN,
    PHASE2_SNAPSHOT_JSON,
    PHASE3_DIR,
    PHASE3_MODELS_DIR,
    PHASE3_REPORTS_DIR,
    PRIMARY_ALPHA,
    READINESS_REPORT,
    SPARSE_CATEGORIES,
    TARGET_COLUMN,
    assert_no_label_columns,
    compare_snapshots,
    load_cohort_metadata,
    load_partition_labels_safe,
    load_split_roles,
    read_json,
    sha256_file,
    snapshot_phase2_artifacts,
)
from phase3_conformal_risk_control import (  # noqa: E402
    CATEGORY_DIAGNOSTICS_CSV,
    CRC_EXECUTION_RISK_METRICS_JSON,
    CRC_THRESHOLD_RESULTS_CSV,
    HASHES_JSON,
    MANIFEST_JSON,
    SCORE_DISTRIBUTION_HISTOGRAM_CSV,
    SCORE_DISTRIBUTION_SUMMARY_CSV,
    build_category_descriptive_diagnostics,
    candidate_thresholds,
    corrected_risk_bound,
    execution_failure_loss,
    score_histogram,
    select_group_level_crc_threshold,
    select_row_level_crc_threshold,
    selection_indicator,
    summarize_score_distribution,
)
from phase3_probability_calibration import (  # noqa: E402
    CALIBRATED_CALIBRATION_PREDICTIONS_CSV,
    CALIBRATED_LOCKED_TEST_PREDICTIONS_CSV,
    CALIBRATOR_METADATA_JSON,
    calibration_metrics,
)


def _all_keys(payload: Any) -> list[str]:
    keys: list[str] = []
    if isinstance(payload, dict):
        for key, value in payload.items():
            keys.append(str(key))
            keys.extend(_all_keys(value))
    elif isinstance(payload, list):
        for item in payload:
            keys.extend(_all_keys(item))
    return keys


@pytest.fixture(scope="module")
def calibration_frame() -> pd.DataFrame:
    split = load_split_roles()
    cal_ids = split.loc[split["role"].eq("calibration"), "id"].tolist()
    cal = pd.read_csv(
        CALIBRATED_CALIBRATION_PREDICTIONS_CSV, float_precision="round_trip"
    )
    labels = load_partition_labels_safe("calibration")
    meta = load_cohort_metadata().set_index("id").loc[cal_ids].reset_index()
    assert cal["id"].tolist() == cal_ids
    frame = pd.DataFrame(
        {
            "id": cal_ids,
            "raw_probability": cal["raw_probability"].to_numpy(dtype=float),
            "calibrated_probability": cal["calibrated_probability"].to_numpy(
                dtype=float
            ),
        }
    )
    frame[GROUP_COLUMN] = meta[GROUP_COLUMN].astype(str).to_numpy()
    frame["category_short"] = meta["category_short"].astype(str).to_numpy()
    frame[TARGET_COLUMN] = frame["id"].map(labels).astype(int)
    return frame


@pytest.fixture(scope="module")
def crc_results() -> pd.DataFrame:
    return pd.read_csv(
        CRC_THRESHOLD_RESULTS_CSV, float_precision="round_trip"
    )


@pytest.fixture(scope="module")
def crc_metrics() -> dict[str, Any]:
    return read_json(CRC_EXECUTION_RISK_METRICS_JSON)


# ---------------------------------------------------------------------------
# 1. Selection rule, bounded non-decreasing loss, exact threshold ties
# ---------------------------------------------------------------------------
def test_selection_indicator_and_loss_are_exact_bounded_and_monotone() -> None:
    scores = [0.1, 0.2, 0.2, 0.35, 1.0]
    y = [0, 1, 0, 1, 0]
    sel = selection_indicator(scores, 0.2)
    assert sel.tolist() == [True, True, True, False, False]

    losses = execution_failure_loss(scores, y, 0.2)
    assert losses.tolist() == [0.0, 1.0, 0.0, 0.0, 0.0]
    assert ((losses >= 0.0) & (losses <= 1.0)).all()

    thresholds = np.linspace(0.0, 1.0, 101)
    previous = np.zeros(len(scores), dtype=float)
    for threshold in thresholds:
        current = execution_failure_loss(scores, y, float(threshold))
        assert ((current >= 0.0) & (current <= 1.0)).all()
        assert (current >= previous - 1e-15).all()
        previous = current

    # No rounding: a score one ULP above the threshold is not selected.
    tiny = np.nextafter(0.2, np.inf)
    assert selection_indicator([0.2, tiny], 0.2).tolist() == [True, False]
    with pytest.raises(ValueError):
        selection_indicator(scores, -0.01)
    with pytest.raises(ValueError):
        selection_indicator(scores, 1.01)
    with pytest.raises(ValueError):
        execution_failure_loss(scores, [0, 1, 2, 0, 1], 0.5)


def test_corrected_risk_bound_formula_and_validation() -> None:
    assert math.isclose(corrected_risk_bound(1.0, 4), 2.0 / 5.0, abs_tol=1e-15)
    assert math.isclose(corrected_risk_bound(0.0, 608), 1.0 / 609.0, abs_tol=1e-15)
    assert math.isclose(corrected_risk_bound(2.5, 573), 3.5 / 574.0, abs_tol=1e-15)
    with pytest.raises(ValueError):
        corrected_risk_bound(1.0, 0)
    with pytest.raises(ValueError):
        corrected_risk_bound(-0.1, 10)


def test_candidate_thresholds_preserve_exact_scores_and_add_full_coverage() -> None:
    scores = [0.5, 0.1, 0.5, 0.2]
    candidates = candidate_thresholds(scores)
    assert candidates.tolist() == [0.1, 0.2, 0.5, 1.0]
    # No rounding: a value differing in the last bits remains distinct.
    perturbed = 0.1 + 1e-16
    candidates2 = candidate_thresholds([0.1, perturbed])
    assert len(candidates2) == 3
    assert candidates2[0] == 0.1
    assert candidates2[1] == perturbed
    assert candidates2[2] == 1.0
    # 1.0 is not duplicated if already observed.
    assert candidate_thresholds([0.25, 1.0]).tolist() == [0.25, 1.0]
    with pytest.raises(ValueError):
        candidate_thresholds([])


# ---------------------------------------------------------------------------
# 2. Row-level CRC: largest admissible threshold, ties, deterministic
# ---------------------------------------------------------------------------
def test_row_level_crc_selects_largest_admissible_threshold() -> None:
    scores = [0.1, 0.2, 0.3, 0.4]
    y = [0, 1, 0, 1]
    result = select_row_level_crc_threshold(scores, y, 0.5)
    assert result["loss_unit"] == "individual_rows"
    assert result["n_calibration_units"] == 4
    assert result["n_calibration_rows"] == 4
    assert result["lambda_selected"] == 0.3
    assert result["zero_coverage_fallback"] is False
    assert result["executed_calls"] == 3
    assert result["abstained_calls"] == 1
    assert result["execution_coverage"] == pytest.approx(0.75)
    assert result["executed_failures"] == 1
    assert result["unit_loss_sum"] == 1.0
    assert result["empirical_mean_unit_loss"] == pytest.approx(0.25)
    assert result["row_weighted_joint_execution_failure_risk"] == pytest.approx(0.25)
    assert result["crc_corrected_risk_bound"] == pytest.approx(0.4)
    assert result["conditional_failure_rate_among_executed"] == pytest.approx(1 / 3)
    assert result["bound_satisfied"] is True
    # The next candidate threshold violates the bound.
    next_bound = corrected_risk_bound(2.0, 4)
    assert next_bound > 0.5
    assert "conditional failure rate" in result["joint_and_conditional_loss_note"].lower()


def test_tied_scores_are_selected_together_and_deterministic() -> None:
    scores = [0.2, 0.2, 0.2, 0.5]
    y = [0, 0, 0, 1]
    first = select_row_level_crc_threshold(scores, y, 0.25)
    second = select_row_level_crc_threshold(scores, y, 0.25)
    assert first == second
    assert first["lambda_selected"] == 0.2
    assert first["ties_at_selected_lambda"] == 3
    assert first["executed_calls"] == 3
    assert first["executed_failures"] == 0
    assert first["crc_corrected_risk_bound"] == pytest.approx(1.0 / 5.0)
    assert first["conditional_failure_rate_among_executed"] == 0.0
    # If the tied block includes a failure, all tied rows are still selected
    # together and the threshold stops before the next higher score.
    tied_fail = select_row_level_crc_threshold([0.2, 0.2, 0.2, 0.5], [0, 1, 0, 1], 0.45)
    assert tied_fail["lambda_selected"] == 0.2
    assert tied_fail["ties_at_selected_lambda"] == 3
    assert tied_fail["executed_calls"] == 3
    assert tied_fail["executed_failures"] == 1
    assert tied_fail["crc_corrected_risk_bound"] == pytest.approx(0.4)
    assert tied_fail["conditional_failure_rate_among_executed"] == pytest.approx(1 / 3)


def test_zero_coverage_fallback_when_no_positive_threshold_is_admissible() -> None:
    scores = [0.1, 0.2, 0.3]
    y = [1, 1, 1]
    result = select_row_level_crc_threshold(scores, y, 0.05)
    assert result["lambda_selected"] is None
    assert result["zero_coverage_fallback"] is True
    assert result["lambda_representation"] == "below_min_calibration_score"
    assert result["executed_calls"] == 0
    assert result["abstained_calls"] == 3
    assert result["execution_coverage"] == 0.0
    assert result["executed_failures"] == 0
    assert result["unit_loss_sum"] == 0.0
    assert result["crc_corrected_risk_bound"] == pytest.approx(1.0 / 4.0)
    assert result["bound_satisfied"] is False
    assert math.isnan(result["conditional_failure_rate_among_executed"])
    assert result["n_calibration_units"] == 3
    assert result["min_calibration_score"] == 0.1
    assert result["max_calibration_score"] == 0.3
    # Group-level also returns a deterministic zero-coverage fallback.
    grouped = select_group_level_crc_threshold(
        scores, y, ["g1", "g2", "g3"], 0.05
    )
    assert grouped["lambda_selected"] is None
    assert grouped["zero_coverage_fallback"] is True
    assert grouped["n_calibration_units"] == 3
    assert grouped["crc_corrected_risk_bound"] == pytest.approx(1.0 / 4.0)


# ---------------------------------------------------------------------------
# 3. Group-level alternative uses bounded group-mean loss
# ---------------------------------------------------------------------------
def test_group_level_crc_uses_group_mean_bounded_loss_and_differs_from_rows() -> None:
    scores = [0.1, 0.2, 0.3, 0.4]
    y = [0, 0, 1, 0]
    groups = ["g1", "g1", "g2", "g3"]

    row = select_row_level_crc_threshold(scores, y, 0.45)
    group = select_group_level_crc_threshold(scores, y, groups, 0.45)
    # Row-level at alpha=0.45 can execute all rows (bound 0.4 <= 0.45).
    assert row["lambda_selected"] == 1.0
    assert row["executed_calls"] == 4
    assert row["executed_failures"] == 1
    assert row["crc_corrected_risk_bound"] == pytest.approx(0.4)
    assert row["n_calibration_units"] == 4
    # Group level: selecting score 0.3 exposes the g2 failure; group loss sum=1
    # yields bound 2/4=0.5 > 0.45, so the largest admissible threshold is 0.2.
    assert group["loss_unit"] == "near_duplicate_groups"
    assert group["n_calibration_units"] == 3
    assert group["n_calibration_rows"] == 4
    assert group["lambda_selected"] == 0.2
    assert group["executed_calls"] == 2
    assert group["execution_coverage"] == pytest.approx(0.5)
    assert group["executed_failures"] == 0
    assert group["unit_loss_sum"] == 0.0
    assert group["empirical_mean_unit_loss"] == 0.0
    assert group["crc_corrected_risk_bound"] == pytest.approx(0.25)
    assert group["conditional_failure_rate_among_executed"] == 0.0
    assert "group-uniform" in group["estimand"]
    assert "not automatically" in group["guarantee_unit_note"]

    # Brute-force comparison over several alphas and random tied groups.
    rng = np.random.default_rng(7)
    random_scores = np.round(rng.uniform(0.0, 1.0, size=40), 2)
    random_y = rng.integers(0, 2, size=40)
    random_groups = [f"g{idx // 2}" for idx in range(40)]
    codes, uniques = pd.factorize(pd.Series(random_groups), sort=True)
    for alpha in (0.05, 0.2, 0.5, 0.9):
        computed = select_group_level_crc_threshold(
            random_scores, random_y, random_groups, alpha
        )
        best = None
        for threshold in candidate_thresholds(random_scores):
            selected = random_scores <= float(threshold)
            row_loss = selected.astype(float) * random_y
            group_losses = np.array(
                [
                    row_loss[codes == idx].sum() / np.sum(codes == idx)
                    for idx in range(len(uniques))
                ]
            )
            assert ((group_losses >= 0.0) & (group_losses <= 1.0)).all()
            if (1.0 + group_losses.sum()) / (len(uniques) + 1) <= alpha + 1e-12:
                best = (float(threshold), float(group_losses.sum()))
        if best is None:
            assert computed["lambda_selected"] is None
            assert computed["zero_coverage_fallback"] is True
            assert computed["crc_corrected_risk_bound"] == pytest.approx(
                1.0 / (len(uniques) + 1)
            )
        else:
            assert computed["lambda_selected"] == pytest.approx(best[0], abs=1e-15)
            assert computed["unit_loss_sum"] == pytest.approx(best[1], abs=1e-12)
            assert computed["crc_corrected_risk_bound"] <= alpha + 1e-12


# ---------------------------------------------------------------------------
# 4. CRC artifacts match independent recomputation across all alpha values
# ---------------------------------------------------------------------------
def test_crc_threshold_results_match_recomputation_for_all_alphas(
    calibration_frame: pd.DataFrame, crc_results: pd.DataFrame
) -> None:
    assert len(crc_results) == 8
    assert set(crc_results["loss_unit"]) == {"individual_rows", "near_duplicate_groups"}
    for unit in ("individual_rows", "near_duplicate_groups"):
        sub = crc_results[crc_results["loss_unit"].eq(unit)]
        assert sorted(sub["alpha"].astype(float).tolist()) == sorted(ALPHA_VALUES)
    for column in (
        "lambda_selected",
        "executed_calls",
        "execution_coverage",
        "executed_failures",
        "empirical_mean_unit_loss",
        "row_weighted_joint_execution_failure_risk",
        "crc_corrected_risk_bound",
        "conditional_failure_rate_among_executed",
        "bound_satisfied",
        "zero_coverage_fallback",
    ):
        assert column in crc_results.columns

    scores = calibration_frame["calibrated_probability"].to_numpy(dtype=float)
    y = calibration_frame[TARGET_COLUMN].to_numpy(dtype=int)
    groups = calibration_frame[GROUP_COLUMN].astype(str).to_numpy()
    n = len(scores)
    n_groups = int(calibration_frame[GROUP_COLUMN].nunique())
    assert n == 608
    assert n_groups == 573

    codes, uniques = pd.factorize(pd.Series(groups), sort=True)
    assert len(uniques) == n_groups
    group_counts = np.bincount(codes, minlength=n_groups).astype(float)
    candidate_set = set(float(x) for x in candidate_thresholds(scores))

    for _, row in crc_results.iterrows():
        alpha = float(row["alpha"])
        unit = row["loss_unit"]
        lam = row["lambda_selected"]
        zero_fallback = bool(row["zero_coverage_fallback"])
        if pd.isna(lam):
            assert zero_fallback is True
            selected = np.zeros(n, dtype=bool)
        else:
            assert zero_fallback is False
            lam = float(lam)
            assert lam in candidate_set
            selected = scores <= lam
        executed = int(selected.sum())
        failures = int((selected & (y == 1)).sum())
        assert int(row["executed_calls"]) == executed
        assert int(row["abstained_calls"]) == n - executed
        assert float(row["execution_coverage"]) == pytest.approx(executed / n)
        assert int(row["executed_failures"]) == failures
        joint_risk = failures / n
        assert float(row["row_weighted_joint_execution_failure_risk"]) == pytest.approx(
            joint_risk
        )
        if executed > 0:
            assert float(row["conditional_failure_rate_among_executed"]) == pytest.approx(
                failures / executed
            )
        else:
            assert math.isnan(float(row["conditional_failure_rate_among_executed"]))

        row_loss = selected.astype(float) * y
        if unit == "individual_rows":
            unit_loss_sum = float(row_loss.sum())
            n_units = n
            assert int(row["n_calibration_units"]) == n
        else:
            group_losses = (
                np.bincount(codes, weights=row_loss, minlength=n_groups)
                / group_counts
            )
            unit_loss_sum = float(group_losses.sum())
            n_units = n_groups
            assert int(row["n_calibration_units"]) == n_groups
        bound = (1.0 + unit_loss_sum) / (n_units + 1.0)
        assert float(row["unit_loss_sum"]) == pytest.approx(unit_loss_sum)
        assert float(row["empirical_mean_unit_loss"]) == pytest.approx(
            unit_loss_sum / n_units
        )
        assert float(row["crc_corrected_risk_bound"]) == pytest.approx(bound)
        assert bool(row["bound_satisfied"]) is (bound <= alpha + 1e-12)
        assert bound <= alpha + 1e-12

        # Reproduce threshold selection directly across all candidate scores.
        feasible_lambdas: list[float] = []
        for threshold in candidate_thresholds(scores):
            sel_t = scores <= float(threshold)
            loss_t = sel_t.astype(float) * y
            if unit == "individual_rows":
                sum_t = float(loss_t.sum())
            else:
                gl = (
                    np.bincount(codes, weights=loss_t, minlength=n_groups)
                    / group_counts
                )
                sum_t = float(gl.sum())
            if (1.0 + sum_t) / (n_units + 1.0) <= alpha + 1e-12:
                feasible_lambdas.append(float(threshold))
        if pd.isna(lam):
            assert feasible_lambdas == []
        else:
            assert float(lam) == max(feasible_lambdas)

        # Cross-check selector functions directly against the artifact row.
        selector = (
            select_row_level_crc_threshold
            if unit == "individual_rows"
            else lambda s, yy, a: select_group_level_crc_threshold(s, yy, groups, a)
        )
        recomputed = selector(scores, y, alpha)
        if pd.isna(lam):
            assert recomputed["lambda_selected"] is None
        else:
            assert recomputed["lambda_selected"] == pytest.approx(float(lam))
        assert recomputed["crc_corrected_risk_bound"] == pytest.approx(bound)
        assert recomputed["executed_calls"] == executed
        assert recomputed["executed_failures"] == failures

    # Primary alpha exists for both units and row-level conditional rate
    # exceeds alpha (joint risk is not a conditional failure-rate bound).
    primary_row = crc_results[
        crc_results["loss_unit"].eq("individual_rows")
        & np.isclose(crc_results["alpha"], PRIMARY_ALPHA)
    ].iloc[0]
    primary_group = crc_results[
        crc_results["loss_unit"].eq("near_duplicate_groups")
        & np.isclose(crc_results["alpha"], PRIMARY_ALPHA)
    ].iloc[0]
    assert primary_row["lambda_selected"] == pytest.approx(0.178559, abs=1e-6)
    assert int(primary_row["executed_calls"]) == 352
    assert int(primary_row["executed_failures"]) == 29
    assert primary_row["crc_corrected_risk_bound"] == pytest.approx(0.049261, abs=1e-6)
    assert primary_row["conditional_failure_rate_among_executed"] > PRIMARY_ALPHA
    assert primary_group["lambda_selected"] == pytest.approx(0.175017, abs=1e-6)
    assert int(primary_group["executed_calls"]) == 351
    assert int(primary_group["executed_failures"]) == 28
    assert primary_group["crc_corrected_risk_bound"] == pytest.approx(0.049652, abs=1e-6)
    assert primary_group["conditional_failure_rate_among_executed"] > PRIMARY_ALPHA


# ---------------------------------------------------------------------------
# 5. CRC JSON metrics and explicit estimand/assumption reporting
# ---------------------------------------------------------------------------
def test_crc_execution_risk_metrics_json_content(crc_metrics: dict[str, Any]) -> None:
    assert crc_metrics["primary_alpha"] == PRIMARY_ALPHA
    assert crc_metrics["alpha_values"] == ALPHA_VALUES
    assert crc_metrics["calibration_rows"] == 608
    assert crc_metrics["calibration_groups"] == 573
    assert len(crc_metrics["all_alpha_results"]) == 8
    assert set(crc_metrics["loss_definitions"]) == {
        "individual_rows",
        "near_duplicate_groups",
    }
    assert "L_i(lambda)" in crc_metrics["loss_definitions"]["individual_rows"]
    assert "mean_{i in g}" in crc_metrics["loss_definitions"]["near_duplicate_groups"]
    assert "(1 + sum_unit_losses) / (n_units + 1)" in crc_metrics[
        "finite_sample_correction"
    ]
    assert "not guaranteed" in crc_metrics["conditional_failure_rate_note"]
    assert any("exchangeable" in item.lower() for item in crc_metrics["assumptions"])
    assert "not established" in crc_metrics["exchangeability_caveat"]
    for key in ("primary_row_level_policy", "primary_group_level_policy"):
        policy = crc_metrics[key]
        assert policy["alpha"] == PRIMARY_ALPHA
        assert policy["is_primary_alpha"] is True
        assert policy["bound_satisfied"] is True
        assert policy["crc_corrected_risk_bound"] <= PRIMARY_ALPHA + 1e-12
        assert policy["loss_unit"] in {"individual_rows", "near_duplicate_groups"}
        assert "execution_coverage" in policy
        assert "executed_failures" in policy
        assert "conditional_failure_rate_among_executed" in policy
    assert crc_metrics["primary_row_level_policy"]["loss_unit"] == "individual_rows"
    assert (
        crc_metrics["primary_group_level_policy"]["loss_unit"]
        == "near_duplicate_groups"
    )
    verification = crc_metrics["verification"]
    assert verification["frozen_hashes_verified"] is True
    assert verification["locked_test_labels_loaded"] is False
    assert verification["label_columns_absent_from_all_prediction_files"] is True
    assert verification["calibration_prediction_outputs_match_frozen_calibrator"] is True
    assert verification["locked_test_prediction_outputs_match_frozen_calibrator"] is True
    assert verification["calibration_rows"] == 608
    assert verification["locked_test_rows"] == 608
    assert crc_metrics["test_labels_loaded"] is False
    assert crc_metrics["test_performance_computed"] is False
    assert crc_metrics["final_locked_test_evaluation_performed"] is False
    for key in _all_keys(crc_metrics):
        assert not any(
            token in key.lower()
            for token in (
                "test_brier",
                "test_log_loss",
                "test_ece",
                "test_roc",
                "test_ap",
                "test_precision",
                "test_recall",
                "test_f1",
            )
        )


# ---------------------------------------------------------------------------
# 6. Score distribution outputs
# ---------------------------------------------------------------------------
def test_score_distribution_and_histogram_outputs(
    calibration_frame: pd.DataFrame,
) -> None:
    summary = pd.read_csv(
        SCORE_DISTRIBUTION_SUMMARY_CSV, float_precision="round_trip"
    )
    histogram = pd.read_csv(
        SCORE_DISTRIBUTION_HISTOGRAM_CSV, float_precision="round_trip"
    )
    assert len(summary) == 2
    assert set(summary["score_type"]) == {"raw", "calibrated"}
    assert (summary["n"] == 608).all()
    assert len(histogram) == 40
    assert set(histogram["score_type"]) == {"raw", "calibrated"}

    for score_type, column in (
        ("raw", "raw_probability"),
        ("calibrated", "calibrated_probability"),
    ):
        values = calibration_frame[column].to_numpy(dtype=float)
        row = summary[summary["score_type"].eq(score_type)].iloc[0]
        assert math.isclose(float(row["mean"]), float(values.mean()), abs_tol=1e-12)
        assert math.isclose(float(row["std"]), float(values.std(ddof=0)), abs_tol=1e-12)
        assert float(row["min"]) == float(values.min())
        assert float(row["max"]) == float(values.max())
        assert int(row["n_unique"]) == len(np.unique(values))
        sub = histogram[histogram["score_type"].eq(score_type)]
        assert len(sub) == 20
        assert int(sub["count"].sum()) == 608
        assert math.isclose(float(sub["fraction"].sum()), 1.0, abs_tol=1e-12)
        counts, edges = np.histogram(values, bins=np.linspace(0.0, 1.0, 21))
        np.testing.assert_array_equal(sub["count"].to_numpy(dtype=int), counts)
        np.testing.assert_allclose(
            sub["bin_lower"].to_numpy(dtype=float), edges[:-1], atol=1e-15
        )
        np.testing.assert_allclose(
            sub["bin_upper"].to_numpy(dtype=float), edges[1:], atol=1e-15
        )

    rebuilt_summary = summarize_score_distribution(
        calibration_frame["raw_probability"],
        calibration_frame["calibrated_probability"],
    )
    saved_tidy = summary.sort_values("score_type").reset_index(drop=True)
    np.testing.assert_allclose(
        saved_tidy["mean"].to_numpy(dtype=float),
        rebuilt_summary.sort_values("score_type")["mean"].to_numpy(dtype=float),
        atol=1e-12,
    )
    rebuilt_hist = score_histogram(
        calibration_frame["raw_probability"],
        calibration_frame["calibrated_probability"],
    )
    np.testing.assert_array_equal(
        histogram["count"].to_numpy(dtype=int), rebuilt_hist["count"].to_numpy(dtype=int)
    )


# ---------------------------------------------------------------------------
# 7. Category-wise descriptive diagnostics and suppression
# ---------------------------------------------------------------------------
def test_category_diagnostics_suppression_and_calibration_only_totals(
    calibration_frame: pd.DataFrame,
    crc_results: pd.DataFrame,
) -> None:
    diag = pd.read_csv(CATEGORY_DIAGNOSTICS_CSV)
    assert len(diag) == 10
    assert int(diag["n_calibration"].sum()) == CALIBRATION_PARTITION_ROWS
    assert int(diag["y_loss_0"].sum()) == 450
    assert int(diag["y_loss_1"].sum()) == 158
    assert set(diag["category"]) == set(calibration_frame["category_short"].unique())

    sparse = set(SPARSE_CATEGORIES)
    assert diag.loc[diag["category"].isin(sparse), "sparse_category_flag"].all()
    assert not diag.loc[~diag["category"].isin(sparse), "sparse_category_flag"].any()

    expected_eligible = {"live_multiple", "live_simple", "parallel", "parallel_multiple"}
    assert set(diag.loc[diag["diagnostic_metrics_computed"], "category"]) == (
        expected_eligible
    )

    reason_by_category = {
        "java": "sample_size_below_20_suppressed",
        "javascript": "sample_size_below_20_suppressed",
        "live_parallel": "sparse_category_small_sample_suppressed",
        "live_parallel_multiple": "sparse_category_small_sample_suppressed",
        "multiple": "minority_class_count_below_5_suppressed",
        "simple": "minority_class_count_below_5_suppressed",
    }
    for category, expected_reason in reason_by_category.items():
        row = diag[diag["category"].eq(category)].iloc[0]
        assert bool(row["diagnostic_metrics_computed"]) is False
        assert row["suppression_reason"] == expected_reason
        for column in (
            "raw_brier_score",
            "calibrated_brier_score",
            "raw_log_loss",
            "calibrated_log_loss",
            "raw_ece",
            "calibrated_ece",
            "primary_executed_calls",
            "primary_execution_coverage",
            "primary_executed_failures",
            "primary_conditional_failure_rate",
        ):
            assert math.isnan(float(row[column]))

    primary_row = crc_results[
        crc_results["loss_unit"].eq("individual_rows")
        & np.isclose(crc_results["alpha"], PRIMARY_ALPHA)
    ].iloc[0]
    primary_lambda = float(primary_row["lambda_selected"])

    for category in sorted(expected_eligible):
        row = diag[diag["category"].eq(category)].iloc[0]
        subset = calibration_frame[
            calibration_frame["category_short"].astype(str).eq(category)
        ]
        assert bool(row["diagnostic_metrics_computed"]) is True
        assert int(row["n_calibration"]) == len(subset)
        assert int(row["y_loss_0"]) == int((subset[TARGET_COLUMN] == 0).sum())
        assert int(row["y_loss_1"]) == int((subset[TARGET_COLUMN] == 1).sum())
        raw_metrics = calibration_metrics(
            subset[TARGET_COLUMN].to_numpy(dtype=int),
            subset["raw_probability"].to_numpy(dtype=float),
        )
        cal_metrics = calibration_metrics(
            subset[TARGET_COLUMN].to_numpy(dtype=int),
            subset["calibrated_probability"].to_numpy(dtype=float),
        )
        assert float(row["raw_brier_score"]) == pytest.approx(raw_metrics["brier_score"])
        assert float(row["calibrated_brier_score"]) == pytest.approx(
            cal_metrics["brier_score"]
        )
        assert float(row["raw_log_loss"]) == pytest.approx(raw_metrics["log_loss"])
        assert float(row["calibrated_log_loss"]) == pytest.approx(cal_metrics["log_loss"])
        assert float(row["raw_ece"]) == pytest.approx(raw_metrics["ece"])
        assert float(row["calibrated_ece"]) == pytest.approx(cal_metrics["ece"])
        selected = subset["calibrated_probability"].to_numpy(dtype=float) <= primary_lambda
        executed = int(selected.sum())
        failures = int(
            (selected & (subset[TARGET_COLUMN].to_numpy(dtype=int) == 1)).sum()
        )
        assert int(row["primary_executed_calls"]) == executed
        assert float(row["primary_execution_coverage"]) == pytest.approx(
            executed / len(subset)
        )
        assert int(row["primary_executed_failures"]) == failures
        if executed > 0:
            assert float(row["primary_conditional_failure_rate"]) == pytest.approx(
                failures / executed
            )

    next_lambda = None
    candidates = candidate_thresholds(
        calibration_frame["calibrated_probability"].to_numpy(dtype=float)
    )
    larger = candidates[candidates > primary_lambda]
    if len(larger):
        next_lambda = float(larger[0])
    assert next_lambda is None or next_lambda > primary_lambda

    rebuilt = build_category_descriptive_diagnostics(
        calibration_frame,
        primary_row_lambda=primary_lambda,
    )
    merged = diag.merge(
        rebuilt,
        on="category",
        suffixes=("_saved", "_new"),
        validate="one_to_one",
    )
    assert len(merged) == len(diag)
    computed_mask = merged["diagnostic_metrics_computed_saved"]
    np.testing.assert_allclose(
        merged.loc[computed_mask, "calibrated_brier_score_saved"].to_numpy(dtype=float),
        merged.loc[computed_mask, "calibrated_brier_score_new"].to_numpy(dtype=float),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        merged.loc[computed_mask, "raw_brier_score_saved"].to_numpy(dtype=float),
        merged.loc[computed_mask, "raw_brier_score_new"].to_numpy(dtype=float),
        atol=1e-12,
    )


# ---------------------------------------------------------------------------
# 8. Manifest/hash integrity, report completeness, preservation, no test data
# ---------------------------------------------------------------------------
def test_manifest_and_hashes_integrity_and_phase2_preservation(
    crc_metrics: dict[str, Any],
) -> None:
    manifest = read_json(MANIFEST_JSON)
    hashes = read_json(HASHES_JSON)
    snapshot = read_json(PHASE2_SNAPSHOT_JSON)

    assert manifest["selected_model"]["retrained"] is False
    assert manifest["selected_calibrator"]["method"] == "platt"
    assert manifest["primary_alpha"] == PRIMARY_ALPHA
    assert manifest["alpha_values"] == ALPHA_VALUES
    assert manifest["calibration_partition_rows"] == 608
    assert manifest["calibration_partition_groups"] == 573
    assert manifest["test_locked"] is True
    assert manifest["test_labels_loaded"] is False
    assert manifest["no_test_metrics_computed"] is True
    assert manifest["final_locked_test_evaluation_implemented"] is False
    assert manifest["no_calibration_labels_used_for_calibrator_fit_or_selection"] is True
    assert manifest["no_conditional_rate_guarantee_claimed"] is True
    assert manifest["preflight_all_checks_passed"] is True
    assert manifest["crc_result_units"] == ["individual_rows", "near_duplicate_groups"]
    assert (
        manifest["calibrator_frozen"]["metadata_sha256"]
        == sha256_file(CALIBRATOR_METADATA_JSON)
    )
    assert hashes["no_test_labels_loaded"] is True
    assert hashes["no_test_performance_computed"] is True

    # Every Phase 3 artifact except manifest.json is listed with current hashes.
    expected_paths: set[str] = set()
    for directory in (PHASE3_DIR, PHASE3_MODELS_DIR, PHASE3_REPORTS_DIR):
        for path in directory.rglob("*"):
            if path.is_file() and path.name != "manifest.json":
                expected_paths.add(
                    str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
                )
    listed = {
        entry["path"]: entry for entry in manifest["artifacts"]
    }
    assert set(listed) == expected_paths
    assert manifest["artifact_count_including_hashes"] == len(expected_paths)
    for rel_path, entry in listed.items():
        path = ROOT / rel_path
        assert path.exists()
        assert sha256_file(path) == entry["sha256"]
        assert path.stat().st_size == entry["size_bytes"]

    generated = hashes["generated_artifacts"]
    assert set(generated) == expected_paths - {
        "results/phase3/hashes.json",
    }
    for rel_path, digest in generated.items():
        assert sha256_file(ROOT / rel_path) == digest
    assert sha256_file(HASHES_JSON) == listed["results/phase3/hashes.json"]["sha256"]
    assert manifest["hashes_file"] == "results/phase3/hashes.json"
    assert manifest["readiness_report"] == "reports/phase3/PHASE3_METHODOLOGY_READINESS.md"
    assert manifest["final_report"] == "reports/phase3/PHASE3_CALIBRATION_AND_CRC_REPORT.md"

    # Phase 2 artifacts and frozen inputs are preserved.
    current_snapshot = snapshot_phase2_artifacts()
    preservation = compare_snapshots(snapshot, current_snapshot)
    assert preservation["unchanged"] is True
    assert preservation["missing"] == []
    assert preservation["added"] == []
    assert preservation["changed"] == []
    assert manifest["phase2_preservation"]["unchanged"] is True
    assert hashes["phase2_preservation"]["unchanged"] is True
    assert hashes["phase2_preservation"]["n_files_checked"] == len(snapshot)
    assert (
        hashes["inputs"]["dataset"]["sha256"] == snapshot[
            "data/processed/phase2_official_ast_v1.csv"
        ]["sha256"]
    )
    assert (
        hashes["inputs"]["lightgbm_c_model"]["sha256"]
        == snapshot["models/lightgbm/C_lightgbm.joblib"]["sha256"]
    )
    assert crc_metrics["verification"]["frozen_hashes_verified"] is True

    # Reports and required methodological caveats exist.
    assert READINESS_REPORT.exists()
    assert FINAL_REPORT.exists()
    report = FINAL_REPORT.read_text(encoding="utf-8")
    for needle in (
        "Phase 3 Probability Calibration and Conformal Risk Control Report",
        "No final locked-test evaluation was performed",
        "## 1. Methodology readiness, frozen inputs, and unresolved-label audit",
        "## 2. Probability calibration comparison (training OOF only)",
        "## 3. Conformal Risk Control results (calibration partition only)",
        "## 4. Category-wise descriptive diagnostics (calibration partition only, post hoc)",
        "## 5. Group-level exchangeability assessment",
        "## 6. Artifacts and methodological limitations",
        "## 7. Reproducibility and no locked-test evaluation",
        "Prespecified row-level CRC across alpha",
        "Group-level CRC alternative across alpha",
        "conditional failure rate",
        "not guaranteed",
        "row exchangeability",
        "row-level finite-sample guarantee",
        "Platt Scaling",
        "live_parallel",
        "live_parallel_multiple",
        "573",
    ):
        assert needle in report
    # Group audit is present in the manifest and current report inputs.
    group_audit = read_json(GROUP_AUDIT_JSON)
    assert group_audit["n_groups_with_mixed_y_loss_labels"] == 5
    assert group_audit["exchangeability_assessment"][
        "row_level_exchangeability_established"
    ] is False


def test_locked_test_predictions_remain_label_free_and_no_test_metrics(
    crc_metrics: dict[str, Any],
) -> None:
    with pytest.raises(ValueError, match="test labels"):
        load_partition_labels_safe("test")

    locked_test = pd.read_csv(CALIBRATED_LOCKED_TEST_PREDICTIONS_CSV)
    assert list(locked_test.columns) == [
        "id",
        "raw_probability",
        "calibrated_probability",
        "calibrator_method",
    ]
    assert_no_label_columns(locked_test.columns, context="calibrated locked test")
    assert len(locked_test) == 608
    split = load_split_roles()
    test_ids = split.loc[split["role"].eq("test"), "id"].tolist()
    assert locked_test["id"].tolist() == test_ids
    for column in ("raw_probability", "calibrated_probability"):
        values = locked_test[column].to_numpy(dtype=float)
        assert np.isfinite(values).all()
        assert ((values >= 0.0) & (values <= 1.0)).all()
    assert crc_metrics["verification"]["locked_test_labels_loaded"] is False

    metadata = read_json(CALIBRATOR_METADATA_JSON)
    assert metadata["application"]["locked_test"]["test_labels_loaded_for_application"] is False
    assert metadata["application"]["locked_test"]["test_performance_computed"] is False
    assert metadata["application"]["locked_test"]["labels_in_output_files"] is False

    manifest = read_json(MANIFEST_JSON)
    assert "calibrated_locked_test_predictions.csv" in " ".join(
        entry["path"] for entry in manifest["artifacts"]
    )
    # No locked-test performance artifact is present in Phase 3 outputs.
    phase3_names = {
        path.name
        for directory in (PHASE3_DIR, PHASE3_REPORTS_DIR)
        for path in directory.rglob("*")
        if path.is_file()
    }
    forbidden_names = {
        "locked_test_metrics.json",
        "test_performance.csv",
        "test_metrics.json",
        "locked_test_evaluation.csv",
    }
    assert phase3_names.isdisjoint(forbidden_names)
    report = FINAL_REPORT.read_text(encoding="utf-8")
    assert "test labels were never loaded" in report
    assert "no locked-test performance" in report.lower()
