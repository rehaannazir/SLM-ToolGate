"""Phase 5 Experiment B: group-disjoint window recalibration diagnostic.

Deterministic repeated windows are sampled without replacement from the frozen
calibration partition (573 groups) to recalibrate the group-level CRC threshold
at k = 50, 100, 200, 400 groups, and evaluated on disjoint sampled groups from
the frozen locked-test partition (578 groups).  Calibration windows use only
calibration-partition scores and labels; evaluation/test labels never enter
threshold selection.  The frozen gate threshold is evaluated on the identical
evaluation subsets for a paired comparison.

This is an exploratory finite-sample diagnostic.  It never claims conditional
failure-rate control or a distribution-free guarantee from these windows.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gate.gate_config import compare_snapshots, snapshot_frozen_artifacts, verify_all_frozen_artifacts  # noqa: E402
from phase2_common import sha256_file  # noqa: E402
from phase3_conformal_risk_control import select_group_level_crc_threshold  # noqa: E402
from phase5_common import (  # noqa: E402
    GROUP_COL,
    PHASE3_CALIBRATED_CALIBRATION_CSV,
    PHASE4_EVAL_PREDICTIONS_CSV,
    PRIMARY_ALPHA,
    PRIMARY_LAMBDA,
    WINDOW_DIR,
    WINDOW_K_VALUES,
    WINDOW_REPEATS,
    WINDOW_SEED_BASE,
    compute_group_policy_metrics,
    deterministic_group_hash,
    ensure_phase5_directories,
    load_split_with_cohort,
    relpath,
    write_csv_file,
    write_json,
    write_text_file,
)

WINDOW_RUNS_CSV = WINDOW_DIR / "window_policy_runs.csv"
WINDOW_SUMMARY_CSV = WINDOW_DIR / "window_recalibration_summary.csv"
WINDOW_STABILITY_CSV = WINDOW_DIR / "window_threshold_stability.csv"
WINDOW_SUMMARY_JSON = WINDOW_DIR / "window_recalibration_summary.json"
WINDOW_REPORT_MD = ROOT / "reports" / "phase5" / "WINDOW_RECALIBRATION_REPORT.md"

FEASIBILITY_TOLERANCE = 1e-12


def _validate_scores_and_labels(
    scores: Sequence[float], y_loss: Sequence[int], alpha: float
) -> tuple[np.ndarray, np.ndarray]:
    s = np.asarray(scores, dtype=float).reshape(-1)
    y = np.asarray(y_loss, dtype=float).reshape(-1)
    if len(s) != len(y):
        raise ValueError("score/label length mismatch")
    if len(s) == 0:
        raise ValueError("empty calibration input")
    if not np.isfinite(s).all() or ((s < 0.0) | (s > 1.0)).any():
        raise ValueError("scores must be finite in [0,1]")
    if not np.isin(y, [0.0, 1.0]).all():
        raise ValueError("labels must be binary 0/1")
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError("alpha must be in (0,1)")
    return s, y


def select_group_crc_threshold_fast(
    scores: Sequence[float],
    y_loss: Sequence[int],
    group_ids: Sequence[str],
    alpha: float,
) -> Dict[str, Any]:
    """Exact vectorized equivalent of the frozen group-level CRC selector.

    Uses sum_g L_g(lambda) = sum_i selected_i * y_i / |g_i| and checks the same
    corrected bound (1 + unit_loss_sum)/(n_groups + 1) <= alpha with the same
    tolerance and candidate set (unique unrounded scores plus 1.0 if needed).
    """
    s, y = _validate_scores_and_labels(scores, y_loss, alpha)
    group_arr = np.asarray([str(g) for g in group_ids], dtype=object).reshape(-1)
    if len(group_arr) != len(s):
        raise ValueError("group_ids length mismatch")
    codes, uniques = pd.factorize(pd.Series(group_arr, dtype=object), sort=True)
    n_groups = len(uniques)
    group_counts = np.bincount(codes, minlength=n_groups).astype(float)
    if (group_counts <= 0).any():
        raise ValueError("Invalid group encoding")

    order = np.argsort(s, kind="mergesort")
    sorted_s = s[order]
    row_weights = y[order] / group_counts[codes[order]]
    uniq_scores, starts, counts = np.unique(
        sorted_s, return_index=True, return_counts=True
    )
    cumulative = np.cumsum(row_weights)
    ends = starts + counts - 1
    sums = cumulative[ends]
    bounds = (1.0 + sums) / (float(n_groups) + 1.0)
    feasible = bounds <= float(alpha) + FEASIBILITY_TOLERANCE

    if feasible.any():
        idx = int(np.where(feasible)[0][-1])
        lam = float(uniq_scores[idx])
        unit_loss_sum = float(sums[idx])
        # If the last observed score is below 1.0 and executing all rows is
        # feasible, the frozen candidate list also includes threshold 1.0.
        full_sum = float(cumulative[-1])
        full_bound = (1.0 + full_sum) / (float(n_groups) + 1.0)
        if float(sorted_s[-1]) < 1.0 and full_bound <= float(alpha) + FEASIBILITY_TOLERANCE:
            lam = 1.0
            unit_loss_sum = full_sum
        bound = float((1.0 + unit_loss_sum) / (float(n_groups) + 1.0))
        return {
            "lambda_selected": lam,
            "zero_coverage_fallback": False,
            "unit_loss_sum": unit_loss_sum,
            "crc_corrected_risk_bound": bound,
            "bound_satisfied": bool(bound <= float(alpha) + FEASIBILITY_TOLERANCE),
            "n_calibration_units": int(n_groups),
            "n_calibration_rows": int(len(s)),
        }
    bound = float(1.0 / (float(n_groups) + 1.0))
    return {
        "lambda_selected": None,
        "zero_coverage_fallback": True,
        "unit_loss_sum": 0.0,
        "crc_corrected_risk_bound": bound,
        "bound_satisfied": bool(bound <= float(alpha) + FEASIBILITY_TOLERANCE),
        "n_calibration_units": int(n_groups),
        "n_calibration_rows": int(len(s)),
    }


def load_window_pools() -> tuple[pd.DataFrame, pd.DataFrame]:
    split = load_split_with_cohort()
    cal_split = split.loc[split["split"].eq("validation")].copy()
    test_split = split.loc[split["split"].eq("test")].copy()
    cal_split = cal_split.rename(columns={"split": "role"})
    test_split = test_split.rename(columns={"split": "role"})

    cal_pred = pd.read_csv(
        PHASE3_CALIBRATED_CALIBRATION_CSV, float_precision="round_trip", low_memory=False
    )
    if cal_split["id"].astype(str).tolist() != cal_pred["id"].astype(str).tolist():
        raise ValueError("Calibration prediction IDs do not align with frozen split")
    cal = cal_split[["id", GROUP_COL, "candidate_row_index", "y_loss", "category_short"]].copy()
    cal["calibrated_probability"] = cal_pred["calibrated_probability"].astype(float).to_numpy()
    cal["raw_probability"] = cal_pred["raw_probability"].astype(float).to_numpy()

    test_pred = pd.read_csv(
        PHASE4_EVAL_PREDICTIONS_CSV, float_precision="round_trip", low_memory=False
    )
    if test_split["id"].astype(str).tolist() != test_pred["id"].astype(str).tolist():
        raise ValueError("Test prediction IDs do not align with frozen split")
    test = test_pred[
        ["id", GROUP_COL, "category_short", "y_loss", "raw_probability", "calibrated_probability"]
    ].copy()
    test["candidate_row_index"] = test_split["candidate_row_index"].to_numpy()

    if len(cal) != 608 or len(test) != 608:
        raise ValueError("Unexpected partition row counts")
    cal_groups = set(cal[GROUP_COL].astype(str))
    test_groups = set(test[GROUP_COL].astype(str))
    if cal_groups & test_groups:
        raise ValueError("Group overlap between calibration and test pools")
    if set(cal["id"].astype(str)) & set(test["id"].astype(str)):
        raise ValueError("ID overlap between calibration and test pools")
    if len(cal_groups) != 573 or len(test_groups) != 578:
        raise ValueError("Unexpected group counts in calibration/test pools")
    return cal.reset_index(drop=True), test.reset_index(drop=True)


def derive_window_seed(k: int, repeat: int, stream: int) -> int:
    if stream not in (0, 1):
        raise ValueError("stream must be 0 (calibration) or 1 (evaluation)")
    return int(WINDOW_SEED_BASE + k * 10000 + repeat * 2 + stream)


def select_groups_deterministic(
    sorted_groups: Sequence[str], k: int, seed: int
) -> List[str]:
    if k <= 0 or k > len(sorted_groups):
        raise ValueError("k must be in [1, number of groups]")
    rng = np.random.default_rng(int(seed))
    indices = rng.choice(len(sorted_groups), size=int(k), replace=False)
    selected = sorted((str(sorted_groups[int(i)]) for i in indices))
    if len(set(selected)) != k:
        raise AssertionError("Group sampling produced duplicates")
    return selected


def _add_prefixed_metrics(record: Dict[str, Any], prefix: str, metrics: Mapping[str, Any]) -> None:
    for key, value in metrics.items():
        record[f"{prefix}_{key}"] = value


def _nanstat(values: np.ndarray, stat: str) -> float:
    clean = values[np.isfinite(values)]
    if len(clean) == 0:
        return float("nan")
    if stat == "mean":
        return float(np.mean(clean))
    if stat == "std":
        return float(np.std(clean, ddof=0))
    if stat == "median":
        return float(np.median(clean))
    if stat == "min":
        return float(np.min(clean))
    if stat == "max":
        return float(np.max(clean))
    if stat == "p05":
        return float(np.quantile(clean, 0.05))
    if stat == "p25":
        return float(np.quantile(clean, 0.25))
    if stat == "p75":
        return float(np.quantile(clean, 0.75))
    if stat == "p95":
        return float(np.quantile(clean, 0.95))
    raise ValueError(f"Unknown stat: {stat}")


def _summarize_policy_runs(
    runs: pd.DataFrame, *, k: int, policy: str, prefix: str
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    subset = runs[runs["k"].astype(int).eq(int(k))]
    n = int(len(subset))
    def col(name: str) -> np.ndarray:
        return subset[f"{prefix}_{name}"].astype(float).to_numpy()

    def bool_col(name: str) -> np.ndarray:
        return subset[f"{prefix}_{name}"].astype(bool).to_numpy()

    lam_values = subset["window_lambda"].astype(float).to_numpy() if policy == "window_policy" else np.full(n, PRIMARY_LAMBDA)
    # For window policy lambda_selected=None is stored blank/NaN; count fallback separately.
    lambda_finite = lam_values[np.isfinite(lam_values)]
    fallback_count = (
        int(subset["window_zero_coverage_fallback"].astype(bool).sum())
        if policy == "window_policy"
        else 0
    )
    summary: Dict[str, Any] = {
        "k": int(k),
        "policy": policy,
        "policy_definition": (
            "Frozen Phase 3 group-CRC alpha=0.05 threshold; constant lambda=0.17501723653727247"
            if policy == "frozen_policy"
            else "Window recalibrated group-CRC alpha=0.05 threshold from k calibration groups"
        ),
        "n_windows": n,
        "calibration_groups_per_window": int(k),
        "evaluation_groups_per_window": int(k),
        "calibration_rows_mean": float(subset["calibration_rows"].astype(float).mean()),
        "calibration_rows_min": int(subset["calibration_rows"].astype(int).min()),
        "calibration_rows_max": int(subset["calibration_rows"].astype(int).max()),
        "evaluation_rows_mean": float(subset["evaluation_rows"].astype(float).mean()),
        "evaluation_rows_min": int(subset["evaluation_rows"].astype(int).min()),
        "evaluation_rows_max": int(subset["evaluation_rows"].astype(int).max()),
        "executed_calls_mean": float(col("executed_calls").mean()),
        "executed_failures_mean": float(col("executed_failures").mean()),
        "execution_coverage_mean": _nanstat(col("execution_coverage"), "mean"),
        "execution_coverage_std": _nanstat(col("execution_coverage"), "std"),
        "execution_coverage_median": _nanstat(col("execution_coverage"), "median"),
        "execution_coverage_min": _nanstat(col("execution_coverage"), "min"),
        "execution_coverage_max": _nanstat(col("execution_coverage"), "max"),
        "empirical_joint_risk_mean": _nanstat(col("empirical_joint_risk"), "mean"),
        "empirical_joint_risk_std": _nanstat(col("empirical_joint_risk"), "std"),
        "empirical_joint_risk_median": _nanstat(col("empirical_joint_risk"), "median"),
        "empirical_joint_risk_max": _nanstat(col("empirical_joint_risk"), "max"),
        "conditional_failure_rate_mean": _nanstat(col("conditional_failure_rate"), "mean"),
        "conditional_failure_rate_median": _nanstat(col("conditional_failure_rate"), "median"),
        "conditional_failure_rate_max": _nanstat(col("conditional_failure_rate"), "max"),
        "conditional_failure_rate_finite_windows": int(np.isfinite(col("conditional_failure_rate")).sum()),
        "group_mean_bounded_loss_mean": _nanstat(col("group_mean_bounded_loss"), "mean"),
        "group_mean_bounded_loss_std": _nanstat(col("group_mean_bounded_loss"), "std"),
        "group_mean_bounded_loss_median": _nanstat(col("group_mean_bounded_loss"), "median"),
        "group_mean_bounded_loss_max": _nanstat(col("group_mean_bounded_loss"), "max"),
        "evaluation_corrected_bound_mean": _nanstat(col("evaluation_corrected_bound"), "mean"),
        "evaluation_corrected_bound_max": _nanstat(col("evaluation_corrected_bound"), "max"),
        "groups_with_executed_calls_mean": float(col("groups_with_executed_calls").mean()),
        "groups_with_executed_failures_mean": float(col("groups_with_executed_failures").mean()),
        "realized_group_risk_violation_count": int(bool_col("group_realized_risk_violation").sum()),
        "realized_group_risk_violation_rate": float(bool_col("group_realized_risk_violation").mean()),
        "row_joint_risk_violation_count": int(bool_col("row_joint_risk_violation").sum()),
        "row_joint_risk_violation_rate": float(bool_col("row_joint_risk_violation").mean()),
        "conditional_rate_exceeds_alpha_count": int(bool_col("conditional_rate_exceeds_alpha").sum()),
        "conditional_rate_exceeds_alpha_rate": float(bool_col("conditional_rate_exceeds_alpha").mean()),
        "evaluation_bound_violation_count": int(bool_col("evaluation_bound_violation").sum()),
        "evaluation_bound_violation_rate": float(bool_col("evaluation_bound_violation").mean()),
        "calibration_applied_bound_violation_count": int(
            subset[f"calibration_{prefix}_evaluation_bound_violation"].astype(bool).sum()
        ),
        "calibration_applied_bound_violation_rate": float(
            subset[f"calibration_{prefix}_evaluation_bound_violation"].astype(bool).mean()
        ),
        "lambda_mean": float(lambda_finite.mean()) if len(lambda_finite) else float("nan"),
        "lambda_std": float(lambda_finite.std(ddof=0)) if len(lambda_finite) else float("nan"),
        "lambda_min": float(lambda_finite.min()) if len(lambda_finite) else float("nan"),
        "lambda_median": float(np.median(lambda_finite)) if len(lambda_finite) else float("nan"),
        "lambda_max": float(lambda_finite.max()) if len(lambda_finite) else float("nan"),
        "lambda_iqr": (
            float(np.quantile(lambda_finite, 0.75) - np.quantile(lambda_finite, 0.25))
            if len(lambda_finite)
            else float("nan")
        ),
        "lambda_unique_values": int(len(np.unique(lambda_finite))) if len(lambda_finite) else 0,
        "zero_fallback_count": fallback_count,
        "zero_fallback_rate": float(fallback_count / n) if n else float("nan"),
    }
    stability = {
        "k": int(k),
        "n_windows": n,
        "alpha": PRIMARY_ALPHA,
        "min_achievable_positive_coverage_bound_floor_1_over_k_plus_1": float(1.0 / (int(k) + 1.0)),
        "lambda_mean": summary["lambda_mean"],
        "lambda_std": summary["lambda_std"],
        "lambda_min": summary["lambda_min"],
        "lambda_p05": _nanstat(lambda_finite, "p05") if len(lambda_finite) else float("nan"),
        "lambda_p25": _nanstat(lambda_finite, "p25") if len(lambda_finite) else float("nan"),
        "lambda_median": summary["lambda_median"],
        "lambda_p75": _nanstat(lambda_finite, "p75") if len(lambda_finite) else float("nan"),
        "lambda_p95": _nanstat(lambda_finite, "p95") if len(lambda_finite) else float("nan"),
        "lambda_max": summary["lambda_max"],
        "lambda_iqr": summary["lambda_iqr"],
        "lambda_unique_values": summary["lambda_unique_values"],
        "zero_fallback_count": fallback_count,
        "zero_fallback_rate": summary["zero_fallback_rate"],
        "nonfallback_windows": int(n - fallback_count),
    }
    return summary, stability


def run_window_recalibration() -> Dict[str, Any]:
    ensure_phase5_directories()
    frozen_before = snapshot_frozen_artifacts()
    frozen_verification = verify_all_frozen_artifacts()
    cal_pool, eval_pool = load_window_pools()
    cal_groups_sorted = sorted(cal_pool[GROUP_COL].astype(str).unique().tolist())
    eval_groups_sorted = sorted(eval_pool[GROUP_COL].astype(str).unique().tolist())

    run_records: List[Dict[str, Any]] = []
    for k in WINDOW_K_VALUES:
        if int(k) > len(cal_groups_sorted) or int(k) > len(eval_groups_sorted):
            raise ValueError(f"k={k} exceeds available groups")
        for repeat in range(WINDOW_REPEATS):
            seed_cal = derive_window_seed(k, repeat, 0)
            seed_eval = derive_window_seed(k, repeat, 1)
            cal_groups = select_groups_deterministic(cal_groups_sorted, k, seed_cal)
            eval_groups = select_groups_deterministic(eval_groups_sorted, k, seed_eval)
            if set(cal_groups) & set(eval_groups):
                raise AssertionError("Calibration/evaluation group overlap in a window")
            cal_sub = cal_pool[cal_pool[GROUP_COL].astype(str).isin(set(cal_groups))].copy()
            eval_sub = eval_pool[eval_pool[GROUP_COL].astype(str).isin(set(eval_groups))].copy()
            if cal_sub[GROUP_COL].nunique() != k or eval_sub[GROUP_COL].nunique() != k:
                raise AssertionError("Selected group counts differ from k")

            cal_scores = cal_sub["calibrated_probability"].astype(float).to_numpy()
            cal_y = cal_sub["y_loss"].astype(int).to_numpy()
            cal_g = cal_sub[GROUP_COL].astype(str).to_numpy()
            # Threshold selection uses ONLY calibration-window rows and labels.
            win = select_group_crc_threshold_fast(
                cal_scores, cal_y, cal_g, alpha=PRIMARY_ALPHA
            )
            lam = win["lambda_selected"]
            zero_fallback = bool(win["zero_coverage_fallback"])
            win_cal_exec = (
                np.zeros(len(cal_sub), dtype=bool)
                if lam is None
                else cal_scores <= float(lam)
            )
            frozen_cal_exec = cal_scores <= PRIMARY_LAMBDA
            cal_win_metrics = compute_group_policy_metrics(
                y_loss=cal_y,
                group_ids=cal_g,
                execute_mask=win_cal_exec,
                alpha=PRIMARY_ALPHA,
            )
            cal_frozen_metrics = compute_group_policy_metrics(
                y_loss=cal_y,
                group_ids=cal_g,
                execute_mask=frozen_cal_exec,
                alpha=PRIMARY_ALPHA,
            )

            eval_scores = eval_sub["calibrated_probability"].astype(float).to_numpy()
            eval_y = eval_sub["y_loss"].astype(int).to_numpy()
            eval_g = eval_sub[GROUP_COL].astype(str).to_numpy()
            frozen_exec = eval_scores <= PRIMARY_LAMBDA
            win_exec = (
                np.zeros(len(eval_sub), dtype=bool)
                if lam is None
                else eval_scores <= float(lam)
            )
            frozen_eval_metrics = compute_group_policy_metrics(
                y_loss=eval_y,
                group_ids=eval_g,
                execute_mask=frozen_exec,
                alpha=PRIMARY_ALPHA,
            )
            win_eval_metrics = compute_group_policy_metrics(
                y_loss=eval_y,
                group_ids=eval_g,
                execute_mask=win_exec,
                alpha=PRIMARY_ALPHA,
            )
            record: Dict[str, Any] = {
                "k": int(k),
                "repeat": int(repeat),
                "seed_calibration": seed_cal,
                "seed_evaluation": seed_eval,
                "calibration_groups": int(cal_sub[GROUP_COL].nunique()),
                "calibration_rows": int(len(cal_sub)),
                "evaluation_groups": int(eval_sub[GROUP_COL].nunique()),
                "evaluation_rows": int(len(eval_sub)),
                "calibration_groups_sha256": deterministic_group_hash(cal_g),
                "evaluation_groups_sha256": deterministic_group_hash(eval_g),
                "window_lambda": float(lam) if lam is not None else float("nan"),
                "window_zero_coverage_fallback": zero_fallback,
                "window_calibration_unit_loss_sum": float(win["unit_loss_sum"]),
                "window_calibration_corrected_bound": float(win["crc_corrected_risk_bound"]),
                "window_calibration_bound_satisfied": bool(win["bound_satisfied"]),
            }
            _add_prefixed_metrics(record, "calibration_frozen", cal_frozen_metrics)
            _add_prefixed_metrics(record, "calibration_window", cal_win_metrics)
            _add_prefixed_metrics(record, "frozen", frozen_eval_metrics)
            _add_prefixed_metrics(record, "window", win_eval_metrics)
            run_records.append(record)
        print(f"window recalibration k={k} complete: {WINDOW_REPEATS} deterministic windows")

    runs_df = pd.DataFrame(run_records)
    write_csv_file(WINDOW_RUNS_CSV, runs_df)

    summary_rows: List[Dict[str, Any]] = []
    stability_rows: List[Dict[str, Any]] = []
    for k in WINDOW_K_VALUES:
        frozen_summary, frozen_stability = _summarize_policy_runs(
            runs_df, k=k, policy="frozen_policy", prefix="frozen"
        )
        window_summary, window_stability = _summarize_policy_runs(
            runs_df, k=k, policy="window_policy", prefix="window"
        )
        summary_rows.extend([frozen_summary, window_summary])
        stability_rows.append(window_stability)
    summary_df = pd.DataFrame(summary_rows).sort_values(
        ["k", "policy"], kind="mergesort"
    ).reset_index(drop=True)
    stability_df = pd.DataFrame(stability_rows).sort_values("k").reset_index(drop=True)
    write_csv_file(WINDOW_SUMMARY_CSV, summary_df)
    write_csv_file(WINDOW_STABILITY_CSV, stability_df)

    frozen_after = snapshot_frozen_artifacts()
    preservation = compare_snapshots(frozen_before, frozen_after)
    if not preservation["unchanged"]:
        raise RuntimeError(f"Frozen artifacts changed during window recalibration: {preservation}")
    verify_all_frozen_artifacts()

    summary = {
        "schema_version": "phase5_window_recalibration_summary_v1",
        "run": "phase5_window_recalibration_v1",
        "status": "passed",
        "scope": (
            "Exploratory repeated group-disjoint window recalibration diagnostic at "
            f"k={list(WINDOW_K_VALUES)} with {WINDOW_REPEATS} deterministic windows per k; "
            "never claims conditional-rate control or a deployment guarantee."
        ),
        "config": {
            "alpha": PRIMARY_ALPHA,
            "frozen_lambda": PRIMARY_LAMBDA,
            "k_values": list(WINDOW_K_VALUES),
            "n_windows_per_k": WINDOW_REPEATS,
            "total_windows": int(len(runs_df)),
            "seed_base": WINDOW_SEED_BASE,
            "seed_rule": (
                "seed = seed_base + k*10000 + repeat*2 + stream; stream=0 for "
                "calibration-partition group sample, stream=1 for evaluation/test "
                "group sample; simple random sample without replacement over sorted group IDs"
            ),
            "calibration_pool_rows": int(len(cal_pool)),
            "calibration_pool_groups": int(cal_pool[GROUP_COL].nunique()),
            "evaluation_pool_rows": int(len(eval_pool)),
            "evaluation_pool_groups": int(eval_pool[GROUP_COL].nunique()),
            "calibration_evaluation_groups_disjoint": True,
            "calibration_labels_used_for_threshold_selection": True,
            "evaluation_labels_used_for_threshold_selection": False,
        },
        "definitions": {
            "loss_unit": "near_duplicate_groups",
            "group_loss": "mean_{i in g} 1[calibrated p_fail <= lambda] * y_loss_i",
            "corrected_bound": "(1 + sum_g group_loss_g) / (n_groups + 1)",
            "coverage": "executed rows / evaluation rows",
            "joint_risk": "executed failures / evaluation rows",
            "conditional_failure_rate": "executed failures / executed rows (NaN if no execution; not controlled)",
            "realized_group_risk_violation": "evaluation group-mean bounded loss > alpha",
            "evaluation_bound_violation": "evaluation corrected bound > alpha",
            "small_window_note": (
                "With k calibration groups the smallest positive-count corrected bound is "
                "1/(k+1); for k=50,100,200,400 this is 0.019608, 0.009901, 0.004975, 0.002494. "
                "Small windows have coarse candidate thresholds, discrete coverage jumps, and "
                "frequent boundary/fallback behavior; agreement is noisy and not a guarantee."
            ),
        },
        "stability": stability_df.to_dict(orient="records"),
        "summary_rows": summary_df.to_dict(orient="records"),
        "preservation": {
            **preservation,
            "snapshot_before_count": len(frozen_before),
            "snapshot_after_count": len(frozen_after),
        },
        "frozen_verification_before": frozen_verification,
        "outputs": {
            relpath(path): {
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
            }
            for path in (
                WINDOW_RUNS_CSV,
                WINDOW_SUMMARY_CSV,
                WINDOW_STABILITY_CSV,
            )
        },
        "prohibitions": {
            "no_model_retraining": True,
            "no_calibrator_refitting": True,
            "no_frozen_threshold_change": True,
            "no_claim_of_conditional_rate_control": True,
            "no_claim_of_distribution_free_guarantee_from_windows": True,
        },
    }
    report = render_window_report(summary, summary_df, stability_df)
    write_text_file(WINDOW_REPORT_MD, report)
    summary["outputs"][relpath(WINDOW_REPORT_MD)] = {
        "sha256": sha256_file(WINDOW_REPORT_MD),
        "size_bytes": WINDOW_REPORT_MD.stat().st_size,
    }
    write_json(WINDOW_SUMMARY_JSON, summary)
    return summary


def render_window_report(
    summary: Mapping[str, Any],
    summary_df: pd.DataFrame,
    stability_df: pd.DataFrame,
) -> str:
    def fmt(value: Any, digits: int = 4) -> str:
        try:
            if value is None or pd.isna(value):
                return "n/a"
            return f"{float(value):.{digits}f}"
        except Exception:
            return str(value)

    lines = [
        "# Phase 5 Experiment B: Window Recalibration Diagnostic",
        "",
        "**Scope:** Exploratory deterministic repeated-window diagnostic; no model retraining, no calibrator refitting, and no change to the frozen threshold.",
        "",
        "## 1. Protocol",
        "",
        f"- Alpha: `{PRIMARY_ALPHA}`; loss unit: `near_duplicate_groups`; frozen comparison threshold: `{PRIMARY_LAMBDA}`.",
        f"- Window sizes: `k = {list(WINDOW_K_VALUES)}` groups; **{WINDOW_REPEATS}** deterministic repeated windows per k (total {summary['config']['total_windows']} windows).",
        f"- Calibration pool: {summary['config']['calibration_pool_rows']} rows / {summary['config']['calibration_pool_groups']} groups from the frozen calibration partition.",
        f"- Evaluation pool: {summary['config']['evaluation_pool_rows']} rows / {summary['config']['evaluation_pool_groups']} groups from the frozen test partition.",
        "- Each window samples k calibration groups and k evaluation groups without replacement with deterministic seeds; calibration and evaluation groups are disjoint by partition and verified disjoint per window.",
        "- Threshold selection uses **only calibration-window scores and labels**. Evaluation/test labels never enter the calibration threshold calculation for any window. The frozen threshold is applied to the identical evaluation subset.",
        "",
        "## 2. Aggregate comparison",
        "",
        "| k | Policy | Windows | Eval groups | Eval rows mean | Coverage mean | Coverage median | Joint risk mean | Conditional rate median | Group mean loss mean | Eval corrected bound mean | Realized risk violation rate | Eval bound violation rate | λ mean | λ std | Zero fallback rate |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in summary_df.iterrows():
        lines.append(
            f"| {int(row['k'])} | {row['policy']} | {int(row['n_windows'])} | "
            f"{int(row['evaluation_groups_per_window'])} | {fmt(row['evaluation_rows_mean'], 2)} | "
            f"{fmt(row['execution_coverage_mean'])} | {fmt(row['execution_coverage_median'])} | "
            f"{fmt(row['empirical_joint_risk_mean'], 6)} | {fmt(row['conditional_failure_rate_median'])} | "
            f"{fmt(row['group_mean_bounded_loss_mean'], 6)} | {fmt(row['evaluation_corrected_bound_mean'], 6)} | "
            f"{fmt(row['realized_group_risk_violation_rate'])} | {fmt(row['evaluation_bound_violation_rate'])} | "
            f"{fmt(row['lambda_mean'], 6)} | {fmt(row['lambda_std'], 6)} | {fmt(row['zero_fallback_rate'])} |"
        )
    lines.extend(
        [
            "",
            "## 3. Threshold stability",
            "",
            "| k | Minimum positive bound 1/(k+1) | λ mean | λ std | λ p05 | λ median | λ p95 | λ max | Unique λ values | Zero-fallback count |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for _, row in stability_df.iterrows():
        lines.append(
            f"| {int(row['k'])} | {fmt(row['min_achievable_positive_coverage_bound_floor_1_over_k_plus_1'], 6)} | "
            f"{fmt(row['lambda_mean'], 6)} | {fmt(row['lambda_std'], 6)} | {fmt(row['lambda_p05'], 6)} | "
            f"{fmt(row['lambda_median'], 6)} | {fmt(row['lambda_p95'], 6)} | {fmt(row['lambda_max'], 6)} | "
            f"{int(row['lambda_unique_values'])} | {int(row['zero_fallback_count'])}/{int(row['n_windows'])} |"
        )
    lines.extend(
        [
            "",
            "## 4. Finite-sample interpretation and non-claims",
            "",
            "- The corrected-bound floor `1/(k+1)` is coarse at k=50 (0.0196) and decreases as k grows; candidate thresholds are observed score values, so coverage changes in discrete jumps and threshold selection at small k is unstable.",
            "- Violation counts/rates here are empirical frequencies across repeated finite evaluation windows, not proof of a distribution-free guarantee. Realized group risk can exceed `alpha` even when a selection-stage corrected bound is satisfied.",
            "- The conditional failure rate `executed failures / executed` is reported descriptively and is **not** controlled by the CRC bound; some windows exceed `alpha` in conditional rate even when joint/group risk is lower.",
            "- The window policy is not substituted for the frozen policy and no threshold was tuned on the locked-test labels; calibration thresholds use calibration-partition labels only. Test labels are used only to evaluate the paired windows in this exploratory diagnostic.",
            "- Phase 1-4 artifacts were hash-verified unchanged before and after the experiment.",
            "",
            "## 5. Artifacts",
            "",
            "- `results/phase5/window_recalibration/window_policy_runs.csv` (per-window records; {total} rows)",
            "- `results/phase5/window_recalibration/window_recalibration_summary.csv`",
            "- `results/phase5/window_recalibration/window_threshold_stability.csv`",
            "- `results/phase5/window_recalibration/window_recalibration_summary.json`",
            "",
        ]
    )
    return "\n".join(lines).replace("{total}", str(summary["config"]["total_windows"]))


def main() -> None:
    summary = run_window_recalibration()
    print(
        "Phase 5 window recalibration passed: "
        f"windows={summary['config']['total_windows']}, "
        f"k={summary['config']['k_values']}, "
        f"frozen preservation unchanged={summary['preservation']['unchanged']}"
    )


if __name__ == "__main__":
    main()
