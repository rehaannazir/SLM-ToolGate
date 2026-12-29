"""Offline replay of all 608 frozen locked-test records through RiskGate.

The replay reads only existing frozen artifacts, re-evaluates each test
feature vector with the offline RiskGate (frozen LightGBM C + Platt), verifies
the resulting raw/calibrated probabilities and decisions against the Phase 3
and Phase 4 artifacts, joins authorized actual outcomes by sample ID, and
writes:
- results/gate/offline_replay_results.csv
- results/gate/offline_replay_summary.json
- results/gate/offline_replay_summary.md

No model is retrained, no calibrator is refitted, no threshold is selected or
changed, and no Phase 2/3/4 artifact is modified.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gate.gate_config import (  # noqa: E402
    GATE_DIR,
    POLICY_ID,
    POLICY_RULE,
    PRIMARY_ALPHA,
    compare_snapshots,
    snapshot_frozen_artifacts,
    verify_all_frozen_artifacts,
    write_json,
)
from gate.risk_gate import RiskGate  # noqa: E402
from phase3_common import (  # noqa: E402
    GROUP_COLUMN,
    OFFICIAL_COHORT_CSV,
    TARGET_COLUMN,
    load_split_roles,
    read_json,
    sha256_file,
)

REPLAY_RESULTS_CSV = GATE_DIR / "offline_replay_results.csv"
REPLAY_SUMMARY_JSON = GATE_DIR / "offline_replay_summary.json"
REPLAY_SUMMARY_MD = GATE_DIR / "offline_replay_summary.md"

PHASE3_RAW_TEST_PREDICTIONS = (
    ROOT / "results" / "phase3" / "raw_locked_test_predictions.csv"
)
PHASE3_CALIBRATED_TEST_PREDICTIONS = (
    ROOT / "results" / "phase3" / "calibrated_locked_test_predictions.csv"
)
PHASE4_EVALUATION_PREDICTIONS = (
    ROOT / "results" / "phase4" / "test_evaluation_predictions.csv"
)
PHASE4_SELECTIVE_METRICS = (
    ROOT / "results" / "phase4" / "test_selective_execution_metrics.csv"
)

PROBABILITY_TOLERANCE = 1e-12
METRIC_TOLERANCE = 1e-12


def _rel(path: Path) -> str:
    return str(Path(path).resolve().relative_to(ROOT.resolve())).replace("\\", "/")


def _write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(
        path,
        index=False,
        encoding="utf-8",
        lineterminator="\n",
        float_format="%.17g",
    )


def _metrics_from_replay(frame: pd.DataFrame) -> Dict[str, Any]:
    n = int(len(frame))
    executed = frame["executed"].astype(int).to_numpy()
    y = frame["actual_outcome"].astype(int).to_numpy()
    executed_failures_mask = (executed == 1) & (y == 1)
    executed_calls = int(executed.sum())
    executed_failures = int(executed_failures_mask.sum())
    abstained_calls = n - executed_calls
    correctly_executed = int(((executed == 1) & (y == 0)).sum())
    n_groups = int(frame["group_id"].nunique())
    group_losses: List[float] = []
    groups_with_executed = 0
    groups_with_failure = 0
    for _, group in frame.groupby("group_id", sort=True):
        size = int(len(group))
        executed_in_group = int(group["executed"].sum())
        failures_in_group = int(group["executed_failure"].sum())
        if executed_in_group:
            groups_with_executed += 1
        if failures_in_group:
            groups_with_failure += 1
        group_losses.append(float(failures_in_group / size))
    return {
        "n_test_observations": n,
        "n_test_groups": n_groups,
        "total_failures": int(y.sum()),
        "overall_failure_rate": float(y.sum() / n) if n else float("nan"),
        "executed_calls": executed_calls,
        "abstained_calls": abstained_calls,
        "execution_coverage": float(executed_calls / n) if n else float("nan"),
        "executed_failures": executed_failures,
        "correctly_executed_calls": correctly_executed,
        "empirical_joint_risk": float(executed_failures / n) if n else float("nan"),
        "conditional_failure_rate": (
            float(executed_failures / executed_calls)
            if executed_calls
            else float("nan")
        ),
        "group_level_mean_bounded_loss": (
            float(np.mean(group_losses)) if group_losses else float("nan")
        ),
        "groups_with_executed_calls": groups_with_executed,
        "groups_with_executed_failures": groups_with_failure,
    }


def _render_summary_markdown(summary: Dict[str, Any]) -> str:
    metrics = summary["metrics"]
    policy = summary["frozen_policy"]
    lines = [
        "# Offline RiskGate Replay Summary",
        "",
        "**Status:** PASSED  ",
        f"**Records replayed:** {summary['records_replayed']}  ",
        f"**Phase 4 decisions matched exactly:** "
        f"{summary['matches_phase4_decisions_exactly']}  ",
        f"**Decision mismatches:** {summary['decision_mismatch_count']}  ",
        "**Scope:** Read-only offline replay of the frozen LightGBM C + Platt + "
        "group-CRC system. No retraining, refitting, threshold selection, or "
        "modification of Phase 2/3/4 artifacts.",
        "",
        "## Frozen policy",
        "",
        f"- Policy: `{policy['policy']}` (loss unit `{policy['loss_unit']}`)",
        f"- Alpha: `{policy['alpha']}`",
        f"- Frozen lambda: `{policy['lambda']}`",
        f"- Rule: {policy['rule']}",
        f"- Features: `{policy['n_features']}` exact Configuration C features",
        f"- Model SHA-256: `{policy['model_sha256']}`",
        f"- Calibrator SHA-256: `{policy['calibrator_sha256']}`",
        "",
        "## Replay metrics (authorized locked-test outcomes)",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Test observations | {metrics['n_test_observations']} |",
        f"| Executed calls | {metrics['executed_calls']} |",
        f"| Abstained calls | {metrics['abstained_calls']} |",
        f"| Execution coverage | {metrics['execution_coverage']:.6f} |",
        f"| Executed failures | {metrics['executed_failures']} |",
        f"| Correctly executed calls | {metrics['correctly_executed_calls']} |",
        f"| Empirical joint risk | {metrics['empirical_joint_risk']:.6f} |",
        f"| Conditional failure rate | {metrics['conditional_failure_rate']:.6f} |",
        f"| Group-level mean bounded loss | "
        f"{metrics['group_level_mean_bounded_loss']:.6f} |",
        f"| Test groups | {metrics['n_test_groups']} |",
        f"| Groups with executed calls | {metrics['groups_with_executed_calls']} |",
        f"| Groups with executed failures | {metrics['groups_with_executed_failures']} |",
        "",
        "## Verification",
        "",
        f"- Decision agreement with Phase 4 primary policy: "
        f"{summary['matches_phase4_decisions_exactly']}",
        f"- Maximum absolute raw-probability difference: "
        f"{summary['probability_verification']['max_abs_diff_raw_probability']:.3e}",
        f"- Maximum absolute calibrated-probability difference: "
        f"{summary['probability_verification']['max_abs_diff_calibrated_probability']:.3e}",
        f"- Phase 4 primary metrics matched: "
        f"{summary['phase4_metrics_verification']['all_metrics_match']}",
        f"- Frozen artifacts unchanged: {summary['preservation']['unchanged']} "
        f"({summary['preservation']['n_files_checked']} files checked)",
        f"- Rows with approved structural missing values passed to the frozen "
        f"pipeline imputer: {summary['gate_input_validation']['rows_with_approved_missing_values']}",
        "",
        "**Outputs:** `results/gate/offline_replay_results.csv`, "
        "`results/gate/offline_replay_summary.json`, and this summary.",
        "",
    ]
    return "\n".join(lines)


def run_offline_replay() -> Dict[str, Any]:
    """Replay all 608 test records and write replay CSV plus summary files."""
    before = snapshot_frozen_artifacts()
    verify_all_frozen_artifacts()

    gate = RiskGate.from_artifacts()
    config = gate.config
    split = load_split_roles()
    test_ids = split.loc[split["role"].eq("test"), "id"].astype(str).tolist()
    if len(test_ids) != 608 or len(set(test_ids)) != 608:
        raise ValueError("Expected exactly 608 unique locked-test sample IDs")

    cohort = pd.read_csv(OFFICIAL_COHORT_CSV, low_memory=False)
    if cohort["id"].duplicated().any():
        raise ValueError("Duplicate sample IDs in frozen cohort")
    cohort_by_id = cohort.set_index("id")
    missing_ids = [sample_id for sample_id in test_ids if sample_id not in cohort_by_id.index]
    if missing_ids:
        raise ValueError(f"Test IDs missing from frozen cohort: {missing_ids[:5]}")
    test_frame = cohort_by_id.loc[test_ids].reset_index()

    raw_pred = pd.read_csv(PHASE3_RAW_TEST_PREDICTIONS, float_precision="round_trip")
    cal_pred = pd.read_csv(
        PHASE3_CALIBRATED_TEST_PREDICTIONS, float_precision="round_trip"
    )
    phase4_pred = pd.read_csv(
        PHASE4_EVALUATION_PREDICTIONS, float_precision="round_trip"
    )
    for name, frame in (
        ("phase3 raw test predictions", raw_pred),
        ("phase3 calibrated test predictions", cal_pred),
        ("phase4 evaluation predictions", phase4_pred),
    ):
        if frame["id"].astype(str).tolist() != test_ids:
            raise ValueError(f"{name}: IDs/order do not align with frozen test split")

    required_phase4 = {
        "id",
        "y_loss",
        "raw_probability",
        "calibrated_probability",
        "primary_group_crc_execute",
        "primary_group_crc_abstain",
        "primary_group_crc_alpha_0.05_lambda",
    }
    missing_cols = required_phase4 - set(phase4_pred.columns)
    if missing_cols:
        raise ValueError(f"Phase 4 predictions missing columns: {sorted(missing_cols)}")

    raw_values = raw_pred["raw_probability"].astype(float).to_numpy()
    cal_values = cal_pred["calibrated_probability"].astype(float).to_numpy()
    phase4_raw = phase4_pred["raw_probability"].astype(float).to_numpy()
    phase4_cal = phase4_pred["calibrated_probability"].astype(float).to_numpy()
    if not np.allclose(raw_values, phase4_raw, rtol=0.0, atol=PROBABILITY_TOLERANCE):
        raise ValueError("Phase 3 and Phase 4 raw test probabilities disagree")
    if not np.allclose(cal_values, phase4_cal, rtol=0.0, atol=PROBABILITY_TOLERANCE):
        raise ValueError("Phase 3 and Phase 4 calibrated test probabilities disagree")

    outcomes = test_frame[TARGET_COLUMN].to_numpy()
    if pd.isna(outcomes).any() or not set(np.unique(outcomes.astype(int))) <= {0, 1}:
        raise ValueError("Authorized locked-test outcomes contain missing/invalid values")
    outcomes = outcomes.astype(int)
    phase4_outcomes = phase4_pred["y_loss"].astype(int).to_numpy()
    if not np.array_equal(outcomes, phase4_outcomes):
        raise ValueError("Cohort outcomes and Phase 4 evaluation outcomes disagree")

    phase4_lambda = phase4_pred["primary_group_crc_alpha_0.05_lambda"].astype(float).to_numpy()
    if not np.all(phase4_lambda == config.lambda_value):
        raise ValueError("Phase 4 primary lambda does not equal frozen gate lambda")

    rows: List[Dict[str, Any]] = []
    decision_mismatches: List[str] = []
    max_raw_diff = 0.0
    max_cal_diff = 0.0
    rows_with_approved_missing = 0
    for index, sample_id in enumerate(test_ids):
        source_row = test_frame.iloc[index]
        feature_vector = {}
        for feature in config.feature_names:
            value = source_row[feature]
            feature_vector[feature] = None if pd.isna(value) else value
        result = gate.evaluate(feature_vector)
        if result.missing_imputed_features:
            rows_with_approved_missing += 1

        raw_frozen = float(raw_values[index])
        cal_frozen = float(cal_values[index])
        max_raw_diff = max(max_raw_diff, abs(result.raw_probability - raw_frozen))
        max_cal_diff = max(max_cal_diff, abs(result.calibrated_probability - cal_frozen))
        phase4_execute = int(phase4_pred.iloc[index]["primary_group_crc_execute"])
        phase4_decision = "EXECUTE" if phase4_execute == 1 else "ABSTAIN"
        matches = result.decision == phase4_decision
        if not matches:
            decision_mismatches.append(str(sample_id))
        actual_outcome = int(outcomes[index])
        executed = 1 if result.decision == "EXECUTE" else 0
        rows.append(
            {
                "sample_id": str(sample_id),
                "group_id": str(source_row[GROUP_COLUMN]),
                "category": str(source_row["category_short"]),
                "raw_probability": raw_frozen,
                "calibrated_probability": cal_frozen,
                "frozen_lambda": config.lambda_value,
                "decision": result.decision,
                "executed": executed,
                "actual_outcome": actual_outcome,
                "executed_failure": int(executed == 1 and actual_outcome == 1),
                "phase4_decision": phase4_decision,
                "matches_phase4_decision": bool(matches),
                "missing_imputed_features": ";".join(result.missing_imputed_features),
            }
        )

    if max_raw_diff > PROBABILITY_TOLERANCE:
        raise ValueError(
            f"Gate raw probabilities differ from frozen predictions by {max_raw_diff}"
        )
    if max_cal_diff > PROBABILITY_TOLERANCE:
        raise ValueError(
            f"Gate calibrated probabilities differ from frozen predictions by {max_cal_diff}"
        )
    if decision_mismatches:
        raise ValueError(
            f"{len(decision_mismatches)} replay decisions differ from Phase 4: "
            f"{decision_mismatches[:10]}"
        )

    replay = pd.DataFrame(rows)
    if len(replay) != 608:
        raise ValueError(f"Expected 608 replay rows, found {len(replay)}")
    metrics = _metrics_from_replay(replay)

    phase4_metrics = pd.read_csv(PHASE4_SELECTIVE_METRICS, float_precision="round_trip")
    primary = phase4_metrics.loc[phase4_metrics["is_primary_policy"].astype(bool)]
    if len(primary) != 1:
        raise ValueError("Expected exactly one Phase 4 primary policy row")
    primary = primary.iloc[0]
    metric_keys = [
        "n_test_observations",
        "n_test_groups",
        "total_failures",
        "overall_failure_rate",
        "executed_calls",
        "abstained_calls",
        "execution_coverage",
        "executed_failures",
        "correctly_executed_calls",
        "empirical_joint_risk",
        "conditional_failure_rate",
        "group_level_mean_bounded_loss",
        "groups_with_executed_calls",
        "groups_with_executed_failures",
    ]
    metric_checks: Dict[str, bool] = {}
    for key in metric_keys:
        a = float(metrics[key])
        b = float(primary[key])
        metric_checks[key] = bool(
            math.isclose(a, b, rel_tol=0.0, abs_tol=METRIC_TOLERANCE)
        )
    if not all(metric_checks.values()):
        failed = [k for k, ok in metric_checks.items() if not ok]
        raise ValueError(f"Replay metrics differ from Phase 4 primary metrics: {failed}")
    if (
        float(metrics["empirical_joint_risk"])
        > float(metrics["conditional_failure_rate"]) + 1.0
    ):
        raise AssertionError("Unexpected metric relation")

    _write_csv(REPLAY_RESULTS_CSV, replay)

    after = snapshot_frozen_artifacts()
    preservation = compare_snapshots(before, after)
    if not preservation["unchanged"]:
        raise RuntimeError(
            f"Frozen Phase 2/3/4 artifacts changed during offline replay: {preservation}"
        )
    frozen_check = verify_all_frozen_artifacts()

    summary: Dict[str, Any] = {
        "schema_version": "offline_replay_summary_v1",
        "run": "offline_replay_v1",
        "status": "passed",
        "records_replayed": int(len(replay)),
        "all_records_replayed": True,
        "decision_mismatch_count": 0,
        "matches_phase4_decisions_exactly": True,
        "phase4_decision_reference": {
            "path": _rel(PHASE4_EVALUATION_PREDICTIONS),
            "sha256": sha256_file(PHASE4_EVALUATION_PREDICTIONS),
            "column": "primary_group_crc_execute / primary_group_crc_abstain",
        },
        "probability_verification": {
            "tolerance": PROBABILITY_TOLERANCE,
            "max_abs_diff_raw_probability": float(max_raw_diff),
            "max_abs_diff_calibrated_probability": float(max_cal_diff),
            "passed": True,
            "source_raw_predictions": _rel(PHASE3_RAW_TEST_PREDICTIONS),
            "source_calibrated_predictions": _rel(PHASE3_CALIBRATED_TEST_PREDICTIONS),
        },
        "frozen_policy": {
            "policy": config.policy,
            "alpha": PRIMARY_ALPHA,
            "lambda": config.lambda_value,
            "loss_unit": config.loss_unit,
            "rule": POLICY_RULE,
            "n_features": len(config.feature_names),
            "feature_names": list(config.feature_names),
            "approved_missing_features": list(config.approved_missing_features),
            "model_path": _rel(config.model_path),
            "model_sha256": config.model_sha256,
            "calibrator_path": _rel(config.calibrator_path),
            "calibrator_sha256": config.calibrator_sha256,
        },
        "decision_counts": {
            "EXECUTE": int((replay["decision"] == "EXECUTE").sum()),
            "ABSTAIN": int((replay["decision"] == "ABSTAIN").sum()),
        },
        "outcome_counts": {
            "y_loss_0": int((replay["actual_outcome"] == 0).sum()),
            "y_loss_1": int((replay["actual_outcome"] == 1).sum()),
        },
        "metrics": metrics,
        "phase4_metrics_verification": {
            "reference_path": _rel(PHASE4_SELECTIVE_METRICS),
            "reference_sha256": sha256_file(PHASE4_SELECTIVE_METRICS),
            "tolerance": METRIC_TOLERANCE,
            "keys_checked": metric_keys,
            "metric_checks": metric_checks,
            "all_metrics_match": True,
        },
        "gate_input_validation": {
            "required_feature_count": len(config.feature_names),
            "rows_with_approved_missing_values": rows_with_approved_missing,
            "invalid_or_unexpected_feature_errors": 0,
        },
        "authorized_actual_outcome": {
            "source": _rel(OFFICIAL_COHORT_CSV),
            "source_sha256": sha256_file(OFFICIAL_COHORT_CSV),
            "joined_by_sample_id": True,
            "matches_phase4_outcomes": True,
        },
        "outputs": {
            "replay_results_csv": _rel(REPLAY_RESULTS_CSV),
            "replay_results_sha256": sha256_file(REPLAY_RESULTS_CSV),
            "summary_json": _rel(REPLAY_SUMMARY_JSON),
            "summary_markdown": _rel(REPLAY_SUMMARY_MD),
        },
        "preservation": {
            **preservation,
            "snapshot_before_count": len(before),
            "snapshot_after_count": len(after),
        },
        "frozen_verification": {
            "phase2_snapshot_files_checked": frozen_check["phase2_snapshot"][
                "n_files_checked"
            ],
            "phase3_manifest_artifacts_checked": frozen_check["phase3_manifest"][
                "n_artifacts_checked"
            ],
            "phase4_manifest_artifacts_checked": frozen_check["phase4_manifest"][
                "n_artifacts_checked"
            ],
            "frozen_files_snapshot_count": frozen_check[
                "frozen_files_snapshot_count"
            ],
        },
    }
    write_json(REPLAY_SUMMARY_JSON, summary)
    REPLAY_SUMMARY_MD.write_text(
        _render_summary_markdown(summary), encoding="utf-8"
    )
    return summary


def main() -> None:
    summary = run_offline_replay()
    print(
        "Offline replay passed: "
        f"{summary['records_replayed']} records, "
        f"decisions matched Phase 4 = {summary['matches_phase4_decisions_exactly']}, "
        f"mismatches = {summary['decision_mismatch_count']}, "
        f"executed = {summary['decision_counts']['EXECUTE']}, "
        f"abstained = {summary['decision_counts']['ABSTAIN']}, "
        f"frozen unchanged = {summary['preservation']['unchanged']}"
    )


if __name__ == "__main__":
    main()
