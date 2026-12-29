"""Tests for the locked-test offline RiskGate replay."""
from __future__ import annotations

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

from gate import FEATURE_NAMES, PRIMARY_ALPHA, PRIMARY_LAMBDA, RiskGate  # noqa: E402
from gate.gate_config import (  # noqa: E402
    EXPECTED_CALIBRATOR_SHA256,
    EXPECTED_MODEL_SHA256,
    verify_all_frozen_artifacts,
)
from phase3_common import OFFICIAL_COHORT_CSV, load_split_roles, read_json  # noqa: E402
from run_offline_replay import (  # noqa: E402
    PHASE4_EVALUATION_PREDICTIONS,
    PHASE4_SELECTIVE_METRICS,
    REPLAY_RESULTS_CSV,
    REPLAY_SUMMARY_JSON,
    REPLAY_SUMMARY_MD,
    _metrics_from_replay,
    run_offline_replay,
)


def _read_replay() -> pd.DataFrame:
    return pd.read_csv(REPLAY_RESULTS_CSV, float_precision="round_trip")


def _test_ids() -> list[str]:
    split = load_split_roles()
    return split.loc[split["role"].eq("test"), "id"].astype(str).tolist()


def test_01_replay_artifacts_schema_and_counts() -> None:
    assert REPLAY_RESULTS_CSV.exists() and REPLAY_RESULTS_CSV.stat().st_size > 0
    assert REPLAY_SUMMARY_JSON.exists() and REPLAY_SUMMARY_JSON.stat().st_size > 0
    assert REPLAY_SUMMARY_MD.exists() and REPLAY_SUMMARY_MD.stat().st_size > 0
    replay = _read_replay()
    required = {
        "sample_id",
        "group_id",
        "category",
        "raw_probability",
        "calibrated_probability",
        "frozen_lambda",
        "decision",
        "executed",
        "actual_outcome",
        "executed_failure",
        "phase4_decision",
        "matches_phase4_decision",
        "missing_imputed_features",
    }
    assert required <= set(replay.columns)
    assert len(replay) == 608
    assert replay["sample_id"].is_unique
    assert replay["sample_id"].tolist() == _test_ids()
    assert set(replay["decision"]) == {"EXECUTE", "ABSTAIN"}
    assert int(replay["executed"].sum()) == 350
    assert int((replay["decision"] == "ABSTAIN").sum()) == 258
    assert int(replay["actual_outcome"].sum()) == 148
    assert int(replay["executed_failure"].sum()) == 24
    assert (replay["executed_failure"] == (
        replay["executed"].astype(int) & replay["actual_outcome"].astype(int)
    ).astype(int)).all()
    assert replay["matches_phase4_decision"].astype(bool).all()
    assert (replay["decision"] == replay["phase4_decision"]).all()
    assert (replay["frozen_lambda"].astype(float) == PRIMARY_LAMBDA).all()
    assert set(replay.loc[replay["missing_imputed_features"].notna(), "missing_imputed_features"]) == {
        ";".join(
            [
                "schema_complexity",
                "argument_count_ratio",
                "query_tool_cosine",
            ]
        )
    }
    assert int(replay["missing_imputed_features"].notna().sum()) == 3

    summary = read_json(REPLAY_SUMMARY_JSON)
    assert summary["status"] == "passed"
    assert summary["records_replayed"] == 608
    assert summary["all_records_replayed"] is True
    assert summary["decision_mismatch_count"] == 0
    assert summary["matches_phase4_decisions_exactly"] is True
    assert summary["frozen_policy"]["lambda"] == PRIMARY_LAMBDA
    assert summary["frozen_policy"]["alpha"] == PRIMARY_ALPHA
    assert summary["decision_counts"] == {"EXECUTE": 350, "ABSTAIN": 258}
    assert summary["outcome_counts"] == {"y_loss_0": 460, "y_loss_1": 148}
    assert summary["preservation"]["unchanged"] is True
    assert summary["gate_input_validation"]["rows_with_approved_missing_values"] == 3
    markdown = REPLAY_SUMMARY_MD.read_text(encoding="utf-8")
    assert "# Offline RiskGate Replay Summary" in markdown
    assert "608" in markdown and "350" in markdown and "258" in markdown


def test_02_replay_matches_phase4_decisions_and_probabilities_exactly() -> None:
    replay = _read_replay()
    phase4 = pd.read_csv(PHASE4_EVALUATION_PREDICTIONS, float_precision="round_trip")
    raw_phase3 = pd.read_csv(
        ROOT / "results" / "phase3" / "raw_locked_test_predictions.csv",
        float_precision="round_trip",
    )
    cal_phase3 = pd.read_csv(
        ROOT / "results" / "phase3" / "calibrated_locked_test_predictions.csv",
        float_precision="round_trip",
    )
    ids = _test_ids()
    assert phase4["id"].astype(str).tolist() == ids
    assert raw_phase3["id"].astype(str).tolist() == ids
    assert cal_phase3["id"].astype(str).tolist() == ids
    assert replay["sample_id"].tolist() == ids

    assert np.array_equal(
        replay["raw_probability"].to_numpy(dtype=float),
        raw_phase3["raw_probability"].to_numpy(dtype=float),
    )
    assert np.array_equal(
        replay["raw_probability"].to_numpy(dtype=float),
        phase4["raw_probability"].to_numpy(dtype=float),
    )
    assert np.array_equal(
        replay["calibrated_probability"].to_numpy(dtype=float),
        cal_phase3["calibrated_probability"].to_numpy(dtype=float),
    )
    assert np.array_equal(
        replay["calibrated_probability"].to_numpy(dtype=float),
        phase4["calibrated_probability"].to_numpy(dtype=float),
    )
    expected_execute = (
        phase4["calibrated_probability"].to_numpy(dtype=float) <= PRIMARY_LAMBDA
    ).astype(int)
    assert np.array_equal(
        replay["executed"].to_numpy(dtype=int),
        expected_execute,
    )
    assert np.array_equal(
        replay["executed"].to_numpy(dtype=int),
        phase4["primary_group_crc_execute"].to_numpy(dtype=int),
    )
    assert np.array_equal(
        replay["actual_outcome"].to_numpy(dtype=int),
        phase4["y_loss"].to_numpy(dtype=int),
    )

    cohort = pd.read_csv(OFFICIAL_COHORT_CSV, low_memory=False).set_index("id")
    authorized = cohort.loc[ids, "y_loss"].to_numpy(dtype=int)
    assert np.array_equal(replay["actual_outcome"].to_numpy(dtype=int), authorized)
    assert replay["group_id"].tolist() == cohort.loc[ids, "group_id_near_0.9"].astype(str).tolist()
    assert replay["category"].tolist() == cohort.loc[ids, "category_short"].astype(str).tolist()

    summary = read_json(REPLAY_SUMMARY_JSON)
    assert summary["probability_verification"]["max_abs_diff_raw_probability"] == 0.0
    assert summary["probability_verification"]["max_abs_diff_calibrated_probability"] == 0.0
    assert summary["probability_verification"]["passed"] is True
    assert summary["authorized_actual_outcome"]["joined_by_sample_id"] is True
    assert summary["authorized_actual_outcome"]["matches_phase4_outcomes"] is True


def test_03_replay_metrics_recompute_and_match_phase4_and_summary() -> None:
    replay = _read_replay()
    metrics = _metrics_from_replay(replay)
    phase4 = pd.read_csv(PHASE4_SELECTIVE_METRICS, float_precision="round_trip")
    primary = phase4.loc[phase4["is_primary_policy"].astype(bool)].iloc[0]
    for key in (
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
    ):
        assert float(metrics[key]) == pytest.approx(float(primary[key]), rel=0.0, abs=1e-12)
    assert metrics["n_test_observations"] == 608
    assert metrics["n_test_groups"] == 578
    assert metrics["executed_calls"] == 350
    assert metrics["abstained_calls"] == 258
    assert metrics["executed_failures"] == 24
    assert metrics["correctly_executed_calls"] == 326
    assert metrics["execution_coverage"] == pytest.approx(350 / 608)
    assert metrics["empirical_joint_risk"] == pytest.approx(24 / 608)
    assert metrics["conditional_failure_rate"] == pytest.approx(24 / 350)
    assert metrics["groups_with_executed_calls"] == 334
    assert metrics["groups_with_executed_failures"] == 24

    summary = read_json(REPLAY_SUMMARY_JSON)
    for key, value in metrics.items():
        if key in summary["metrics"]:
            assert float(summary["metrics"][key]) == pytest.approx(
                float(value), rel=0.0, abs=1e-12
            )
    assert summary["phase4_metrics_verification"]["all_metrics_match"] is True
    assert all(summary["phase4_metrics_verification"]["metric_checks"].values())
    assert summary["phase4_metrics_verification"]["reference_path"] == (
        "results/phase4/test_selective_execution_metrics.csv"
    )


def test_04_replay_csv_supports_gate_spot_check() -> None:
    replay = _read_replay().set_index("sample_id")
    cohort = pd.read_csv(OFFICIAL_COHORT_CSV, low_memory=False).set_index("id")
    gate = RiskGate.from_artifacts()
    sample_ids = [
        "java_10",
        "java_13",
        "java_14",
        str(cohort.loc[cohort["schema_complexity"].isna()].index[0]),
    ]
    for sample_id in sample_ids:
        row = cohort.loc[sample_id]
        vector = {
            feature: (None if pd.isna(row[feature]) else row[feature])
            for feature in FEATURE_NAMES
        }
        result = gate.evaluate(vector)
        frozen = replay.loc[sample_id]
        assert result.raw_probability == pytest.approx(
            float(frozen["raw_probability"]), rel=0.0, abs=1e-12
        )
        assert result.calibrated_probability == pytest.approx(
            float(frozen["calibrated_probability"]), rel=0.0, abs=1e-12
        )
        assert result.decision == str(frozen["decision"])


def test_05_replay_runner_reproduces_summary_and_preserves_frozen_artifacts() -> None:
    before_hashes = verify_all_frozen_artifacts()
    summary = run_offline_replay()
    assert summary["status"] == "passed"
    assert summary["records_replayed"] == 608
    assert summary["decision_mismatch_count"] == 0
    assert summary["matches_phase4_decisions_exactly"] is True
    assert summary["preservation"]["unchanged"] is True
    assert summary["preservation"]["snapshot_before_count"] == summary["preservation"]["snapshot_after_count"]
    after_hashes = verify_all_frozen_artifacts()
    assert before_hashes["gate_inputs"]["model_sha256"] == after_hashes["gate_inputs"]["model_sha256"] == EXPECTED_MODEL_SHA256
    assert before_hashes["gate_inputs"]["calibrator_sha256"] == after_hashes["gate_inputs"]["calibrator_sha256"] == EXPECTED_CALIBRATOR_SHA256
    assert before_hashes["phase2_snapshot"]["unchanged"] is True
    assert before_hashes["phase3_manifest"]["all_manifest_artifacts_match"] is True
    assert before_hashes["phase4_manifest"]["all_manifest_artifacts_match"] is True
    replay = _read_replay()
    assert len(replay) == 608
    assert sum(replay["decision"] == "EXECUTE") == 350
    assert all(
        math.isclose(float(value), PRIMARY_LAMBDA, rel_tol=0.0, abs_tol=0.0)
        for value in replay["frozen_lambda"].to_numpy(dtype=float)
    )
