"""Tests for frozen Phase 2 AST cohorts, feature configs, and split preparation."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from audit_common import (  # noqa: E402
    FEATURE_COLUMNS,
    PARSER_INTEGRITY_FEATURES,
    REDUCED_FEATURE_COLUMNS,
)
from build_phase2_cohorts import (  # noqa: E402
    build_cohort_frames,
    write_phase2_artifacts,
)
from phase2_common import (  # noqa: E402
    CANDIDATE_CSV,
    COHORT_COLUMNS,
    CROSSWALK_CSV,
    DATASET_MANIFEST_JSON,
    EXPECTED_COUNTS,
    EXPECTED_MISSING_COUNTS,
    FEATURE_BOUNDS,
    FEATURE_CONFIG_A,
    FEATURE_CONFIG_B,
    FEATURE_CONFIG_C,
    FEATURE_CONFIGS,
    FEATURE_CONFIGS_JSON,
    FORBIDDEN_PREDICTOR_CATEGORIES,
    FORBIDDEN_PREDICTORS,
    GUARD_LABEL_STATUS,
    GUARD_SUBSET_CSV,
    MASTER_CSV,
    OFFICIAL_COHORT_CSV,
    OFFICIAL_LABEL_STATUS,
    SENSITIVITY_COHORT_CSV,
    SIMPLE_363,
    VALIDATION_JSON,
    assert_no_forbidden_predictors,
    feature_configuration_payload,
    read_csv_exact,
    sha256_file,
    validate_feature_configurations,
    validate_numeric_bounds,
)
from prepare_phase2_grouped_split import (  # noqa: E402
    GROUP_COLUMN,
    PROPOSED_RATIOS,
    RANDOM_STATE,
    SPLIT_NAMES,
    assign_grouped_splits,
    check_input_contract,
    execute_split,
    preview_split,
    validate_split_assignment,
)
from validate_phase2_cohorts import validate_all  # noqa: E402

KNOWN_HASHES = {
    "master": "46d460291bf7ed0a655a535ff453d88126003ecfe25add6e6764134b96969483",
    "candidate": "adee0eb906bad90b4f621141be523ef2ab13a4852de5671d6b519fb9e9049545",
    "crosswalk": "16cd3791157ae870d53e2a04f2b3075a79f21ab65dd2dfcc2ed19e7008d4d3c7",
}
EXPECTED_SHA = {
    "official": "8c9a838c3c285e4ce9ff858ceb1e52536a172e09a4b4cd3eb0c9c17a0fb86abd",
    "sensitivity": "020e9777400549f64144dc351a504fa035af4494ab578787d89e5001379fc6dc",
    "guard": "bce22b5a7bfbc781d169347de4f6316fefece2527345e2e789071b22eb99e67c",
}
REPORTS = ROOT / "reports" / "audits"


@pytest.fixture(scope="module")
def frozen():
    return {
        "official": read_csv_exact(OFFICIAL_COHORT_CSV),
        "sensitivity": read_csv_exact(SENSITIVITY_COHORT_CSV),
        "guard": read_csv_exact(GUARD_SUBSET_CSV),
    }


def test_feature_configurations_exact_and_nested():
    assert FEATURE_CONFIG_A == [
        "mean_log_prob",
        "min_token_prob",
        "mean_entropy",
        "max_entropy",
        "mean_margin",
        "name_mean_log_prob",
        "args_mean_log_prob",
    ]
    assert len(FEATURE_CONFIG_A) == 7
    assert len(FEATURE_CONFIG_B) == 12
    assert len(FEATURE_CONFIG_C) == 18
    assert FEATURE_CONFIG_C == list(REDUCED_FEATURE_COLUMNS)
    assert set(FEATURE_CONFIG_A).issubset(FEATURE_CONFIG_B)
    assert set(FEATURE_CONFIG_B).issubset(FEATURE_CONFIG_C)
    assert not set(FEATURE_CONFIG_C) & set(PARSER_INTEGRITY_FEATURES)
    result = validate_feature_configurations()
    assert result["feature_configurations_valid"] is True
    assert result["sizes"] == {"A": 7, "B": 12, "C": 18}

    payload = feature_configuration_payload()
    assert payload["configurations"]["A"]["features"] == FEATURE_CONFIG_A
    assert payload["configurations"]["B"]["features"] == FEATURE_CONFIG_B
    assert payload["configurations"]["C"]["features"] == FEATURE_CONFIG_C
    assert payload["full_23_feature_set"]["status"] == "diagnostic_only_never_deployable"
    assert payload["full_23_feature_set"]["included_in_frozen_cohort_files"] is False
    assert payload["full_23_feature_set"]["features"] == list(FEATURE_COLUMNS)
    assert len(FEATURE_COLUMNS) == 23


def test_forbidden_predictor_assertion_rejects_each_category():
    for category, names in FORBIDDEN_PREDICTOR_CATEGORIES.items():
        assert names, category
        for name in names:
            assert name in FORBIDDEN_PREDICTORS
            with pytest.raises(ValueError):
                assert_no_forbidden_predictors(FEATURE_CONFIG_C + [name], context=category)
    with pytest.raises(ValueError, match="duplicate"):
        assert_no_forbidden_predictors(["mean_log_prob", "mean_log_prob"])
    with pytest.raises(TypeError):
        assert_no_forbidden_predictors("mean_log_prob")  # type: ignore[arg-type]
    assert_no_forbidden_predictors(FEATURE_CONFIG_A)
    assert_no_forbidden_predictors(FEATURE_CONFIG_B)
    assert_no_forbidden_predictors(FEATURE_CONFIG_C)
    assert len(FORBIDDEN_PREDICTORS) >= 31


def test_frozen_files_hashes_manifest_and_source_immutability():
    assert sha256_file(MASTER_CSV) == KNOWN_HASHES["master"]
    assert sha256_file(CANDIDATE_CSV) == KNOWN_HASHES["candidate"]
    assert sha256_file(CROSSWALK_CSV) == KNOWN_HASHES["crosswalk"]
    manifest = json.loads(DATASET_MANIFEST_JSON.read_text(encoding="utf-8"))
    assert manifest["split_status"] == "not_executed"
    for key, path in {
        "official": OFFICIAL_COHORT_CSV,
        "sensitivity": SENSITIVITY_COHORT_CSV,
        "guard": GUARD_SUBSET_CSV,
    }.items():
        assert path.exists()
        assert sha256_file(path) == EXPECTED_SHA[key]
        assert manifest["cohorts"][key]["sha256"] == EXPECTED_SHA[key]
        assert manifest["cohorts"][key]["columns"] == len(COHORT_COLUMNS) == 32
    config_payload = json.loads(FEATURE_CONFIGS_JSON.read_text(encoding="utf-8"))
    assert config_payload == feature_configuration_payload()


def test_cohort_counts_labels_and_exclusions(frozen):
    official = frozen["official"]
    sensitivity = frozen["sensitivity"]
    guard = frozen["guard"]
    assert (len(official), len(sensitivity), len(guard)) == (2431, 2464, 33)
    assert official["y_loss"].value_counts().to_dict() == {"0": 1838, "1": 593}
    assert sensitivity["y_loss"].value_counts().to_dict() == {"0": 1838, "1": 626}
    assert guard["y_loss"].value_counts().to_dict() == {"1": 33}
    for key, df in frozen.items():
        assert df["id"].is_unique
        assert SIMPLE_363 not in set(df["id"])
        assert not df["evaluation_type"].eq("RELEVANCE").any()
        assert df["evaluation_type"].eq("AST").all()
        assert df["group_id_near_0.9"].str.strip().ne("").all()
        assert df["group_id_exact"].str.strip().ne("").all()
    assert official["is_integrity_guard"].eq("True").sum() == 0
    assert official["label_status"].eq(OFFICIAL_LABEL_STATUS).all()
    assert sensitivity["is_integrity_guard"].eq("True").sum() == 33
    assert guard["is_integrity_guard"].eq("True").sum() == 33
    assert guard["label_status"].eq(GUARD_LABEL_STATUS).all()
    assert not set(official["id"]) & set(guard["id"])
    # guard flag explicitly distinguishes official vs guard rows in sensitivity
    assert set(sensitivity["is_integrity_guard"]) == {"False", "True"}
    guard_ids = set(guard["id"])
    assert set(sensitivity.loc[sensitivity["is_integrity_guard"] == "True", "id"]) == guard_ids
    assert set(sensitivity.loc[sensitivity["is_integrity_guard"] == "False", "id"]) == set(
        official["id"]
    )
    # No mixed official/guard groups
    mixed = sensitivity.groupby("group_id_near_0.9")["is_integrity_guard"].nunique()
    assert (mixed == 1).all()


def test_feature_values_missingness_bounds_and_target_unchanged(frozen):
    candidate = read_csv_exact(CANDIDATE_CSV)
    for key, df in frozen.items():
        assert list(df.columns) == COHORT_COLUMNS
        idx = df["candidate_row_index"].astype(int).tolist()
        assert df["y_loss"].tolist() == candidate.loc[idx, "y_loss"].tolist()
        for feature in FEATURE_CONFIG_C:
            assert df[feature].tolist() == candidate.loc[idx, feature].tolist()
        missing = {
            feature: int(df[feature].str.strip().eq("").sum())
            for feature in FEATURE_CONFIG_C
        }
        nonzero = {k: v for k, v in missing.items() if v > 0}
        assert nonzero == EXPECTED_MISSING_COUNTS[key]
        assert validate_numeric_bounds(df)["passed"] is True
        for feature in FEATURE_CONFIG_C:
            assert feature in FEATURE_BOUNDS
    # structural missingness is identical row mask across the three features
    official = frozen["official"]
    masks = [
        official[f].str.strip().eq("")
        for f in ("schema_complexity", "argument_count_ratio", "query_tool_cosine")
    ]
    assert masks[0].sum() == 6
    assert masks[0].equals(masks[1]) and masks[0].equals(masks[2])


def test_numeric_bound_validator_detects_violation(frozen):
    df = frozen["official"].head(10).copy()
    df.loc[df.index[0], "min_token_prob"] = "1.5"
    result = validate_numeric_bounds(df)
    assert result["passed"] is False
    assert any(f["feature"] == "min_token_prob" for f in result["failures"])


def test_group_integrity_metadata_and_recomputed_sizes(frozen):
    candidate = read_csv_exact(CANDIDATE_CSV)
    assert frozen["official"]["group_id_near_0.9"].nunique() == 2296
    assert frozen["sensitivity"]["group_id_near_0.9"].nunique() == 2329
    assert frozen["guard"]["group_id_near_0.9"].nunique() == 33
    for key, df in frozen.items():
        near = df.groupby("group_id_near_0.9")["id"].transform("size").astype(str)
        exact = df.groupby("group_id_exact")["id"].transform("size").astype(str)
        assert near.tolist() == df["group_size_near_0.9"].tolist()
        assert exact.tolist() == df["group_size_exact"].tolist()
        src_near = candidate.loc[df["candidate_row_index"].astype(int), "group_size_near_0.9"]
        src_exact = candidate.loc[df["candidate_row_index"].astype(int), "group_size_exact"]
        assert df["source_group_size_near_0.9"].tolist() == src_near.astype(str).tolist()
        assert df["source_group_size_exact"].tolist() == src_exact.astype(str).tolist()
        changed_near = sorted(df.loc[df["group_size_near_0.9"] != df["source_group_size_near_0.9"], "id"])
        changed_exact = sorted(df.loc[df["group_size_exact"] != df["source_group_size_exact"], "id"])
        expected = ["multiple_185"] if key in {"official", "sensitivity"} else []
        assert changed_near == expected
        assert changed_exact == expected


def test_build_reproducible_and_refuses_overwrite(tmp_path):
    frames = build_cohort_frames()
    for key in ("official", "sensitivity", "guard"):
        assert len(frames[key]) == EXPECTED_COUNTS[key]["rows"]
    out_dir = tmp_path / "cohorts"
    manifest = write_phase2_artifacts(
        output_dir=out_dir,
        config_path=tmp_path / "feature_configs.json",
        manifest_path=tmp_path / "manifest.json",
        candidate_csv=CANDIDATE_CSV,
        crosswalk_csv=CROSSWALK_CSV,
    )
    for key, path in {
        "official": out_dir / OFFICIAL_COHORT_CSV.name,
        "sensitivity": out_dir / SENSITIVITY_COHORT_CSV.name,
        "guard": out_dir / GUARD_SUBSET_CSV.name,
    }.items():
        assert sha256_file(path) == EXPECTED_SHA[key]
        assert manifest["cohorts"][key]["sha256"] == EXPECTED_SHA[key]
    assert sha256_file(tmp_path / "feature_configs.json") == sha256_file(FEATURE_CONFIGS_JSON)
    with pytest.raises(FileExistsError):
        write_phase2_artifacts(
            output_dir=out_dir,
            config_path=tmp_path / "feature_configs.json",
            manifest_path=tmp_path / "manifest.json",
            candidate_csv=CANDIDATE_CSV,
            crosswalk_csv=CROSSWALK_CSV,
        )


def test_validation_engine_passes_and_report_matches():
    result = validate_all()
    assert result["passed"] is True
    assert result["n_checks"] == 13
    assert result["n_passed"] == 13
    assert result["n_failed"] == 0
    persisted = json.loads(VALIDATION_JSON.read_text(encoding="utf-8"))
    assert persisted["passed"] is True
    assert persisted["n_checks"] == 13
    assert persisted["source_hashes"] == KNOWN_HASHES


def _synthetic_group_frame(n_groups: int = 60) -> pd.DataFrame:
    rows = []
    for g in range(n_groups):
        size = 1 + (g % 3)
        for k in range(size):
            rows.append(
                {
                    "id": f"row_{g}_{k}",
                    "candidate_row_index": len(rows),
                    "group_id_near_0.9": f"grp_{g:03d}",
                }
            )
    return pd.DataFrame(rows)


def test_grouped_split_assignment_reproducible_and_group_safe():
    frame = _synthetic_group_frame()
    a = assign_grouped_splits(frame, random_state=RANDOM_STATE)
    b = assign_grouped_splits(frame, random_state=RANDOM_STATE)
    assert a.equals(b)
    assert set(a.unique()) == set(SPLIT_NAMES)
    summary = validate_split_assignment(frame, a)
    assert summary["groups_crossing_splits"] == 0
    assert summary["n_rows"] == len(frame)
    assert summary["splits"]["train"]["rows"] > summary["splits"]["validation"]["rows"]
    assert summary["splits"]["validation"]["rows"] > 0
    assert summary["splits"]["test"]["rows"] > 0
    assert 0.40 <= summary["splits"]["train"]["fraction"] <= 0.60
    assert 0.15 <= summary["splits"]["validation"]["fraction"] <= 0.35
    assert 0.15 <= summary["splits"]["test"]["fraction"] <= 0.35
    other = assign_grouped_splits(frame, random_state=RANDOM_STATE + 1)
    assert not a.equals(other)
    # Ratios ignored if invalid
    with pytest.raises(ValueError):
        assign_grouped_splits(frame, ratios=(0.6, 0.3, 0.3))
    with pytest.raises(ValueError):
        assign_grouped_splits(frame, ratios=(0.5, 0.25))
    with pytest.raises(KeyError):
        assign_grouped_splits(frame, group_col="missing_group")
    tiny = pd.DataFrame({"id": ["a", "b"], "group_id_near_0.9": ["x", "y"]})
    with pytest.raises(ValueError):
        assign_grouped_splits(tiny)


def test_split_check_mode_and_synthetic_execute(tmp_path):
    contract = check_input_contract()
    assert contract["rows"] == 2431
    assert contract["groups"] == 2296
    assert contract["grouping_column"] == GROUP_COLUMN
    assert contract["proposed_ratios"] == {
        "train": 0.5,
        "validation": 0.25,
        "test": 0.25,
    }
    assert contract["random_state"] == 42
    assert contract["split_executed"] is False
    assert contract["split_artifacts_written"] == []
    canonical_split = ROOT / "data" / "processed" / "phase2_official_ast_split_v1.csv"
    assert canonical_split.exists()
    canonical_sha_before = sha256_file(canonical_split)

    synth_csv = tmp_path / "synthetic_cohort.csv"
    _synthetic_group_frame().to_csv(synth_csv, index=False)
    preview = preview_split(synth_csv)
    assert preview["preview_only_not_persisted"] is True
    assert preview["split_summary"]["groups_crossing_splits"] == 0
    out = tmp_path / "split.csv"
    assert not out.exists()
    executed = execute_split(synth_csv, out)
    assert out.exists()
    assert executed["split_executed"] is True
    written = pd.read_csv(out)
    assert set(written.columns) == {
        "id",
        "candidate_row_index",
        "group_id_near_0.9",
        "split",
    }
    # Re-execution refuses to overwrite
    with pytest.raises(FileExistsError):
        execute_split(synth_csv, out)
    # Canonical locked split was not altered by check/preview/synthetic exercise
    assert sha256_file(canonical_split) == canonical_sha_before


def test_phase2_reports_exist_with_required_statements():
    required_files = [
        REPORTS / "PHASE2_DATASET_FREEZE_REPORT.md",
        REPORTS / "FEATURE_CONFIGURATIONS.md",
        REPORTS / "DATASET_VALIDATION_REPORT.md",
    ]
    for path in required_files:
        assert path.exists(), f"missing report: {path}"
    freeze = required_files[0].read_text(encoding="utf-8")
    configs = required_files[1].read_text(encoding="utf-8")
    validation = required_files[2].read_text(encoding="utf-8")
    for text in (freeze, validation):
        assert "2,431" in text and "2,464" in text and "33" in text
        assert "simple_363" in text
        assert "RELEVANCE" in text
        assert "not executed" in text.lower() or "not_executed" in text.lower()
    assert "7" in configs and "12" in configs and "18" in configs
    assert "mean_log_prob" in configs
    assert "diagnostic" in configs.lower() and "23" in configs
    for category in FORBIDDEN_PREDICTOR_CATEGORIES:
        assert category in configs
