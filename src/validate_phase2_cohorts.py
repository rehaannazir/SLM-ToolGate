"""Read-only validation of the frozen Phase 2 AST modeling cohorts.

Run:
    py -3.13 src/validate_phase2_cohorts.py
    py -3.13 src/validate_phase2_cohorts.py --report results/phase2_cohort_validation.json

Writes only the validation summary JSON; cohort, source, manifest, and config
files are never modified.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from phase2_common import (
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
    FORBIDDEN_PREDICTORS,
    GUARD_LABEL_STATUS,
    GUARD_SUBSET_CSV,
    MASTER_CSV,
    OFFICIAL_COHORT_CSV,
    OFFICIAL_LABEL_STATUS,
    PARSER_INTEGRITY_FEATURES,
    SENSITIVITY_COHORT_CSV,
    SIMPLE_363,
    VALIDATION_JSON,
    assert_no_forbidden_predictors,
    read_csv_exact,
    sha256_file,
    validate_feature_configurations,
    validate_numeric_bounds,
)

KNOWN_SOURCE_HASHES = {
    "master": "46d460291bf7ed0a655a535ff453d88126003ecfe25add6e6764134b96969483",
    "candidate": "adee0eb906bad90b4f621141be523ef2ab13a4852de5671d6b519fb9e9049545",
    "crosswalk": "16cd3791157ae870d53e2a04f2b3075a79f21ab65dd2dfcc2ed19e7008d4d3c7",
}


def _check(
    check_id: str,
    name: str,
    passed: bool,
    details: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "check_id": check_id,
        "name": name,
        "passed": bool(passed),
        "details": details,
    }


def _load_cohorts() -> Dict[str, pd.DataFrame]:
    paths = {
        "official": OFFICIAL_COHORT_CSV,
        "sensitivity": SENSITIVITY_COHORT_CSV,
        "guard": GUARD_SUBSET_CSV,
    }
    for label, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(f"Required frozen cohort missing ({label}): {path}")
    return {key: read_csv_exact(path) for key, path in paths.items()}


def validate_all() -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # V01 - required files exist
    # ------------------------------------------------------------------
    required_paths = {
        "official_cohort": OFFICIAL_COHORT_CSV,
        "sensitivity_cohort": SENSITIVITY_COHORT_CSV,
        "guard_subset": GUARD_SUBSET_CSV,
        "feature_configurations_json": FEATURE_CONFIGS_JSON,
        "dataset_manifest_json": DATASET_MANIFEST_JSON,
    }
    missing_required = [
        label for label, path in required_paths.items() if not path.exists()
    ]
    checks.append(
        _check(
            "V01",
            "All frozen cohort, guard-subset, feature-config, and manifest artifacts exist",
            not missing_required,
            {
                "missing": missing_required,
                "paths": {
                    k: str(v.relative_to(Path.cwd())) if v.is_relative_to(Path.cwd()) else str(v)
                    for k, v in required_paths.items()
                },
            },
        )
    )

    cohorts = _load_cohorts()
    official = cohorts["official"]
    sensitivity = cohorts["sensitivity"]
    guard = cohorts["guard"]
    candidate = read_csv_exact(CANDIDATE_CSV)
    crosswalk = read_csv_exact(CROSSWALK_CSV)
    manifest = json.loads(DATASET_MANIFEST_JSON.read_text(encoding="utf-8"))
    config_json = json.loads(FEATURE_CONFIGS_JSON.read_text(encoding="utf-8"))

    # ------------------------------------------------------------------
    # V02 - immutable source hashes
    # ------------------------------------------------------------------
    source_hashes = {
        "master": sha256_file(MASTER_CSV),
        "candidate": sha256_file(CANDIDATE_CSV),
        "crosswalk": sha256_file(CROSSWALK_CSV),
    }
    source_ok = all(source_hashes[k] == v for k, v in KNOWN_SOURCE_HASHES.items())
    checks.append(
        _check(
            "V02",
            "Master, candidate, and crosswalk source hashes are unchanged",
            source_ok,
            {"expected": KNOWN_SOURCE_HASHES, "actual": source_hashes},
        )
    )

    # ------------------------------------------------------------------
    # V03 - row counts
    # ------------------------------------------------------------------
    row_counts = {
        "official": int(len(official)),
        "sensitivity": int(len(sensitivity)),
        "guard": int(len(guard)),
    }
    expected_rows = {k: EXPECTED_COUNTS[k]["rows"] for k in row_counts}
    checks.append(
        _check(
            "V03",
            "Cohort row counts match the frozen v1 contract",
            row_counts == expected_rows,
            {"expected": expected_rows, "actual": row_counts},
        )
    )

    # ------------------------------------------------------------------
    # V04 - label distributions
    # ------------------------------------------------------------------
    label_summary: Dict[str, Any] = {}
    label_ok = True
    for key, df in cohorts.items():
        y0 = int(df["y_loss"].eq("0").sum())
        y1 = int(df["y_loss"].eq("1").sum())
        other = sorted(set(df["y_loss"]) - {"0", "1"})
        expected = EXPECTED_COUNTS[key]
        label_summary[key] = {
            "rows": int(len(df)),
            "y_loss_0": y0,
            "y_loss_1": y1,
            "unexpected_y_values": other,
            "expected": {
                "y_loss_0": expected["y_loss_0"],
                "y_loss_1": expected["y_loss_1"],
            },
        }
        if (
            y0 != expected["y_loss_0"]
            or y1 != expected["y_loss_1"]
            or other
            or y0 + y1 != len(df)
        ):
            label_ok = False
    checks.append(
        _check(
            "V04",
            "Label distributions match expected y_loss counts in all cohorts",
            label_ok,
            label_summary,
        )
    )

    # ------------------------------------------------------------------
    # V05 - unique IDs and traceability to source crosswalk
    # ------------------------------------------------------------------
    cw_by_index = crosswalk.set_index("candidate_row_index", drop=False)
    id_details: Dict[str, Any] = {}
    id_ok = True
    for key, df in cohorts.items():
        ids_unique = bool(df["id"].is_unique)
        idx_as_str = df["candidate_row_index"].astype(str)
        idx_in_cw = bool(idx_as_str.isin(cw_by_index.index).all())
        mapped_ids = cw_by_index.loc[idx_as_str, "id"].astype(str).tolist() if idx_in_cw else []
        ids_match_crosswalk = mapped_ids == df["id"].astype(str).tolist()
        id_details[key] = {
            "unique_ids": ids_unique,
            "n_unique": int(df["id"].nunique()),
            "candidate_row_indices_in_crosswalk": idx_in_cw,
            "ids_match_crosswalk": ids_match_crosswalk,
        }
        if not (ids_unique and idx_in_cw and ids_match_crosswalk):
            id_ok = False
    id_details["official_sensitivity_id_overlap"] = int(
        len(set(official["id"]) & set(sensitivity["id"]))
    )
    id_details["official_sensitivity_label_status_merge_expected"] = True
    if set(official["id"]) & set(guard["id"]):
        id_ok = False
    checks.append(
        _check(
            "V05",
            "All cohort IDs are unique, align to crosswalk row indices, and are disjoint where required",
            id_ok,
            id_details,
        )
    )

    # ------------------------------------------------------------------
    # V06 - exclusion and guard-identification contract
    # ------------------------------------------------------------------
    guard_overlap_in_sens = int(sensitivity["is_integrity_guard"].eq("True").sum())
    guard_ids_expected = set(
        crosswalk.loc[
            crosswalk["label_status"].eq(GUARD_LABEL_STATUS), "id"
        ].astype(str)
    )
    guard_ids_expected.discard(SIMPLE_363)
    exclusion_details = {
        "simple_363_present": {
            "official": bool(SIMPLE_363 in set(official["id"])),
            "sensitivity": bool(SIMPLE_363 in set(sensitivity["id"])),
            "guard": bool(SIMPLE_363 in set(guard["id"])),
        },
        "guard_count": {
            "official": int(official["is_integrity_guard"].eq("True").sum()),
            "sensitivity": guard_overlap_in_sens,
            "guard": int(guard["is_integrity_guard"].eq("True").sum()),
        },
        "guard_ids_match_source": bool(set(guard["id"]) == guard_ids_expected),
        "official_label_statuses": sorted(official["label_status"].unique().tolist()),
        "sensitivity_label_statuses": sorted(sensitivity["label_status"].unique().tolist()),
        "guard_label_statuses": sorted(guard["label_status"].unique().tolist()),
        "evaluation_types": {
            key: sorted(df["evaluation_type"].unique().tolist())
            for key, df in cohorts.items()
        },
        "all_ids_ast_non_relevance": bool(
            set(official["id"]) | set(sensitivity["id"]) | set(guard["id"])
            <= set(crosswalk.loc[crosswalk["evaluation_type"].eq("AST"), "id"].astype(str))
        ),
        "guard_flag_consistent_with_label_status": bool(
            (
                official["is_integrity_guard"].eq("True")
                == official["label_status"].eq(GUARD_LABEL_STATUS)
            ).all()
            and (
                sensitivity["is_integrity_guard"].eq("True")
                == sensitivity["label_status"].eq(GUARD_LABEL_STATUS)
            ).all()
            and (
                guard["is_integrity_guard"].eq("True")
                == guard["label_status"].eq(GUARD_LABEL_STATUS)
            ).all()
        ),
    }
    exclusion_ok = (
        not any(exclusion_details["simple_363_present"].values())
        and exclusion_details["guard_count"]
        == {"official": 0, "sensitivity": 33, "guard": 33}
        and exclusion_details["guard_ids_match_source"]
        and exclusion_details["official_label_statuses"] == [OFFICIAL_LABEL_STATUS]
        and exclusion_details["sensitivity_label_statuses"]
        == sorted([GUARD_LABEL_STATUS, OFFICIAL_LABEL_STATUS])
        and exclusion_details["guard_label_statuses"] == [GUARD_LABEL_STATUS]
        and all(v == ["AST"] for v in exclusion_details["evaluation_types"].values())
        and exclusion_details["all_ids_ast_non_relevance"]
        and exclusion_details["guard_flag_consistent_with_label_status"]
    )
    checks.append(
        _check(
            "V06",
            "Exclusions and guard/official identification meet the frozen cohort contract",
            exclusion_ok,
            exclusion_details,
        )
    )

    # ------------------------------------------------------------------
    # V07 - exact schema and feature-column contract
    # ------------------------------------------------------------------
    schema_ok = all(list(df.columns) == COHORT_COLUMNS for df in cohorts.values())
    feature_columns_in_files = {
        key: [c for c in df.columns if c in set(FEATURE_CONFIG_C)] for key, df in cohorts.items()
    }
    unexpected_predictor_columns = {
        key: sorted(
            set(df.columns)
            - set(COHORT_COLUMNS)
        )
        for key, df in cohorts.items()
    }
    checks.append(
        _check(
            "V07",
            "Cohort schemas are exact and feature columns equal the approved 18-feature set",
            bool(
                schema_ok
                and all(
                    cols == FEATURE_CONFIG_C
                    for cols in feature_columns_in_files.values()
                )
                and not any(unexpected_predictor_columns.values())
            ),
            {
                "expected_columns": list(COHORT_COLUMNS),
                "expected_feature_columns": list(FEATURE_CONFIG_C),
                "schemas_match": {k: list(df.columns) == COHORT_COLUMNS for k, df in cohorts.items()},
                "feature_columns_by_cohort": feature_columns_in_files,
                "unexpected_columns": unexpected_predictor_columns,
            },
        )
    )

    # ------------------------------------------------------------------
    # V08 - feature configuration definitions and forbidden-predictor assertion
    # ------------------------------------------------------------------
    config_valid = validate_feature_configurations()
    config_json_ok = bool(
        config_json.get("configurations", {}).get("A", {}).get("features") == FEATURE_CONFIG_A
        and config_json.get("configurations", {}).get("B", {}).get("features") == FEATURE_CONFIG_B
        and config_json.get("configurations", {}).get("C", {}).get("features") == FEATURE_CONFIG_C
        and config_json.get("approved_cohort_feature_columns") == FEATURE_CONFIG_C
        and config_json.get("full_23_feature_set", {}).get("included_in_frozen_cohort_files") is False
        and config_json.get("full_23_feature_set", {}).get("status") == "diagnostic_only_never_deployable"
        and config_json.get("forbidden_predictors") == list(FORBIDDEN_PREDICTORS)
    )
    rejects_forbidden = 0
    for col in ["loss", "ground_truth_json", "raw_response", "id", "group_id_near_0.9", "status"]:
        try:
            assert_no_forbidden_predictors(FEATURE_CONFIG_C + [col], context="validation probe")
        except ValueError:
            rejects_forbidden += 1
    parser_overlap = sorted(set(FEATURE_CONFIG_C) & set(PARSER_INTEGRITY_FEATURES))
    full23_overlap = sorted(set(FEATURE_CONFIG_C) & set(config_json.get("full_23_feature_set", {}).get("features", [])))
    checks.append(
        _check(
            "V08",
            "Feature configurations A/B/C are exact, properly nested, and reject forbidden predictors",
            bool(
                config_valid["feature_configurations_valid"]
                and config_json_ok
                and rejects_forbidden == 6
                and not parser_overlap
                and len(full23_overlap) == 18
            ),
            {
                "config_validation": config_valid,
                "config_json_matches_definitions": config_json_ok,
                "forbidden_probe_rejections": rejects_forbidden,
                "parser_integrity_overlap_with_cohort_features": parser_overlap,
                "full_23_diagnostic_overlap_with_cohort_features": full23_overlap,
            },
        )
    )

    # ------------------------------------------------------------------
    # V09 - feature values and target labels unchanged from source candidate
    # ------------------------------------------------------------------
    feature_match_details: Dict[str, Any] = {}
    values_ok = True
    for key, df in cohorts.items():
        idx = df["candidate_row_index"].astype(int).tolist()
        mismatches = 0
        label_mismatches = 0
        for feature in FEATURE_CONFIG_C:
            src_values = candidate.loc[idx, feature].astype(str).tolist()
            if src_values != df[feature].astype(str).tolist():
                mismatches += 1
                values_ok = False
        if candidate.loc[idx, "y_loss"].astype(str).tolist() != df["y_loss"].astype(str).tolist():
            label_mismatches += 1
            values_ok = False
        feature_match_details[key] = {
            "features_checked": len(FEATURE_CONFIG_C),
            "feature_columns_with_mismatch": mismatches,
            "target_mismatches": label_mismatches,
        }
    checks.append(
        _check(
            "V09",
            "All feature values and target labels match the source candidate exactly (no silent alteration)",
            values_ok,
            {"initial_target_mismatch": label_mismatches, "cohorts": feature_match_details},
        )
    )

    # ------------------------------------------------------------------
    # V10 - missing values
    # ------------------------------------------------------------------
    missing_details: Dict[str, Any] = {}
    missing_ok = True
    for key, df in cohorts.items():
        missing_map = {
            feature: int((df[feature].astype(str).str.strip() == "").sum())
            for feature in FEATURE_CONFIG_C
        }
        nonzero = {k: v for k, v in missing_map.items() if v > 0}
        expected = EXPECTED_MISSING_COUNTS[key]
        if nonzero != expected:
            missing_ok = False
        # For official/sensitivity, the three structural missingness masks must align.
        mask_alignment: Dict[str, Any] = {}
        if key in {"official", "sensitivity"}:
            masks = {
                feature: df[feature].astype(str).str.strip().eq("")
                for feature in expected
            }
            if masks:
                reference = next(iter(masks.values()))
                mask_alignment = {
                    "same_rows_for_schema_complexity_argument_count_ratio_query_tool_cosine": all(
                        mask.equals(reference) for mask in masks.values()
                    ),
                    "n_rows_affected": int(reference.sum()),
                }
                if not mask_alignment[
                    "same_rows_for_schema_complexity_argument_count_ratio_query_tool_cosine"
                ]:
                    missing_ok = False
        missing_details[key] = {
            "expected_nonzero": expected,
            "actual_nonzero": nonzero,
            "total_missing_cells": int(sum(missing_map.values())),
            "allowed_missing_features_only": set(nonzero).issubset(
                {"schema_complexity", "argument_count_ratio", "query_tool_cosine"}
            ),
            "mask_alignment": mask_alignment,
        }
    checks.append(
        _check(
            "V10",
            "Missing values are preserved and match the expected structural missingness only",
            missing_ok,
            missing_details,
        )
    )

    # ------------------------------------------------------------------
    # V11 - numeric feature bounds and types
    # ------------------------------------------------------------------
    bounds_details: Dict[str, Any] = {}
    bounds_ok = True
    for key, df in cohorts.items():
        result = validate_numeric_bounds(df)
        bounds_details[key] = result
        if not result["passed"]:
            bounds_ok = False
    checks.append(
        _check(
            "V11",
            "All approved numeric features are finite and within semantic bounds (missing allowed)",
            bounds_ok,
            bounds_details,
        )
    )

    # ------------------------------------------------------------------
    # V12 - duplicate-group integrity and metadata consistency
    # ------------------------------------------------------------------
    group_details: Dict[str, Any] = {}
    group_ok = True
    for key, df in cohorts.items():
        not_missing_group = bool(
            df["group_id_near_0.9"].str.strip().ne("").all()
            and df["group_id_exact"].str.strip().ne("").all()
        )
        near_actual = df.groupby("group_id_near_0.9")["id"].transform("size").astype(int).astype(str)
        exact_actual = df.groupby("group_id_exact")["id"].transform("size").astype(int).astype(str)
        near_sizes_consistent = near_actual.tolist() == df["group_size_near_0.9"].tolist()
        exact_sizes_consistent = exact_actual.tolist() == df["group_size_exact"].tolist()
        near_group_counts = df.groupby("group_id_near_0.9").size().value_counts().sort_index().to_dict()
        exact_group_counts = df.groupby("group_id_exact").size().value_counts().sort_index().to_dict()
        source_near_match = (
            df["source_group_size_near_0.9"].tolist()
            == candidate.loc[df["candidate_row_index"].astype(int), "group_size_near_0.9"].astype(str).tolist()
        )
        source_exact_match = (
            df["source_group_size_exact"].tolist()
            == candidate.loc[df["candidate_row_index"].astype(int), "group_size_exact"].astype(str).tolist()
        )
        changed_near = sorted(
            df.loc[
                df["group_size_near_0.9"] != df["source_group_size_near_0.9"], "id"
            ].tolist()
        )
        changed_exact = sorted(
            df.loc[
                df["group_size_exact"] != df["source_group_size_exact"], "id"
            ].tolist()
        )
        expected_changed = ["multiple_185"] if key in {"official", "sensitivity"} else []
        group_counts = df["group_id_near_0.9"].nunique()
        expected_groups = EXPECTED_COUNTS[key]["near_groups"]
        guard_groups_are_pure = True
        if key == "sensitivity":
            per_group = df.groupby("group_id_near_0.9")["is_integrity_guard"].nunique()
            guard_groups_are_pure = bool((per_group == 1).all())
        group_details[key] = {
            "groups_not_missing": not_missing_group,
            "near_0.9_groups": int(group_counts),
            "expected_near_0.9_groups": int(expected_groups),
            "near_0.9_group_size_distribution": {
                str(k): int(v) for k, v in near_group_counts.items()
            },
            "exact_group_size_distribution": {
                str(k): int(v) for k, v in exact_group_counts.items()
            },
            "group_size_near_0.9_matches_counts": near_sizes_consistent,
            "group_size_exact_matches_counts": exact_sizes_consistent,
            "source_group_sizes_preserved": bool(source_near_match and source_exact_match),
            "rows_with_recomputed_group_size": {
                "near_0.9": changed_near,
                "exact": changed_exact,
            },
            "expected_recomputed_rows": expected_changed,
            "guard_and_official_not_mixed_in_group": guard_groups_are_pure,
        }
        if not (
            not_missing_group
            and near_sizes_consistent
            and exact_sizes_consistent
            and source_near_match
            and source_exact_match
            and changed_near == expected_changed
            and changed_exact == expected_changed
            and group_counts == expected_groups
            and guard_groups_are_pure
        ):
            group_ok = False
    checks.append(
        _check(
            "V12",
            "Duplicate-group metadata is consistent, complete, and guard/official groups are not mixed",
            group_ok,
            group_details,
        )
    )

    # ------------------------------------------------------------------
    # V13 - manifest and publication integrity; frozen split state
    # ------------------------------------------------------------------
    manifest_checks: Dict[str, Any] = {}
    manifest_ok = True
    file_map = {
        "official": OFFICIAL_COHORT_CSV,
        "sensitivity": SENSITIVITY_COHORT_CSV,
        "guard": GUARD_SUBSET_CSV,
    }
    for key, path in file_map.items():
        actual_sha = sha256_file(path)
        actual_rows = int(len(cohorts[key]))
        actual_cols = int(len(cohorts[key].columns))
        info = manifest.get("cohorts", {}).get(key, {})
        ok = bool(
            info.get("sha256") == actual_sha
            and info.get("rows") == actual_rows
            and info.get("columns") == actual_cols
        )
        manifest_checks[key] = {
            "sha256_matches": info.get("sha256") == actual_sha,
            "rows_match": info.get("rows") == actual_rows,
            "columns_match": info.get("columns") == actual_cols,
            "sha256": actual_sha,
        }
        manifest_ok = manifest_ok and ok
    config_sha = sha256_file(FEATURE_CONFIGS_JSON)
    manifest_config_sha = manifest.get("feature_configuration", {}).get("sha256")
    manifest_checks["feature_configuration_sha256_matches"] = (
        config_sha == manifest_config_sha
    )
    manifest_ok = manifest_ok and (config_sha == manifest_config_sha)
    # The frozen manifest preserves its pre-split historical status marker; the
    # locked split is a separate Phase 2 modeling artifact.
    manifest_checks["frozen_manifest_split_status"] = manifest.get("split_status")
    manifest_checks["frozen_manifest_split_status_preserved"] = (
        manifest.get("split_status") == "not_executed"
    )
    split_path = OFFICIAL_COHORT_CSV.parent / "phase2_official_ast_split_v1.csv"
    if split_path.exists():
        split_df = read_csv_exact(split_path)
        official_df = cohorts["official"]
        split_sha = sha256_file(split_path)
        expected_cols = ["id", "candidate_row_index", "group_id_near_0.9", "split"]
        schema_ok = list(split_df.columns) == expected_cols
        alignment_ok = bool(
            len(split_df) == len(official_df)
            and split_df["id"].tolist() == official_df["id"].tolist()
            and split_df["candidate_row_index"].tolist()
            == official_df["candidate_row_index"].tolist()
            and split_df["group_id_near_0.9"].tolist()
            == official_df["group_id_near_0.9"].tolist()
        )
        labels_ok = set(split_df["split"].unique()) == {"train", "validation", "test"}
        counts = split_df["split"].value_counts().to_dict()
        counts_ok = counts == {"train": 1215, "validation": 608, "test": 608}
        group_nunique = (
            pd.DataFrame(
                {
                    "group": official_df["group_id_near_0.9"].values,
                    "split": split_df["split"].values,
                }
            )
            .groupby("group")["split"]
            .nunique()
        )
        groups_separated = bool((group_nunique == 1).all())
        expected_split_sha = (
            "787086867b9ff8f9ae34cb68d6a6416472c63e5741cc48bffd3fc5a83ddd25a1"
        )
        split_ok = bool(
            schema_ok
            and alignment_ok
            and labels_ok
            and counts_ok
            and groups_separated
            and split_sha == expected_split_sha
        )
        manifest_checks["split_artifact"] = {
            "path": str(split_path),
            "sha256": split_sha,
            "expected_sha256": expected_split_sha,
            "rows": int(len(split_df)),
            "split_counts": counts,
            "schema_ok": schema_ok,
            "alignment_ok": alignment_ok,
            "labels_ok": labels_ok,
            "counts_ok": counts_ok,
            "groups_separated": groups_separated,
        }
        manifest_checks["split_artifact_valid"] = split_ok
        manifest_ok = manifest_ok and split_ok
    else:
        split_artifact_candidates = [
            OFFICIAL_COHORT_CSV.parent / "phase2_official_ast_split_v1.csv",
            OFFICIAL_COHORT_CSV.parent / "phase2_ast_guard_sensitivity_split_v1.csv",
            Path("results") / "phase2_split_manifest.json",
        ]
        existing_split_artifacts = [
            str(p) for p in split_artifact_candidates if p.exists()
        ]
        manifest_checks["no_persisted_final_split_artifact"] = (
            not existing_split_artifacts
        )
        manifest_checks["existing_split_artifacts"] = existing_split_artifacts
        manifest_ok = manifest_ok and not existing_split_artifacts
    checks.append(
        _check(
            "V13",
            "Manifest hashes/counts match files and split state is valid",
            manifest_ok,
            manifest_checks,
        )
    )

    return {
        "validation_version": "phase2_cohort_validation_v1",
        "scope": "Frozen Phase 2 official AST and guard sensitivity cohorts (read-only source validation)",
        "passed": all(c["passed"] for c in checks),
        "n_checks": len(checks),
        "n_passed": sum(1 for c in checks if c["passed"]),
        "n_failed": sum(1 for c in checks if not c["passed"]),
        "checks": checks,
        "source_hashes": source_hashes,
        "output_hashes": {
            "official": sha256_file(OFFICIAL_COHORT_CSV),
            "sensitivity": sha256_file(SENSITIVITY_COHORT_CSV),
            "guard": sha256_file(GUARD_SUBSET_CSV),
            "feature_configurations": config_sha,
            "dataset_manifest": sha256_file(DATASET_MANIFEST_JSON),
        },
    }


def print_summary(result: Dict[str, Any]) -> None:
    print(
        f"Phase 2 cohort validation: {'PASS' if result['passed'] else 'FAIL'} "
        f"({result['n_passed']}/{result['n_checks']} checks passed)"
    )
    for check in result["checks"]:
        print(
            f"  [{'PASS' if check['passed'] else 'FAIL'}] "
            f"{check['check_id']} - {check['name']}"
        )
        if not check["passed"]:
            print(f"         details: {json.dumps(check['details'], ensure_ascii=False)}")


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate frozen Phase 2 cohorts (read-only).")
    parser.add_argument("--report", type=Path, default=VALIDATION_JSON)
    parser.add_argument("--no-report", action="store_true")
    args = parser.parse_args(argv)
    result = validate_all()
    print_summary(result)
    if not args.no_report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"Wrote validation report: {args.report}")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
