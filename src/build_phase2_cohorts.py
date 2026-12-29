"""Build the immutable Phase 2 AST modeling cohorts and feature configuration.

Run once to create versioned artifacts:
    py -3.13 src/build_phase2_cohorts.py

The script refuses to overwrite existing target artifacts. It never edits the
master dataset, the Phase 1 candidate/crosswalk, or any source labels/features.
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
    FEATURE_CONFIGS_JSON,
    FEATURE_CONFIG_C,
    FEATURE_CONFIGS,
    FORBIDDEN_PREDICTORS,
    GUARD_LABEL_STATUS,
    GUARD_SUBSET_CSV,
    MASTER_CSV,
    OFFICIAL_COHORT_CSV,
    OFFICIAL_LABEL_STATUS,
    SENSITIVITY_COHORT_CSV,
    SIMPLE_363,
    assert_no_forbidden_predictors,
    feature_configuration_payload,
    read_csv_exact,
    sha256_file,
    validate_feature_configurations,
)


def _load_sources(candidate_csv: Path, crosswalk_csv: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not candidate_csv.exists():
        raise FileNotFoundError(f"Required candidate dataset missing: {candidate_csv}")
    if not crosswalk_csv.exists():
        raise FileNotFoundError(f"Required candidate crosswalk missing: {crosswalk_csv}")
    candidate = read_csv_exact(candidate_csv)
    crosswalk = read_csv_exact(crosswalk_csv)
    if len(candidate) != len(crosswalk):
        raise ValueError(
            f"Candidate/crosswalk row mismatch: {len(candidate)} vs {len(crosswalk)}"
        )
    if crosswalk["candidate_row_index"].tolist() != [str(i) for i in range(len(candidate))]:
        raise ValueError("Crosswalk candidate_row_index does not align 1:1 with candidate rows")
    return candidate, crosswalk


def _build_frame(
    candidate: pd.DataFrame,
    crosswalk: pd.DataFrame,
    mask: pd.Series,
) -> pd.DataFrame:
    idx = crosswalk.index[mask]
    out = pd.DataFrame()
    out["id"] = crosswalk.loc[idx, "id"].values
    out["candidate_row_index"] = crosswalk.loc[idx, "candidate_row_index"].astype(int).values
    out["evaluation_type"] = crosswalk.loc[idx, "evaluation_type"].values
    out["label_status"] = crosswalk.loc[idx, "label_status"].values
    out["is_integrity_guard"] = crosswalk.loc[idx, "is_integrity_guard"].values

    for feature in FEATURE_CONFIG_C:
        out[feature] = candidate.loc[idx, feature].values

    out["y_loss"] = candidate.loc[idx, "y_loss"].values
    out["category_short"] = candidate.loc[idx, "category_short"].values
    out["group_id"] = candidate.loc[idx, "group_id"].values
    out["group_id_exact"] = candidate.loc[idx, "group_id_exact"].values
    out["group_id_near_0.9"] = candidate.loc[idx, "group_id_near_0.9"].values
    out["source_group_size_exact"] = candidate.loc[idx, "group_size_exact"].values
    out["source_group_size_near_0.9"] = candidate.loc[idx, "group_size_near_0.9"].values

    # Recompute cohort-relative group sizes. Only `multiple_185` changes:
    # its exact/near-0.9 group shrank from 2 to 1 after excluding simple_363.
    out["group_size_exact"] = (
        out.groupby("group_id_exact")["id"].transform("size").astype(int).astype(str).values
    )
    out["group_size_near_0.9"] = (
        out.groupby("group_id_near_0.9")["id"].transform("size")
        .astype(int)
        .astype(str)
        .values
    )
    out = out[COHORT_COLUMNS].reset_index(drop=True)

    # No feature value may be altered while selecting/serialising rows.
    for feature in FEATURE_CONFIG_C:
        expected = candidate.loc[idx, feature].values
        actual = out[feature].values
        if list(expected) != list(actual):
            raise AssertionError(f"Feature values changed during cohort build: {feature}")
    return out


def build_cohort_frames(
    candidate_csv: Path = CANDIDATE_CSV,
    crosswalk_csv: Path = CROSSWALK_CSV,
) -> Dict[str, pd.DataFrame]:
    """Return official, sensitivity, and guard-only cohort frames."""
    validate_feature_configurations()
    assert_no_forbidden_predictors(FEATURE_CONFIG_C, context="approved cohort features")
    candidate, crosswalk = _load_sources(candidate_csv, crosswalk_csv)
    if "id" not in crosswalk.columns or not crosswalk["id"].is_unique:
        raise ValueError("Candidate crosswalk IDs must be present and unique")

    official_mask = (
        crosswalk["label_status"].eq(OFFICIAL_LABEL_STATUS)
        & crosswalk["is_integrity_guard"].eq("False")
        & crosswalk["evaluation_type"].eq("AST")
        & crosswalk["id"].ne(SIMPLE_363)
    )
    guard_mask = (
        crosswalk["label_status"].eq(GUARD_LABEL_STATUS)
        & crosswalk["is_integrity_guard"].eq("True")
        & crosswalk["evaluation_type"].eq("AST")
        & crosswalk["id"].ne(SIMPLE_363)
    )
    sensitivity_mask = official_mask | guard_mask

    frames = {
        "official": _build_frame(candidate, crosswalk, official_mask),
        "sensitivity": _build_frame(candidate, crosswalk, sensitivity_mask),
        "guard": _build_frame(candidate, crosswalk, guard_mask),
    }

    # Fast contract checks before any file write.
    for key, expected_key in [
        ("official", "official"),
        ("sensitivity", "sensitivity"),
        ("guard", "guard"),
    ]:
        df = frames[key]
        exp = EXPECTED_COUNTS[expected_key]
        if len(df) != exp["rows"]:
            raise ValueError(f"{key} row count {len(df)} != expected {exp['rows']}")
        y0 = int(df["y_loss"].eq("0").sum())
        y1 = int(df["y_loss"].eq("1").sum())
        if y0 != exp["y_loss_0"] or y1 != exp["y_loss_1"]:
            raise ValueError(
                f"{key} label distribution ({y0}, {y1}) != expected "
                f"({exp['y_loss_0']}, {exp['y_loss_1']})"
            )
        if int(df["is_integrity_guard"].eq("True").sum()) != exp["guards"]:
            raise ValueError(f"{key} guard count mismatch")
        if df["id"].duplicated().any():
            raise ValueError(f"{key} contains duplicate IDs")
        if SIMPLE_363 in set(df["id"]):
            raise ValueError(f"{key} contains excluded unresolved record {SIMPLE_363}")
        if not df["evaluation_type"].eq("AST").all():
            raise ValueError(f"{key} contains non-AST records")
        if list(df.columns) != COHORT_COLUMNS:
            raise ValueError(f"{key} schema does not match COHORT_COLUMNS")

    return frames


def _write_text_new(path: Path, text: str) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_csv_new(path: Path, df: pd.DataFrame) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")


def _manifest_payload(
    frames: Dict[str, pd.DataFrame],
    targets: Dict[str, Path],
    config_path: Path,
    candidate_csv: Path,
    crosswalk_csv: Path,
) -> Dict[str, Any]:
    def file_info(path: Path) -> Dict[str, Any]:
        return {
            "path": str(path.relative_to(Path.cwd())) if path.is_relative_to(Path.cwd()) else str(path),
            "size_bytes": int(path.stat().st_size),
            "sha256": sha256_file(path),
            "rows": int(len(pd.read_csv(path, dtype=str, keep_default_na=False, low_memory=False))),
            "columns": int(len(pd.read_csv(path, nrows=1).columns)),
        }

    return {
        "schema_version": "phase2_dataset_manifest_v1",
        "dataset_version": "phase2_v1",
        "purpose": "Immutable Phase 2 AST tool-call failure-risk modeling cohorts",
        "target": "y_loss",
        "grouping_key": "group_id_near_0.9",
        "source_files": {
            "master_csv": {
                "path": str(MASTER_CSV.relative_to(Path.cwd())) if MASTER_CSV.is_relative_to(Path.cwd()) else str(MASTER_CSV),
                "sha256": sha256_file(MASTER_CSV),
            },
            "candidate_csv": {
                "path": str(candidate_csv.relative_to(Path.cwd())) if candidate_csv.is_relative_to(Path.cwd()) else str(candidate_csv),
                "sha256": sha256_file(candidate_csv),
            },
            "crosswalk_csv": {
                "path": str(crosswalk_csv.relative_to(Path.cwd())) if crosswalk_csv.is_relative_to(Path.cwd()) else str(crosswalk_csv),
                "sha256": sha256_file(crosswalk_csv),
            },
        },
        "exclusions": {
            "source_candidate_rows": 2465,
            "excluded_integrity_guard_rows_from_primary": 33,
            "excluded_unresolved_simple_363_from_both_cohorts": 1,
            "relevance_rows_in_source_candidate": 0,
            "official_cohort_rows": 2431,
            "sensitivity_cohort_rows": 2464,
            "guard_only_rows": 33,
            "notes": [
                "The existing candidate already excludes all non-AST rows (including RELEVANCE) and syntax-invalid AST rows.",
                "The primary official-AST cohort excludes all integrity-guard rows and unresolved simple_363.",
                "The sensitivity cohort retains official AST plus the 33 guard rows and excludes simple_363.",
                "No labels or feature values were changed; unresolved rows were excluded, not relabelled.",
            ],
        },
        "feature_configuration": {
            "path": str(config_path.relative_to(Path.cwd())) if config_path.is_relative_to(Path.cwd()) else str(config_path),
            "sha256": sha256_file(config_path),
            "configs": {key: len(value) for key, value in FEATURE_CONFIGS.items()},
            "cohort_feature_columns": list(FEATURE_CONFIG_C),
            "full_23_feature_status": "diagnostic_only_never_deployable",
        },
        "cohorts": {
            "official": {
                **file_info(targets["official"]),
                "rows": int(len(frames["official"])),
                "y_loss_0": int(frames["official"]["y_loss"].eq("0").sum()),
                "y_loss_1": int(frames["official"]["y_loss"].eq("1").sum()),
                "guard_rows": int(frames["official"]["is_integrity_guard"].eq("True").sum()),
                "near_0.9_groups": int(frames["official"]["group_id_near_0.9"].nunique()),
                "near_0.9_group_size_distribution": {
                    str(k): int(v)
                    for k, v in frames["official"]
                    .groupby("group_id_near_0.9")
                    .size()
                    .value_counts()
                    .sort_index()
                    .items()
                },
            },
            "sensitivity": {
                **file_info(targets["sensitivity"]),
                "rows": int(len(frames["sensitivity"])),
                "y_loss_0": int(frames["sensitivity"]["y_loss"].eq("0").sum()),
                "y_loss_1": int(frames["sensitivity"]["y_loss"].eq("1").sum()),
                "guard_rows": int(frames["sensitivity"]["is_integrity_guard"].eq("True").sum()),
                "near_0.9_groups": int(frames["sensitivity"]["group_id_near_0.9"].nunique()),
                "near_0.9_group_size_distribution": {
                    str(k): int(v)
                    for k, v in frames["sensitivity"]
                    .groupby("group_id_near_0.9")
                    .size()
                    .value_counts()
                    .sort_index()
                    .items()
                },
            },
            "guard": {
                **file_info(targets["guard"]),
                "rows": int(len(frames["guard"])),
                "y_loss_0": int(frames["guard"]["y_loss"].eq("0").sum()),
                "y_loss_1": int(frames["guard"]["y_loss"].eq("1").sum()),
                "guard_rows": int(frames["guard"]["is_integrity_guard"].eq("True").sum()),
                "near_0.9_groups": int(frames["guard"]["group_id_near_0.9"].nunique()),
                "note": "Guard records are whole-response/trajectory integrity failures, not official AST checker failures.",
            },
        },
        "forbidden_predictors_count": len(FORBIDDEN_PREDICTORS),
        "split_status": "not_executed",
    }


def write_phase2_artifacts(
    output_dir: Path = OFFICIAL_COHORT_CSV.parent,
    config_path: Path = FEATURE_CONFIGS_JSON,
    manifest_path: Path = DATASET_MANIFEST_JSON,
    candidate_csv: Path = CANDIDATE_CSV,
    crosswalk_csv: Path = CROSSWALK_CSV,
) -> Dict[str, Any]:
    frames = build_cohort_frames(candidate_csv, crosswalk_csv)
    targets = {
        "official": output_dir / OFFICIAL_COHORT_CSV.name,
        "sensitivity": output_dir / SENSITIVITY_COHORT_CSV.name,
        "guard": output_dir / GUARD_SUBSET_CSV.name,
    }
    # Check all destinations before writing anything.
    for path in [*targets.values(), config_path, manifest_path]:
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing artifact: {path}")

    payload = feature_configuration_payload()
    config_text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    _write_text_new(config_path, config_text)
    for key in ["official", "sensitivity", "guard"]:
        _write_csv_new(targets[key], frames[key])

    manifest = _manifest_payload(
        frames, targets, config_path, candidate_csv, crosswalk_csv
    )
    _write_text_new(manifest_path, json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return manifest


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build frozen Phase 2 modeling cohorts (v1).")
    parser.add_argument("--candidate", type=Path, default=CANDIDATE_CSV)
    parser.add_argument("--crosswalk", type=Path, default=CROSSWALK_CSV)
    parser.add_argument("--output-dir", type=Path, default=OFFICIAL_COHORT_CSV.parent)
    parser.add_argument("--config-json", type=Path, default=FEATURE_CONFIGS_JSON)
    parser.add_argument("--manifest-json", type=Path, default=DATASET_MANIFEST_JSON)
    args = parser.parse_args(argv)

    manifest = write_phase2_artifacts(
        output_dir=args.output_dir,
        config_path=args.config_json,
        manifest_path=args.manifest_json,
        candidate_csv=args.candidate,
        crosswalk_csv=args.crosswalk,
    )
    print("Built frozen Phase 2 cohorts:")
    for key, info in manifest["cohorts"].items():
        print(
            f"  {key}: rows={info['rows']} y0={info['y_loss_0']} "
            f"y1={info['y_loss_1']} guards={info['guard_rows']} "
            f"sha256={info['sha256']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
