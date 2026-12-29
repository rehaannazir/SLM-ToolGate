"""Shared read-only infrastructure for the Phase 3 calibration and CRC work.

This module centralizes Phase 3 paths, frozen-input verification, a safe
partition-label reader that never returns test labels, and Phase 2 artifact
snapshotting. It does not modify any Phase 2 or frozen input artifact.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence

import numpy as np
import pandas as pd

from phase2_common import (
    FEATURE_CONFIG_C,
    FEATURE_CONFIGS_JSON,
    OFFICIAL_COHORT_CSV,
    ROOT,
    sha256_file,
)

# ---------------------------------------------------------------------------
# Frozen inputs / Phase 2 selected-model paths
# ---------------------------------------------------------------------------
SPLIT_CSV = ROOT / "data" / "processed" / "phase2_official_ast_split_v1.csv"
SPLIT_METADATA_JSON = ROOT / "results" / "phase2" / "split_metadata.json"
FEATURE_CONFIGS_MANIFEST_JSON = FEATURE_CONFIGS_JSON

LIGHTGBM_DIR = ROOT / "results" / "phase2" / "lightgbm"
LIGHTGBM_C_MODEL = ROOT / "models" / "lightgbm" / "C_lightgbm.joblib"
LIGHTGBM_MODEL_METADATA_JSON = LIGHTGBM_DIR / "model_metadata.json"
LIGHTGBM_SELECTED_HYPERPARAMS_JSON = LIGHTGBM_DIR / "selected_hyperparameters.json"
LIGHTGBM_FEATURE_LISTS_JSON = LIGHTGBM_DIR / "feature_lists.json"
LIGHTGBM_HASHES_JSON = LIGHTGBM_DIR / "hashes.json"
LIGHTGBM_MANIFEST_JSON = LIGHTGBM_DIR / "manifest.json"
LIGHTGBM_OOF_CSV = LIGHTGBM_DIR / "oof_training_predictions.csv"
LIGHTGBM_CALIBRATION_PREDICTIONS_CSV = LIGHTGBM_DIR / "calibration_predictions.csv"
LIGHTGBM_LOCKED_TEST_PREDICTIONS_CSV = LIGHTGBM_DIR / "locked_test_predictions.csv"
LIGHTGBM_FOLD_ASSIGNMENTS_CSV = LIGHTGBM_DIR / "fold_assignments.csv"

ADJUDICATION_QUEUE_CSV = (
    ROOT
    / "data"
    / "audit"
    / "manual_label_audit_100"
    / "outputs"
    / "HUMAN_ADJUDICATION_QUEUE.csv"
)
LABEL_POLICY_DECISIONS_MD = ROOT / "reports" / "audits" / "LABEL_POLICY_DECISIONS.md"

PHASE3_DIR = ROOT / "results" / "phase3"
PHASE3_MODELS_DIR = ROOT / "models" / "phase3"
PHASE3_REPORTS_DIR = ROOT / "reports" / "phase3"

# Canonical Phase 3 artifacts.
READINESS_REPORT = PHASE3_REPORTS_DIR / "PHASE3_METHODOLOGY_READINESS.md"
FINAL_REPORT = PHASE3_REPORTS_DIR / "PHASE3_CALIBRATION_AND_CRC_REPORT.md"
PREFLIGHT_AUDIT_JSON = PHASE3_DIR / "preflight_audit.json"
PHASE2_SNAPSHOT_JSON = PHASE3_DIR / "phase2_artifact_snapshot.json"
GROUP_AUDIT_JSON = PHASE3_DIR / "group_exchangeability_audit.json"
GROUP_SUMMARY_CSV = PHASE3_DIR / "calibration_group_summary.csv"
MULTI_GROUP_CSV = PHASE3_DIR / "calibration_multi_member_groups.csv"

# Expected frozen hashes (also independently documented in Phase 2 artifacts).
EXPECTED_DATASET_SHA256 = (
    "8c9a838c3c285e4ce9ff858ceb1e52536a172e09a4b4cd3eb0c9c17a0fb86abd"
)
EXPECTED_SPLIT_SHA256 = (
    "787086867b9ff8f9ae34cb68d6a6416472c63e5741cc48bffd3fc5a83ddd25a1"
)
EXPECTED_SPLIT_METADATA_SHA256 = (
    "eda205cb7b9384a9a8f97caa5fef5dd71032a8812df2aa2d7c68f7d51a66b2e2"
)
EXPECTED_FOLD_ASSIGNMENTS_SHA256 = (
    "9f3e5ec1a6a48f9aa359022d8aa1be8f28e9d2fc0d625f3764f82d5f035daf27"
)
EXPECTED_LIGHTGBM_C_MODEL_SHA256 = (
    "53f178c177df94aae1e47a4bbe087394f058639d492f25e5787d8506930d88b5"
)
EXPECTED_LIGHTGBM_C_OOF_SHA256 = (
    "861d5caeaccfb0ac12088aa7073fe647f3ef4fa0da32858f02da0bf521006fa1"
)
EXPECTED_LIGHTGBM_C_CALIBRATION_SHA256 = (
    "ea6566751234e563da7ae5d48adc5a896d1eb439ddfec542ef10d26c216da1f9"
)
EXPECTED_LIGHTGBM_C_LOCKED_TEST_SHA256 = (
    "1d7668f40608e9a5a7e61f7bd88922241ef29c29dcc2e24773fc689e710fcf3f"
)

TARGET_COLUMN = "y_loss"
GROUP_COLUMN = "group_id_near_0.9"
MODEL_ALGORITHM = "lightgbm"
MODEL_CONFIG = "C"
MODEL_ALGORITHM_DISPLAY = "LightGBM"
CALIBRATION_PARTITION_ROWS = 608
CALIBRATION_PARTITION_GROUPS = 573
TRAIN_PARTITION_ROWS = 1215
TEST_PARTITION_ROWS = 608

ALPHA_VALUES: List[float] = [0.01, 0.025, 0.05, 0.10]
PRIMARY_ALPHA = 0.05
SPARSE_CATEGORIES = ["live_parallel", "live_parallel_multiple"]

# Documented convention for log loss with exact 0/1 probabilities.
LOG_LOSS_EPS = 1e-15


def _rel(path: Path) -> str:
    return str(Path(path).resolve().relative_to(ROOT.resolve())).replace("\\", "/")


def write_json(path: Path, payload: Any) -> None:
    """Write deterministic UTF-8 JSON with a trailing newline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def assert_finite_unit_interval(
    values: Sequence[float] | np.ndarray, *, context: str
) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        arr = arr.reshape(-1)
    if arr.size == 0:
        raise ValueError(f"{context}: empty probability vector")
    if not np.isfinite(arr).all():
        raise ValueError(f"{context}: non-finite probability detected")
    if (arr < 0.0).any() or (arr > 1.0).any():
        raise ValueError(f"{context}: probability outside [0, 1]")
    return arr


def verify_frozen_hashes() -> Dict[str, str]:
    """Verify frozen cohort/split/metadata hashes without modifying them."""
    actual_dataset = sha256_file(OFFICIAL_COHORT_CSV)
    actual_split = sha256_file(SPLIT_CSV)
    actual_metadata = sha256_file(SPLIT_METADATA_JSON)
    actual_folds = sha256_file(LIGHTGBM_FOLD_ASSIGNMENTS_CSV)
    checks = {
        "dataset": (actual_dataset, EXPECTED_DATASET_SHA256),
        "split": (actual_split, EXPECTED_SPLIT_SHA256),
        "split_metadata": (actual_metadata, EXPECTED_SPLIT_METADATA_SHA256),
        "fold_assignments": (actual_folds, EXPECTED_FOLD_ASSIGNMENTS_SHA256),
    }
    for name, (actual, expected) in checks.items():
        if actual != expected:
            raise ValueError(
                f"Frozen hash mismatch for {name}: {actual} != {expected}"
            )
    return {
        "dataset_sha256": actual_dataset,
        "split_sha256": actual_split,
        "split_metadata_sha256": actual_metadata,
        "fold_assignments_sha256": actual_folds,
    }


def load_split_roles() -> pd.DataFrame:
    """Load the locked split with canonical roles train/calibration/test."""
    verify_frozen_hashes()
    split = pd.read_csv(SPLIT_CSV, dtype=str, keep_default_na=False)
    if split["id"].duplicated().any():
        raise ValueError("Duplicate IDs in locked split")
    expected_columns = ["id", "candidate_row_index", GROUP_COLUMN, "split"]
    if list(split.columns) != expected_columns:
        raise ValueError(f"Unexpected split columns: {list(split.columns)}")
    split = split.copy()
    split["role"] = split["split"].map(
        {"train": "train", "validation": "calibration", "test": "test"}
    )
    if split["role"].isna().any():
        raise ValueError("Unexpected source split label")
    counts = split["role"].value_counts().to_dict()
    if counts != {
        "train": TRAIN_PARTITION_ROWS,
        "calibration": CALIBRATION_PARTITION_ROWS,
        "test": TEST_PARTITION_ROWS,
    }:
        raise ValueError(f"Unexpected partition counts: {counts}")
    return split


def split_ids(partition: str) -> List[str]:
    if partition not in {"train", "calibration", "test"}:
        raise ValueError(f"Unknown partition: {partition}")
    split = load_split_roles()
    return split.loc[split["role"].eq(partition), "id"].tolist()


def load_cohort_metadata() -> pd.DataFrame:
    """Load only non-label cohort metadata (never reads the y_loss column)."""
    cohort = pd.read_csv(
        OFFICIAL_COHORT_CSV,
        usecols=["id", "candidate_row_index", "category_short", GROUP_COLUMN],
        dtype={"id": str, "candidate_row_index": str, "category_short": str, GROUP_COLUMN: str},
        keep_default_na=False,
    )
    if len(cohort) != 2431 or cohort["id"].duplicated().any():
        raise ValueError("Unexpected cohort metadata rows/duplicate IDs")
    return cohort


def load_partition_labels_safe(partition: str) -> Dict[str, int]:
    """Return y_loss labels for one approved partition only.

    Test labels are deliberately prohibited: calling this for ``test`` raises.
    The CSV is streamed with ``csv.reader`` so the y_loss cell of rows outside
    the requested partition is never accessed.
    """
    if partition not in {"train", "calibration"}:
        raise ValueError(
            "Safe label loading is restricted to train/calibration; test labels "
            "must never be loaded in Phase 3."
        )
    split = load_split_roles()
    target_ids = set(split.loc[split["role"].eq(partition), "id"])
    labels: Dict[str, int] = {}
    with open(OFFICIAL_COHORT_CSV, "r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        id_idx = header.index("id")
        y_idx = header.index(TARGET_COLUMN)
        for row in reader:
            row_id = row[id_idx]
            if row_id not in target_ids:
                continue  # do not access y_loss for other partitions
            raw = row[y_idx].strip()
            if raw not in {"0", "1"}:
                raise ValueError(f"Unexpected y_loss value for {row_id}: {raw!r}")
            labels[row_id] = int(raw)
    if set(labels) != target_ids:
        raise ValueError(f"Label coverage mismatch for partition {partition}")
    return labels


def assert_no_label_columns(columns: Iterable[str], *, context: str) -> None:
    columns = list(columns)
    forbidden = {
        TARGET_COLUMN,
        "loss",
        "label",
        "labels",
        "label_status",
        "y_true",
        "target",
    }
    bad = [
        column
        for column in columns
        if column.lower() in forbidden
        or "loss" in column.lower()
        or "label" in column.lower()
        or column.lower().startswith("y_")
    ]
    if bad:
        raise ValueError(f"{context}: forbidden label-like columns present: {bad}")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def collect_phase2_paths() -> List[Path]:
    """Collect every pre-existing Phase 2 artifact that Phase 3 must preserve."""
    roots = [
        ROOT / "results" / "phase2",
        ROOT / "models" / "logistic_regression",
        ROOT / "models" / "random_forest",
        ROOT / "models" / "lightgbm",
        ROOT / "reports" / "phase2",
        ROOT / "data" / "processed",
    ]
    paths: List[Path] = []
    for root in roots:
        if not root.exists():
            continue
        for path in sorted(root.rglob("*")):
            if path.is_file():
                rel = _rel(path)
                if rel.startswith("data/processed/") and not path.name.startswith(
                    "phase2_"
                ):
                    continue
                if "__pycache__" in path.parts:
                    continue
                paths.append(path)
    for pattern in ("results/phase2_*.json", "results/phase2_*.csv"):
        for path in sorted(ROOT.glob(pattern)):
            if path.is_file():
                paths.append(path)
    # De-duplicate and return deterministic sorted order.
    unique = {_rel(path): path for path in paths}
    return [unique[key] for key in sorted(unique)]


def snapshot_phase2_artifacts() -> Dict[str, Dict[str, Any]]:
    snapshot: Dict[str, Dict[str, Any]] = {}
    for path in collect_phase2_paths():
        snapshot[_rel(path)] = {
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        }
    return snapshot


def compare_snapshots(
    before: Mapping[str, Mapping[str, Any]],
    after: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Any]:
    before_keys = set(before)
    after_keys = set(after)
    missing = sorted(before_keys - after_keys)
    added = sorted(after_keys - before_keys)
    changed = sorted(
        key
        for key in before_keys & after_keys
        if before[key]["sha256"] != after[key]["sha256"]
        or before[key]["size_bytes"] != after[key]["size_bytes"]
    )
    return {
        "unchanged": not missing and not added and not changed,
        "n_files_checked": len(before_keys),
        "missing": missing,
        "added": added,
        "changed": changed,
    }


def ensure_phase3_directories() -> None:
    for directory in (
        PHASE3_DIR,
        PHASE3_MODELS_DIR,
        PHASE3_REPORTS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


__all__ = [
    "ADJUDICATION_QUEUE_CSV",
    "ALPHA_VALUES",
    "CALIBRATION_PARTITION_GROUPS",
    "CALIBRATION_PARTITION_ROWS",
    "EXPECTED_DATASET_SHA256",
    "EXPECTED_FOLD_ASSIGNMENTS_SHA256",
    "EXPECTED_LIGHTGBM_C_CALIBRATION_SHA256",
    "EXPECTED_LIGHTGBM_C_LOCKED_TEST_SHA256",
    "EXPECTED_LIGHTGBM_C_MODEL_SHA256",
    "EXPECTED_LIGHTGBM_C_OOF_SHA256",
    "EXPECTED_SPLIT_METADATA_SHA256",
    "EXPECTED_SPLIT_SHA256",
    "FEATURE_CONFIG_C",
    "FEATURE_CONFIGS_MANIFEST_JSON",
    "FINAL_REPORT",
    "GROUP_AUDIT_JSON",
    "GROUP_COLUMN",
    "GROUP_SUMMARY_CSV",
    "LABEL_POLICY_DECISIONS_MD",
    "LIGHTGBM_CALIBRATION_PREDICTIONS_CSV",
    "LIGHTGBM_C_MODEL",
    "LIGHTGBM_DIR",
    "LIGHTGBM_FEATURE_LISTS_JSON",
    "LIGHTGBM_FOLD_ASSIGNMENTS_CSV",
    "LIGHTGBM_HASHES_JSON",
    "LIGHTGBM_LOCKED_TEST_PREDICTIONS_CSV",
    "LIGHTGBM_MANIFEST_JSON",
    "LIGHTGBM_MODEL_METADATA_JSON",
    "LIGHTGBM_OOF_CSV",
    "LIGHTGBM_SELECTED_HYPERPARAMS_JSON",
    "LOG_LOSS_EPS",
    "MODEL_ALGORITHM",
    "MODEL_ALGORITHM_DISPLAY",
    "MODEL_CONFIG",
    "MULTI_GROUP_CSV",
    "OFFICIAL_COHORT_CSV",
    "PHASE2_SNAPSHOT_JSON",
    "PHASE3_DIR",
    "PHASE3_MODELS_DIR",
    "PHASE3_REPORTS_DIR",
    "PREFLIGHT_AUDIT_JSON",
    "PRIMARY_ALPHA",
    "READINESS_REPORT",
    "SPARSE_CATEGORIES",
    "SPLIT_CSV",
    "SPLIT_METADATA_JSON",
    "TARGET_COLUMN",
    "TEST_PARTITION_ROWS",
    "TRAIN_PARTITION_ROWS",
    "assert_finite_unit_interval",
    "assert_no_label_columns",
    "collect_phase2_paths",
    "compare_snapshots",
    "ensure_phase3_directories",
    "load_cohort_metadata",
    "load_partition_labels_safe",
    "load_split_roles",
    "read_json",
    "sha256_bytes",
    "sha256_file",
    "snapshot_phase2_artifacts",
    "split_ids",
    "verify_frozen_hashes",
    "write_json",
]
