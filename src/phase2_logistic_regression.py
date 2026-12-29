"""Phase 2 complete Logistic Regression training pipeline.

This script executes the first supervised ML experiment for the frozen
official AST cohort only. It performs essential validation, loads the locked
grouped split, runs grouped 5-fold CV on the training partition only for
configurations A/B/C, fits the selected Logistic Regression pipeline on the
training partition, and generates calibration and locked test predictions.
It never computes or inspects test performance and never modifies the frozen
cohort or split.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from phase2_common import (
    CANDIDATE_CSV,
    DATASET_MANIFEST_JSON,
    FEATURE_CONFIGS,
    FEATURE_CONFIGS_JSON,
    FEATURE_CONFIG_A,
    FEATURE_CONFIG_B,
    FEATURE_CONFIG_C,
    OFFICIAL_COHORT_CSV,
    PROCESSED_DIR,
    RESULTS_DIR,
    ROOT,
    assert_no_forbidden_predictors,
    read_csv_exact,
    sha256_file,
)

# ---------------------------------------------------------------------------
# Fixed protocol
# ---------------------------------------------------------------------------
GROUP_COLUMN = "group_id_near_0.9"
TARGET_COLUMN = "y_loss"
POSITIVE_LABEL = 1
C_GRID: Tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0)
CLASS_WEIGHT_GRID: Tuple[Any, ...] = (None, "balanced")
MAX_ITER = 5000
N_SPLITS = 5
RANDOM_STATE = 42
CONFIG_KEYS: Tuple[str, ...] = ("A", "B", "C")

EXPECTED_DATASET_ROWS = 2431
EXPECTED_Y0 = 1838
EXPECTED_Y1 = 593
EXPECTED_SPLIT_ROWS = {"train": 1215, "calibration": 608, "test": 608}
EXPECTED_SPLIT_RAW_LABELS = {"train": "train", "calibration": "validation", "test": "test"}
EXPECTED_SPLIT_SHA256 = "787086867b9ff8f9ae34cb68d6a6416472c63e5741cc48bffd3fc5a83ddd25a1"
SPLIT_LABEL_MAPPING = {"train": "train", "validation": "calibration", "test": "test"}
SPLIT_ROLE_MAP = {"train": "train", "validation": "calibration", "test": "test"}

SPLIT_CSV = PROCESSED_DIR / "phase2_official_ast_split_v1.csv"
PHASE2_RESULTS_DIR = RESULTS_DIR / "phase2"
SPLIT_METADATA_JSON = PHASE2_RESULTS_DIR / "split_metadata.json"
MODELS_DIR = ROOT / "models" / "logistic_regression"
LR_RESULTS_DIR = PHASE2_RESULTS_DIR / "logistic_regression"
LR_REPORTS_DIR = ROOT / "reports" / "phase2" / "logistic_regression"
LR_REPORT_PATH = LR_REPORTS_DIR / "PHASE2_LOGISTIC_REGRESSION_REPORT.md"

METRIC_NAMES: Tuple[str, ...] = (
    "average_precision",
    "roc_auc",
    "precision",
    "recall",
    "f1",
    "balanced_accuracy",
    "log_loss",
    "brier_score",
)


# ---------------------------------------------------------------------------
# Small IO / serialization helpers
# ---------------------------------------------------------------------------
def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default) + "\n",
        encoding="utf-8",
    )


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return _rel(value)
    raise TypeError(f"Object of type {type(value)!r} is not JSON serializable")


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")


# ---------------------------------------------------------------------------
# Dataset + split validation
# ---------------------------------------------------------------------------
def validate_dataset(
    cohort_csv: Path = OFFICIAL_COHORT_CSV,
    *,
    expected_sha256: str | None = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Validate the frozen primary cohort and return a typed modeling frame.

    The frozen CSV is only read; no file is modified.
    """
    if not cohort_csv.exists():
        raise FileNotFoundError(f"Frozen primary cohort not found: {cohort_csv}")
    raw = read_csv_exact(cohort_csv)
    actual_sha = sha256_file(cohort_csv)

    manifest = json.loads(DATASET_MANIFEST_JSON.read_text(encoding="utf-8"))
    manifest_sha = manifest["cohorts"]["official"]["sha256"]
    if actual_sha != manifest_sha:
        raise ValueError(
            f"Primary cohort SHA-256 mismatch vs manifest: {actual_sha} != {manifest_sha}"
        )
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise ValueError(
            f"Primary cohort SHA-256 mismatch vs expected: {actual_sha} != {expected_sha256}"
        )
    if len(raw) != EXPECTED_DATASET_ROWS:
        raise ValueError(f"Expected {EXPECTED_DATASET_ROWS} rows, got {len(raw)}")
    if raw["id"].duplicated().any():
        raise ValueError("Frozen cohort contains duplicate IDs")
    if "evaluation_type" in raw.columns and not raw["evaluation_type"].eq("AST").all():
        raise ValueError("Frozen cohort contains non-AST rows")
    if "is_integrity_guard" in raw.columns and raw["is_integrity_guard"].eq("True").any():
        raise ValueError("Frozen primary cohort must contain no integrity-guard rows")
    if "simple_363" in set(raw["id"]):
        raise ValueError("Unresolved simple_363 record must not be in primary cohort")
    if raw["y_loss"].value_counts().to_dict() != {"0": EXPECTED_Y0, "1": EXPECTED_Y1}:
        raise ValueError(
            f"Unexpected y_loss distribution: {raw['y_loss'].value_counts().to_dict()}"
        )

    df = raw.copy()
    df[TARGET_COLUMN] = pd.to_numeric(df[TARGET_COLUMN], errors="raise").astype(int)
    for feature in FEATURE_CONFIG_C:
        if feature not in df.columns:
            raise KeyError(f"Missing approved feature column: {feature}")
        converted = pd.to_numeric(df[feature].replace({"": np.nan}), errors="coerce")
        originally_missing = df[feature].str.strip().eq("")
        if converted.isna().sum() != originally_missing.sum():
            raise ValueError(f"Non-numeric or unexpected missing values in {feature}")
        df[feature] = converted
    # Keep only metadata/target + approved feature columns for pipeline use.
    keep = [
        "id",
        "candidate_row_index",
        "evaluation_type",
        "label_status",
        "is_integrity_guard",
        *FEATURE_CONFIG_C,
        "y_loss",
        "category_short",
        "group_id",
        "group_id_exact",
        GROUP_COLUMN,
        "group_size_exact",
        "group_size_near_0.9",
        "source_group_size_exact",
        "source_group_size_near_0.9",
    ]
    missing_keep = [c for c in keep if c not in df.columns]
    if missing_keep:
        raise KeyError(f"Frozen cohort missing expected columns: {missing_keep}")

    info = {
        "path": _rel(cohort_csv),
        "sha256": actual_sha,
        "manifest_sha256": manifest_sha,
        "rows": int(len(raw)),
        "columns": int(len(raw.columns)),
        "y_loss_0": int(raw["y_loss"].eq("0").sum()),
        "y_loss_1": int(raw["y_loss"].eq("1").sum()),
        "missing_counts": {
            f: int(raw[f].str.strip().eq("").sum())
            for f in FEATURE_CONFIG_C
            if raw[f].str.strip().eq("").any()
        },
        "manifest_sha256_file": sha256_file(DATASET_MANIFEST_JSON),
        "feature_configurations_sha256": sha256_file(FEATURE_CONFIGS_JSON),
    }
    return df, info


def validate_and_load_split(
    df: pd.DataFrame,
    split_csv: Path = SPLIT_CSV,
    *,
    expected_sha256: str | None = EXPECTED_SPLIT_SHA256,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load the locked split and verify zero group overlap and alignment."""
    if not split_csv.exists():
        raise FileNotFoundError(f"Locked split assignment missing: {split_csv}")
    split_raw = read_csv_exact(split_csv)
    actual_sha = sha256_file(split_csv)
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise ValueError(
            f"Locked split SHA-256 mismatch: {actual_sha} != {expected_sha256}"
        )
    expected_cols = ["id", "candidate_row_index", GROUP_COLUMN, "split"]
    if list(split_raw.columns) != expected_cols:
        raise ValueError(f"Unexpected split schema: {list(split_raw.columns)}")
    if len(split_raw) != len(df):
        raise ValueError(f"Split rows {len(split_raw)} != cohort rows {len(df)}")
    if split_raw["id"].duplicated().any():
        raise ValueError("Split assignment has duplicate IDs")
    if split_raw["id"].tolist() != df["id"].tolist():
        raise ValueError("Split IDs/order do not align with frozen primary cohort")
    if split_raw["candidate_row_index"].tolist() != df["candidate_row_index"].tolist():
        raise ValueError("Split candidate_row_index does not align with frozen cohort")
    if split_raw[GROUP_COLUMN].tolist() != df[GROUP_COLUMN].tolist():
        raise ValueError("Split group IDs do not align with frozen cohort")
    raw_splits = set(split_raw["split"].unique())
    if raw_splits != set(SPLIT_LABEL_MAPPING):
        raise ValueError(f"Unexpected split labels: {sorted(raw_splits)}")

    split = split_raw["split"].map(SPLIT_ROLE_MAP)
    if split.isna().any():
        raise ValueError("Unmapped split values present")
    if split.value_counts().to_dict() != EXPECTED_SPLIT_ROWS:
        raise ValueError(
            f"Unexpected split row counts: {split.value_counts().to_dict()}"
        )

    merged = df.copy()
    merged["split"] = split.values
    # Group separation checks.
    group_sets = {
        role: set(merged.loc[merged["split"].eq(role), GROUP_COLUMN])
        for role in ("train", "calibration", "test")
    }
    overlaps = {
        "train_calibration": int(len(group_sets["train"] & group_sets["calibration"])),
        "train_test": int(len(group_sets["train"] & group_sets["test"])),
        "calibration_test": int(len(group_sets["calibration"] & group_sets["test"])),
    }
    if any(overlaps.values()):
        raise AssertionError(f"Group overlap detected across splits: {overlaps}")
    n_groups_per_row = merged.groupby("id")[GROUP_COLUMN].nunique()
    if not (n_groups_per_row == 1).all():
        raise AssertionError("A row maps to multiple groups")
    group_to_split = merged.groupby(GROUP_COLUMN)["split"].nunique()
    if (group_to_split > 1).any():
        raise AssertionError("Some groups cross split boundaries")

    info = {
        "path": _rel(split_csv),
        "sha256": actual_sha,
        "rows": int(len(split_raw)),
        "columns": expected_cols,
        "source_split_labels": sorted(raw_splits),
        "split_label_mapping": SPLIT_LABEL_MAPPING,
        "group_column": GROUP_COLUMN,
        "groups_crossing_splits": 0,
        "pairwise_group_overlap": overlaps,
        "row_counts": {
            role: int((merged["split"] == role).sum())
            for role in ("train", "calibration", "test")
        },
        "group_counts": {
            role: int(merged.loc[merged["split"].eq(role), GROUP_COLUMN].nunique())
            for role in ("train", "calibration", "test")
        },
    }
    return merged, info


def build_split_metadata(
    merged: pd.DataFrame,
    dataset_info: Mapping[str, Any],
    split_info: Mapping[str, Any],
) -> Dict[str, Any]:
    roles = ("train", "calibration", "test")
    categories = sorted(merged["category_short"].unique().tolist())
    split_rows: Dict[str, Any] = {}
    for role in roles:
        sub = merged[merged["split"].eq(role)]
        y_counts = {
            "y_loss_0": int(sub[TARGET_COLUMN].eq(0).sum()),
            "y_loss_1": int(sub[TARGET_COLUMN].eq(1).sum()),
        }
        categories_counts = sub["category_short"].value_counts().sort_index().to_dict()
        split_rows[role] = {
            "rows": int(len(sub)),
            "fraction": float(len(sub) / len(merged)),
            "groups": int(sub[GROUP_COLUMN].nunique()),
            **y_counts,
            "positive_rate": float(y_counts["y_loss_1"] / len(sub)),
            "category_distribution": {str(k): int(v) for k, v in categories_counts.items()},
        }
    all_category_counts = merged["category_short"].value_counts().sort_index().to_dict()
    return {
        "split_version": "phase2_grouped_split_v1",
        "created_for": "Phase 2 Logistic Regression (locked for all future algorithms)",
        "cohort": {
            "path": dataset_info["path"],
            "sha256": dataset_info["sha256"],
            "rows": dataset_info["rows"],
            "y_loss_0": dataset_info["y_loss_0"],
            "y_loss_1": dataset_info["y_loss_1"],
        },
        "split_assignment": {
            "path": split_info["path"],
            "sha256": split_info["sha256"],
            "columns": split_info["columns"],
            "rows": split_info["rows"],
            "source_split_labels": split_info["source_split_labels"],
            "split_label_mapping": SPLIT_LABEL_MAPPING,
            "canonical_roles": list(roles),
        },
        "protocol": {
            "group_key": GROUP_COLUMN,
            "random_state": RANDOM_STATE,
            "requested_ratios": {"train": 0.50, "calibration": 0.25, "test": 0.25},
            "split_script": "src/prepare_phase2_grouped_split.py",
            "split_mode_executed": "execute",
            "group_crossing_splits": int(split_info["groups_crossing_splits"]),
            "pairwise_group_overlap": split_info["pairwise_group_overlap"],
            "test_locked": True,
        },
        "splits": split_rows,
        "category_distribution_overall": {
            str(k): int(v) for k, v in all_category_counts.items()
        },
        "category_list": categories,
    }


# ---------------------------------------------------------------------------
# Features, preprocessing and CV
# ---------------------------------------------------------------------------
def select_features(df: pd.DataFrame, config_key: str) -> Tuple[pd.DataFrame, List[str]]:
    """Select exact canonical features with forbidden-predictor assertion."""
    if config_key not in FEATURE_CONFIGS:
        raise KeyError(f"Unknown feature configuration: {config_key}")
    features = list(FEATURE_CONFIGS[config_key])
    canonical = {
        "A": list(FEATURE_CONFIG_A),
        "B": list(FEATURE_CONFIG_B),
        "C": list(FEATURE_CONFIG_C),
    }[config_key]
    if features != canonical:
        raise AssertionError(f"Feature config {config_key} drifted from canonical definition")
    assert_no_forbidden_predictors(features, context=f"phase2 config {config_key}")
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise KeyError(f"Feature columns missing from data for config {config_key}: {missing}")
    matrix = df[features].astype(float).copy()
    return matrix, features


def make_logistic_pipeline(features: Sequence[str], C: float, class_weight: Any) -> Pipeline:
    """Fold-internal median imputation + scaling + Logistic Regression."""
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    preprocess = ColumnTransformer(
        transformers=[("numeric", numeric, list(features))],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    clf = LogisticRegression(
        C=float(C),
        class_weight=class_weight,
        max_iter=MAX_ITER,
        solver="lbfgs",
        random_state=RANDOM_STATE,
    )
    return Pipeline(steps=[("preprocess", preprocess), ("classifier", clf)])


def build_cv_folds(
    y: Sequence[int] | np.ndarray | pd.Series,
    groups: Sequence[Any] | np.ndarray | pd.Series,
    *,
    n_splits: int = N_SPLITS,
    random_state: int = RANDOM_STATE,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Deterministic grouped stratified folds, shared by all configs."""
    y_arr = np.asarray(y, dtype=int)
    groups_arr = np.asarray(groups)
    if len(y_arr) != len(groups_arr):
        raise ValueError("y and groups lengths differ")
    sgkf = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )
    folds = [
        (np.asarray(tr, dtype=int), np.asarray(va, dtype=int))
        for tr, va in sgkf.split(np.zeros(len(y_arr)), y_arr, groups_arr)
    ]
    if len(folds) != n_splits:
        raise AssertionError("Unexpected fold count")
    seen = np.concatenate([va for _, va in folds])
    if sorted(seen.tolist()) != list(range(len(y_arr))):
        raise AssertionError("Validation folds do not cover each training row exactly once")
    for fold_id, (tr, va) in enumerate(folds):
        if set(groups_arr[tr]) & set(groups_arr[va]):
            raise AssertionError(f"Group overlap in CV fold {fold_id}")
        if len(set(y_arr[tr])) < 2 or len(set(y_arr[va])) < 2:
            raise AssertionError(f"Fold {fold_id} is missing a class")
    return folds


def compute_metrics(y_true: Sequence[int] | np.ndarray, y_prob: Sequence[float] | np.ndarray) -> Dict[str, float]:
    """Compute all requested CV metrics from labels and positive probabilities."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=float)
    if len(y) != len(p):
        raise ValueError("y_true and y_prob lengths differ")
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Invalid probabilities supplied to metric computation")
    pred = (p >= 0.5).astype(int)
    return {
        "average_precision": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "log_loss": float(log_loss(y, np.clip(p, 1e-15, 1 - 1e-15), labels=[0, 1])),
        "brier_score": float(brier_score_loss(y, p)),
    }


def _mean_std(fold_records: Sequence[Mapping[str, float]]) -> Tuple[Dict[str, float], Dict[str, float]]:
    means: Dict[str, float] = {}
    stds: Dict[str, float] = {}
    for metric in METRIC_NAMES:
        values = np.asarray([float(r[metric]) for r in fold_records], dtype=float)
        means[metric] = float(np.mean(values))
        stds[metric] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    return means, stds


def _selection_key(result: Mapping[str, Any]) -> Tuple[Any, ...]:
    cw = result["class_weight"]
    cw_order = 0 if cw is None else 1
    return (
        -float(result["mean"]["average_precision"]),
        -float(result["mean"]["roc_auc"]),
        float(result["mean"]["log_loss"]),
        float(result["C"]),
        cw_order,
    )


def run_cv_search(
    config_key: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    groups_train: pd.Series,
    folds: Sequence[Tuple[np.ndarray, np.ndarray]],
    *,
    c_grid: Sequence[float] = C_GRID,
    class_weight_grid: Sequence[Any] = CLASS_WEIGHT_GRID,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Run grouped CV on training data only; return parameter results + fold rows."""
    features = list(X_train.columns)
    param_results: List[Dict[str, Any]] = []
    fold_rows: List[Dict[str, Any]] = []
    for C in c_grid:
        for class_weight in class_weight_grid:
            records: List[Dict[str, Any]] = []
            for fold_id, (tr_idx, va_idx) in enumerate(folds):
                pipe = make_logistic_pipeline(features, C, class_weight)
                pipe.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
                prob = pipe.predict_proba(X_train.iloc[va_idx])[:, 1]
                metrics = compute_metrics(y_train.iloc[va_idx].to_numpy(), prob)
                rec = {
                    "config": config_key,
                    "C": float(C),
                    "class_weight": class_weight,
                    "fold": int(fold_id),
                    "n_train": int(len(tr_idx)),
                    "n_valid": int(len(va_idx)),
                    "n_valid_positive": int(y_train.iloc[va_idx].sum()),
                    "n_valid_groups": int(groups_train.iloc[va_idx].nunique()),
                    **metrics,
                }
                records.append(rec)
                fold_rows.append(rec)
            means, stds = _mean_std(records)
            param_results.append(
                {
                    "config": config_key,
                    "C": float(C),
                    "class_weight": class_weight,
                    "n_folds": len(records),
                    "mean": means,
                    "std": stds,
                    "fold_metrics": records,
                }
            )
    best = sorted(param_results, key=_selection_key)[0]
    return param_results, fold_rows, best


# ---------------------------------------------------------------------------
# Full experiment
# ---------------------------------------------------------------------------
def run_experiment(
    *,
    cohort_csv: Path = OFFICIAL_COHORT_CSV,
    split_csv: Path = SPLIT_CSV,
    models_dir: Path = MODELS_DIR,
    results_dir: Path = LR_RESULTS_DIR,
    report_dir: Path = LR_REPORTS_DIR,
    split_metadata_path: Path = SPLIT_METADATA_JSON,
) -> Dict[str, Any]:
    """Execute complete LR pipeline and write all required artifacts/report."""
    df, dataset_info = validate_dataset(cohort_csv)
    merged, split_info = validate_and_load_split(df, split_csv)
    split_metadata = build_split_metadata(merged, dataset_info, split_info)
    write_json(split_metadata_path, split_metadata)

    train_df = merged[merged["split"].eq("train")].reset_index(drop=True)
    cal_df = merged[merged["split"].eq("calibration")].reset_index(drop=True)
    test_df = merged[merged["split"].eq("test")].reset_index(drop=True)
    y_train = train_df[TARGET_COLUMN].astype(int).reset_index(drop=True)
    groups_train = train_df[GROUP_COLUMN].astype(str).reset_index(drop=True)

    folds = build_cv_folds(y_train, groups_train, n_splits=N_SPLITS, random_state=RANDOM_STATE)
    fold_assignment = pd.DataFrame(
        {
            "id": train_df["id"].values,
            "candidate_row_index": train_df["candidate_row_index"].values,
            "y_loss": y_train.values,
            GROUP_COLUMN: groups_train.values,
            "fold": np.full(len(train_df), -1, dtype=int),
        }
    )
    for fold_id, (_, va_idx) in enumerate(folds):
        fold_assignment.loc[va_idx, "fold"] = fold_id
    if (fold_assignment["fold"] < 0).any():
        raise AssertionError("Some training rows lack a CV fold assignment")
    # Fold assignment must be feature-independent and identical across configs.
    fold_assignment_sha = hashlib_sha256_text(
        fold_assignment.to_csv(index=False, lineterminator="\n")
    )

    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    write_csv(results_dir / "cv_fold_assignments.csv", fold_assignment)

    all_param_results: List[Dict[str, Any]] = []
    all_fold_rows: List[Dict[str, Any]] = []
    selected_hyperparameters: Dict[str, Any] = {}
    feature_lists: Dict[str, List[str]] = {}
    config_summaries: Dict[str, Any] = {}
    model_metadata: Dict[str, Any] = {
        "pipeline_version": "phase2_logistic_regression_v1",
        "algorithm": "LogisticRegression",
        "target": TARGET_COLUMN,
        "positive_label": POSITIVE_LABEL,
        "group_key": GROUP_COLUMN,
        "dataset": dataset_info,
        "split": split_info,
        "split_metadata_sha256": sha256_file(split_metadata_path),
        "cv_protocol": {
            "method": "StratifiedGroupKFold",
            "n_splits": N_SPLITS,
            "shuffle": True,
            "random_state": RANDOM_STATE,
            "tuning_partition": "train",
            "shared_folds_across_configs": True,
            "fold_assignment_sha256": fold_assignment_sha,
            "fold_assignment_file": "cv_fold_assignments.csv",
        },
        "hyperparameter_grid": {
            "C": list(C_GRID),
            "class_weight": list(CLASS_WEIGHT_GRID),
            "max_iter": MAX_ITER,
            "selection_metric": "average_precision",
        },
        "preprocessing": {
            "type": "ColumnTransformer+SimpleImputer(median)+StandardScaler",
            "imputation_strategy": "median",
            "imputation_fit_partition": "training folds / full training only",
            "zero_replacement_used": False,
        },
        "environment": {
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "sklearn_version": sklearn.__version__,
            "joblib_version": joblib.__version__,
        },
        "no_test_metrics_computed": True,
        "test_labels_not_inspected": True,
        "configs": {},
        "artifacts": {},
    }

    for config_key in CONFIG_KEYS:
        X_train, features = select_features(train_df, config_key)
        X_cal, _ = select_features(cal_df, config_key)
        X_test, _ = select_features(test_df, config_key)
        y_cal = cal_df[TARGET_COLUMN].astype(int).reset_index(drop=True)
        feature_lists[config_key] = features

        param_results, fold_rows, best = run_cv_search(
            config_key, X_train, y_train, groups_train, folds
        )
        all_param_results.extend(param_results)
        all_fold_rows.extend(fold_rows)
        selected = {
            "config": config_key,
            "C": float(best["C"]),
            "class_weight": best["class_weight"],
            "max_iter": MAX_ITER,
            "selection_metric": "average_precision",
            "cv_mean": best["mean"],
            "cv_std": best["std"],
            "n_features": len(features),
            "features": features,
        }
        selected_hyperparameters[config_key] = selected

        # OOF predictions for training observations using selected params.
        oof_prob = np.full(len(X_train), np.nan, dtype=float)
        oof_fold = np.full(len(X_train), -1, dtype=int)
        for fold_id, (tr_idx, va_idx) in enumerate(folds):
            fold_model = make_logistic_pipeline(
                features, best["C"], best["class_weight"]
            )
            fold_model.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
            oof_prob[va_idx] = fold_model.predict_proba(X_train.iloc[va_idx])[:, 1]
            oof_fold[va_idx] = fold_id
        if not np.isfinite(oof_prob).all():
            raise AssertionError(f"Non-finite OOF predictions for config {config_key}")
        oof_frame = pd.DataFrame(
            {
                "config": config_key,
                "id": train_df["id"].values,
                "candidate_row_index": train_df["candidate_row_index"].values,
                "y_loss": y_train.values,
                GROUP_COLUMN: groups_train.values,
                "fold": oof_fold,
                "oof_risk_score": oof_prob,
                "oof_predicted_label": (oof_prob >= 0.5).astype(int),
            }
        )
        oof_path = results_dir / f"{config_key}_training_oof_predictions.csv"
        write_csv(oof_path, oof_frame)

        # Final fit on full training partition only.
        final_model = make_logistic_pipeline(features, best["C"], best["class_weight"])
        final_model.fit(X_train, y_train)
        model_path = models_dir / f"{config_key}_logistic_regression.joblib"
        joblib.dump(final_model, model_path, compress=0)
        model_sha = sha256_file(model_path)

        # Calibration predictions (labels preserved for later CRC; never used in fit/tuning).
        cal_prob = final_model.predict_proba(X_cal)[:, 1]
        if not np.isfinite(cal_prob).all():
            raise AssertionError(f"Non-finite calibration predictions for config {config_key}")
        cal_frame = pd.DataFrame(
            {
                "config": config_key,
                "id": cal_df["id"].values,
                "candidate_row_index": cal_df["candidate_row_index"].values,
                "y_loss": y_cal.values,
                GROUP_COLUMN: cal_df[GROUP_COLUMN].values,
                "risk_score": cal_prob,
                "predicted_label": (cal_prob >= 0.5).astype(int),
            }
        )
        cal_path = results_dir / f"{config_key}_calibration_predictions.csv"
        write_csv(cal_path, cal_frame)

        # Locked test predictions: save scores only, NO labels, NO metrics.
        test_prob = final_model.predict_proba(X_test)[:, 1]
        if not np.isfinite(test_prob).all():
            raise AssertionError(f"Non-finite test predictions for config {config_key}")
        test_frame = pd.DataFrame(
            {
                "config": config_key,
                "id": test_df["id"].values,
                "candidate_row_index": test_df["candidate_row_index"].values,
                GROUP_COLUMN: test_df[GROUP_COLUMN].values,
                "split": "test",
                "risk_score": test_prob,
                "predicted_label": (test_prob >= 0.5).astype(int),
            }
        )
        test_path = results_dir / f"{config_key}_locked_test_predictions.csv"
        write_csv(test_path, test_frame)

        # Inspect fitted preprocessing statistics for audit (train-only fit).
        preprocess = final_model.named_steps["preprocess"]
        numeric_pipe = preprocess.named_transformers_["numeric"]
        imputer = numeric_pipe.named_steps["imputer"]
        scaler = numeric_pipe.named_steps["scaler"]
        config_meta = {
            "config": config_key,
            "n_features": len(features),
            "features": features,
            "selected_hyperparameters": {
                "C": float(best["C"]),
                "class_weight": best["class_weight"],
                "max_iter": MAX_ITER,
            },
            "cv_mean": best["mean"],
            "cv_std": best["std"],
            "selection_metric": "average_precision",
            "model_path": _rel(model_path),
            "model_sha256": model_sha,
            "oof_predictions_path": _rel(oof_path),
            "oof_predictions_sha256": sha256_file(oof_path),
            "calibration_predictions_path": _rel(cal_path),
            "calibration_predictions_sha256": sha256_file(cal_path),
            "test_predictions_path": _rel(test_path),
            "test_predictions_sha256": sha256_file(test_path),
            "n_train_rows": int(len(train_df)),
            "n_calibration_rows": int(len(cal_df)),
            "n_test_rows": int(len(test_df)),
            "imputer_statistics": {
                f: float(v) for f, v in zip(features, imputer.statistics_)
            },
            "scaler_means": {
                f: float(v) for f, v in zip(features, scaler.mean_)
            },
            "scaler_scales": {
                f: float(v) for f, v in zip(features, scaler.scale_)
            },
            "selected_fold_metrics": best["fold_metrics"],
        }
        model_metadata["configs"][config_key] = config_meta
        config_summaries[config_key] = {
            "n_features": len(features),
            "selected_C": float(best["C"]),
            "selected_class_weight": best["class_weight"],
            "cv_mean": best["mean"],
            "cv_std": best["std"],
        }

    best_config = sorted(
        CONFIG_KEYS,
        key=lambda k: (
            -selected_hyperparameters[k]["cv_mean"]["average_precision"],
            -selected_hyperparameters[k]["cv_mean"]["roc_auc"],
            selected_hyperparameters[k]["cv_mean"]["log_loss"],
        ),
    )[0]

    # Artifact tables.
    hyper_rows = []
    fold_flat_rows = []
    for res in all_param_results:
        row = {
            "config": res["config"],
            "C": res["C"],
            "class_weight": res["class_weight"],
            "n_folds": res["n_folds"],
        }
        for metric in METRIC_NAMES:
            row[f"mean_{metric}"] = res["mean"][metric]
            row[f"std_{metric}"] = res["std"][metric]
        hyper_rows.append(row)
    for rec in all_fold_rows:
        fold_flat_rows.append(rec)
    hyper_df = pd.DataFrame(hyper_rows)
    fold_df = pd.DataFrame(fold_flat_rows)
    hyper_path = results_dir / "cv_hyperparameter_results.csv"
    fold_path = results_dir / "cv_fold_metrics.csv"
    write_csv(hyper_path, hyper_df)
    write_csv(fold_path, fold_df)

    write_json(results_dir / "feature_lists.json", feature_lists)
    write_json(results_dir / "selected_hyperparameters.json", selected_hyperparameters)
    write_json(
        results_dir / "cv_search_results.json",
        {
            "selection_metric": "average_precision",
            "selection_rule": "max mean CV AP; tie-break mean ROC-AUC, lower log loss, lower C, class_weight None first",
            "n_configs": len(CONFIG_KEYS),
            "n_hyperparameter_combinations_per_config": len(C_GRID) * len(CLASS_WEIGHT_GRID),
            "n_splits": N_SPLITS,
            "results": all_param_results,
            "best_by_config": {
                k: {
                    "C": selected_hyperparameters[k]["C"],
                    "class_weight": selected_hyperparameters[k]["class_weight"],
                    "cv_mean": selected_hyperparameters[k]["cv_mean"],
                    "cv_std": selected_hyperparameters[k]["cv_std"],
                }
                for k in CONFIG_KEYS
            },
            "best_config_by_cv_ap": best_config,
        },
    )

    # Hash inventory for reproducibility (includes all pipeline outputs except
    # the Markdown report, which is written below and can be updated with test
    # outcome metadata without changing numeric artifacts).
    dataset_split_hashes = {
        "dataset": {
            "path": dataset_info["path"],
            "sha256": dataset_info["sha256"],
            "rows": dataset_info["rows"],
            "y_loss_0": dataset_info["y_loss_0"],
            "y_loss_1": dataset_info["y_loss_1"],
        },
        "split": {
            "path": split_info["path"],
            "sha256": split_info["sha256"],
            "rows": split_info["rows"],
            "row_counts": split_info["row_counts"],
            "group_counts": split_info["group_counts"],
        },
        "manifests": {
            "dataset_manifest": {
                "path": _rel(DATASET_MANIFEST_JSON),
                "sha256": sha256_file(DATASET_MANIFEST_JSON),
            },
            "feature_configurations": {
                "path": _rel(FEATURE_CONFIGS_JSON),
                "sha256": sha256_file(FEATURE_CONFIGS_JSON),
            },
            "split_metadata": {
                "path": _rel(split_metadata_path),
                "sha256": sha256_file(split_metadata_path),
            },
        },
    }
    split_hashes = {
        "split_assignment": dataset_split_hashes["split"],
        "split_metadata": dataset_split_hashes["manifests"]["split_metadata"],
        "fold_assignments_sha256": fold_assignment_sha,
        "fold_assignments_file": "cv_fold_assignments.csv",
    }
    write_json(results_dir / "dataset_and_split_hashes.json", dataset_split_hashes)
    write_json(results_dir / "split_hashes.json", split_hashes)

    # Overall experiment summary (no test metrics).
    experiment_summary = {
        "experiment": "phase2_logistic_regression_v1",
        "status": "COMPLETE_TRAIN_CALIBRATION_TEST_PREDICTIONS_LOCKED",
        "dataset": dataset_info,
        "split": split_info,
        "feature_configurations": {
            k: {"n_features": len(feature_lists[k]), "features": feature_lists[k]}
            for k in CONFIG_KEYS
        },
        "cv": {
            "method": "StratifiedGroupKFold",
            "n_splits": N_SPLITS,
            "shuffle": True,
            "random_state": RANDOM_STATE,
            "tuning_partition": "train",
            "shared_folds_across_configs": True,
            "fold_assignment_sha256": fold_assignment_sha,
            "selection_metric": "average_precision",
        },
        "selected_by_config": selected_hyperparameters,
        "config_comparison": config_summaries,
        "best_config_by_cv_average_precision": best_config,
        "models": {
            k: {
                "path": model_metadata["configs"][k]["model_path"],
                "sha256": model_metadata["configs"][k]["model_sha256"],
            }
            for k in CONFIG_KEYS
        },
        "predictions": {
            k: {
                "oof": model_metadata["configs"][k]["oof_predictions_path"],
                "calibration": model_metadata["configs"][k]["calibration_predictions_path"],
                "locked_test": model_metadata["configs"][k]["test_predictions_path"],
            }
            for k in CONFIG_KEYS
        },
        "test_metrics_computed": False,
        "test_labels_inspected": False,
        "test_locked": True,
        "other_algorithms_trained": False,
        "calibration_or_crc_implemented": False,
    }
    write_json(results_dir / "experiment_summary.json", experiment_summary)
    write_json(results_dir / "model_metadata.json", model_metadata)

    # Collect generated artifact hashes for a run manifest.
    artifact_paths = [
        split_metadata_path,
        results_dir / "cv_fold_assignments.csv",
        results_dir / "cv_hyperparameter_results.csv",
        results_dir / "cv_fold_metrics.csv",
        results_dir / "feature_lists.json",
        results_dir / "selected_hyperparameters.json",
        results_dir / "cv_search_results.json",
        results_dir / "dataset_and_split_hashes.json",
        results_dir / "split_hashes.json",
        results_dir / "experiment_summary.json",
        results_dir / "model_metadata.json",
    ]
    for k in CONFIG_KEYS:
        artifact_paths.extend(
            [
                models_dir / f"{k}_logistic_regression.joblib",
                results_dir / f"{k}_training_oof_predictions.csv",
                results_dir / f"{k}_calibration_predictions.csv",
                results_dir / f"{k}_locked_test_predictions.csv",
            ]
        )
    run_manifest = {
        "run": "phase2_logistic_regression_v1",
        "artifacts": [
            {"path": _rel(p), "sha256": sha256_file(p), "size_bytes": int(p.stat().st_size)}
            for p in artifact_paths
        ],
    }
    write_json(results_dir / "run_manifest.json", run_manifest)

    # Render final report with all required sections (test outcome appended/updated separately).
    report_text = render_report(
        dataset_info=dataset_info,
        split_metadata=split_metadata,
        feature_lists=feature_lists,
        selected_hyperparameters=selected_hyperparameters,
        all_param_results=all_param_results,
        all_fold_rows=all_fold_rows,
        config_summaries=config_summaries,
        best_config=best_config,
        model_metadata=model_metadata,
        experiment_summary=experiment_summary,
    )
    report_path = report_dir / "PHASE2_LOGISTIC_REGRESSION_REPORT.md"
    report_path.write_text(report_text, encoding="utf-8")
    return experiment_summary


def hashlib_sha256_text(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Report rendering
# ---------------------------------------------------------------------------
def _fmt(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}"


def render_report(
    *,
    dataset_info: Mapping[str, Any],
    split_metadata: Mapping[str, Any],
    feature_lists: Mapping[str, Sequence[str]],
    selected_hyperparameters: Mapping[str, Any],
    all_param_results: Sequence[Mapping[str, Any]],
    all_fold_rows: Sequence[Mapping[str, Any]],
    config_summaries: Mapping[str, Any],
    best_config: str,
    model_metadata: Mapping[str, Any],
    experiment_summary: Mapping[str, Any],
) -> str:
    lines: List[str] = []
    lines.append("# Phase 2 Logistic Regression Report")
    lines.append("")
    lines.append(
        "**Project:** Distribution-Free Conformal Risk Control for Selective Tool Execution and Hallucination Mitigation in Small Language Model Agents  "
    )
    lines.append("**Date:** 2026-12-29  ")
    lines.append("**Experiment:** Phase 2 first supervised ML experiment - Logistic Regression (A/B/C)  ")
    lines.append(
        "**Status:** COMPLETE - grouped CV on training partition; calibration preserved; locked test predictions generated; **no test performance computed or inspected**."
    )
    lines.append("")
    lines.append("## 1. Dataset details")
    lines.append("")
    lines.append(
        "Primary frozen cohort only: `data/processed/phase2_official_ast_v1.csv`. "
        "No guard-sensitivity rows, guard-only rows, RELEVANCE rows, or master-dataset substitutions were used."
    )
    lines.append("")
    lines.append("| Property | Value |")
    lines.append("|---|---|")
    lines.append(f"| Path | `{dataset_info['path']}` |")
    lines.append(f"| SHA-256 | `{dataset_info['sha256']}` |")
    lines.append(f"| Rows | {dataset_info['rows']:,} |")
    lines.append(f"| `y_loss=0` | {dataset_info['y_loss_0']:,} |")
    lines.append(f"| `y_loss=1` | {dataset_info['y_loss_1']:,} |")
    lines.append(
        "| Positive rate | "
        f"{dataset_info['y_loss_1'] / dataset_info['rows']:.4f} |"
    )
    lines.append(
        "| Structural missingness | "
        + ", ".join(f"`{k}`: {v}" for k, v in dataset_info["missing_counts"].items())
        + " |"
    )
    lines.append(
        f"| Dataset manifest | `{dataset_info['manifest_sha256_file']}` (`split_status` in frozen manifest remains `not_executed`; split executed separately under this modeling phase) |"
    )
    lines.append("")
    lines.append(
        "The frozen cohort and manifest were not modified. The locked split assignment was executed with the existing "
        "`src/prepare_phase2_grouped_split.py --mode execute` tool."
    )
    lines.append("")
    lines.append("## 2. Split sizes and distributions")
    lines.append("")
    lines.append(
        "The executed split script labels the middle partition `validation`; for this and all future Phase 2 experiments that partition is the **calibration** partition. "
        "The mapping is recorded in `results/phase2/split_metadata.json`."
    )
    lines.append("")
    lines.append("| Role | Source label | Rows | Fraction | `y_loss=0` | `y_loss=1` | Positive rate | Groups |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    source_labels = {
        role_alias: raw_label
        for raw_label, role_alias in split_metadata["split_assignment"][
            "split_label_mapping"
        ].items()
    }
    for role in ("train", "calibration", "test"):
        s = split_metadata["splits"][role]
        lines.append(
            f"| {role} | `{source_labels[role]}` | "
            f"{s['rows']:,} | {s['fraction']:.4f} | {s['y_loss_0']:,} | {s['y_loss_1']:,} | "
            f"{s['positive_rate']:.4f} | {s['groups']:,} |"
        )
    lines.append("")
    lines.append(
        f"- Split file: `{split_metadata['split_assignment']['path']}`  "
    )
    lines.append(
        f"- Split SHA-256: `{split_metadata['split_assignment']['sha256']}`  "
    )
    lines.append(
        f"- Group key: `{split_metadata['protocol']['group_key']}`; random state: `{split_metadata['protocol']['random_state']}`; "
        f"requested ratios: 50/25/25; zero group overlap: {split_metadata['protocol']['group_crossing_splits']} groups crossing splits; "
        f"pairwise overlaps: {split_metadata['protocol']['pairwise_group_overlap']}."
    )
    lines.append(
        "- This split is locked and must be reused unchanged by Random Forest, LightGBM, and Phase 3 CRC."
    )
    lines.append("")
    lines.append("### Category distributions by split")
    lines.append("")
    categories = split_metadata["category_list"]
    lines.append("| Category | Train | Calibration | Test |")
    lines.append("|---|---:|---:|---:|")
    for category in categories:
        vals = [
            split_metadata["splits"][role]["category_distribution"].get(str(category), 0)
            for role in ("train", "calibration", "test")
        ]
        lines.append(f"| `{category}` | {vals[0]} | {vals[1]} | {vals[2]} |")
    lines.append("")
    lines.append("## 3. Feature experiments")
    lines.append("")
    lines.append(
        "Feature definitions come from `src/phase2_common.py` and `reports/audits/FEATURE_CONFIGURATIONS.md`. "
        "The forbidden-predictor assertion `assert_no_forbidden_predictors()` ran before every feature matrix was created. "
        "No target, ground-truth, ID, raw-response, parser-gate, post-execution, grouping, or benchmark metadata was used as a predictor."
    )
    lines.append("")
    for key, title in (
        ("A", "Uncertainty only (7 features)"),
        ("B", "Uncertainty + schema/argument consistency (12 features)"),
        ("C", "Reduced 18 features (caveated existing set)"),
    ):
        lines.append(f"### Configuration {key} - {title}")
        lines.append("")
        lines.append(", ".join(f"`{f}`" for f in feature_lists[key]))
        lines.append("")
    lines.append("## 4. Hyperparameter search results")
    lines.append("")
    lines.append(
        "Grid: `C` in `[0.01, 0.1, 1, 10, 100]`; `class_weight` in `[None, balanced]`; `max_iter=5000`; "
        "`StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` on the **training partition only** "
        "(1,215 rows, 1,145 groups), with identical fold assignments for A, B, and C. "
        "Preprocessing (`SimpleImputer(strategy='median')` -> `StandardScaler`) was fit inside each training fold and again on the full training partition only. "
        "Primary selection metric: Average Precision (AP)."
    )
    lines.append("")
    lines.append("### Selected hyperparameters")
    lines.append("")
    lines.append("| Config | Features | C | class_weight | Selection metric |")
    lines.append("|---|---:|---:|---|---|")
    for key in CONFIG_KEYS:
        sel = selected_hyperparameters[key]
        lines.append(
            f"| {key} | {sel['n_features']} | {sel['C']:g} | `{sel['class_weight']}` | Average Precision |"
        )
    lines.append("")
    lines.append(
        f"Total grouped-CV fits: {len(CONFIG_KEYS)} configs x {len(C_GRID)} C values x {len(CLASS_WEIGHT_GRID)} class-weight options x {N_SPLITS} folds "
        f"= {len(all_fold_rows)} fold evaluations. All hyperparameter combinations evaluated: {len(all_param_results)}; "
        "full results are in `results/phase2/logistic_regression/cv_hyperparameter_results.csv` and `cv_search_results.json`."
    )
    lines.append("")
    lines.append("## 5. CV metrics (selected hyperparameters)")
    lines.append("")
    lines.append("### Mean and standard deviation across 5 grouped folds")
    lines.append("")
    metric_cols = list(METRIC_NAMES)
    header = "| Config | " + " | ".join(metric_cols) + " |"
    lines.append(header)
    lines.append("|---|" + "|".join(["---:"] * len(metric_cols)) + "|")
    for key in CONFIG_KEYS:
        mean = selected_hyperparameters[key]["cv_mean"]
        std = selected_hyperparameters[key]["cv_std"]
        cells = [f"{_fmt(mean[m])} ± {_fmt(std[m])}" for m in metric_cols]
        lines.append(f"| {key} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("### Each fold's performance (selected hyperparameters)")
    lines.append("")
    for key in CONFIG_KEYS:
        sel = selected_hyperparameters[key]
        selected_folds = [f for f in all_fold_rows if f["config"] == key and f["C"] == sel["C"] and f["class_weight"] == sel["class_weight"]]
        selected_folds = sorted(selected_folds, key=lambda r: r["fold"])
        lines.append(f"#### Configuration {key} (C={sel['C']:g}, class_weight=`{sel['class_weight']}`)")
        lines.append("")
        lines.append("| Fold | Valid rows | Valid positives | " + " | ".join(metric_cols) + " |")
        lines.append("|---:|---:|---:|" + "|".join(["---:"] * len(metric_cols)) + "|")
        for r in selected_folds:
            cells = [f"{r[m]:.4f}" for m in metric_cols]
            lines.append(
                f"| {r['fold']} | {r['n_valid']} | {r['n_valid_positive']} | " + " | ".join(cells) + " |"
            )
        lines.append("")
    lines.append("## 6. Feature-configuration comparison and best configuration")
    lines.append("")
    lines.append("| Config | Features | Selected C | Selected class_weight | Mean CV AP | Std CV AP | Mean ROC-AUC | Mean Log Loss |")
    lines.append("|---|---:|---:|---|---:|---:|---:|---:|")
    for key in CONFIG_KEYS:
        sel = selected_hyperparameters[key]
        lines.append(
            f"| {key} | {sel['n_features']} | {sel['C']:g} | `{sel['class_weight']}` | "
            f"{sel['cv_mean']['average_precision']:.4f} | {sel['cv_std']['average_precision']:.4f} | "
            f"{sel['cv_mean']['roc_auc']:.4f} | {sel['cv_mean']['log_loss']:.4f} |"
        )
    lines.append("")
    lines.append(
        f"**Best configuration by primary CV metric (Average Precision): `{best_config}`.** "
        "This ranking is based only on grouped CV on the training partition; calibration labels were not used for tuning and test performance was not computed or inspected. "
        "For Configuration C, rubric-proxy/correlation caveats from `FEATURE_CONFIGURATIONS.md` still apply; the comparison is diagnostic and does not by itself establish deployability."
    )
    lines.append("")
    lines.append("## 7. Model artifacts")
    lines.append("")
    lines.append("All fitted pipelines use scikit-learn `Pipeline`/`ColumnTransformer` with fold-internal median imputation and standard scaling. No preprocessing was fit on calibration or test data.")
    lines.append("")
    lines.append("| Config | Model path | Model SHA-256 | Selected C | class_weight | Features |")
    lines.append("|---|---|---|---:|---|---:|")
    for key in CONFIG_KEYS:
        meta = model_metadata["configs"][key]
        lines.append(
            f"| {key} | `{meta['model_path']}` | `{meta['model_sha256']}` | "
            f"{meta['selected_hyperparameters']['C']:g} | `{meta['selected_hyperparameters']['class_weight']}` | {meta['n_features']} |"
        )
    lines.append("")
    lines.append("Additional saved artifacts:")
    lines.append("")
    lines.append("- `results/phase2/split_metadata.json` - locked split protocol, counts, category distributions, hashes")
    lines.append("- `data/processed/phase2_official_ast_split_v1.csv` - deterministic split assignment (id, candidate_row_index, group_id_near_0.9, split)")
    lines.append("- `results/phase2/logistic_regression/cv_fold_assignments.csv` - shared training folds (fold ids per training row)")
    lines.append("- `results/phase2/logistic_regression/cv_fold_metrics.csv` - all fold-level CV metrics for all hyperparameter combinations")
    lines.append("- `results/phase2/logistic_regression/cv_hyperparameter_results.csv` - mean/std CV metrics per hyperparameter combination")
    lines.append("- `results/phase2/logistic_regression/cv_search_results.json` - full search results and selected hyperparameters")
    lines.append("- `results/phase2/logistic_regression/selected_hyperparameters.json` - selected C/class_weight per config")
    lines.append("- `results/phase2/logistic_regression/feature_lists.json` - exact feature lists A/B/C")
    lines.append("- `results/phase2/logistic_regression/model_metadata.json` - model/dataset/split/preprocessing metadata and hashes")
    lines.append("- `results/phase2/logistic_regression/experiment_summary.json` - overall summary (no test metrics)")
    lines.append("- `results/phase2/logistic_regression/dataset_and_split_hashes.json` and `split_hashes.json` - hash traceability")
    lines.append("- `models/logistic_regression/{A,B,C}_logistic_regression.joblib` - three fitted models")
    lines.append("- `results/phase2/logistic_regression/{A,B,C}_training_oof_predictions.csv` - OOF risk scores for training rows")
    lines.append("- `results/phase2/logistic_regression/{A,B,C}_calibration_predictions.csv` - calibration risk scores + labels preserved for CRC")
    lines.append("- `results/phase2/logistic_regression/{A,B,C}_locked_test_predictions.csv` - locked test risk scores (no labels, no metrics)")
    lines.append("- `results/phase2/logistic_regression/run_manifest.json` - SHA-256 inventory of generated artifacts")
    lines.append("")
    lines.append("## 8. Automated tests")
    lines.append("")
    lines.append(
        "Automated tests are in `tests/test_phase2_logistic_regression.py` and cover feature selection, forbidden-feature rejection, "
        "zero group overlap, fold reproducibility/identical folds across configs, missing-value handling (median, not zero), model fitting, "
        "probability validity, model save/load consistency, and absence of calibration/test leakage. Test outcome: see `results/phase2_logistic_regression/pytest_results.txt` (recorded in pytest_results.txt)."
    )
    lines.append("")
    lines.append("## 9. Limitations")
    lines.append("")
    lines.append("- Only Logistic Regression was trained in this task; no Random Forest, LightGBM, calibration, or CRC was executed.")
    lines.append("- Test labels were not used for tuning, metrics, or inspection; test generalization performance is intentionally unknown and must not be claimed.")
    lines.append("- Calibration predictions are preserved for later conformal risk control; no Platt scaling, isotonic calibration, or CRC was implemented.")
    lines.append("- The primary cohort contains only official AST labels from the frozen Phase 2 dataset; the 33 integrity-guard rows remain excluded from primary training (they are whole-response integrity failures, not official AST checker failures).")
    lines.append("- Six structural-missing rows in the primary cohort involve `schema_complexity`, `argument_count_ratio`, and `query_tool_cosine`; median imputation was fit inside training only and missing values were not replaced with zero. Imputation may lose information and is a documented limitation.")
    lines.append("- Configuration C includes schema/argument and length/call-count/query-similarity features that may be rubric proxies or benchmark artifacts; its CV result is caveated and requires ablation/subgroup diagnostics before deployment claims.")
    lines.append("- Cross-validation metrics are training-partition grouped CV estimates, not final locked-test estimates; no nested hyperparameter selection was performed.")
    lines.append("- Human adjudication of disputed records (including `simple_363`) remains pending; no labels were altered.")
    lines.append("")
    lines.append("## 10. Remaining work")
    lines.append("")
    lines.append("- Train Random Forest and LightGBM on the exact same locked split and feature configurations A/B/C, reusing this split assignment and preprocessing discipline.")
    lines.append("- Compare all algorithms on grouped CV AP and secondary metrics, with ablation/diagnostics for Configuration C.")
    lines.append("- Perform Phase 3 probability calibration (e.g., Platt/isotonic) and conformal risk control using the preserved calibration partition and explicit safety/selective-execution objectives.")
    lines.append("- Keep the locked test set untouched until the pre-specified final evaluation stage; report final test performance only then, with the pre-registered protocol.")
    lines.append("- Resolve label-policy and human-adjudication issues before any final deployment claim.")
    lines.append("")
    return "\n".join(lines)


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run complete Phase 2 Logistic Regression pipeline on frozen primary cohort."
    )
    parser.add_argument("--cohort", type=Path, default=OFFICIAL_COHORT_CSV)
    parser.add_argument("--split", type=Path, default=SPLIT_CSV)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--results-dir", type=Path, default=LR_RESULTS_DIR)
    parser.add_argument("--report-dir", type=Path, default=LR_REPORTS_DIR)
    parser.add_argument("--split-metadata", type=Path, default=SPLIT_METADATA_JSON)
    args = parser.parse_args(argv)
    summary = run_experiment(
        cohort_csv=args.cohort,
        split_csv=args.split,
        models_dir=args.models_dir,
        results_dir=args.results_dir,
        report_dir=args.report_dir,
        split_metadata_path=args.split_metadata,
    )
    print("Phase 2 Logistic Regression experiment complete.")
    print(f"Dataset rows: {summary['dataset']['rows']}")
    print(f"Best config by CV AP: {summary['best_config_by_cv_average_precision']}")
    for key in CONFIG_KEYS:
        sel = summary["selected_by_config"][key]
        print(
            f"  {key}: C={sel['C']:g}, class_weight={sel['class_weight']}, "
            f"mean AP={sel['cv_mean']['average_precision']:.4f}, "
            f"mean ROC-AUC={sel['cv_mean']['roc_auc']:.4f}"
        )
    print("Locked test predictions saved; no test metrics computed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
