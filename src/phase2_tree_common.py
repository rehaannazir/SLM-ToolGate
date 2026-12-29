"""Shared infrastructure for Phase 2 Random Forest and LightGBM experiments.

This module provides deterministic validation, shared-fold loading, median-
imputation pipelines, randomized hyperparameter search, artifact generation,
and category-wise training OOF diagnostics. It never modifies the frozen
cohort, locked split, feature configurations, or Logistic Regression
artifacts, and never computes test-set performance.
"""
from __future__ import annotations

import json
import platform
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline

from phase2_common import (
    DATASET_MANIFEST_JSON,
    FEATURE_CONFIGS,
    FEATURE_CONFIG_A,
    FEATURE_CONFIG_B,
    FEATURE_CONFIG_C,
    OFFICIAL_COHORT_CSV,
    ROOT,
    assert_no_forbidden_predictors,
    sha256_file,
)
from phase2_logistic_regression import (
    compute_metrics,
    select_features,
    validate_and_load_split,
    validate_dataset,
)

# ---------------------------------------------------------------------------
# Fixed protocol constants
# ---------------------------------------------------------------------------
GROUP_COLUMN = "group_id_near_0.9"
TARGET_COLUMN = "y_loss"
CONFIG_KEYS: Tuple[str, ...] = ("A", "B", "C")
N_SPLITS = 5
RANDOM_STATE = 42
SEARCH_N_JOBS = 5

EXPECTED_DATASET_SHA256 = (
    "8c9a838c3c285e4ce9ff858ceb1e52536a172e09a4b4cd3eb0c9c17a0fb86abd"
)
EXPECTED_SPLIT_SHA256 = (
    "787086867b9ff8f9ae34cb68d6a6416472c63e5741cc48bffd3fc5a83ddd25a1"
)
EXPECTED_FOLD_ASSIGNMENTS_SHA256 = (
    "9f3e5ec1a6a48f9aa359022d8aa1be8f28e9d2fc0d625f3764f82d5f035daf27"
)
EXPECTED_SPLIT_METADATA_SHA256 = (
    "eda205cb7b9384a9a8f97caa5fef5dd71032a8812df2aa2d7c68f7d51a66b2e2"
)
EXPECTED_MANIFEST_SHA256 = (
    "ac7060cfede1b9f636d2bb8ed5c5a28e14b76aeabafe05eb533c2aeff660bf25"
)
EXPECTED_FEATURE_CONFIGS_SHA256 = (
    "733ba6818c43b4c438788b95ecda3fa047178da49f73640930d9a63d4f27f5fc"
)

SPLIT_CSV = OFFICIAL_COHORT_CSV.parent / "phase2_official_ast_split_v1.csv"
SPLIT_METADATA_JSON = ROOT / "results" / "phase2" / "split_metadata.json"

LR_RESULTS_DIR = ROOT / "results" / "phase2" / "logistic_regression"
LR_MODELS_DIR = ROOT / "models" / "logistic_regression"
LR_FOLD_ASSIGNMENTS_CSV = LR_RESULTS_DIR / "cv_fold_assignments.csv"
LR_MODEL_METADATA_JSON = LR_RESULTS_DIR / "model_metadata.json"
LR_SELECTED_HYPERPARAMETERS_JSON = LR_RESULTS_DIR / "selected_hyperparameters.json"
LR_CV_FOLD_METRICS_CSV = LR_RESULTS_DIR / "cv_fold_metrics.csv"
LR_RUN_MANIFEST_JSON = LR_RESULTS_DIR / "run_manifest.json"

EXPECTED_SPLIT_ROWS = {"train": 1215, "calibration": 608, "test": 608}
EXPECTED_SPLIT_GROUPS = {"train": 1145, "calibration": 573, "test": 578}
EXPECTED_TRAIN_POSITIVES = 287
EXPECTED_TRAIN_GROUPS = 1145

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
NEGATED_SCORING_NAMES = frozenset({"log_loss", "brier_score"})

# Category-wise OOF AP is only reported when both classes are present and the
# category has enough support for a non-misleading descriptive AP estimate.
MIN_CATEGORY_OOF_N = 20
MIN_CATEGORY_OOF_CLASS_COUNT = 5

# ---------------------------------------------------------------------------
# Generic IO and formatting helpers
# ---------------------------------------------------------------------------


def rel_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return rel_path(value)
    raise TypeError(f"Object of type {type(value)!r} is not JSON serializable")


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default)
        + "\n",
        encoding="utf-8",
    )


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def mean_std(
    fold_records: Sequence[Mapping[str, float]],
) -> Tuple[Dict[str, float], Dict[str, float]]:
    means: Dict[str, float] = {}
    stds: Dict[str, float] = {}
    for metric in METRIC_NAMES:
        values = np.asarray([float(r[metric]) for r in fold_records], dtype=float)
        means[metric] = float(np.mean(values))
        stds[metric] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    return means, stds


# ---------------------------------------------------------------------------
# Frozen-data, split, and exact shared-fold verification
# ---------------------------------------------------------------------------


def verify_frozen_inputs(
    *,
    expected_dataset_sha256: str = EXPECTED_DATASET_SHA256,
    expected_split_sha256: str = EXPECTED_SPLIT_SHA256,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any], Dict[str, Any]]:
    """Validate the frozen cohort, manifest, and locked split hashes."""
    if sha256_file(DATASET_MANIFEST_JSON) != EXPECTED_MANIFEST_SHA256:
        raise ValueError("Frozen dataset manifest SHA-256 mismatch")
    if sha256_file(SPLIT_METADATA_JSON) != EXPECTED_SPLIT_METADATA_SHA256:
        raise ValueError("Split metadata SHA-256 mismatch")
    if sha256_file(ROOT / "results" / "phase2_feature_configurations.json") != (
        EXPECTED_FEATURE_CONFIGS_SHA256
    ):
        raise ValueError("Frozen feature-configurations SHA-256 mismatch")
    df, dataset_info = validate_dataset(
        OFFICIAL_COHORT_CSV, expected_sha256=expected_dataset_sha256
    )
    merged, split_info = validate_and_load_split(
        df, SPLIT_CSV, expected_sha256=expected_split_sha256
    )
    if split_info["row_counts"] != EXPECTED_SPLIT_ROWS:
        raise ValueError(f"Unexpected split row counts: {split_info['row_counts']}")
    if split_info["group_counts"] != EXPECTED_SPLIT_GROUPS:
        raise ValueError(
            f"Unexpected split group counts: {split_info['group_counts']}"
        )
    if any(split_info["pairwise_group_overlap"].values()):
        raise ValueError("Group overlap detected across locked partitions")
    # Verify exact canonical feature definitions and forbidden-predictor guard.
    canonical = {"A": FEATURE_CONFIG_A, "B": FEATURE_CONFIG_B, "C": FEATURE_CONFIG_C}
    for key in CONFIG_KEYS:
        if list(FEATURE_CONFIGS[key]) != list(canonical[key]):
            raise AssertionError(f"Feature configuration {key} drifted from canonical")
        assert_no_forbidden_predictors(
            list(FEATURE_CONFIGS[key]), context=f"phase2 tree config {key}"
        )
    return df, merged, dataset_info, split_info


def load_shared_folds(
    train_df: pd.DataFrame,
    fold_assignments_csv: Path = LR_FOLD_ASSIGNMENTS_CSV,
    *,
    expected_sha256: str = EXPECTED_FOLD_ASSIGNMENTS_SHA256,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], pd.DataFrame, Dict[str, Any]]:
    """Load and verify the exact Logistic Regression CV fold assignments.

    Returns positional (train_indices, validation_indices) fold pairs in the
    same fold order (0..4) used by Logistic Regression, a typed fold frame,
    and verification metadata.
    """
    if not fold_assignments_csv.exists():
        raise FileNotFoundError(
            f"Logistic Regression fold assignments missing: {fold_assignments_csv}"
        )
    actual_sha = sha256_file(fold_assignments_csv)
    if actual_sha != expected_sha256:
        raise ValueError(
            f"Fold assignment SHA-256 mismatch: {actual_sha} != {expected_sha256}"
        )
    lr_meta = read_json(LR_MODEL_METADATA_JSON)
    lr_fold_sha = lr_meta.get("cv_protocol", {}).get("fold_assignment_sha256")
    if lr_fold_sha != actual_sha:
        raise ValueError(
            "Logistic Regression model metadata fold hash does not match the "
            f"fold assignment file: {lr_fold_sha} != {actual_sha}"
        )
    raw = pd.read_csv(fold_assignments_csv, dtype=str, keep_default_na=False)
    expected_cols = [
        "id",
        "candidate_row_index",
        "y_loss",
        GROUP_COLUMN,
        "fold",
    ]
    if list(raw.columns) != expected_cols:
        raise ValueError(f"Unexpected fold assignment schema: {list(raw.columns)}")
    if len(raw) != len(train_df):
        raise ValueError(
            f"Fold rows {len(raw)} != training partition rows {len(train_df)}"
        )
    if raw["id"].duplicated().any():
        raise ValueError("Fold assignment contains duplicate IDs")
    if raw["id"].tolist() != train_df["id"].tolist():
        raise ValueError("Fold assignment IDs/order do not match training partition")
    if raw["candidate_row_index"].astype(int).tolist() != (
        train_df["candidate_row_index"].astype(int).tolist()
    ):
        raise ValueError("Fold assignment candidate_row_index mismatch")
    if raw["y_loss"].astype(int).tolist() != (
        train_df[TARGET_COLUMN].astype(int).tolist()
    ):
        raise ValueError("Fold assignment y_loss mismatch with training labels")
    if raw[GROUP_COLUMN].tolist() != train_df[GROUP_COLUMN].astype(str).tolist():
        raise ValueError("Fold assignment group IDs do not match training partition")

    typed = pd.DataFrame(
        {
            "id": raw["id"].astype(str),
            "candidate_row_index": raw["candidate_row_index"].astype(int),
            "y_loss": raw["y_loss"].astype(int),
            GROUP_COLUMN: raw[GROUP_COLUMN].astype(str),
            "fold": raw["fold"].astype(int),
        }
    )
    if set(typed["fold"].unique()) != set(range(N_SPLITS)):
        raise ValueError(f"Unexpected fold labels: {sorted(typed['fold'].unique())}")
    if typed["fold"].isna().any():
        raise ValueError("Unassigned training rows in fold assignments")

    groups = train_df[GROUP_COLUMN].astype(str).to_numpy()
    y = train_df[TARGET_COLUMN].astype(int).to_numpy()
    fold_values = typed["fold"].to_numpy(dtype=int)
    folds: List[Tuple[np.ndarray, np.ndarray]] = []
    fold_details: List[Dict[str, Any]] = []
    for fold_id in range(N_SPLITS):
        train_idx = np.flatnonzero(fold_values != fold_id).astype(int)
        val_idx = np.flatnonzero(fold_values == fold_id).astype(int)
        if len(val_idx) == 0 or len(train_idx) == 0:
            raise AssertionError(f"Empty train/validation fold {fold_id}")
        if len(set(groups[train_idx]) & set(groups[val_idx])) != 0:
            raise AssertionError(f"Group overlap inside CV fold {fold_id}")
        if len(set(y[train_idx])) < 2 or len(set(y[val_idx])) < 2:
            raise AssertionError(f"Fold {fold_id} is missing a class")
        folds.append((train_idx, val_idx))
        fold_details.append(
            {
                "fold_id": fold_id,
                "n_train": int(len(train_idx)),
                "n_valid": int(len(val_idx)),
                "n_valid_positives": int(y[val_idx].sum()),
                "n_valid_groups": int(len(set(groups[val_idx]))),
                "n_train_groups": int(len(set(groups[train_idx]))),
                "group_overlap": 0,
            }
        )
    # Every training row belongs to exactly one validation fold.
    all_val = np.concatenate([va for _, va in folds])
    if sorted(all_val.tolist()) != list(range(len(train_df))):
        raise AssertionError("Validation folds do not cover training rows once each")
    # Pairwise disjoint groups across validation folds.
    val_group_sets = [set(groups[va]) for _, va in folds]
    for i in range(N_SPLITS):
        for j in range(i + 1, N_SPLITS):
            if val_group_sets[i] & val_group_sets[j]:
                raise AssertionError(f"Groups shared across folds {i} and {j}")
    info = {
        "path": rel_path(fold_assignments_csv),
        "sha256": actual_sha,
        "matches_logistic_regression": True,
        "logistic_regression_metadata_fold_sha256": lr_fold_sha,
        "n_splits": N_SPLITS,
        "n_rows": int(len(typed)),
        "fold_counts": {
            str(k): int(v) for k, v in typed["fold"].value_counts().sort_index().items()
        },
        "fold_positive_counts": {
            str(k): int(v)
            for k, v in typed.groupby("fold")["y_loss"].sum().sort_index().items()
        },
        "folds": fold_details,
    }
    return folds, typed, info


# ---------------------------------------------------------------------------
# Pipeline and preprocessing helpers
# ---------------------------------------------------------------------------


def make_tree_pipeline(features: Sequence[str], classifier: Any) -> Pipeline:
    """Pipeline with fold-internal median imputation (no StandardScaler)."""
    feature_list = list(features)
    numeric = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])
    preprocess = ColumnTransformer(
        transformers=[("numeric", numeric, feature_list)],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline(
        steps=[
            ("preprocess", preprocess),
            ("classifier", classifier),
        ]
    )


def extract_imputer_statistics(model: Pipeline, features: Sequence[str]) -> Dict[str, float]:
    preprocess = model.named_steps["preprocess"]
    numeric = preprocess.named_transformers_["numeric"]
    imputer = numeric.named_steps["imputer"]
    acceleration = list(numeric.named_steps)
    if acceleration != ["imputer"]:
        raise AssertionError(f"Unexpected preprocessing steps: {acceleration}")
    return {str(f): float(v) for f, v in zip(features, imputer.statistics_)}


def make_scoring() -> Dict[str, Any]:
    return {
        "average_precision": "average_precision",
        "roc_auc": "roc_auc",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
        "balanced_accuracy": "balanced_accuracy",
        "log_loss": "neg_log_loss",
        "brier_score": "neg_brier_score",
    }


# ---------------------------------------------------------------------------
# Randomized search
# ---------------------------------------------------------------------------


def _strip_prefix(params: Mapping[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in params.items():
        name = key.split("classifier__", 1)[1] if key.startswith("classifier__") else key
        out[name] = value
    return out


def _params_json(params: Mapping[str, Any]) -> str:
    return json.dumps(dict(sorted(params.items())), sort_keys=True, default=str)


def _format_param_value(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def run_randomized_search(
    *,
    config_key: str,
    pipeline_factory: Callable[..., Pipeline],
    param_distributions: Mapping[str, Sequence[Any]],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    folds: Sequence[Tuple[np.ndarray, np.ndarray]],
    n_iter: int,
    random_state: int = RANDOM_STATE,
    n_jobs: int = SEARCH_N_JOBS,
) -> Dict[str, Any]:
    """Run one controlled RandomizedSearchCV on training data with shared folds.

    Returns candidate-level search rows, fold-level metric rows, and selected
    best parameters/metrics. Calibration and test data are never passed here.
    """
    features = list(X_train.columns)
    estimator = pipeline_factory(features)
    prefixed = {
        f"classifier__{name}": list(values)
        for name, values in param_distributions.items()
    }
    scoring = make_scoring()
    search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=prefixed,
        n_iter=n_iter,
        scoring=scoring,
        cv=list(folds),
        refit=False,
        random_state=random_state,
        n_jobs=n_jobs,
        pre_dispatch="2*n_jobs",
        error_score="raise",
        return_train_score=False,
    )
    start = time.perf_counter()
    search.fit(X_train, y_train)
    duration = time.perf_counter() - start
    cv = search.cv_results_
    n_candidates = len(cv["params"])
    if n_candidates != n_iter:
        raise AssertionError(
            f"RandomizedSearchCV produced {n_candidates} candidates, expected {n_iter}"
        )

    param_names = list(param_distributions.keys())
    candidate_rows: List[Dict[str, Any]] = []
    fold_rows: List[Dict[str, Any]] = []

    for cand_idx in range(n_candidates):
        raw_params = {
            k: _format_param_value(v)
            for k, v in sorted(_strip_prefix(cv["params"][cand_idx]).items())
        }
        candidate_fold_rows: List[Dict[str, Any]] = []
        for fold_id, (tr_idx, va_idx) in enumerate(folds):
            metrics: Dict[str, float] = {}
            for metric in METRIC_NAMES:
                key = f"split{fold_id}_test_{metric}"
                val = float(cv[key][cand_idx])
                if metric in NEGATED_SCORING_NAMES:
                    val = -val
                metrics[metric] = val
            # Validate finite metric values.
            if not all(np.isfinite(v) for v in metrics.values()):
                raise AssertionError(
                    f"Non-finite CV metric for config {config_key} candidate {cand_idx}"
                )
            fold_row: Dict[str, Any] = {
                "config": config_key,
                "candidate_id": int(cand_idx),
                "fold_id": int(fold_id),
                "n_train": int(len(tr_idx)),
                "n_valid": int(len(va_idx)),
                "n_valid_positive": int(y_train.iloc[va_idx].sum()),
            }
            for name in param_names:
                fold_row[name] = raw_params.get(name)
            fold_row.update(metrics)
            candidate_fold_rows.append(fold_row)
            fold_rows.append(fold_row)

        means, stds = mean_std(candidate_fold_rows)
        # Cross-check our computed mean AP against sklearn's cv_results mean.
        sklearn_mean_ap = float(cv["mean_test_average_precision"][cand_idx])
        if not np.isclose(
            means["average_precision"], sklearn_mean_ap, rtol=0, atol=1e-12
        ):
            raise AssertionError(
                "Recomputed mean AP disagrees with RandomizedSearchCV mean AP"
            )
        candidate_row: Dict[str, Any] = {
            "config": config_key,
            "candidate_id": int(cand_idx),
            "params_json": _params_json(raw_params),
        }
        for name in param_names:
            candidate_row[name] = raw_params.get(name)
        for metric in METRIC_NAMES:
            candidate_row[f"mean_{metric}"] = means[metric]
            candidate_row[f"std_{metric}"] = stds[metric]
        candidate_row["_mean"] = means
        candidate_row["_std"] = stds
        candidate_row["_params"] = raw_params
        candidate_row["_fold_rows"] = sorted(
            candidate_fold_rows, key=lambda r: r["fold_id"]
        )
        candidate_row["_params_json"] = _params_json(raw_params)
        candidate_rows.append(candidate_row)

    # Rank candidates by highest mean CV AP; deterministic tie-breakers:
    # higher mean ROC-AUC, lower mean log loss, then parameter JSON string.
    ranked_indices = sorted(
        range(n_candidates),
        key=lambda i: (
            -candidate_rows[i]["_mean"]["average_precision"],
            -candidate_rows[i]["_mean"]["roc_auc"],
            candidate_rows[i]["_mean"]["log_loss"],
            candidate_rows[i]["_params_json"],
        ),
    )
    best_idx = ranked_indices[0]
    for rank, idx in enumerate(ranked_indices, start=1):
        candidate_rows[idx]["rank"] = int(rank)
        candidate_rows[idx]["selected"] = bool(idx == best_idx)
    by_candidate_id = {c["candidate_id"]: c for c in candidate_rows}
    for row in fold_rows:
        candidate = by_candidate_id[row["candidate_id"]]
        row["rank"] = int(candidate["rank"])
        row["selected"] = bool(candidate["selected"])

    best = candidate_rows[best_idx]
    # Public candidate/fold rows without internal metadata fields.
    public_candidates = [
        {k: v for k, v in row.items() if not k.startswith("_")}
        for row in candidate_rows
    ]
    return {
        "config": config_key,
        "candidates": public_candidates,
        "fold_rows": fold_rows,
        "best": {
            "candidate_id": int(best["candidate_id"]),
            "params": best["_params"],
            "mean": best["_mean"],
            "std": best["_std"],
            "fold_metrics": best["_fold_rows"],
        },
        "n_iter": int(n_iter),
        "random_state": int(random_state),
        "duration_seconds": float(duration),
        "scoring_names": list(METRIC_NAMES),
    }


# ---------------------------------------------------------------------------
# Category-wise training OOF diagnostics
# ---------------------------------------------------------------------------


def build_category_oof_diagnostics(
    *,
    algorithm: str,
    algorithm_display: str,
    config_key: str,
    train_df: pd.DataFrame,
    y_train: Sequence[int] | np.ndarray | pd.Series,
    oof_probabilities: Sequence[float] | np.ndarray,
) -> pd.DataFrame:
    """Descriptive category-wise training OOF diagnostics.

    No calibration or test labels or predictions are used. AP is only computed
    when both classes are present and category support meets the minimum
    thresholds; otherwise it is left blank and marked insufficient.
    """
    y = np.asarray(y_train, dtype=int)
    p = np.asarray(oof_probabilities, dtype=float)
    if len(y) != len(train_df) or len(p) != len(train_df):
        raise ValueError("OOF diagnostics inputs are not aligned")
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Invalid OOF probabilities")
    categories = sorted(train_df["category_short"].astype(str).unique().tolist())
    rows: List[Dict[str, Any]] = []
    for category in categories:
        mask = train_df["category_short"].astype(str).eq(category).to_numpy()
        n = int(mask.sum())
        y_cat = y[mask]
        p_cat = p[mask]
        n_pos = int((y_cat == 1).sum())
        n_neg = int((y_cat == 0).sum())
        both_classes = n_pos > 0 and n_neg > 0
        reliable = bool(
            both_classes
            and n >= MIN_CATEGORY_OOF_N
            and min(n_pos, n_neg) >= MIN_CATEGORY_OOF_CLASS_COUNT
        )
        if reliable:
            ap = float(average_precision_score(y_cat, p_cat))
            computed = True
            reason = ""
        else:
            ap = np.nan
            computed = False
            if not both_classes:
                reason = "single_class_in_training_oof"
            else:
                reason = (
                    f"insufficient_sample_n={n}_min_class={min(n_pos, n_neg)}"
                )
        rows.append(
            {
                "algorithm": algorithm,
                "algorithm_display": algorithm_display,
                "config": config_key,
                "category": category,
                "n": n,
                "y_loss_0": n_neg,
                "y_loss_1": n_pos,
                "failure_rate": (float(n_pos / n) if n else np.nan),
                "failure_rate_pct": (
                    float(n_pos / n * 100.0) if n else np.nan
                ),
                "oof_average_precision": ap,
                "oof_ap_computed": computed,
                "oof_ap_reliable": reliable,
                "insufficient_samples": not reliable,
                "insufficiency_reason": reason,
                "min_n_required": MIN_CATEGORY_OOF_N,
                "min_class_count_required": MIN_CATEGORY_OOF_CLASS_COUNT,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Complete benchmark runner
# ---------------------------------------------------------------------------


def _snapshot_lr_artifacts() -> Dict[str, str]:
    paths: List[Path] = []
    if LR_RESULTS_DIR.exists():
        paths.extend(sorted(p for p in LR_RESULTS_DIR.rglob("*") if p.is_file()))
    if LR_MODELS_DIR.exists():
        paths.extend(sorted(p for p in LR_MODELS_DIR.rglob("*") if p.is_file()))
    return {rel_path(p): sha256_file(p) for p in paths}


def _verify_lr_artifacts_unchanged(before: Mapping[str, str]) -> None:
    after = _snapshot_lr_artifacts()
    if after != dict(before):
        added = sorted(set(after) - set(before))
        removed = sorted(set(before) - set(after))
        changed = sorted(
            k for k in set(before) & set(after) if before[k] != after[k]
        )
        raise RuntimeError(
            "Logistic Regression artifacts changed during tree experiment: "
            f"added={added}, removed={removed}, changed={changed}"
        )


def run_tree_benchmark(
    *,
    algorithm: str,
    algorithm_display: str,
    pipeline_factory: Callable[..., Pipeline],
    param_distributions: Mapping[str, Sequence[Any]],
    n_iter: int,
    fixed_estimator_params: Mapping[str, Any],
    library_version: str,
    models_dir: Path,
    results_dir: Path,
    random_state: int = RANDOM_STATE,
    search_n_jobs: int = SEARCH_N_JOBS,
) -> Dict[str, Any]:
    """Execute a full train/CV/OOF/final-fit/prediction benchmark.

    Test partition labels are never inspected, and no test or calibration
    performance metrics are computed.
    """
    lr_before = _snapshot_lr_artifacts()
    df, merged, dataset_info, split_info = verify_frozen_inputs()
    if sha256_file(OFFICIAL_COHORT_CSV) != EXPECTED_DATASET_SHA256:
        raise RuntimeError("Primary cohort hash mismatch before training")
    if sha256_file(SPLIT_CSV) != EXPECTED_SPLIT_SHA256:
        raise RuntimeError("Locked split hash mismatch before training")
    if sha256_file(LR_FOLD_ASSIGNMENTS_CSV) != EXPECTED_FOLD_ASSIGNMENTS_SHA256:
        raise RuntimeError("Shared fold assignment hash mismatch before training")

    train_df = merged[merged["split"].eq("train")].reset_index(drop=True)
    cal_df = merged[merged["split"].eq("calibration")].reset_index(drop=True)
    test_df = merged[merged["split"].eq("test")].reset_index(drop=True)
    if len(train_df) != 1215 or len(cal_df) != 608 or len(test_df) != 608:
        raise ValueError("Unexpected partition lengths")

    y_train = train_df[TARGET_COLUMN].astype(int).reset_index(drop=True)
    if int(y_train.sum()) != EXPECTED_TRAIN_POSITIVES:
        raise ValueError("Unexpected training positive count")
    groups_train = train_df[GROUP_COLUMN].astype(str).reset_index(drop=True)
    if groups_train.nunique() != EXPECTED_TRAIN_GROUPS:
        raise ValueError("Unexpected training group count")

    folds, fold_df, fold_info = load_shared_folds(train_df)
    fold_lookup = fold_df.set_index("id")["fold"].to_dict()
    fold_ids = np.array([fold_lookup[i] for i in train_df["id"]], dtype=int)
    if not np.array_equal(fold_ids, fold_df["fold"].to_numpy(dtype=int)):
        raise AssertionError("Fold ID order does not match training row order")

    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    # Preserve exact shared fold file bytes in algorithm results directory.
    fold_out_path = results_dir / "fold_assignments.csv"
    shutil.copyfile(LR_FOLD_ASSIGNMENTS_CSV, fold_out_path)
    if sha256_file(fold_out_path) != EXPECTED_FOLD_ASSIGNMENTS_SHA256:
        raise AssertionError("Copied fold_assignments.csv hash mismatch")

    lr_metadata = read_json(LR_MODEL_METADATA_JSON)
    lr_selected = read_json(LR_SELECTED_HYPERPARAMETERS_JSON)

    all_candidate_rows: List[Dict[str, Any]] = []
    all_fold_rows: List[Dict[str, Any]] = []
    feature_lists: Dict[str, List[str]] = {}
    selected_payload: Dict[str, Any] = {}
    config_meta: Dict[str, Any] = {}
    oof_frames: List[pd.DataFrame] = []
    cal_frames: List[pd.DataFrame] = []
    test_frames: List[pd.DataFrame] = []
    category_diag_frames: List[pd.DataFrame] = []

    for config_key in CONFIG_KEYS:
        X_train, features = select_features(train_df, config_key)
        X_cal, _ = select_features(cal_df, config_key)
        X_test, _ = select_features(test_df, config_key)
        feature_lists[config_key] = list(features)
        if list(features) != list(FEATURE_CONFIGS[config_key]):
            raise AssertionError(f"Feature list mismatch for config {config_key}")

        search_result = run_randomized_search(
            config_key=config_key,
            pipeline_factory=pipeline_factory,
            param_distributions=param_distributions,
            X_train=X_train,
            y_train=y_train,
            folds=folds,
            n_iter=n_iter,
            random_state=random_state,
            n_jobs=search_n_jobs,
        )
        best_params = dict(search_result["best"]["params"])
        # Enrich candidate/fold rows with exact valid group counts and selected marker.
        for cand in search_result["candidates"]:
            cand["n_features"] = len(features)
        for row in search_result["fold_rows"]:
            fold_id = int(row["fold_id"])
            row["n_valid_groups"] = fold_info["folds"][fold_id]["n_valid_groups"]
        for row in search_result["best"]["fold_metrics"]:
            row["n_valid_groups"] = fold_info["folds"][int(row["fold_id"])][
                "n_valid_groups"
            ]
        all_candidate_rows.extend(search_result["candidates"])
        all_fold_rows.extend(search_result["fold_rows"])

        # Training OOF predictions using exact shared folds.
        oof_prob = np.full(len(train_df), np.nan, dtype=float)
        oof_fold = np.full(len(train_df), -1, dtype=int)
        fold_imputer_stats: Dict[str, Dict[str, float]] = {}
        for fold_id, (tr_idx, va_idx) in enumerate(folds):
            fold_model = pipeline_factory(features, **best_params)
            fold_model.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
            fold_prob = fold_model.predict_proba(X_train.iloc[va_idx])[:, 1]
            oof_prob[va_idx] = fold_prob
            oof_fold[va_idx] = fold_id
            fold_imputer_stats[str(fold_id)] = extract_imputer_statistics(
                fold_model, features
            )
        if not np.isfinite(oof_prob).all() or (oof_prob < 0).any() or (oof_prob > 1).any():
            raise AssertionError(f"Invalid OOF probabilities for config {config_key}")
        if oof_fold.tolist() != fold_ids.tolist():
            raise AssertionError(f"OOF fold IDs mismatch for config {config_key}")
        oof_aggregate = compute_metrics(y_train.to_numpy(), oof_prob)
        oof_frame = pd.DataFrame(
            {
                "algorithm": algorithm,
                "config": config_key,
                "id": train_df["id"].astype(str).to_numpy(),
                "y_loss": y_train.to_numpy(),
                "fold_id": oof_fold,
                "raw_probability": oof_prob,
            }
        )
        oof_frames.append(oof_frame)

        # Category-wise training OOF diagnostics (training predictions only).
        category_diag_frames.append(
            build_category_oof_diagnostics(
                algorithm=algorithm,
                algorithm_display=algorithm_display,
                config_key=config_key,
                train_df=train_df,
                y_train=y_train.to_numpy(),
                oof_probabilities=oof_prob,
            )
        )

        # Final pipeline fit on complete training partition only.
        final_model = pipeline_factory(features, **best_params)
        final_model.fit(X_train, y_train)
        final_imputer_stats = extract_imputer_statistics(final_model, features)
        model_path = models_dir / f"{config_key}_{algorithm}.joblib"
        joblib.dump(final_model, model_path, compress=0)
        model_sha = sha256_file(model_path)

        # Calibration predictions: no labels in file, no labels used in fit.
        cal_prob = final_model.predict_proba(X_cal)[:, 1]
        if not np.isfinite(cal_prob).all() or (cal_prob < 0).any() or (cal_prob > 1).any():
            raise AssertionError(
                f"Invalid calibration probabilities for config {config_key}"
            )
        cal_frame = pd.DataFrame(
            {
                "algorithm": algorithm,
                "config": config_key,
                "id": cal_df["id"].astype(str).to_numpy(),
                "raw_probability": cal_prob,
            }
        )
        cal_frames.append(cal_frame)

        # Locked test predictions: never access test labels or metrics.
        test_prob = final_model.predict_proba(X_test)[:, 1]
        if not np.isfinite(test_prob).all() or (test_prob < 0).any() or (test_prob > 1).any():
            raise AssertionError(
                f"Invalid locked test probabilities for config {config_key}"
            )
        test_frame = pd.DataFrame(
            {
                "algorithm": algorithm,
                "config": config_key,
                "id": test_df["id"].astype(str).to_numpy(),
                "raw_probability": test_prob,
            }
        )
        test_frames.append(test_frame)

        best = search_result["best"]
        selected_entry = {
            "config": config_key,
            "n_features": len(features),
            "features": list(features),
            "selected_parameters": best_params,
            "selection_metric": "average_precision",
            "cv_mean": best["mean"],
            "cv_std": best["std"],
            "n_search_candidates": int(search_result["n_iter"]),
            "search_random_state": int(search_result["random_state"]),
            "selected_fold_metrics": sorted(
                best["fold_metrics"], key=lambda r: r["fold_id"]
            ),
            "oof_aggregate_metrics": oof_aggregate,
        }
        selected_payload[config_key] = selected_entry

        config_meta[config_key] = {
            "config": config_key,
            "n_features": len(features),
            "features": list(features),
            "selected_hyperparameters": best_params,
            "selection_metric": "average_precision",
            "n_search_candidates": int(search_result["n_iter"]),
            "search_duration_seconds": float(search_result["duration_seconds"]),
            "cv_mean": best["mean"],
            "cv_std": best["std"],
            "selected_fold_metrics": selected_entry["selected_fold_metrics"],
            "oof_aggregate_metrics": oof_aggregate,
            "imputer_statistics": final_imputer_stats,
            "fold_imputer_statistics": fold_imputer_stats,
            "model_path": rel_path(model_path),
            "model_sha256": model_sha,
            "n_train_rows": int(len(train_df)),
            "n_calibration_rows": int(len(cal_df)),
            "n_test_rows": int(len(test_df)),
        }

    # Combined artifact tables.
    search_df = pd.DataFrame(all_candidate_rows)
    param_names = list(param_distributions.keys())
    base_cols = ["config", "candidate_id", "rank", "selected", "params_json"]
    metric_cols = [
        col
        for metric in METRIC_NAMES
        for col in (f"mean_{metric}", f"std_{metric}")
    ]
    search_cols = base_cols + param_names + metric_cols
    remaining = [c for c in search_df.columns if c not in search_cols]
    search_df = search_df[search_cols + remaining]
    search_df = search_df.sort_values(
        ["config", "candidate_id"], kind="stable"
    ).reset_index(drop=True)

    fold_metric_df = pd.DataFrame(all_fold_rows)
    fold_base_cols = [
        "config",
        "candidate_id",
        "fold_id",
        "rank",
        "selected",
        "n_train",
        "n_valid",
        "n_valid_positive",
        "n_valid_groups",
    ]
    fold_cols = fold_base_cols + param_names + list(METRIC_NAMES)
    extra_fold = [c for c in fold_metric_df.columns if c not in fold_cols]
    fold_metric_df = fold_metric_df[fold_cols + extra_fold]
    fold_metric_df = fold_metric_df.sort_values(
        ["config", "candidate_id", "fold_id"], kind="stable"
    ).reset_index(drop=True)

    hyper_path = results_dir / "hyperparameter_search_results.csv"
    fold_metrics_path = results_dir / "cv_fold_metrics.csv"
    write_csv(hyper_path, search_df)
    write_csv(fold_metrics_path, fold_metric_df)

    selected_path = results_dir / "selected_hyperparameters.json"
    feature_path = results_dir / "feature_lists.json"
    write_json(selected_path, selected_payload)
    write_json(feature_path, feature_lists)

    oof_df = pd.concat(oof_frames, ignore_index=True)
    cal_df_out = pd.concat(cal_frames, ignore_index=True)
    test_df_out = pd.concat(test_frames, ignore_index=True)
    # Enforce no label leakage into calibration/test prediction files.
    for frame, label in ((cal_df_out, "calibration"), (test_df_out, "test")):
        if TARGET_COLUMN in frame.columns or "loss" in frame.columns:
            raise AssertionError(f"{label} prediction file would contain labels")
    oof_path = results_dir / "oof_training_predictions.csv"
    cal_path = results_dir / "calibration_predictions.csv"
    test_path = results_dir / "locked_test_predictions.csv"
    write_csv(oof_path, oof_df)
    write_csv(cal_path, cal_df_out)
    write_csv(test_path, test_df_out)

    category_df = pd.concat(category_diag_frames, ignore_index=True)
    category_diag_path = results_dir / "category_wise_oof_diagnostics.csv"
    write_csv(category_diag_path, category_df)

    # Snapshot hashes of generated numeric artifacts used by metadata/hashes.
    generated_hashes = {
        "fold_assignments": sha256_file(fold_out_path),
        "cv_fold_metrics": sha256_file(fold_metrics_path),
        "hyperparameter_search_results": sha256_file(hyper_path),
        "selected_hyperparameters": sha256_file(selected_path),
        "feature_lists": sha256_file(feature_path),
        "oof_training_predictions": sha256_file(oof_path),
        "calibration_predictions": sha256_file(cal_path),
        "locked_test_predictions": sha256_file(test_path),
        "category_wise_oof_diagnostics": sha256_file(category_diag_path),
        "models": {
            cfg: sha256_file(models_dir / f"{cfg}_{algorithm}.joblib")
            for cfg in CONFIG_KEYS
        },
    }

    metadata = {
        "pipeline_version": f"phase2_{algorithm}_v1",
        "algorithm": algorithm_display,
        "algorithm_key": algorithm,
        "target": TARGET_COLUMN,
        "positive_label": 1,
        "group_key": GROUP_COLUMN,
        "dataset": dataset_info,
        "split": split_info,
        "split_metadata_sha256": sha256_file(SPLIT_METADATA_JSON),
        "fold_protocol": {
            "method": "StratifiedGroupKFold (reused exactly from Logistic Regression)",
            "n_splits": N_SPLITS,
            "tuning_partition": "train",
            "matches_logistic_regression": True,
            "fold_assignments_file": rel_path(fold_out_path),
            "fold_assignment_sha256": fold_info["sha256"],
            "fold_counts": fold_info["fold_counts"],
            "fold_positive_counts": fold_info["fold_positive_counts"],
            "fold_details": fold_info["folds"],
            "shared_folds_across_configs": True,
            "logistic_regression_source_path": rel_path(LR_FOLD_ASSIGNMENTS_CSV),
        },
        "search_protocol": {
            "method": "RandomizedSearchCV",
            "n_iter": int(n_iter),
            "cv_folds": N_SPLITS,
            "random_state": int(random_state),
            "randomized_search_n_jobs": int(search_n_jobs),
            "selection_metric": "average_precision",
            "selection_rule": "highest mean CV AP; tie-break mean ROC-AUC, lower log-loss, params JSON",
            "scoring_metrics": list(METRIC_NAMES),
            "threshold_for_precision_recall_f1": 0.50,
            "param_distributions": {
                key: list(values) for key, values in param_distributions.items()
            },
            "fixed_estimator_params": dict(fixed_estimator_params),
        },
        "preprocessing": {
            "type": "ColumnTransformer + SimpleImputer(strategy='median') only",
            "imputation_strategy": "median",
            "imputation_fit_partition": "inside each CV training fold and full training partition only",
            "standard_scaler_used": False,
            "zero_replacement_used": False,
        },
        "environment": {
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "sklearn_version": sklearn.__version__,
            "joblib_version": joblib.__version__,
            "algorithm_library_version": library_version,
        },
        "no_test_metrics_computed": True,
        "test_labels_not_inspected": True,
        "calibration_labels_used_for_training_or_tuning": False,
        "test_labels_used_for_training_tuning_or_metrics": False,
        "calibration_or_crc_or_threshold_selection_implemented": False,
        "configs": config_meta,
        "artifacts": {
            "results_dir": rel_path(results_dir),
            "models_dir": rel_path(models_dir),
            "fold_assignments": rel_path(fold_out_path),
            "cv_fold_metrics": rel_path(fold_metrics_path),
            "hyperparameter_search_results": rel_path(hyper_path),
            "selected_hyperparameters": rel_path(selected_path),
            "feature_lists": rel_path(feature_path),
            "oof_training_predictions": rel_path(oof_path),
            "calibration_predictions": rel_path(cal_path),
            "locked_test_predictions": rel_path(test_path),
            "category_wise_oof_diagnostics": rel_path(category_diag_path),
            "models": {
                cfg: rel_path(models_dir / f"{cfg}_{algorithm}.joblib")
                for cfg in CONFIG_KEYS
            },
            "hashes": generated_hashes,
        },
        "preserved_logistic_regression_artifacts": {
            "unchanged": True,
            "n_files_checked": len(lr_before),
            "run_manifest_sha256": sha256_file(LR_RUN_MANIFEST_JSON),
            "reference_selected_hyperparameters_sha256": sha256_file(
                LR_SELECTED_HYPERPARAMETERS_JSON
            ),
        },
    }
    metadata_path = results_dir / "model_metadata.json"
    write_json(metadata_path, metadata)

    hashes_payload = {
        "dataset": {
            "path": rel_path(OFFICIAL_COHORT_CSV),
            "sha256": sha256_file(OFFICIAL_COHORT_CSV),
            "expected_sha256": EXPECTED_DATASET_SHA256,
        },
        "split": {
            "path": rel_path(SPLIT_CSV),
            "sha256": sha256_file(SPLIT_CSV),
            "expected_sha256": EXPECTED_SPLIT_SHA256,
        },
        "split_metadata": {
            "path": rel_path(SPLIT_METADATA_JSON),
            "sha256": sha256_file(SPLIT_METADATA_JSON),
        },
        "dataset_manifest": {
            "path": rel_path(DATASET_MANIFEST_JSON),
            "sha256": sha256_file(DATASET_MANIFEST_JSON),
        },
        "feature_configurations": {
            "path": rel_path(ROOT / "results" / "phase2_feature_configurations.json"),
            "sha256": sha256_file(ROOT / "results" / "phase2_feature_configurations.json"),
        },
        "fold_assignments": {
            "path": rel_path(fold_out_path),
            "sha256": sha256_file(fold_out_path),
            "source_logistic_regression_path": rel_path(LR_FOLD_ASSIGNMENTS_CSV),
            "source_logistic_regression_sha256": sha256_file(LR_FOLD_ASSIGNMENTS_CSV),
            "matches_logistic_regression": True,
        },
        "logistic_regression_preserved": {
            "unchanged": True,
            "n_files_checked": len(lr_before),
            "run_manifest_sha256": sha256_file(LR_RUN_MANIFEST_JSON),
            "reference_run_manifest": rel_path(LR_RUN_MANIFEST_JSON),
        },
        "generated_artifacts": generated_hashes,
    }
    hashes_path = results_dir / "hashes.json"
    write_json(hashes_path, hashes_payload)

    # Verify frozen inputs and LR preservation again BEFORE writing manifest.
    if sha256_file(OFFICIAL_COHORT_CSV) != EXPECTED_DATASET_SHA256:
        raise RuntimeError("Primary cohort hash mismatch after training")
    if sha256_file(SPLIT_CSV) != EXPECTED_SPLIT_SHA256:
        raise RuntimeError("Locked split hash mismatch after training")
    if sha256_file(LR_FOLD_ASSIGNMENTS_CSV) != EXPECTED_FOLD_ASSIGNMENTS_SHA256:
        raise RuntimeError("Shared fold assignment hash mismatch after training")
    _verify_lr_artifacts_unchanged(lr_before)

    # Write manifest inventory last (excluding the manifest itself).
    artifact_paths: List[Path] = [
        fold_out_path,
        hyper_path,
        fold_metrics_path,
        selected_path,
        feature_path,
        oof_path,
        cal_path,
        test_path,
        category_diag_path,
        metadata_path,
        hashes_path,
    ]
    for cfg in CONFIG_KEYS:
        artifact_paths.append(models_dir / f"{cfg}_{algorithm}.joblib")
    manifest_payload = {
        "run": f"phase2_{algorithm}_v1",
        "algorithm": algorithm_display,
        "algorithm_key": algorithm,
        "test_locked": True,
        "no_test_metrics_computed": True,
        "artifacts": [
            {
                "path": rel_path(p),
                "sha256": sha256_file(p),
                "size_bytes": int(p.stat().st_size),
            }
            for p in artifact_paths
        ],
    }
    manifest_path = results_dir / "manifest.json"
    write_json(manifest_path, manifest_payload)

    return {
        "algorithm": algorithm,
        "algorithm_display": algorithm_display,
        "selected": {
            key: {
                "selected_parameters": selected_payload[key]["selected_parameters"],
                "cv_mean": selected_payload[key]["cv_mean"],
                "cv_std": selected_payload[key]["cv_std"],
                "oof_aggregate_metrics": selected_payload[key]["oof_aggregate_metrics"],
            }
            for key in CONFIG_KEYS
        },
        "results_dir": rel_path(results_dir),
        "models_dir": rel_path(models_dir),
        "dataset_sha256": sha256_file(OFFICIAL_COHORT_CSV),
        "split_sha256": sha256_file(SPLIT_CSV),
        "fold_assignments_sha256": fold_info["sha256"],
        "n_train": len(train_df),
        "n_calibration": len(cal_df),
        "n_test": len(test_df),
    }
