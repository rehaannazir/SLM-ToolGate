"""Build Phase 2 cross-algorithm comparison artifacts and Markdown report.

Reads existing Logistic Regression artifacts without modifying them, reads the
new Random Forest and LightGBM artifacts, verifies their manifests and frozen
hashes, computes descriptive comparison tables and category-wise training OOF
diagnostics, and writes:
  - results/phase2/tree_models_comparison.csv
  - results/phase2/tree_models_fold_metrics.csv
  - results/phase2/tree_models_category_oof_diagnostics.csv
  - results/phase2/tree_models_category_counts.csv
  - reports/phase2/PHASE2_TREE_MODELS_COMPARISON.md

No test labels are inspected and no test performance is computed. Calibration
and test rows are used only for descriptive category counts.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from phase2_common import ROOT, sha256_file
from phase2_logistic_regression import (
    CONFIG_KEYS,
    compute_metrics,
    select_features,
    validate_and_load_split,
    validate_dataset,
)
from phase2_tree_common import (
    EXPECTED_DATASET_SHA256,
    EXPECTED_FOLD_ASSIGNMENTS_SHA256,
    EXPECTED_SPLIT_SHA256,
    GROUP_COLUMN,
    LR_FOLD_ASSIGNMENTS_CSV,
    LR_MODEL_METADATA_JSON,
    LR_RESULTS_DIR,
    LR_SELECTED_HYPERPARAMETERS_JSON,
    METRIC_NAMES,
    N_SPLITS,
    build_category_oof_diagnostics,
    mean_std,
    read_json,
    rel_path,
    verify_frozen_inputs,
    write_csv,
    write_json,
)

RF_RESULTS_DIR = ROOT / "results" / "phase2" / "random_forest"
LGBM_RESULTS_DIR = ROOT / "results" / "phase2" / "lightgbm"
RF_MODELS_DIR = ROOT / "models" / "random_forest"
LGBM_MODELS_DIR = ROOT / "models" / "lightgbm"

COMPARISON_CSV = ROOT / "results" / "phase2" / "tree_models_comparison.csv"
FOLD_CSV = ROOT / "results" / "phase2" / "tree_models_fold_metrics.csv"
CATEGORY_OOF_CSV = (
    ROOT / "results" / "phase2" / "tree_models_category_oof_diagnostics.csv"
)
CATEGORY_COUNTS_CSV = (
    ROOT / "results" / "phase2" / "tree_models_category_counts.csv"
)
REPORT_PATH = ROOT / "reports" / "phase2" / "PHASE2_TREE_MODELS_COMPARISON.md"

ALGORITHM_SPECS = [
    (
        "logistic_regression",
        "Logistic Regression",
        LR_RESULTS_DIR,
        ROOT / "models" / "logistic_regression",
    ),
    ("random_forest", "Random Forest", RF_RESULTS_DIR, RF_MODELS_DIR),
    ("lightgbm", "LightGBM", LGBM_RESULTS_DIR, LGBM_MODELS_DIR),
]


def _fmt(value: float, digits: int = 4) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    return f"{value:.{digits}f}"


def _verify_manifest(results_dir: Path) -> None:
    manifest = read_json(results_dir / "manifest.json")
    for entry in manifest["artifacts"]:
        path = ROOT / entry["path"]
        if not path.exists():
            raise FileNotFoundError(f"Manifest artifact missing: {path}")
        actual = sha256_file(path)
        if actual != entry["sha256"]:
            raise ValueError(f"Manifest hash mismatch for {path}")
        if path.stat().st_size != entry["size_bytes"]:
            raise ValueError(f"Manifest size mismatch for {path}")
    hashes = read_json(results_dir / "hashes.json")
    if hashes["dataset"]["sha256"] != EXPECTED_DATASET_SHA256:
        raise ValueError("Tree results hashes.json dataset hash mismatch")
    if hashes["split"]["sha256"] != EXPECTED_SPLIT_SHA256:
        raise ValueError("Tree results hashes.json split hash mismatch")
    if hashes["fold_assignments"]["sha256"] != EXPECTED_FOLD_ASSIGNMENTS_SHA256:
        raise ValueError("Tree results hashes.json fold hash mismatch")


def _load_algorithm_results() -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Load existing LR + new RF/LGBM selected results without retraining."""
    rows: List[Dict[str, Any]] = []
    fold_rows: List[Dict[str, Any]] = []

    # Existing Logistic Regression artifacts (read-only).
    lr_meta = read_json(LR_MODEL_METADATA_JSON)
    lr_sel = read_json(LR_SELECTED_HYPERPARAMETERS_JSON)
    lr_oof_metrics: Dict[str, Dict[str, float]] = {}
    for config_key in CONFIG_KEYS:
        meta_cfg = lr_meta["configs"][config_key]
        sel_cfg = lr_sel[config_key]
        params = dict(meta_cfg["selected_hyperparameters"])
        mean = dict(meta_cfg["cv_mean"])
        std = dict(meta_cfg["cv_std"])
        oof = pd.read_csv(
            LR_RESULTS_DIR / f"{config_key}_training_oof_predictions.csv"
        )
        oof_metrics = compute_metrics(oof["y_loss"], oof["oof_risk_score"])
        lr_oof_metrics[config_key] = oof_metrics
        row: Dict[str, Any] = {
            "algorithm": "Logistic Regression",
            "algorithm_key": "logistic_regression",
            "config": config_key,
            "n_features": len(meta_cfg["features"]),
            "selected_hyperparameters_json": json.dumps(
                params, sort_keys=True, default=str
            ),
            "oof_average_precision": oof_metrics["average_precision"],
            "oof_roc_auc": oof_metrics["roc_auc"],
        }
        for metric in METRIC_NAMES:
            row[f"mean_{metric}"] = mean[metric]
            row[f"std_{metric}"] = std[metric]
        rows.append(row)
        for fold_metric in meta_cfg["selected_fold_metrics"]:
            fold_rows.append(
                {
                    "algorithm": "Logistic Regression",
                    "algorithm_key": "logistic_regression",
                    "config": config_key,
                    "fold_id": int(fold_metric.get("fold_id", fold_metric.get("fold"))),
                    "n_valid": int(fold_metric["n_valid"]),
                    "n_valid_positive": int(fold_metric["n_valid_positive"]),
                    **{metric: float(fold_metric[metric]) for metric in METRIC_NAMES},
                }
            )

    # Random Forest and LightGBM artifacts (manifest verified read-only).
    for algorithm_key, display, results_dir, models_dir in ALGORITHM_SPECS[1:]:
        _verify_manifest(results_dir)
        meta = read_json(results_dir / "model_metadata.json")
        selected = read_json(results_dir / "selected_hyperparameters.json")
        for config_key in CONFIG_KEYS:
            meta_cfg = meta["configs"][config_key]
            params = dict(meta_cfg["selected_hyperparameters"])
            mean = meta_cfg["cv_mean"]
            std = meta_cfg["cv_std"]
            oof = pd.read_csv(results_dir / "oof_training_predictions.csv")
            oof_c = oof[oof["config"].eq(config_key)]
            oof_metrics = compute_metrics(
                oof_c["y_loss"], oof_c["raw_probability"]
            )
            # Use selected_hyperparameters.json values as a consistency check.
            if not np.isclose(
                mean["average_precision"],
                selected[config_key]["cv_mean"]["average_precision"],
                atol=1e-12,
            ):
                raise AssertionError("CV mean mismatch between artifacts")
            row = {
                "algorithm": display,
                "algorithm_key": algorithm_key,
                "config": config_key,
                "n_features": len(meta_cfg["features"]),
                "selected_hyperparameters_json": json.dumps(
                    params, sort_keys=True, default=str
                ),
                "oof_average_precision": oof_metrics["average_precision"],
                "oof_roc_auc": oof_metrics["roc_auc"],
            }
            for metric in METRIC_NAMES:
                row[f"mean_{metric}"] = mean[metric]
                row[f"std_{metric}"] = std[metric]
            rows.append(row)
            for fold_metric in meta_cfg["selected_fold_metrics"]:
                fold_rows.append(
                    {
                        "algorithm": display,
                        "algorithm_key": algorithm_key,
                        "config": config_key,
                        "fold_id": int(fold_metric["fold_id"]),
                        "n_valid": int(fold_metric["n_valid"]),
                        "n_valid_positive": int(
                            fold_metric["n_valid_positive"]
                        ),
                        **{
                            metric: float(fold_metric[metric])
                            for metric in METRIC_NAMES
                        },
                    }
                )

    comparison_df = pd.DataFrame(rows)
    fold_df = pd.DataFrame(fold_rows)
    ordering = {"logistic_regression": 0, "random_forest": 1, "lightgbm": 2}
    comparison_df["_ord"] = comparison_df["algorithm_key"].map(ordering)
    comparison_df["_cfg"] = comparison_df["config"].map({"A": 0, "B": 1, "C": 2})
    comparison_df = comparison_df.sort_values(["_ord", "_cfg"]).drop(
        columns=["_ord", "_cfg"]
    ).reset_index(drop=True)
    fold_df["_ord"] = fold_df["algorithm_key"].map(ordering)
    fold_df["_cfg"] = fold_df["config"].map({"A": 0, "B": 1, "C": 2})
    fold_df = fold_df.sort_values(["_ord", "_cfg", "fold_id"]).drop(
        columns=["_ord", "_cfg"]
    ).reset_index(drop=True)
    return comparison_df, fold_df, {"lr_oof_metrics": lr_oof_metrics}


def _build_category_tables(
    train_df: pd.DataFrame, merged: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Training-only OOF category diagnostics + descriptive partition counts."""
    category_frames: List[pd.DataFrame] = []
    lr_meta = read_json(LR_MODEL_METADATA_JSON)
    for config_key in CONFIG_KEYS:
        oof = pd.read_csv(
            LR_RESULTS_DIR / f"{config_key}_training_oof_predictions.csv"
        )
        # Join categories onto training-only OOF rows; verify alignment/labels.
        merged_train = train_df[["id", "category_short", "y_loss"]].copy()
        tmp = oof[["id", "y_loss", "oof_risk_score"]].merge(
            merged_train, on="id", how="inner", suffixes=("_oof", "_train")
        )
        if len(tmp) != len(train_df):
            raise AssertionError("LR OOF rows do not cover training partition")
        if tmp["y_loss_oof"].astype(int).tolist() != tmp["y_loss_train"].astype(int).tolist():
            raise AssertionError("LR OOF labels do not match training labels")
        # Reorder to canonical train order.
        tmp = tmp.set_index("id").loc[train_df["id"]].reset_index()
        frame = build_category_oof_diagnostics(
            algorithm="logistic_regression",
            algorithm_display="Logistic Regression",
            config_key=config_key,
            train_df=train_df,
            y_train=train_df["y_loss"].astype(int).to_numpy(),
            oof_probabilities=tmp["oof_risk_score"].to_numpy(),
        )
        category_frames.append(frame)
    for results_dir, algorithm_key, display in (
        (RF_RESULTS_DIR, "random_forest", "Random Forest"),
        (LGBM_RESULTS_DIR, "lightgbm", "LightGBM"),
    ):
        frame = pd.read_csv(results_dir / "category_wise_oof_diagnostics.csv")
        if len(frame) != 3 * train_df["category_short"].nunique():
            raise AssertionError(f"Unexpected category diagnostics size for {algorithm_key}")
        category_frames.append(frame)
    category_oof_df = pd.concat(category_frames, ignore_index=True)

    # Descriptive partition category counts only (no labels/performance).
    categories = sorted(merged["category_short"].astype(str).unique().tolist())
    counts = pd.crosstab(merged["category_short"], merged["split"]).reindex(
        index=categories, columns=["train", "calibration", "test"], fill_value=0
    )
    count_rows: List[Dict[str, Any]] = []
    for category in categories:
        train_n = int(counts.loc[category, "train"])
        cal_n = int(counts.loc[category, "calibration"])
        test_n = int(counts.loc[category, "test"])
        total_n = train_n + cal_n + test_n
        count_rows.append(
            {
                "category": category,
                "train_count": train_n,
                "calibration_count": cal_n,
                "test_count": test_n,
                "total_count": total_n,
                "train_pct": float(train_n / 1215 * 100.0),
                "calibration_pct": float(cal_n / 608 * 100.0),
                "test_pct": float(test_n / 608 * 100.0),
            }
        )
    category_counts_df = pd.DataFrame(count_rows)
    return category_oof_df, category_counts_df


def _fold_ap_map(fold_df: pd.DataFrame, algorithm: str, config: str) -> Dict[int, float]:
    sub = fold_df[
        fold_df["algorithm"].eq(algorithm) & fold_df["config"].eq(config)
    ]
    return {int(r["fold_id"]): float(r["average_precision"]) for _, r in sub.iterrows()}


def _paired_fold_delta(
    fold_df: pd.DataFrame, algorithm: str, left: str, right: str
) -> Dict[str, float]:
    left_map = _fold_ap_map(fold_df, algorithm, left)
    right_map = _fold_ap_map(fold_df, algorithm, right)
    deltas = np.asarray(
        [left_map[i] - right_map[i] for i in range(N_SPLITS)], dtype=float
    )
    return {
        "mean_delta": float(np.mean(deltas)),
        "std_delta": float(np.std(deltas, ddof=1)),
        "wins": int((deltas > 0).sum()),
        "n": int(len(deltas)),
        "deltas": [float(x) for x in deltas],
    }


def _selected_params_text(algorithm_key: str, comparison_df: pd.DataFrame) -> str:
    lines: List[str] = []
    if algorithm_key == "logistic_regression":
        lines.append("**Logistic Regression (existing, unmodified):**")
        lines.append("")
        for _, row in comparison_df[
            comparison_df["algorithm_key"].eq(algorithm_key)
        ].iterrows():
            params = json.loads(row["selected_hyperparameters_json"])
            lines.append(
                f"- Config {row['config']}: `C={params['C']:g}`, "
                f"`class_weight={params['class_weight']}`, "
                f"`max_iter={params['max_iter']}`"
            )
        lines.append("")
    elif algorithm_key == "random_forest":
        lines.append(
            "**Random Forest:** fixed estimator parameters `random_state=42`, "
            "`n_jobs=1`; `RandomizedSearchCV(n_iter=25, cv=5 shared folds, "
            "random_state=42)` per feature configuration."
        )
        lines.append("")
        for _, row in comparison_df[
            comparison_df["algorithm_key"].eq(algorithm_key)
        ].iterrows():
            lines.append(
                f"- Config {row['config']}: `{row['selected_hyperparameters_json']}`"
            )
        lines.append("")
    else:
        lines.append(
            "**LightGBM (4.7.0):** fixed estimator parameters `objective=binary`, "
            "`subsample_freq=1`, `random_state=42`, `verbosity=-1`, `n_jobs=1`, "
            "`deterministic=True`; `RandomizedSearchCV(n_iter=30, cv=5 shared folds, "
            "random_state=42)` per feature configuration. `class_weight` was not "
            "combined with `is_unbalance` or `scale_pos_weight`."
        )
        lines.append("")
        for _, row in comparison_df[
            comparison_df["algorithm_key"].eq(algorithm_key)
        ].iterrows():
            lines.append(
                f"- Config {row['config']}: `{row['selected_hyperparameters_json']}`"
            )
        lines.append("")
    return "\n".join(lines)


def render_report(
    comparison_df: pd.DataFrame,
    fold_df: pd.DataFrame,
    category_oof_df: pd.DataFrame,
    category_counts_df: pd.DataFrame,
) -> str:
    lines: List[str] = []
    lines.append("# Phase 2 Tree Models Comparison: Logistic Regression, Random Forest, and LightGBM")
    lines.append("")
    lines.append(
        "**Project:** Distribution-Free Conformal Risk Control for Selective Tool Execution and Hallucination Mitigation in Small Language Model Agents  "
    )
    lines.append("**Date:** 2026-12-29  ")
    lines.append(
        "**Scope:** Complete Phase 2 training, grouped-CV evaluation, and cross-algorithm comparison for Random Forest and LightGBM against existing Logistic Regression.  "
    )
    lines.append(
        "**Status:** All six tree-model experiments completed; locked test predictions saved; calibration labels not used for tuning; **no test performance computed or inspected**; no probability calibration, threshold selection, or CRC implemented."
    )
    lines.append("")
    lines.append("## 1. Protocol and input verification")
    lines.append("")
    lines.append(
        "| Input / invariant | Verified value |"
    )
    lines.append("|---|---|")
    lines.append(
        f"| Primary cohort | `data/processed/phase2_official_ast_v1.csv`; 2,431 rows; 1,838 `y_loss=0`; 593 `y_loss=1`; SHA-256 `{EXPECTED_DATASET_SHA256}` |"
    )
    lines.append(
        f"| Locked split | `data/processed/phase2_official_ast_split_v1.csv`; train 1,215 / calibration 608 / test 608; SHA-256 `{EXPECTED_SPLIT_SHA256}` |"
    )
    lines.append(
        f"| Split label role mapping | source `validation` -> canonical `calibration`; `results/phase2/split_metadata.json` SHA-256 `{sha256_file(ROOT / 'results' / 'phase2' / 'split_metadata.json')}` |"
    )
    lines.append(
        f"| Shared CV folds | Exact Logistic Regression `cv_fold_assignments.csv` reused; SHA-256 `{EXPECTED_FOLD_ASSIGNMENTS_SHA256}`; 5 folds; 1,215 training rows; no group overlap inside/across folds |"
    )
    lines.append(
        "| Feature configurations | Canonical A (7), B (12), C (18) from `src/phase2_common.py`; forbidden-predictor assertion passed before every feature matrix |"
    )
    lines.append(
        "| Preprocessing | `ColumnTransformer` + `SimpleImputer(strategy='median')` only for RF/LGBM; fitted inside each CV training fold and full training partition; no `StandardScaler`, no zero replacement |"
    )
    lines.append(
        "| Frozen data and Logistic Regression preservation | Dataset, split, fold, and LR artifact hashes verified unchanged before and after each tree training run; existing LR artifacts were read-only in this task |"
    )
    lines.append(
        "| Environment | Python 3.13; scikit-learn 1.8.0; LightGBM 4.7.0; NumPy 2.3.4; pandas 2.3.3; joblib 1.5.3 |"
    )
    lines.append("")
    lines.append(
        "Primary selection metric was mean CV Average Precision (AP) across the exact five shared grouped folds on the training partition only. Precision, recall, and F1 use a fixed threshold of 0.50 with `zero_division=0`; no threshold optimization was performed. Standard deviations are sample standard deviations (`ddof=1`) across the five folds."
    )
    lines.append("")

    lines.append("## 2. Aggregate comparison")
    lines.append("")
    lines.append(
        "| Algorithm | Features | Mean CV AP | Std CV AP | Mean ROC-AUC | Mean Precision@0.50 | Mean Recall@0.50 | Mean F1@0.50 |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for _, row in comparison_df.iterrows():
        lines.append(
            f"| {row['algorithm']} | {row['config']} | "
            f"{_fmt(row['mean_average_precision'])} | {_fmt(row['std_average_precision'])} | "
            f"{_fmt(row['mean_roc_auc'])} | {_fmt(row['mean_precision'])} | "
            f"{_fmt(row['mean_recall'])} | {_fmt(row['mean_f1'])} |"
        )
    lines.append("")
    lines.append(
        "Additional secondary metrics (mean ± sample std across folds):"
    )
    lines.append("")
    lines.append(
        "| Algorithm | Features | ROC-AUC | Precision@0.50 | Recall@0.50 | F1@0.50 | Balanced accuracy | Log loss | Brier score |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for _, row in comparison_df.iterrows():
        cells = []
        for metric in (
            "roc_auc",
            "precision",
            "recall",
            "f1",
            "balanced_accuracy",
            "log_loss",
            "brier_score",
        ):
            cells.append(
                f"{_fmt(row[f'mean_{metric}'])} ± {_fmt(row[f'std_{metric}'])}"
            )
        lines.append(
            f"| {row['algorithm']} | {row['config']} | " + " | ".join(cells) + " |"
        )
    lines.append("")
    lines.append(
        "Training OOF aggregate diagnostics (saved OOF predictions, not used to alter selected hyperparameters):"
    )
    lines.append("")
    lines.append("| Algorithm | Features | OOF AP | OOF ROC-AUC |")
    lines.append("|---|---:|---:|---:|")
    for _, row in comparison_df.iterrows():
        lines.append(
            f"| {row['algorithm']} | {row['config']} | "
            f"{_fmt(row['oof_average_precision'])} | {_fmt(row['oof_roc_auc'])} |"
        )
    lines.append("")
    lines.append(
        "Note: aggregate OOF metrics concatenate held-out fold predictions from five separately fitted fold models and are a different summary from the mean of per-fold metrics; they are reported only as additional training diagnostics. No calibration or test performance was calculated."
    )
    lines.append("")

    lines.append("## 3. Fold-level results (selected hyperparameters)")
    lines.append("")
    lines.append(
        "| Algorithm | Features | Fold | Valid rows | Valid positives | AP | ROC-AUC | Precision@0.50 | Recall@0.50 | F1@0.50 |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for _, row in fold_df.iterrows():
        lines.append(
            f"| {row['algorithm']} | {row['config']} | {int(row['fold_id'])} | "
            f"{int(row['n_valid'])} | {int(row['n_valid_positive'])} | "
            f"{_fmt(row['average_precision'])} | {_fmt(row['roc_auc'])} | "
            f"{_fmt(row['precision'])} | {_fmt(row['recall'])} | {_fmt(row['f1'])} |"
        )
    lines.append("")
    lines.append(
        "Fold composition is identical for all nine algorithm/configuration runs: fold 0 = 243 rows (57 positives), fold 1 = 244 (58), fold 2 = 242 (57), fold 3 = 243 (58), fold 4 = 243 (57). Full metrics including balanced accuracy, log loss, and Brier score are in `results/phase2/tree_models_fold_metrics.csv`."
    )
    lines.append("")

    lines.append("## 4. Selected hyperparameters")
    lines.append("")
    for key in ("logistic_regression", "random_forest", "lightgbm"):
        lines.append(_selected_params_text(key, comparison_df))
    lines.append(
        "All selected values lie within their specified search spaces. LightGBM `subsample_freq=1` was set so the sampled `subsample` parameter takes effect. Hyperparameter selection used only training-partition grouped-CV AP; calibration and test labels were never used."
    )
    lines.append("")

    lines.append("## 5. Feature-configuration comparison")
    lines.append("")
    for algorithm in ("Logistic Regression", "Random Forest", "LightGBM"):
        sub = comparison_df[comparison_df["algorithm"].eq(algorithm)].set_index("config")
        a_ap, b_ap, c_ap = (
            sub.loc["A", "mean_average_precision"],
            sub.loc["B", "mean_average_precision"],
            sub.loc["C", "mean_average_precision"],
        )
        a_auc, b_auc, c_auc = (
            sub.loc["A", "mean_roc_auc"],
            sub.loc["B", "mean_roc_auc"],
            sub.loc["C", "mean_roc_auc"],
        )
        ba = _paired_fold_delta(fold_df, algorithm, "B", "A")
        cb = _paired_fold_delta(fold_df, algorithm, "C", "B")
        ca = _paired_fold_delta(fold_df, algorithm, "C", "A")
        lines.append(
            f"- **{algorithm}:** mean AP A {_fmt(a_ap)} -> B {_fmt(b_ap)} "
            f"(B-A {ba['mean_delta']:+.4f}; B>A in {ba['wins']}/{ba['n']} folds) -> "
            f"C {_fmt(c_ap)} (C-B {cb['mean_delta']:+.4f}; C>B in {cb['wins']}/{cb['n']} folds; "
            f"C-A {ca['mean_delta']:+.4f}; C>A in {ca['wins']}/{ca['n']} folds). "
            f"Mean ROC-AUC A {_fmt(a_auc)} -> B {_fmt(b_auc)} -> C {_fmt(c_auc)}."
        )
    lines.append("")
    # Dynamic feature-configuration interpretation.
    ba_rf = _paired_fold_delta(fold_df, "Random Forest", "B", "A")
    ba_lr = _paired_fold_delta(fold_df, "Logistic Regression", "B", "A")
    ba_lgb = _paired_fold_delta(fold_df, "LightGBM", "B", "A")
    cb_rf = _paired_fold_delta(fold_df, "Random Forest", "C", "B")
    cb_lr = _paired_fold_delta(fold_df, "Logistic Regression", "C", "B")
    cb_lgb = _paired_fold_delta(fold_df, "LightGBM", "C", "B")
    lines.append(
        "**Do schema features improve performance?** Moving from A (uncertainty only) to B "
        "(adding five schema/argument consistency features) improved mean CV AP for all three algorithms: "
        f"Logistic Regression {ba_lr['mean_delta']:+.4f} ({ba_lr['wins']}/{ba_lr['n']} folds), "
        f"Random Forest {ba_rf['mean_delta']:+.4f} ({ba_rf['wins']}/{ba_rf['n']} folds), "
        f"LightGBM {ba_lgb['mean_delta']:+.4f} ({ba_lgb['wins']}/{ba_lgb['n']} folds). "
        "This is a consistent descriptive direction, though it is not a formal significance claim and schema-derived features may act as rubric proxies (see `FEATURE_CONFIGURATIONS.md`)."
    )
    lines.append("")
    lines.append(
        "**Does the reduced 18-feature configuration add meaningful improvement?** "
        f"Relative to B, C improved mean CV AP for Random Forest by {cb_rf['mean_delta']:+.4f} "
        f"({cb_rf['wins']}/{cb_rf['n']} folds), for LightGBM by {cb_lgb['mean_delta']:+.4f} "
        f"({cb_lgb['wins']}/{cb_lgb['n']} folds), and for Logistic Regression by {cb_lr['mean_delta']:+.4f} "
        f"({cb_lr['wins']}/{cb_lr['n']} folds). The gain is clearest for Random Forest; for LightGBM and Logistic Regression it is small and inconsistent across folds. "
        "Configuration C also includes length, call-count, schema complexity, argument-count ratio, and query-tool cosine features that are flagged as potential benchmark artifacts/rubric proxies; C is not automatically deployable. "
        "Across algorithms, C is the highest-mean-AP configuration, but the incremental C-over-B gain is best described as modest/mixed rather than uniformly meaningful; configuration B offers an intermediate performance/feature-parsimony tradeoff (also subject to schema-feature caveats), and A is the narrowest uncertainty-only option."
    )
    lines.append("")
    lines.append(
        "**Are the differences between leading configurations meaningful or marginal?** "
        f"The leading mean CV AP is LightGBM-C {_fmt(comparison_df['mean_average_precision'].max())}; "
        f"Random Forest-C is close ({_fmt(comparison_df.loc[(comparison_df['algorithm']=='Random Forest') & (comparison_df['config']=='C'), 'mean_average_precision'].iloc[0])}) "
        f"and Logistic Regression-C is {_fmt(comparison_df.loc[(comparison_df['algorithm']=='Logistic Regression') & (comparison_df['config']=='C'), 'mean_average_precision'].iloc[0])}. "
        "Given only five grouped folds and fold-level AP standard deviations of roughly 0.05-0.10, these small gaps should be treated as marginal descriptive differences, not definitive rankings or deployment evidence."
    )
    lines.append("")

    lines.append("## 6. Algorithm comparison")
    lines.append("")
    best_row = comparison_df.loc[comparison_df["mean_average_precision"].idxmax()]
    best_roc_row = comparison_df.loc[comparison_df["mean_roc_auc"].idxmax()]
    best_std_row = comparison_df.loc[comparison_df["std_average_precision"].idxmin()]
    best_auc_std_row = comparison_df.loc[comparison_df["std_roc_auc"].idxmin()]
    lines.append(
        f"- **Highest mean CV AP:** {best_row['algorithm']} configuration {best_row['config']} "
        f"({_fmt(best_row['mean_average_precision'])} ± {_fmt(best_row['std_average_precision'])}); "
        f"highest mean CV ROC-AUC is {best_roc_row['algorithm']} configuration {best_roc_row['config']} "
        f"({_fmt(best_roc_row['mean_roc_auc'])})."
    )
    lines.append(
        f"- **Fold stability:** the lowest AP standard deviation across folds is "
        f"{best_std_row['algorithm']} configuration {best_std_row['config']} "
        f"({_fmt(best_std_row['std_average_precision'])}); the lowest ROC-AUC standard deviation is "
        f"{best_auc_std_row['algorithm']} configuration {best_auc_std_row['config']} "
        f"({_fmt(best_auc_std_row['std_roc_auc'])}). Per-algorithm AP standard deviations across A/B/C are: "
        + "; ".join(
            f"{alg} A/B/C = "
            + ", ".join(
                _fmt(
                    comparison_df.loc[
                        (comparison_df["algorithm"] == alg)
                        & (comparison_df["config"] == cfg),
                        "std_average_precision",
                    ].iloc[0]
                )
                for cfg in CONFIG_KEYS
            )
            for alg in ("Logistic Regression", "Random Forest", "LightGBM")
        )
        + "."
    )
    lines.append(
        "- **Performance vs variance:** LightGBM-C combines the highest mean CV AP with the lowest fold AP standard deviation among the nine runs; Random Forest-C is nearly tied in mean AP but has higher fold variance; Logistic Regression-C trails both with comparable-to-higher variance. No small AP gain comes with a visibly better variance trade-off for Random Forest or Logistic Regression."
    )
    lines.append(
        "- **Complexity justification:** LightGBM-C uses relatively compact shallow trees (`max_depth=3`, `n_estimators=100`) and shows the same selected hyperparameters across A/B/C in this search; Random Forest selected deeper/more trees (300-500 trees, `max_depth=30`) and does not surpass LightGBM-C in mean AP. Relative to Logistic Regression, the leading tree model's CV AP improvement is modest (about 0.016 absolute) and based on five folds; this does not by itself justify preferring a more complex model for final deployment. The best CV model is not necessarily the best final deployment model."
    )
    lines.append("")

    lines.append("## 7. Category-wise training OOF diagnostics")
    lines.append("")
    lines.append(
        "Counts and failure rates below use the training partition only (1,215 rows). OOF AP is computed from saved training OOF predictions; it is descriptive and does not use calibration/test labels or performance. AP is suppressed when a category has a single class or fewer than 20 training samples or fewer than 5 samples in a class (minimum thresholds recorded in the CSV)."
    )
    lines.append("")
    # Category counts / rates from RF diagnostics (same for all configs/algorithms).
    train_diag = category_oof_df[
        category_oof_df["algorithm"].eq("random_forest")
        & category_oof_df["config"].eq("A")
    ].copy()
    lines.append(
        "| Category | Train n | Train y=0 | Train y=1 | Train failure rate | OOF AP reporting |"
    )
    lines.append("|---|---:|---:|---:|---:|---|")
    for _, row in train_diag.iterrows():
        reason = (
            "reported"
            if bool(row["oof_ap_computed"])
            else f"suppressed ({row['insufficiency_reason']})"
        )
        lines.append(
            f"| `{row['category']}` | {int(row['n'])} | {int(row['y_loss_0'])} | "
            f"{int(row['y_loss_1'])} | {_fmt(row['failure_rate_pct'], 2)}% | {reason} |"
        )
    lines.append("")
    lines.append("Training OOF Average Precision by category (— = suppressed due to insufficient samples):")
    lines.append("")
    lines.append(
        "| Category | LR-A | LR-B | LR-C | RF-A | RF-B | RF-C | LGBM-A | LGBM-B | LGBM-C |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    order = [
        ("logistic_regression", "A"),
        ("logistic_regression", "B"),
        ("logistic_regression", "C"),
        ("random_forest", "A"),
        ("random_forest", "B"),
        ("random_forest", "C"),
        ("lightgbm", "A"),
        ("lightgbm", "B"),
        ("lightgbm", "C"),
    ]
    pivot = category_oof_df.pivot_table(
        index="category",
        columns=["algorithm", "config"],
        values="oof_average_precision",
        dropna=False,
    )
    for category in sorted(category_oof_df["category"].unique()):
        cells = []
        for alg_key, cfg in order:
            try:
                val = pivot.loc[category, (alg_key, cfg)]
            except KeyError:
                val = np.nan
            cells.append(_fmt(val))
        lines.append(f"| `{category}` | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append(
        "**Category observations:** Training category support is dominated by `live_multiple` (502 rows), `simple` (212), `live_simple` (124), and `multiple` (105), while `live_parallel` (4 rows) and `live_parallel_multiple` (8 rows) are too small for reliable AP and are suppressed. Across models, `multiple` and `simple` have lower OOF AP (roughly 0.31-0.50) despite low failure rates (9/105 = 8.57% and 14/212 = 6.60%), indicating weak ranking of the rare failure cases in those categories; `java` (34/49 = 69.39% failures) and `parallel_multiple` show relatively high OOF AP, while `live_multiple` improves from A to C for all algorithms. Per-category differences are descriptive only and have small per-category sample sizes in several categories."
    )
    lines.append("")
    lines.append(
        "**Descriptive partition category counts (no calibration/test performance computed):**"
    )
    lines.append("")
    lines.append(
        "| Category | Train | Calibration | Test |"
    )
    lines.append("|---|---:|---:|---:|")
    for _, row in category_counts_df.iterrows():
        lines.append(
            f"| `{row['category']}` | {int(row['train_count'])} | "
            f"{int(row['calibration_count'])} | {int(row['test_count'])} |"
        )
    lines.append("")
    lines.append(
        "The earlier split audit found all 10 categories present in every partition, but flagged a composition difference for `live_simple` (train 10.21%, calibration 13.16%, test 6.58%; calibration-vs-test SMD +0.222) and very small `live_parallel` and `live_parallel_multiple` cells (n=4-6 and n=7-9 per partition). These are evaluation limitations; no calibration/test model performance was calculated here."
    )
    lines.append("")

    lines.append("## 8. Artifacts and integrity")
    lines.append("")
    lines.append(
        "New model artifacts and prediction/result artifacts were created without overwriting Logistic Regression artifacts:"
    )
    lines.append("")
    lines.append("| Algorithm | Config | Model path | Model SHA-256 |")
    lines.append("|---|---|---|---|")
    for algorithm_key, display, results_dir, models_dir in ALGORITHM_SPECS[1:]:
        meta = read_json(results_dir / "model_metadata.json")
        for cfg in CONFIG_KEYS:
            lines.append(
                f"| {display} | {cfg} | `{meta['configs'][cfg]['model_path']}` | "
                f"`{meta['configs'][cfg]['model_sha256']}` |"
            )
    lines.append("")
    lines.append(
        "- Random Forest models: `models/random_forest/{A,B,C}_random_forest.joblib`; results: `results/phase2/random_forest/` (`cv_fold_metrics.csv`, `hyperparameter_search_results.csv`, `selected_hyperparameters.json`, `feature_lists.json`, `fold_assignments.csv`, `oof_training_predictions.csv`, `calibration_predictions.csv`, `locked_test_predictions.csv`, `model_metadata.json`, `manifest.json`, `hashes.json`, plus `category_wise_oof_diagnostics.csv`)."
    )
    lines.append(
        "- LightGBM models: `models/lightgbm/{A,B,C}_lightgbm.joblib`; results: `results/phase2/lightgbm/` (same required artifact set plus `category_wise_oof_diagnostics.csv`)."
    )
    lines.append(
        "- Cross-algorithm outputs: `results/phase2/tree_models_comparison.csv`, `results/phase2/tree_models_fold_metrics.csv`, `results/phase2/tree_models_category_oof_diagnostics.csv`, `results/phase2/tree_models_category_counts.csv`."
    )
    lines.append(
        "- Prediction file schemas: OOF predictions contain `algorithm`, `config`, `id`, `y_loss`, `fold_id`, `raw_probability`; calibration and locked-test predictions contain only `algorithm`, `config`, `id`, `raw_probability` (no labels). Each of the three configurations covers every row of its respective partition exactly once."
    )
    lines.append(
        "- Existing Logistic Regression artifacts were hashed before and after tree training and verified unchanged. `results/phase2/random_forest/manifest.json` and `results/phase2/lightgbm/manifest.json` record SHA-256 inventories of all new artifacts."
    )
    lines.append("")

    lines.append("## 9. Research limitations")
    lines.append("")
    lines.append(
        "- **Small dataset:** 2,431 total rows; only 1,215 training rows (287 positive / 928 negative), 608 calibration rows, and 608 locked test rows. Five-fold CV estimates are imprecise and small differences between models/configurations may not replicate."
    )
    lines.append(
        "- **Grouped cross-validation:** folds group by `group_id_near_0.9` to prevent near-duplicate leakage; this is appropriate but yields only five evaluation folds with varying fold difficulty (fold 1 is consistently hardest). No nested hyperparameter search was performed; the same folds were used for search and reported CV, so CV AP is mildly optimistic relative to nested CV."
    )
    lines.append(
        "- **Class imbalance:** only 593/2,431 = 24.39% of the cohort is `y_loss=1` (training 23.62%). `class_weight='balanced'`/`balanced_subsample` was selected in several configurations, which shifts the fixed-0.50 threshold precision/recall balance; raw probabilities are not probability-calibrated."
    )
    lines.append(
        "- **Benchmark category composition differences:** all 10 categories appear in every partition, but `live_simple` is compositionally imbalanced (calibration 80 rows vs test 40 rows; SMD +0.222) and the split was grouped rather than category-stratified. Aggregate CV does not guarantee equal category performance on later evaluation."
    )
    lines.append(
        "- **Small category sample sizes:** `live_parallel` (train n=4) and `live_parallel_multiple` (train n=8) are too small for reliable category-level AP; other categories also have limited positive counts. Category OOF AP is omitted where support is insufficient."
    )
    lines.append(
        "- **Potential benchmark-specific feature artifacts:** Configuration C includes schema/argument, prompt/generation length, call-count, and query-tool cosine features that may act as rubric proxies or benchmark artifacts, and Configuration B's schema-consistency features may also be correlated with label construction. Configuration C is explicitly caveated and not automatically deployable; no causal or deployment claim is made."
    )
    lines.append(
        "- **Raw probabilities are not calibrated:** Random Forest and LightGBM output raw scores; no Platt scaling, isotonic regression, or other probability calibration was performed in this task, so Brier/log-loss and fixed-threshold metrics should not be interpreted as calibrated deployment risk."
    )
    lines.append(
        "- **CV performance is not independent external-test performance:** locked test labels were not inspected and no test performance was computed. The best CV model is not necessarily the best final deployment model; model selection for deployment must wait for the pre-specified final evaluation and Phase 3 calibration/CRC work."
    )
    lines.append(
        "- Calibration labels were preserved for later CRC and were not used for training, tuning, or selection. Human adjudication of disputed records (including `simple_363`) remains pending from the earlier freeze audit."
    )
    lines.append("")

    lines.append("## 10. Tests")
    lines.append("")
    lines.append(
        "Automated tests were added in `tests/test_phase2_random_forest.py` and `tests/test_phase2_lightgbm.py` (plus the existing project suite) covering frozen hashes, locked split/group separation, feature lists and forbidden predictors, exact Logistic Regression fold reuse, no group overlap within folds, fold-internal median imputation, all prediction row-coverage and no-label rules, finite [0,1] probabilities, model save/load consistency, fixed-random-state reproducibility, and absence of calibration/test label usage. Test outcome is recorded in the final execution summary."
    )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    # Verify frozen inputs read-only; ensures hash/group invariants before report.
    df, merged, dataset_info, split_info = verify_frozen_inputs()
    train_df = merged[merged["split"].eq("train")].reset_index(drop=True)

    comparison_df, fold_df, _ = _load_algorithm_results()
    category_oof_df, category_counts_df = _build_category_tables(train_df, merged)

    write_csv(COMPARISON_CSV, comparison_df)
    write_csv(FOLD_CSV, fold_df)
    write_csv(CATEGORY_OOF_CSV, category_oof_df)
    write_csv(CATEGORY_COUNTS_CSV, category_counts_df)

    report = render_report(
        comparison_df, fold_df, category_oof_df, category_counts_df
    )
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")

    # Re-verify frozen hashes at end of comparison generation.
    if sha256_file(ROOT / "data" / "processed" / "phase2_official_ast_v1.csv") != EXPECTED_DATASET_SHA256:
        raise RuntimeError("Dataset hash changed during comparison report generation")
    if sha256_file(ROOT / "data" / "processed" / "phase2_official_ast_split_v1.csv") != EXPECTED_SPLIT_SHA256:
        raise RuntimeError("Split hash changed during comparison report generation")
    if sha256_file(LR_FOLD_ASSIGNMENTS_CSV) != EXPECTED_FOLD_ASSIGNMENTS_SHA256:
        raise RuntimeError("Fold hash changed during comparison report generation")

    print(f"Wrote {rel_path(COMPARISON_CSV)}")
    print(f"Wrote {rel_path(FOLD_CSV)}")
    print(f"Wrote {rel_path(CATEGORY_OOF_CSV)}")
    print(f"Wrote {rel_path(CATEGORY_COUNTS_CSV)}")
    print(f"Wrote {rel_path(REPORT_PATH)}")
    best = comparison_df.loc[comparison_df["mean_average_precision"].idxmax()]
    print(
        "Best mean CV AP:",
        best["algorithm"],
        best["config"],
        round(float(best["mean_average_precision"]), 4),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
