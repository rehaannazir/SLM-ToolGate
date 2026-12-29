"""Phase 2 LightGBM experiments on the frozen official AST cohort.

Trains LightGBM for configurations A (7 features), B (12 features), and C
(18 features) using the exact shared Logistic Regression CV folds, median
imputation inside each fold, and 30-candidate RandomizedSearchCV per feature
configuration. Selects hyperparameters by mean CV Average Precision, generates
training OOF, calibration, and locked-test probabilities, and writes all
required artifacts. Test labels and test performance are never inspected.
"""
from __future__ import annotations

import argparse
import importlib.metadata
from pathlib import Path
from typing import Any, Dict, List, Sequence

try:
    from lightgbm import LGBMClassifier
except ImportError as exc:  # pragma: no cover - depends on environment
    raise ImportError(
        "LightGBM is required for Phase 2 LightGBM experiments. Install "
        "'lightgbm' into the existing project environment."
    ) from exc

from phase2_common import ROOT
from phase2_tree_common import (
    CONFIG_KEYS,
    RANDOM_STATE,
    SEARCH_N_JOBS,
    make_tree_pipeline,
    run_tree_benchmark,
)

ALGORITHM = "lightgbm"
ALGORITHM_DISPLAY = "LightGBM"
N_ITER = 30

MODELS_DIR = ROOT / "models" / "lightgbm"
RESULTS_DIR = ROOT / "results" / "phase2" / "lightgbm"

LGBM_PARAM_DISTRIBUTIONS: Dict[str, List[Any]] = {
    "n_estimators": [100, 200, 400, 600],
    "learning_rate": [0.01, 0.03, 0.05, 0.1],
    "num_leaves": [7, 15, 31, 63],
    "max_depth": [-1, 3, 5, 8],
    "min_child_samples": [10, 20, 40, 60],
    "subsample": [0.7, 0.85, 1.0],
    "colsample_bytree": [0.7, 0.85, 1.0],
    "reg_alpha": [0, 0.1, 1, 5],
    "reg_lambda": [0, 0.1, 1, 5],
    "class_weight": [None, "balanced"],
}
FIXED_ESTIMATOR_PARAMS: Dict[str, Any] = {
    "objective": "binary",
    "subsample_freq": 1,
    "random_state": RANDOM_STATE,
    "verbosity": -1,
    "n_jobs": 1,
    "deterministic": True,
}


def installed_lightgbm_version() -> str:
    try:
        return importlib.metadata.version("lightgbm")
    except importlib.metadata.PackageNotFoundError:  # pragma: no cover
        return "unknown"


def make_lightgbm_pipeline(features: Sequence[str], **params: Any):
    """Create a median-imputation + LGBMClassifier Pipeline."""
    classifier_params = dict(FIXED_ESTIMATOR_PARAMS)
    # Guard against conflicting class-weight controls requested by the protocol.
    forbidden_controls = {"is_unbalance", "scale_pos_weight"}
    if forbidden_controls & set(classifier_params) or forbidden_controls & set(params):
        raise ValueError(
            "Do not combine class_weight with is_unbalance or scale_pos_weight"
        )
    classifier_params.update(params)
    if classifier_params.get("class_weight") is not None and (
        "is_unbalance" in classifier_params
        or "scale_pos_weight" in classifier_params
    ):
        raise ValueError(
            "Do not combine class_weight with is_unbalance or scale_pos_weight"
        )
    classifier = LGBMClassifier(**classifier_params)
    return make_tree_pipeline(features, classifier)


def run_experiment(
    *,
    models_dir: Path = MODELS_DIR,
    results_dir: Path = RESULTS_DIR,
) -> Dict[str, Any]:
    return run_tree_benchmark(
        algorithm=ALGORITHM,
        algorithm_display=ALGORITHM_DISPLAY,
        pipeline_factory=make_lightgbm_pipeline,
        param_distributions=LGBM_PARAM_DISTRIBUTIONS,
        n_iter=N_ITER,
        fixed_estimator_params=FIXED_ESTIMATOR_PARAMS,
        library_version=installed_lightgbm_version(),
        models_dir=models_dir,
        results_dir=results_dir,
        random_state=RANDOM_STATE,
        search_n_jobs=SEARCH_N_JOBS,
    )


def parse_args(argv: Sequence[str] | None = None):
    parser = argparse.ArgumentParser(
        description="Run Phase 2 LightGBM A/B/C experiments."
    )
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    summary = run_experiment(
        models_dir=args.models_dir,
        results_dir=args.results_dir,
    )
    print("Phase 2 LightGBM experiments complete.")
    print(f"LightGBM version: {installed_lightgbm_version()}")
    print(f"Dataset SHA-256: {summary['dataset_sha256']}")
    print(f"Split SHA-256: {summary['split_sha256']}")
    print(f"Shared fold assignments SHA-256: {summary['fold_assignments_sha256']}")
    for key in CONFIG_KEYS:
        sel = summary["selected"][key]
        params = sel["selected_parameters"]
        print(
            f"  {key}: mean AP={sel['cv_mean']['average_precision']:.4f}, "
            f"std AP={sel['cv_std']['average_precision']:.4f}, "
            f"mean ROC-AUC={sel['cv_mean']['roc_auc']:.4f}, "
            f"OOF AP={sel['oof_aggregate_metrics']['average_precision']:.4f}, "
            f"OOF ROC-AUC={sel['oof_aggregate_metrics']['roc_auc']:.4f}; "
            f"params={params}"
        )
    print(f"Results directory: {summary['results_dir']}")
    print(f"Models directory: {summary['models_dir']}")
    print("Locked test predictions saved; no test metrics calculated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
