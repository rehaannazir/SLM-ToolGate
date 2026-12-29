"""Phase 2 Random Forest experiments on the frozen official AST cohort.

Trains Random Forest for configurations A (7 features), B (12 features), and C
(18 features) using the exact shared Logistic Regression CV folds, median
imputation inside each fold, and 25-candidate RandomizedSearchCV per feature
configuration. Selects hyperparameters by mean CV Average Precision, generates
training OOF, calibration, and locked-test probabilities, and writes all
required artifacts. Test labels and test performance are never inspected.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import sklearn
from sklearn.ensemble import RandomForestClassifier

from phase2_common import ROOT
from phase2_tree_common import (
    CONFIG_KEYS,
    N_SPLITS,
    RANDOM_STATE,
    SEARCH_N_JOBS,
    make_tree_pipeline,
    run_tree_benchmark,
)

ALGORITHM = "random_forest"
ALGORITHM_DISPLAY = "Random Forest"
N_ITER = 25

MODELS_DIR = ROOT / "models" / "random_forest"
RESULTS_DIR = ROOT / "results" / "phase2" / "random_forest"

RF_PARAM_DISTRIBUTIONS: Dict[str, List[Any]] = {
    "n_estimators": [300, 500, 700],
    "max_depth": [None, 10, 20, 30],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", 0.5, 0.8, 1.0],
    "class_weight": [None, "balanced", "balanced_subsample"],
    "criterion": ["gini", "entropy"],
}
FIXED_ESTIMATOR_PARAMS: Dict[str, Any] = {
    "random_state": RANDOM_STATE,
    "n_jobs": 1,
}


def make_random_forest_pipeline(
    features: Sequence[str], **params: Any
):
    """Create a median-imputation + RandomForestClassifier Pipeline."""
    classifier_params = dict(FIXED_ESTIMATOR_PARAMS)
    classifier_params.update(params)
    classifier = RandomForestClassifier(**classifier_params)
    return make_tree_pipeline(features, classifier)


def run_experiment(
    *,
    models_dir: Path = MODELS_DIR,
    results_dir: Path = RESULTS_DIR,
) -> Dict[str, Any]:
    return run_tree_benchmark(
        algorithm=ALGORITHM,
        algorithm_display=ALGORITHM_DISPLAY,
        pipeline_factory=make_random_forest_pipeline,
        param_distributions=RF_PARAM_DISTRIBUTIONS,
        n_iter=N_ITER,
        fixed_estimator_params=FIXED_ESTIMATOR_PARAMS,
        library_version=sklearn.__version__,
        models_dir=models_dir,
        results_dir=results_dir,
        random_state=RANDOM_STATE,
        search_n_jobs=SEARCH_N_JOBS,
    )


def parse_args(argv: Sequence[str] | None = None):
    parser = argparse.ArgumentParser(
        description="Run Phase 2 Random Forest A/B/C experiments."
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
    print("Phase 2 Random Forest experiments complete.")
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
