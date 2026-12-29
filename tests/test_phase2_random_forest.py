"""Tests for the Phase 2 Random Forest pipeline and saved artifacts.

Covers frozen input hashes, locked split group separation, forbidden
predictors, exact canonical feature lists, exact reuse of the Logistic
Regression folds, no group overlap, fold-internal median imputation (no
scaler), OOF/calibration/test coverage, label-free calibration/test prediction
files, finite [0, 1] probabilities, fixed-seed reproducibility, no
calibration/test label leakage, selection rule integrity, category OOF
diagnostics, manifest hashes, and preservation of Logistic Regression
artifacts. No test performance is ever computed or inspected.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from phase2_common import (  # noqa: E402
    FEATURE_CONFIGS,
    FEATURE_CONFIG_A,
    FEATURE_CONFIG_B,
    FEATURE_CONFIG_C,
    FORBIDDEN_PREDICTOR_CATEGORIES,
    OFFICIAL_COHORT_CSV,
    assert_no_forbidden_predictors,
    sha256_file,
)
from phase2_logistic_regression import (  # noqa: E402
    CONFIG_KEYS,
    TARGET_COLUMN,
    compute_metrics,
    select_features,
    validate_and_load_split,
    validate_dataset,
)
from phase2_random_forest import (  # noqa: E402
    ALGORITHM,
    FIXED_ESTIMATOR_PARAMS,
    MODELS_DIR,
    N_ITER,
    RESULTS_DIR,
    RF_PARAM_DISTRIBUTIONS,
    make_random_forest_pipeline,
)
from phase2_tree_common import (  # noqa: E402
    EXPECTED_DATASET_SHA256,
    EXPECTED_FOLD_ASSIGNMENTS_SHA256,
    EXPECTED_SPLIT_SHA256,
    GROUP_COLUMN,
    LR_FOLD_ASSIGNMENTS_CSV,
    LR_MODELS_DIR,
    LR_MODEL_METADATA_JSON,
    LR_RESULTS_DIR,
    LR_RUN_MANIFEST_JSON,
    METRIC_NAMES,
    SPLIT_CSV,
    SPLIT_METADATA_JSON,
    build_category_oof_diagnostics,
    run_randomized_search,
)

EXPECTED_DATASET_SHA = EXPECTED_DATASET_SHA256
EXPECTED_SPLIT_SHA = EXPECTED_SPLIT_SHA256
EXPECTED_FOLD_SHA = EXPECTED_FOLD_ASSIGNMENTS_SHA256

REQUIRED_RESULT_FILES = [
    "cv_fold_metrics.csv",
    "hyperparameter_search_results.csv",
    "selected_hyperparameters.json",
    "feature_lists.json",
    "fold_assignments.csv",
    "oof_training_predictions.csv",
    "calibration_predictions.csv",
    "locked_test_predictions.csv",
    "model_metadata.json",
    "manifest.json",
    "hashes.json",
]

EXPECTED_RF_SEARCH_SPACE = {
    "n_estimators": [300, 500, 700],
    "max_depth": [None, 10, 20, 30],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", 0.5, 0.8, 1.0],
    "class_weight": [None, "balanced", "balanced_subsample"],
    "criterion": ["gini", "entropy"],
}


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def validated():
    df, dataset_info = validate_dataset(
        OFFICIAL_COHORT_CSV, expected_sha256=EXPECTED_DATASET_SHA
    )
    merged, split_info = validate_and_load_split(
        df, SPLIT_CSV, expected_sha256=EXPECTED_SPLIT_SHA
    )
    return df, dataset_info, merged, split_info


@pytest.fixture(scope="module")
def metadata():
    return _read_json(RESULTS_DIR / "model_metadata.json")


@pytest.fixture(scope="module")
def selected():
    return _read_json(RESULTS_DIR / "selected_hyperparameters.json")


@pytest.fixture(scope="module")
def train_df(validated):
    _, _, merged, _ = validated
    return merged[merged["split"].eq("train")].reset_index(drop=True)


def test_frozen_hashes_and_locked_split_group_separation(validated):
    df, info, merged, split_info = validated
    assert len(df) == 2431
    assert df[TARGET_COLUMN].value_counts().to_dict() == {0: 1838, 1: 593}
    assert info["sha256"] == EXPECTED_DATASET_SHA
    assert sha256_file(OFFICIAL_COHORT_CSV) == EXPECTED_DATASET_SHA
    assert sha256_file(SPLIT_CSV) == EXPECTED_SPLIT_SHA
    assert split_info["sha256"] == EXPECTED_SPLIT_SHA
    assert sha256_file(SPLIT_METADATA_JSON) == (
        "eda205cb7b9384a9a8f97caa5fef5dd71032a8812df2aa2d7c68f7d51a66b2e2"
    )
    assert split_info["row_counts"] == {
        "train": 1215,
        "calibration": 608,
        "test": 608,
    }
    assert split_info["group_counts"] == {
        "train": 1145,
        "calibration": 573,
        "test": 578,
    }
    assert split_info["pairwise_group_overlap"] == {
        "train_calibration": 0,
        "train_test": 0,
        "calibration_test": 0,
    }
    assert merged.groupby(GROUP_COLUMN)["split"].nunique().max() == 1
    group_sets = {
        role: set(merged.loc[merged["split"].eq(role), GROUP_COLUMN])
        for role in ("train", "calibration", "test")
    }
    assert not (group_sets["train"] & group_sets["calibration"])
    assert not (group_sets["train"] & group_sets["test"])
    assert not (group_sets["calibration"] & group_sets["test"])
    assert merged.loc[merged["split"].eq("train"), TARGET_COLUMN].sum() == 287


def test_feature_configurations_exact_and_forbidden_predictors(validated):
    _, _, merged, _ = validated
    expected = {"A": FEATURE_CONFIG_A, "B": FEATURE_CONFIG_B, "C": FEATURE_CONFIG_C}
    saved_features = _read_json(RESULTS_DIR / "feature_lists.json")
    assert saved_features == expected
    for key in CONFIG_KEYS:
        X, features = select_features(merged, key)
        assert features == expected[key]
        assert features == FEATURE_CONFIGS[key]
        assert list(X.columns) == expected[key]
        assert len(features) == {"A": 7, "B": 12, "C": 18}[key]
        assert_no_forbidden_predictors(features)
        assert not set(features) & {
            TARGET_COLUMN,
            "id",
            GROUP_COLUMN,
            "category_short",
            "evaluation_type",
            "syntax_valid",
        }
        with pytest.raises(KeyError):
            select_features(merged, "D")
    for category, names in FORBIDDEN_PREDICTOR_CATEGORIES.items():
        assert names, category
        for name in names:
            for key in CONFIG_KEYS:
                with pytest.raises(ValueError):
                    assert_no_forbidden_predictors(
                        FEATURE_CONFIGS[key] + [name], context=f"{key}:{category}"
                    )
    with pytest.raises(ValueError):
        assert_no_forbidden_predictors(list(FEATURE_CONFIG_A) + ["mean_log_prob"])
    with pytest.raises(TypeError):
        assert_no_forbidden_predictors("mean_log_prob")  # type: ignore[arg-type]


def test_exact_lr_fold_reuse_and_no_fold_group_overlap(validated, train_df, metadata):
    fold_path = RESULTS_DIR / "fold_assignments.csv"
    assert sha256_file(fold_path) == EXPECTED_FOLD_SHA
    assert sha256_file(LR_FOLD_ASSIGNMENTS_CSV) == EXPECTED_FOLD_SHA
    assert fold_path.read_bytes() == LR_FOLD_ASSIGNMENTS_CSV.read_bytes()

    fold_df = pd.read_csv(fold_path, dtype=str, keep_default_na=False)
    assert list(fold_df.columns) == [
        "id",
        "candidate_row_index",
        "y_loss",
        GROUP_COLUMN,
        "fold",
    ]
    assert len(fold_df) == 1215
    assert fold_df["id"].tolist() == train_df["id"].tolist()
    assert fold_df["candidate_row_index"].astype(int).tolist() == (
        train_df["candidate_row_index"].astype(int).tolist()
    )
    assert fold_df["y_loss"].astype(int).tolist() == (
        train_df[TARGET_COLUMN].astype(int).tolist()
    )
    assert fold_df[GROUP_COLUMN].tolist() == train_df[GROUP_COLUMN].astype(str).tolist()
    fold_values = fold_df["fold"].astype(int)
    assert set(fold_values.unique()) == {0, 1, 2, 3, 4}
    assert fold_values.value_counts().sort_index().tolist() == [243, 244, 242, 243, 243]
    positives = (
        fold_df.assign(fold=fold_values)
        .groupby("fold")["y_loss"]
        .apply(lambda s: int(s.astype(int).sum()))
        .tolist()
    )
    assert positives == [57, 58, 57, 58, 57]

    groups = train_df[GROUP_COLUMN].astype(str).to_numpy()
    y = train_df[TARGET_COLUMN].astype(int).to_numpy()
    seen_valid = []
    for fold_id in range(5):
        va = np.flatnonzero(fold_values.to_numpy() == fold_id)
        tr = np.flatnonzero(fold_values.to_numpy() != fold_id)
        seen_valid.extend(va.tolist())
        assert len(set(groups[tr]) & set(groups[va])) == 0
        assert len(set(y[tr])) == 2
        assert len(set(y[va])) == 2
    assert sorted(seen_valid) == list(range(len(train_df)))
    val_sets = [
        set(groups[fold_values.to_numpy() == fold_id]) for fold_id in range(5)
    ]
    for i in range(5):
        for j in range(i + 1, 5):
            assert not (val_sets[i] & val_sets[j])

    lr_meta = _read_json(LR_MODEL_METADATA_JSON)
    assert lr_meta["cv_protocol"]["fold_assignment_sha256"] == EXPECTED_FOLD_SHA
    assert metadata["fold_protocol"]["fold_assignment_sha256"] == EXPECTED_FOLD_SHA
    assert metadata["fold_protocol"]["matches_logistic_regression"] is True
    assert metadata["fold_protocol"]["shared_folds_across_configs"] is True
    assert metadata["fold_protocol"]["n_splits"] == 5
    for key in CONFIG_KEYS:
        assert metadata["configs"][key]["selected_hyperparameters"]
        assert len(metadata["configs"][key]["selected_fold_metrics"]) == 5
        assert metadata["configs"][key]["n_train_rows"] == 1215


def test_fold_internal_median_imputation_and_no_scaler(validated, train_df, metadata):
    # No StandardScaler anywhere; only a median imputer inside the pipeline.
    assert metadata["preprocessing"]["standard_scaler_used"] is False
    assert metadata["preprocessing"]["imputation_strategy"] == "median"
    fold_df = pd.read_csv(RESULTS_DIR / "fold_assignments.csv")
    fold_values = fold_df["fold"].to_numpy(dtype=int)

    for key in CONFIG_KEYS:
        features = FEATURE_CONFIGS[key]
        model = joblib.load(MODELS_DIR / f"{key}_{ALGORITHM}.joblib")
        assert list(model.named_steps) == ["preprocess", "classifier"]
        preprocess = model.named_steps["preprocess"]
        numeric = preprocess.named_transformers_["numeric"]
        assert list(numeric.named_steps) == ["imputer"]
        assert numeric.named_steps["imputer"].strategy == "median"
        # No scaling step anywhere in the pipeline.
        all_steps = []
        for _, step in model.named_steps.items():
            if hasattr(step, "named_steps"):
                all_steps.extend(list(step.named_steps))
        assert "scaler" not in all_steps
        assert "standardscaler" not in all_steps
        assert preprocess.feature_names_in_.tolist() == features

        # Final imputer statistics match training-partition medians exactly.
        expected_train_medians = np.asarray(
            [float(train_df[f].median()) for f in features], dtype=float
        )
        assert np.allclose(
            numeric.named_steps["imputer"].statistics_,
            expected_train_medians,
            rtol=0,
            atol=1e-12,
        )
        saved_stats = metadata["configs"][key]["imputer_statistics"]
        for f in features:
            assert saved_stats[f] == pytest.approx(
                float(train_df[f].median()), rel=1e-12, abs=1e-12
            )

        # Fold imputer statistics match each fold's training-only medians and
        # differ from full-train medians for at least one fold (proves the
        # imputer is fitted inside each CV training fold).
        fold_stats = metadata["configs"][key]["fold_imputer_statistics"]
        assert set(fold_stats) == {"0", "1", "2", "3", "4"}
        any_different_from_full = False
        for fold_id in range(5):
            tr_idx = np.flatnonzero(fold_values != fold_id)
            fold_medians = [
                float(train_df.iloc[tr_idx][f].median()) for f in features
            ]
            recorded = [float(fold_stats[str(fold_id)][f]) for f in features]
            assert np.allclose(recorded, fold_medians, rtol=0, atol=1e-12)
            if not np.allclose(fold_medians, expected_train_medians, rtol=0, atol=1e-12):
                any_different_from_full = True
        assert any_different_from_full

    # Non-zero medians for structurally missing features (not zero-filled)
    # and training medians differ from calibration medians (not fitted there).
    _, _, merged, _ = validated
    cal_df = merged[merged["split"].eq("calibration")].reset_index(drop=True)
    assert metadata["configs"]["C"]["imputer_statistics"][
        "argument_count_ratio"
    ] == pytest.approx(1.0)
    assert metadata["configs"]["C"]["imputer_statistics"][
        "schema_complexity"
    ] == pytest.approx(2.302585092994046)
    assert metadata["configs"]["C"]["imputer_statistics"][
        "query_tool_cosine"
    ] == pytest.approx(0.4678530693054199)
    train_med = float(train_df["query_tool_cosine"].median())
    cal_med = float(cal_df["query_tool_cosine"].median())
    assert train_med != pytest.approx(cal_med)
    assert metadata["configs"]["C"]["imputer_statistics"][
        "query_tool_cosine"
    ] == pytest.approx(train_med)

    # Unit test: pipeline imputes using the fit (training) subset median only.
    X = pd.DataFrame(
        {
            "f1": [1.0, 2.0, np.nan, 4.0, 5.0, 6.0, 7.0, 8.0],
            "f2": [10.0, np.nan, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0],
        }
    )
    y = pd.Series([0, 1, 0, 1, 0, 1, 0, 1])
    pipe = make_random_forest_pipeline(
        list(X.columns), n_estimators=10, random_state=42, n_jobs=1
    )
    pipe.fit(X.iloc[:6], y.iloc[:6])
    fitted_numeric = pipe.named_steps["preprocess"].named_transformers_["numeric"]
    train_f1_median = float(X.iloc[:6]["f1"].median())
    train_f2_median = float(X.iloc[:6]["f2"].median())
    assert fitted_numeric.named_steps["imputer"].statistics_.tolist() == pytest.approx(
        [train_f1_median, train_f2_median]
    )
    validation = pd.DataFrame({"f1": [np.nan, 100.0], "f2": [np.nan, 200.0]})
    transformed = pd.DataFrame(
        pipe.named_steps["preprocess"].transform(validation),
        columns=list(X.columns),
    )
    assert np.isfinite(transformed.to_numpy()).all()
    assert transformed.iloc[0]["f1"] == pytest.approx(train_f1_median)
    assert transformed.iloc[0]["f2"] == pytest.approx(train_f2_median)


def test_oof_calibration_test_coverage_and_no_labels(validated, train_df):
    _, _, merged, _ = validated
    cal_df = merged[merged["split"].eq("calibration")].reset_index(drop=True)
    test_df = merged[merged["split"].eq("test")].reset_index(drop=True)
    fold_df = pd.read_csv(RESULTS_DIR / "fold_assignments.csv")

    oof = pd.read_csv(RESULTS_DIR / "oof_training_predictions.csv")
    assert list(oof.columns) == [
        "algorithm",
        "config",
        "id",
        "y_loss",
        "fold_id",
        "raw_probability",
    ]
    assert len(oof) == 3 * 1215
    assert set(oof["algorithm"]) == {ALGORITHM}
    assert set(oof["config"]) == set(CONFIG_KEYS)
    fold_lookup = dict(zip(fold_df["id"], fold_df["fold"]))
    for key in CONFIG_KEYS:
        sub = oof[oof["config"].eq(key)].reset_index(drop=True)
        assert len(sub) == 1215
        assert sub["id"].is_unique
        assert sub["id"].tolist() == train_df["id"].tolist()
        assert sub["y_loss"].astype(int).tolist() == (
            train_df[TARGET_COLUMN].astype(int).tolist()
        )
        assert sub["fold_id"].astype(int).tolist() == [
            int(fold_lookup[i]) for i in train_df["id"]
        ]
        # Every training row is predicted exactly once as held-out OOF, and
        # fold labels match the exact shared fold assignment.
        assert sub["fold_id"].value_counts().sort_index().tolist() == [
            243,
            244,
            242,
            243,
            243,
        ]

    for label, path, part, expected_n in (
        ("calibration", RESULTS_DIR / "calibration_predictions.csv", cal_df, 608),
        ("test", RESULTS_DIR / "locked_test_predictions.csv", test_df, 608),
    ):
        pred = pd.read_csv(path)
        assert list(pred.columns) == [
            "algorithm",
            "config",
            "id",
            "raw_probability",
        ]
        assert TARGET_COLUMN not in pred.columns
        assert "loss" not in pred.columns
        assert not any("label" in c.lower() for c in pred.columns)
        assert len(pred) == 3 * expected_n
        assert set(pred["algorithm"]) == {ALGORITHM}
        for key in CONFIG_KEYS:
            sub = pred[pred["config"].eq(key)]
            assert len(sub) == expected_n
            assert sub["id"].is_unique
            assert sub["id"].tolist() == part["id"].tolist()
        assert set(pred["id"]) == set(part["id"])


def test_probabilities_finite_unit_interval_and_match_saved_models(
    validated, metadata, selected
):
    _, _, merged, _ = validated
    train_df = merged[merged["split"].eq("train")].reset_index(drop=True)
    cal_df = merged[merged["split"].eq("calibration")].reset_index(drop=True)
    test_df = merged[merged["split"].eq("test")].reset_index(drop=True)
    oof = pd.read_csv(RESULTS_DIR / "oof_training_predictions.csv")
    cal_pred = pd.read_csv(RESULTS_DIR / "calibration_predictions.csv")
    test_pred = pd.read_csv(RESULTS_DIR / "locked_test_predictions.csv")

    for key in CONFIG_KEYS:
        model_path = MODELS_DIR / f"{key}_{ALGORITHM}.joblib"
        assert model_path.exists()
        meta = metadata["configs"][key]
        assert sha256_file(model_path) == meta["model_sha256"]
        assert meta["features"] == FEATURE_CONFIGS[key]
        assert meta["n_features"] == len(FEATURE_CONFIGS[key])
        assert meta["model_path"] == (
            f"models/{ALGORITHM}/{key}_{ALGORITHM}.joblib"
        )

        model = joblib.load(model_path)
        assert model.named_steps["classifier"].__class__.__name__ == (
            "RandomForestClassifier"
        )
        assert model.named_steps["classifier"].n_jobs == 1
        assert model.named_steps["classifier"].random_state == 42

        for frame in (oof, cal_pred, test_pred):
            p = frame.loc[frame["config"].eq(key), "raw_probability"].to_numpy(
                dtype=float
            )
            assert np.isfinite(p).all()
            assert (p >= 0.0).all() and (p <= 1.0).all()

        X_cal, _ = select_features(cal_df, key)
        expected_cal = model.predict_proba(X_cal)[:, 1]
        saved_cal = cal_pred.loc[
            cal_pred["config"].eq(key), "raw_probability"
        ].to_numpy(dtype=float)
        assert np.allclose(saved_cal, expected_cal, atol=1e-10, rtol=0)

        X_test, _ = select_features(test_df, key)
        expected_test = model.predict_proba(X_test)[:, 1]
        saved_test = test_pred.loc[
            test_pred["config"].eq(key), "raw_probability"
        ].to_numpy(dtype=float)
        assert np.allclose(saved_test, expected_test, atol=1e-10, rtol=0)

        # OOF predictions are held-out fold predictions; verify finite,
        # correct shape, and consistent with saved training OOF diagnostics.
        oof_sub = oof[oof["config"].eq(key)].reset_index(drop=True)
        assert len(oof_sub) == len(train_df)
        actual = oof_sub["y_loss"].astype(int).to_numpy()
        prob = oof_sub["raw_probability"].to_numpy(dtype=float)
        recomputed = compute_metrics(actual, prob)
        recorded = selected[key]["oof_aggregate_metrics"]
        for metric in METRIC_NAMES:
            assert recomputed[metric] == pytest.approx(
                float(recorded[metric]), rel=1e-12, abs=1e-12
            )
            assert recomputed[metric] == pytest.approx(
                float(meta["oof_aggregate_metrics"][metric]),
                rel=1e-12,
                abs=1e-12,
            )


def test_hyperparameter_search_valid_selection_and_metrics(
    metadata, selected
):
    assert metadata["search_protocol"]["method"] == "RandomizedSearchCV"
    assert metadata["search_protocol"]["n_iter"] == N_ITER == 25
    assert metadata["search_protocol"]["cv_folds"] == 5
    assert metadata["search_protocol"]["random_state"] == 42
    assert metadata["search_protocol"]["selection_metric"] == "average_precision"
    assert metadata["search_protocol"]["param_distributions"] == (
        EXPECTED_RF_SEARCH_SPACE
    )
    assert RF_PARAM_DISTRIBUTIONS == EXPECTED_RF_SEARCH_SPACE
    assert metadata["search_protocol"]["fixed_estimator_params"] == (
        FIXED_ESTIMATOR_PARAMS
    )
    assert FIXED_ESTIMATOR_PARAMS == {"random_state": 42, "n_jobs": 1}

    hyper = pd.read_csv(
        RESULTS_DIR / "hyperparameter_search_results.csv",
        dtype={"params_json": str},
    )
    fold_metrics = pd.read_csv(RESULTS_DIR / "cv_fold_metrics.csv")
    assert len(hyper) == 3 * 25
    assert len(fold_metrics) == 3 * 25 * 5
    assert set(hyper["config"]) == set(CONFIG_KEYS)
    assert set(fold_metrics["config"]) == set(CONFIG_KEYS)
    for metric in METRIC_NAMES:
        assert f"mean_{metric}" in hyper.columns
        assert f"std_{metric}" in hyper.columns
        assert metric in fold_metrics.columns
        assert fold_metrics[metric].notna().all()
        assert np.isfinite(fold_metrics[metric].to_numpy(dtype=float)).all()
        assert np.isfinite(hyper[f"mean_{metric}"].to_numpy(dtype=float)).all()
        assert np.isfinite(hyper[f"std_{metric}"].to_numpy(dtype=float)).all()

    for key in CONFIG_KEYS:
        h = hyper[hyper["config"].eq(key)].reset_index(drop=True)
        assert len(h) == 25
        assert h["candidate_id"].nunique() == 25
        assert h["selected"].sum() == 1
        assert sorted(h["rank"].tolist()) == list(range(1, 26))
        # Every candidate parameter value lies in the defined search space.
        for raw in h["params_json"]:
            params = json.loads(raw)
            assert set(params) == set(EXPECTED_RF_SEARCH_SPACE)
            for name, allowed in EXPECTED_RF_SEARCH_SPACE.items():
                assert params[name] in allowed, (name, params[name])
        selected_row = h[h["selected"]].iloc[0]
        assert selected_row["rank"] == 1
        assert float(selected_row["mean_average_precision"]) == pytest.approx(
            float(h["mean_average_precision"].max()), rel=0, abs=1e-12
        )
        sel_params = selected[key]["selected_parameters"]
        assert sel_params == json.loads(selected_row["params_json"])
        assert metadata["configs"][key]["selected_hyperparameters"] == sel_params
        assert selected[key]["n_search_candidates"] == 25
        assert selected[key]["search_random_state"] == 42
        assert selected[key]["selection_metric"] == "average_precision"
        assert selected[key]["features"] == FEATURE_CONFIGS[key]
        assert metadata["configs"][key]["selection_metric"] == "average_precision"
        assert metadata["configs"][key]["n_search_candidates"] == 25

        # Fold-level metrics: 25 candidates x 5 folds, coverage exactly once
        # per candidate/fold; all values finite and in [0, 1] for rate metrics.
        fm = fold_metrics[fold_metrics["config"].eq(key)]
        assert len(fm) == 125
        for cand_id, group in fm.groupby("candidate_id"):
            assert len(group) == 5
            assert group["fold_id"].tolist() == [0, 1, 2, 3, 4]
            assert int(group["n_valid"].sum()) == 1215
            assert int(group["n_valid_positive"].sum()) == 287
            assert int(group["n_valid_groups"].sum()) == 1145
            assert int(group["n_train"].sum()) == 4 * 1215
            assert group["selected"].sum() == (
                5 if cand_id == int(selected_row["candidate_id"]) else 0
            )
        for metric in (
            "average_precision",
            "roc_auc",
            "precision",
            "recall",
            "f1",
            "balanced_accuracy",
        ):
            assert (fold_metrics[metric] >= 0).all()
            assert (fold_metrics[metric] <= 1).all()

        # Selected fold metrics in cv_fold_metrics match selected metadata and
        # the mean/std fields in selected_hyperparameters.json are consistent.
        sel_fm = fm[fm["selected"]].sort_values("fold_id")
        assert len(sel_fm) == 5
        assert sel_fm["fold_id"].tolist() == [0, 1, 2, 3, 4]
        meta_folds = sorted(
            metadata["configs"][key]["selected_fold_metrics"],
            key=lambda r: int(r["fold_id"]),
        )
        assert len(meta_folds) == 5
        for metric in METRIC_NAMES:
            values = sel_fm[metric].to_numpy(dtype=float)
            assert float(selected[key]["cv_mean"][metric]) == pytest.approx(
                float(np.mean(values)), rel=0, abs=1e-12
            )
            assert float(selected[key]["cv_std"][metric]) == pytest.approx(
                float(np.std(values, ddof=1)), rel=0, abs=1e-12
            )
            assert float(metadata["configs"][key]["cv_mean"][metric]) == pytest.approx(
                float(selected[key]["cv_mean"][metric]), rel=0, abs=1e-12
            )
            for i, row in enumerate(meta_folds):
                assert float(row[metric]) == pytest.approx(
                    float(values[i]), rel=0, abs=1e-12
                )


def test_fixed_seed_reproducibility(metadata, selected):
    # Pipeline determinism with fixed random_state=42, n_jobs=1 on synthetic
    # data containing missing values.
    rng = np.random.default_rng(7)
    n = 120
    X = pd.DataFrame(
        {
            "f1": rng.normal(size=n),
            "f2": rng.normal(size=n),
            "f3": rng.integers(0, 3, size=n).astype(float),
        }
    )
    X.loc[[2, 15, 44], "f1"] = np.nan
    y = pd.Series((X["f1"].fillna(0) + 0.3 * rng.normal(size=n) > 0).astype(int))
    if y.nunique() < 2:
        y.iloc[0], y.iloc[1] = 0, 1
    for key in CONFIG_KEYS:
        params = selected[key]["selected_parameters"]
        features = ["f1", "f2", "f3"]
        p1 = make_random_forest_pipeline(features, **params)
        p2 = make_random_forest_pipeline(features, **params)
        p1.fit(X, y)
        p2.fit(X, y)
        prob1 = p1.predict_proba(X)[:, 1]
        prob2 = p2.predict_proba(X)[:, 1]
        assert np.array_equal(prob1, prob2)
        assert np.array_equal(
            p1.named_steps["classifier"].feature_importances_,
            p2.named_steps["classifier"].feature_importances_,
        )
        assert [int(t.random_state) for t in p1.named_steps["classifier"].estimators_] == [
            int(t.random_state) for t in p2.named_steps["classifier"].estimators_
        ]

    # RandomizedSearchCV helper determinism with the same fixed seed.
    folds = []
    for fold_id in range(3):
        va = np.arange(fold_id * 40, (fold_id + 1) * 40)
        tr = np.setdiff1d(np.arange(n), va)
        assert len(set(y.iloc[tr])) == 2 and len(set(y.iloc[va])) == 2
        folds.append((tr, va))
    r1 = run_randomized_search(
        config_key="T",
        pipeline_factory=lambda feats: make_random_forest_pipeline(
            feats, n_estimators=5
        ),
        param_distributions={"max_depth": [2, 4], "min_samples_leaf": [1, 2]},
        X_train=X,
        y_train=y,
        folds=folds,
        n_iter=3,
        random_state=42,
        n_jobs=1,
    )
    r2 = run_randomized_search(
        config_key="T",
        pipeline_factory=lambda feats: make_random_forest_pipeline(
            feats, n_estimators=5
        ),
        param_distributions={"max_depth": [2, 4], "min_samples_leaf": [1, 2]},
        X_train=X,
        y_train=y,
        folds=folds,
        n_iter=3,
        random_state=42,
        n_jobs=1,
    )
    assert [c["params_json"] for c in r1["candidates"]] == [
        c["params_json"] for c in r2["candidates"]
    ]
    assert [c["mean_average_precision"] for c in r1["candidates"]] == pytest.approx(
        [c["mean_average_precision"] for c in r2["candidates"]], rel=0, abs=1e-12
    )
    assert r1["best"]["params"] == r2["best"]["params"]


def test_model_save_load_consistency(validated, metadata):
    _, _, merged, _ = validated
    cal_df = merged[merged["split"].eq("calibration")].reset_index(drop=True)
    for key in CONFIG_KEYS:
        original_path = MODELS_DIR / f"{key}_{ALGORITHM}.joblib"
        loaded = joblib.load(original_path)
        assert sha256_file(original_path) == metadata["configs"][key]["model_sha256"]
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp) / f"{key}_reloaded.joblib"
            joblib.dump(loaded, tmp_path, compress=0)
            reloaded = joblib.load(tmp_path)
            X_cal, _ = select_features(cal_df, key)
            p1 = loaded.predict_proba(X_cal)[:, 1]
            p2 = reloaded.predict_proba(X_cal)[:, 1]
            assert np.allclose(p1, p2, atol=0, rtol=0)
            assert np.array_equal(
                loaded.named_steps["classifier"].feature_importances_,
                reloaded.named_steps["classifier"].feature_importances_,
            )
        sel_params = metadata["configs"][key]["selected_hyperparameters"]
        clf = loaded.named_steps["classifier"]
        assert clf.random_state == 42
        assert clf.n_jobs == 1
        for name, value in sel_params.items():
            assert clf.get_params()[name] == value


def test_no_calibration_or_test_label_leakage_and_no_test_metrics(
    validated, metadata, selected
):
    _, _, merged, _ = validated
    train_df = merged[merged["split"].eq("train")].reset_index(drop=True)
    train_ids = set(train_df["id"])
    cal_ids = set(merged.loc[merged["split"].eq("calibration"), "id"])
    test_ids = set(merged.loc[merged["split"].eq("test"), "id"])
    assert not train_ids & cal_ids
    assert not train_ids & test_ids
    assert not cal_ids & test_ids

    fold_assign = pd.read_csv(RESULTS_DIR / "fold_assignments.csv")
    assert set(fold_assign["id"]) == train_ids
    assert not set(fold_assign["id"]) & cal_ids
    assert not set(fold_assign["id"]) & test_ids
    assert set(fold_assign["y_loss"]) == {0, 1}

    # Only training-partition labels appear in OOF files; calibration/test
    # prediction files carry no labels and are exactly schema-restricted.
    oof = pd.read_csv(RESULTS_DIR / "oof_training_predictions.csv")
    assert set(oof["id"]) == train_ids
    for key in CONFIG_KEYS:
        assert oof.loc[oof["config"].eq(key), "y_loss"].astype(int).tolist() == (
            train_df[TARGET_COLUMN].astype(int).tolist()
        )
        for fn in (
            "calibration_predictions.csv",
            "locked_test_predictions.csv",
        ):
            frame = pd.read_csv(RESULTS_DIR / fn)
            assert TARGET_COLUMN not in frame.columns
            assert not any("loss" in c.lower() for c in frame.columns)

    # Metadata leakage flags.
    assert metadata["no_test_metrics_computed"] is True
    assert metadata["test_labels_not_inspected"] is True
    assert metadata["calibration_labels_used_for_training_or_tuning"] is False
    assert metadata["test_labels_used_for_training_tuning_or_metrics"] is False
    assert metadata["calibration_or_crc_or_threshold_selection_implemented"] is False
    assert metadata["preprocessing"]["imputation_fit_partition"].startswith(
        "inside each CV training fold"
    )
    assert metadata["preserved_logistic_regression_artifacts"]["unchanged"] is True

    # No test metric keys/files anywhere in results JSON.
    for path in RESULTS_DIR.glob("*.json"):
        payload = _read_json(path)
        text = json.dumps(payload).lower()
        assert "test_average_precision" not in text
        assert "test_roc_auc" not in text
        assert "test_f1" not in text
        assert "test_precision" not in text
        assert "test_recall" not in text
        assert "test_confusion" not in text
    assert list(RESULTS_DIR.glob("*test*metrics*")) == []
    assert "test_metrics" not in metadata
    for key in CONFIG_KEYS:
        assert "test" not in selected[key]
        assert "calibration" not in selected[key]

    # Hyperparameter search was training-only: all CV rows refer to the 5
    # shared training folds and never to calibration/test rows.
    fold_metrics = pd.read_csv(RESULTS_DIR / "cv_fold_metrics.csv")
    assert int(fold_metrics["n_valid"].sum()) == 3 * 25 * 1215
    assert fold_metrics["n_valid_groups"].sum() == 3 * 25 * 1145
    # Training imputer statistics match training medians, not calibration
    # medians (verified separately), and OOF metrics are training-only.
    oof_metrics = selected["A"]["oof_aggregate_metrics"]
    saved_oof = oof[oof["config"].eq("A")]
    recomputed = compute_metrics(
        saved_oof["y_loss"].astype(int).to_numpy(),
        saved_oof["raw_probability"].to_numpy(dtype=float),
    )
    for metric in METRIC_NAMES:
        assert float(oof_metrics[metric]) == pytest.approx(
            recomputed[metric], rel=1e-12, abs=1e-12
        )


def test_category_oof_diagnostics_training_only(validated, train_df):
    diag = pd.read_csv(RESULTS_DIR / "category_wise_oof_diagnostics.csv")
    assert len(diag) == 3 * train_df["category_short"].nunique()
    assert set(diag["config"]) == set(CONFIG_KEYS)
    expected_categories = sorted(train_df["category_short"].astype(str).unique())
    assert sorted(diag["category"].unique()) == expected_categories
    oof = pd.read_csv(RESULTS_DIR / "oof_training_predictions.csv")
    for key in CONFIG_KEYS:
        sub = diag[diag["config"].eq(key)].set_index("category")
        assert set(sub.index) == set(expected_categories)
        oof_sub = oof[oof["config"].eq(key)].merge(
            train_df[["id", "category_short"]], on="id", how="inner"
        )
        assert len(oof_sub) == len(train_df)
        for category, group in oof_sub.groupby("category_short"):
            row = sub.loc[category]
            assert int(row["n"]) == len(group)
            assert int(row["y_loss_0"]) == int((group["y_loss"] == 0).sum())
            assert int(row["y_loss_1"]) == int((group["y_loss"] == 1).sum())
            assert float(row["failure_rate"]) == pytest.approx(
                float(group["y_loss"].sum() / len(group))
            )
        # Small categories are suppressed; no AP computed for them.
        for cat in ("live_parallel", "live_parallel_multiple"):
            row = sub.loc[cat]
            assert bool(row["insufficient_samples"]) is True
            assert bool(row["oof_ap_computed"]) is False
            assert pd.isna(row["oof_average_precision"])
            assert isinstance(row["insufficiency_reason"], str)
            assert row["insufficiency_reason"]
        # Reported per-category OOF AP matches recomputed AP on training OOF.
        for category, row in sub.iterrows():
            if bool(row["oof_ap_computed"]):
                g = oof_sub[oof_sub["category_short"].eq(category)]
                assert int(row["n"]) >= 20
                assert min(int(row["y_loss_0"]), int(row["y_loss_1"])) >= 5
                ap = average_precision_score(
                    g["y_loss"].astype(int), g["raw_probability"].astype(float)
                )
                assert float(row["oof_average_precision"]) == pytest.approx(
                    float(ap), rel=1e-12, abs=1e-12
                )
                assert bool(row["oof_ap_reliable"]) is True
            else:
                assert bool(row["insufficient_samples"]) is True

    # Synthetic single-class category must not receive an AP value.
    synthetic = pd.DataFrame(
        {"category_short": ["single"] * 30 + ["small"] * 4}
    )
    y = np.asarray([0] * 30 + [0, 0, 1, 1])
    p = np.linspace(0.05, 0.95, 34)
    synth_diag = build_category_oof_diagnostics(
        algorithm=ALGORITHM,
        algorithm_display="Random Forest",
        config_key="A",
        train_df=synthetic,
        y_train=y,
        oof_probabilities=p,
    )
    single_row = synth_diag[synth_diag["category"].eq("single")].iloc[0]
    small_row = synth_diag[synth_diag["category"].eq("small")].iloc[0]
    assert bool(single_row["oof_ap_computed"]) is False
    assert pd.isna(single_row["oof_average_precision"])
    assert single_row["insufficiency_reason"] == "single_class_in_training_oof"
    assert bool(small_row["oof_ap_computed"]) is False
    assert pd.isna(small_row["oof_average_precision"])
    assert "insufficient_sample" in small_row["insufficiency_reason"]


def test_manifest_hashes_and_lr_preservation(validated, metadata, selected):
    _, dataset_info, _, split_info = validated
    for name in REQUIRED_RESULT_FILES:
        assert (RESULTS_DIR / name).exists(), name
    for key in CONFIG_KEYS:
        model_path = MODELS_DIR / f"{key}_{ALGORITHM}.joblib"
        assert model_path.exists()
        assert sha256_file(model_path) == metadata["configs"][key]["model_sha256"]

    manifest = _read_json(RESULTS_DIR / "manifest.json")
    assert manifest["algorithm_key"] == ALGORITHM
    assert manifest["test_locked"] is True
    assert manifest["no_test_metrics_computed"] is True
    assert len(manifest["artifacts"]) >= 13
    for entry in manifest["artifacts"]:
        path = ROOT / entry["path"]
        assert path.exists(), entry["path"]
        assert sha256_file(path) == entry["sha256"], entry["path"]
        assert path.stat().st_size == entry["size_bytes"]
    manifest_paths = {entry["path"] for entry in manifest["artifacts"]}
    for required in (
        "results/phase2/random_forest/cv_fold_metrics.csv",
        "results/phase2/random_forest/hyperparameter_search_results.csv",
        "results/phase2/random_forest/selected_hyperparameters.json",
        "results/phase2/random_forest/feature_lists.json",
        "results/phase2/random_forest/fold_assignments.csv",
        "results/phase2/random_forest/oof_training_predictions.csv",
        "results/phase2/random_forest/calibration_predictions.csv",
        "results/phase2/random_forest/locked_test_predictions.csv",
        "results/phase2/random_forest/model_metadata.json",
        "results/phase2/random_forest/hashes.json",
        "models/random_forest/A_random_forest.joblib",
        "models/random_forest/B_random_forest.joblib",
        "models/random_forest/C_random_forest.joblib",
    ):
        assert required in manifest_paths, required

    hashes = _read_json(RESULTS_DIR / "hashes.json")
    assert hashes["dataset"]["sha256"] == EXPECTED_DATASET_SHA
    assert hashes["split"]["sha256"] == EXPECTED_SPLIT_SHA
    assert hashes["fold_assignments"]["sha256"] == EXPECTED_FOLD_SHA
    assert hashes["fold_assignments"]["matches_logistic_regression"] is True
    assert hashes["split_metadata"]["sha256"] == sha256_file(SPLIT_METADATA_JSON)
    gen = hashes["generated_artifacts"]
    for key, rel in (
        ("cv_fold_metrics", "results/phase2/random_forest/cv_fold_metrics.csv"),
        (
            "hyperparameter_search_results",
            "results/phase2/random_forest/hyperparameter_search_results.csv",
        ),
        (
            "selected_hyperparameters",
            "results/phase2/random_forest/selected_hyperparameters.json",
        ),
        ("feature_lists", "results/phase2/random_forest/feature_lists.json"),
        (
            "oof_training_predictions",
            "results/phase2/random_forest/oof_training_predictions.csv",
        ),
        (
            "calibration_predictions",
            "results/phase2/random_forest/calibration_predictions.csv",
        ),
        (
            "locked_test_predictions",
            "results/phase2/random_forest/locked_test_predictions.csv",
        ),
        (
            "category_wise_oof_diagnostics",
            "results/phase2/random_forest/category_wise_oof_diagnostics.csv",
        ),
    ):
        assert gen[key] == sha256_file(ROOT / rel), key
    for key in CONFIG_KEYS:
        assert gen["models"][key] == sha256_file(
            MODELS_DIR / f"{key}_{ALGORITHM}.joblib"
        )

    # Frozen inputs still intact after all experiments.
    assert sha256_file(OFFICIAL_COHORT_CSV) == EXPECTED_DATASET_SHA
    assert sha256_file(SPLIT_CSV) == EXPECTED_SPLIT_SHA
    assert sha256_file(LR_FOLD_ASSIGNMENTS_CSV) == EXPECTED_FOLD_SHA
    assert split_info["sha256"] == EXPECTED_SPLIT_SHA
    assert dataset_info["sha256"] == EXPECTED_DATASET_SHA

    # Existing LR artifacts were preserved unchanged (referenced hashes intact).
    lr_manifest_sha = sha256_file(LR_RUN_MANIFEST_JSON)
    assert lr_manifest_sha == metadata["preserved_logistic_regression_artifacts"][
        "run_manifest_sha256"
    ]
    assert lr_manifest_sha == hashes["logistic_regression_preserved"][
        "run_manifest_sha256"
    ]
    assert hashes["logistic_regression_preserved"]["unchanged"] is True
    assert metadata["preserved_logistic_regression_artifacts"]["unchanged"] is True
    assert sha256_file(LR_MODELS_DIR / "C_logistic_regression.joblib") == _read_json(
        LR_RESULTS_DIR / "model_metadata.json"
    )["configs"]["C"]["model_sha256"]
    assert sha256_file(LR_RESULTS_DIR / "cv_fold_assignments.csv") == EXPECTED_FOLD_SHA


def test_comparison_report_and_category_outputs():
    from phase2_tree_models_comparison import (
        CATEGORY_COUNTS_CSV,
        CATEGORY_OOF_CSV,
        COMPARISON_CSV,
        FOLD_CSV,
        REPORT_PATH,
    )

    assert REPORT_PATH.exists()
    report = REPORT_PATH.read_text(encoding="utf-8")
    for required in [
        "Phase 2 Tree Models Comparison",
        "Logistic Regression",
        "Random Forest",
        "LightGBM",
        "Mean CV AP",
        "Fold-level results",
        "Selected hyperparameters",
        "Category-wise training OOF diagnostics",
        "Research limitations",
        "live_simple",
        "live_parallel",
        "no test performance computed or inspected",
    ]:
        assert required in report, required
    comparison = pd.read_csv(COMPARISON_CSV)
    assert len(comparison) == 9
    assert set(comparison["algorithm"]) == {
        "Logistic Regression",
        "Random Forest",
        "LightGBM",
    }
    folds = pd.read_csv(FOLD_CSV)
    assert len(folds) == 9 * 5
    assert set(folds["fold_id"]) == {0, 1, 2, 3, 4}
    cat_oof = pd.read_csv(CATEGORY_OOF_CSV)
    assert len(cat_oof) == 9 * 10
    counts = pd.read_csv(CATEGORY_COUNTS_CSV)
    assert len(counts) == 10
    assert int(counts["train_count"].sum()) == 1215
    assert int(counts["calibration_count"].sum()) == 608
    assert int(counts["test_count"].sum()) == 608
    # Best mean CV AP row is LightGBM config C; must not claim test evidence.
    best = comparison.loc[comparison["mean_average_precision"].idxmax()]
    assert best["algorithm"] == "LightGBM"
    assert best["config"] == "C"
    assert "not test evidence" in report.lower() or "no test performance" in report.lower()
