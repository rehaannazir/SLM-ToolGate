"""Tests for the Phase 2 Logistic Regression pipeline and saved artifacts.

These tests verify the frozen dataset/split contract, feature selection and
leakage guards, grouped-CV fold reproducibility, fold-internal median
preprocessing, fitted models, probability prediction validity, model
save/load consistency, and absence of calibration/test leakage. They never
compute or inspect test performance.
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

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from phase2_common import (  # noqa: E402
    FEATURE_CONFIGS,
    FEATURE_CONFIG_A,
    FEATURE_CONFIG_B,
    FEATURE_CONFIG_C,
    FEATURE_CONFIGS_JSON,
    FORBIDDEN_PREDICTOR_CATEGORIES,
    GUARD_SUBSET_CSV,
    OFFICIAL_COHORT_CSV,
    assert_no_forbidden_predictors,
    sha256_file,
)
from phase2_logistic_regression import (  # noqa: E402
    CLASS_WEIGHT_GRID,
    CONFIG_KEYS,
    C_GRID,
    EXPECTED_SPLIT_SHA256,
    GROUP_COLUMN,
    LR_REPORT_PATH,
    LR_RESULTS_DIR,
    METRIC_NAMES,
    MODELS_DIR,
    N_SPLITS,
    RANDOM_STATE,
    SPLIT_CSV,
    SPLIT_METADATA_JSON,
    TARGET_COLUMN,
    build_cv_folds,
    compute_metrics,
    make_logistic_pipeline,
    select_features,
    validate_and_load_split,
    validate_dataset,
)

EXPECTED_DATASET_SHA = "8c9a838c3c285e4ce9ff858ceb1e52536a172e09a4b4cd3eb0c9c17a0fb86abd"


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def validated():
    df, dataset_info = validate_dataset()
    merged, split_info = validate_and_load_split(df, SPLIT_CSV)
    return df, dataset_info, merged, split_info


@pytest.fixture(scope="module")
def metadata():
    return _read_json(LR_RESULTS_DIR / "model_metadata.json")


@pytest.fixture(scope="module")
def summary():
    return _read_json(LR_RESULTS_DIR / "experiment_summary.json")


def test_primary_dataset_validation_and_manifest_hash(validated):
    df, info, merged, _ = validated
    assert len(df) == 2431
    assert df[TARGET_COLUMN].value_counts().to_dict() == {0: 1838, 1: 593}
    assert info["sha256"] == EXPECTED_DATASET_SHA
    assert info["rows"] == 2431
    assert info["y_loss_0"] == 1838
    assert info["y_loss_1"] == 593
    assert info["missing_counts"] == {
        "schema_complexity": 6,
        "argument_count_ratio": 6,
        "query_tool_cosine": 6,
    }
    assert sha256_file(OFFICIAL_COHORT_CSV) == EXPECTED_DATASET_SHA
    assert merged["is_integrity_guard"].astype(str).str.lower().eq("true").sum() == 0
    assert "simple_363" not in set(merged["id"])
    assert merged["evaluation_type"].eq("AST").all()
    # Guard-only dataset is present in project but must not be used as primary input.
    assert sha256_file(GUARD_SUBSET_CSV) == (
        "bce22b5a7bfbc781d169347de4f6316fefece2527345e2e789071b22eb99e67c"
    )


def test_locked_split_schema_groups_counts_and_metadata(validated):
    _, _, merged, split_info = validated
    assert sha256_file(SPLIT_CSV) == EXPECTED_SPLIT_SHA256
    assert split_info["sha256"] == EXPECTED_SPLIT_SHA256
    split_df = pd.read_csv(SPLIT_CSV, dtype=str, keep_default_na=False)
    assert list(split_df.columns) == [
        "id",
        "candidate_row_index",
        GROUP_COLUMN,
        "split",
    ]
    assert len(split_df) == 2431
    assert split_df["id"].is_unique
    assert split_df["id"].tolist() == merged["id"].tolist()
    assert set(split_df["split"]) == {"train", "validation", "test"}
    assert split_df["split"].map({"train": "train", "validation": "calibration", "test": "test"}).value_counts().to_dict() == {
        "train": 1215,
        "calibration": 608,
        "test": 608,
    }
    group_sets = {
        role: set(merged.loc[merged["split"].eq(role), GROUP_COLUMN])
        for role in ("train", "calibration", "test")
    }
    assert not (group_sets["train"] & group_sets["calibration"])
    assert not (group_sets["train"] & group_sets["test"])
    assert not (group_sets["calibration"] & group_sets["test"])
    assert len(group_sets["train"]) == 1145
    assert len(group_sets["calibration"]) == 573
    assert len(group_sets["test"]) == 578
    assert merged.groupby(GROUP_COLUMN)["split"].nunique().max() == 1

    meta = _read_json(SPLIT_METADATA_JSON)
    assert meta["protocol"]["group_key"] == GROUP_COLUMN
    assert meta["protocol"]["random_state"] == 42
    assert meta["protocol"]["requested_ratios"] == {
        "train": 0.5,
        "calibration": 0.25,
        "test": 0.25,
    }
    assert meta["protocol"]["group_crossing_splits"] == 0
    assert meta["protocol"]["pairwise_group_overlap"] == {
        "train_calibration": 0,
        "train_test": 0,
        "calibration_test": 0,
    }
    assert meta["protocol"]["test_locked"] is True
    assert meta["split_assignment"]["sha256"] == EXPECTED_SPLIT_SHA256
    assert meta["split_assignment"]["split_label_mapping"] == {
        "train": "train",
        "validation": "calibration",
        "test": "test",
    }
    for role in ("train", "calibration", "test"):
        sub = merged[merged["split"].eq(role)]
        entry = meta["splits"][role]
        assert entry["rows"] == len(sub)
        assert entry["groups"] == sub[GROUP_COLUMN].nunique()
        assert entry["y_loss_0"] == int(sub[TARGET_COLUMN].eq(0).sum())
        assert entry["y_loss_1"] == int(sub[TARGET_COLUMN].eq(1).sum())
        assert sum(entry["category_distribution"].values()) == len(sub)
        assert entry["category_distribution"] == {
            str(k): int(v) for k, v in sub["category_short"].value_counts().sort_index().items()
        }
    assert meta["splits"]["train"]["y_loss_1"] == 287
    assert meta["splits"]["calibration"]["y_loss_1"] == 158
    assert meta["splits"]["test"]["y_loss_1"] == 148


def test_feature_selection_exact_and_forbidden_feature_rejection(validated):
    _, _, merged, _ = validated
    expected = {
        "A": FEATURE_CONFIG_A,
        "B": FEATURE_CONFIG_B,
        "C": FEATURE_CONFIG_C,
    }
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
            "group_id_near_0.9",
            "category_short",
            "evaluation_type",
            "syntax_valid",
        }
        with pytest.raises(KeyError):
            select_features(merged, "D")
    # Synthetic missing feature column must fail cleanly.
    with pytest.raises(KeyError):
        select_features(merged.drop(columns=["mean_log_prob"]), "A")
    saved_features = _read_json(LR_RESULTS_DIR / "feature_lists.json")
    assert saved_features == expected
    saved_config = _read_json(FEATURE_CONFIGS_JSON)
    assert saved_config["configurations"]["A"]["features"] == FEATURE_CONFIG_A
    assert saved_config["configurations"]["B"]["features"] == FEATURE_CONFIG_B
    assert saved_config["configurations"]["C"]["features"] == FEATURE_CONFIG_C


def test_forbidden_predictor_categories_rejected():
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


def test_grouped_cv_folds_reproducible_and_shared(validated):
    _, _, merged, _ = validated
    train = merged[merged["split"].eq("train")].reset_index(drop=True)
    y = train[TARGET_COLUMN].astype(int)
    groups = train[GROUP_COLUMN].astype(str)
    folds_a = build_cv_folds(y, groups, n_splits=N_SPLITS, random_state=RANDOM_STATE)
    folds_b = build_cv_folds(y, groups, n_splits=N_SPLITS, random_state=RANDOM_STATE)
    assert len(folds_a) == 5
    for (tr_a, va_a), (tr_b, va_b) in zip(folds_a, folds_b):
        assert np.array_equal(tr_a, tr_b)
        assert np.array_equal(va_a, va_b)
        assert len(set(groups.iloc[tr_a]) & set(groups.iloc[va_a])) == 0
    val_sizes = [len(va) for _, va in folds_a]
    assert val_sizes == [243, 244, 242, 243, 243]
    positives = [int(y.iloc[va].sum()) for _, va in folds_a]
    assert positives == [57, 58, 57, 58, 57]
    all_val = np.concatenate([va for _, va in folds_a])
    assert sorted(all_val.tolist()) == list(range(len(train)))

    fold_assign = pd.read_csv(LR_RESULTS_DIR / "cv_fold_assignments.csv")
    assert len(fold_assign) == len(train)
    assert fold_assign["id"].tolist() == train["id"].tolist()
    assert fold_assign["fold"].value_counts().sort_index().tolist() == [243, 244, 242, 243, 243]
    expected_from_folds = np.full(len(train), -1, dtype=int)
    for fold_id, (_, va) in enumerate(folds_a):
        expected_from_folds[va] = fold_id
    assert fold_assign["fold"].tolist() == expected_from_folds.tolist()
    # The same shared fold assignment is used for all three configs.
    meta = _read_json(LR_RESULTS_DIR / "model_metadata.json")
    assert meta["cv_protocol"]["shared_folds_across_configs"] is True
    assert meta["cv_protocol"]["fold_assignment_sha256"] == sha256_file(
        LR_RESULTS_DIR / "cv_fold_assignments.csv"
    )
    for key in CONFIG_KEYS:
        assert meta["configs"][key]["n_train_rows"] == 1215
        assert "fold_assignment_sha256" in meta["cv_protocol"]


def test_missing_value_handling_uses_training_median_not_zero(validated):
    _, _, merged, _ = validated
    train = merged[merged["split"].eq("train")].reset_index(drop=True)
    meta = _read_json(LR_RESULTS_DIR / "model_metadata.json")
    for key in ("B", "C"):
        model = joblib.load(MODELS_DIR / f"{key}_logistic_regression.joblib")
        preprocess = model.named_steps["preprocess"]
        numeric = preprocess.named_transformers_["numeric"]
        imputer = numeric.named_steps["imputer"]
        scaler = numeric.named_steps["scaler"]
        features = FEATURE_CONFIGS[key]
        assert list(imputer.statistics_) == pytest.approx(
            [float(train[f].median()) for f in features], rel=1e-12, abs=1e-12
        )
        assert list(scaler.mean_) == pytest.approx(
            [float(train[f].fillna(train[f].median()).mean()) for f in features],
            rel=1e-12,
            abs=1e-12,
        )
        saved_stats = meta["configs"][key]["imputer_statistics"]
        for f in features:
            assert saved_stats[f] == pytest.approx(float(train[f].median()), rel=1e-12, abs=1e-12)
    # Non-zero medians for structurally missing features (not replaced with zero).
    c_stats = meta["configs"]["C"]["imputer_statistics"]
    assert c_stats["argument_count_ratio"] == pytest.approx(1.0)
    assert c_stats["schema_complexity"] == pytest.approx(2.302585092994046)
    assert c_stats["query_tool_cosine"] == pytest.approx(0.4678530693054199)
    assert c_stats["argument_count_ratio"] != 0.0
    assert c_stats["schema_complexity"] != 0.0
    assert c_stats["query_tool_cosine"] != 0.0

    # Unit check: missing values go through median imputation, never zero, and
    # StandardScaler sees imputed finite values.
    X = pd.DataFrame(
        {
            "f1": [1.0, 2.0, np.nan, 4.0, 5.0, 6.0, 7.0, 8.0],
            "f2": [10.0, np.nan, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0],
        }
    )
    y = pd.Series([0, 1, 0, 1, 0, 1, 0, 1])
    pipe = make_logistic_pipeline(list(X.columns), C=1.0, class_weight=None)
    pipe.fit(X, y)
    fitted_numeric = pipe.named_steps["preprocess"].named_transformers_["numeric"]
    assert list(fitted_numeric.named_steps["imputer"].statistics_) == pytest.approx([5.0, 50.0])
    assert not np.isclose(
        fitted_numeric.named_steps["imputer"].statistics_[0], 0.0
    )
    transformed = pipe.named_steps["preprocess"].transform(X)
    assert np.isfinite(transformed).all()


def test_fitted_models_and_probability_prediction_validity(validated, metadata, summary):
    _, _, merged, _ = validated
    cal_df = merged[merged["split"].eq("calibration")].reset_index(drop=True)
    test_df = merged[merged["split"].eq("test")].reset_index(drop=True)
    for key in CONFIG_KEYS:
        meta = metadata["configs"][key]
        model_path = MODELS_DIR / f"{key}_logistic_regression.joblib"
        assert model_path.exists()
        assert sha256_file(model_path) == meta["model_sha256"]
        model = joblib.load(model_path)
        assert isinstance(model, object)
        assert list(model.named_steps) == ["preprocess", "classifier"]
        clf = model.named_steps["classifier"]
        assert clf.__class__.__name__ == "LogisticRegression"
        assert float(clf.C) == pytest.approx(meta["selected_hyperparameters"]["C"])
        assert clf.class_weight == meta["selected_hyperparameters"]["class_weight"]
        assert clf.max_iter == 5000
        assert meta["n_features"] == len(FEATURE_CONFIGS[key])
        assert meta["features"] == FEATURE_CONFIGS[key]

        cal_pred = pd.read_csv(LR_RESULTS_DIR / f"{key}_calibration_predictions.csv")
        assert len(cal_pred) == 608
        assert cal_pred["id"].tolist() == cal_df["id"].tolist()
        assert cal_pred["y_loss"].tolist() == cal_df[TARGET_COLUMN].tolist()
        assert cal_pred["risk_score"].notna().all()
        assert ((cal_pred["risk_score"] >= 0) & (cal_pred["risk_score"] <= 1)).all()
        assert cal_pred["predicted_label"].tolist() == (
            cal_pred["risk_score"] >= 0.5
        ).astype(int).tolist()
        X_cal, _ = select_features(cal_df, key)
        expected_cal = model.predict_proba(X_cal)[:, 1]
        assert np.allclose(cal_pred["risk_score"].to_numpy(), expected_cal, atol=1e-10)

        oof = pd.read_csv(LR_RESULTS_DIR / f"{key}_training_oof_predictions.csv")
        assert len(oof) == 1215
        train_df = merged[merged["split"].eq("train")].reset_index(drop=True)
        assert oof["id"].tolist() == train_df["id"].tolist()
        assert oof["y_loss"].tolist() == train_df[TARGET_COLUMN].tolist()
        assert oof["oof_risk_score"].notna().all()
        assert ((oof["oof_risk_score"] >= 0) & (oof["oof_risk_score"] <= 1)).all()
        assert oof["oof_predicted_label"].tolist() == (
            oof["oof_risk_score"] >= 0.5
        ).astype(int).tolist()

        test_pred = pd.read_csv(LR_RESULTS_DIR / f"{key}_locked_test_predictions.csv")
        assert len(test_pred) == 608
        assert test_pred["id"].tolist() == test_df["id"].tolist()
        assert TARGET_COLUMN not in test_pred.columns
        assert "loss" not in test_pred.columns
        assert test_pred["risk_score"].notna().all()
        assert ((test_pred["risk_score"] >= 0) & (test_pred["risk_score"] <= 1)).all()
        assert test_pred["predicted_label"].tolist() == (
            test_pred["risk_score"] >= 0.5
        ).astype(int).tolist()
        X_test, _ = select_features(test_df, key)
        expected_test = model.predict_proba(X_test)[:, 1]
        assert np.allclose(test_pred["risk_score"].to_numpy(), expected_test, atol=1e-10)

        # Every config/params/fold metric set must be complete and finite.
        fold_metrics = pd.read_csv(LR_RESULTS_DIR / "cv_fold_metrics.csv")
        assert set(METRIC_NAMES).issubset(fold_metrics.columns)
        assert fold_metrics[list(METRIC_NAMES)].notna().all().all()
        assert summary["models"][key]["sha256"] == meta["model_sha256"]
        assert summary["test_metrics_computed"] is False


def test_model_save_load_consistency(validated, metadata, tmp_path):
    _, _, merged, _ = validated
    cal_df = merged[merged["split"].eq("calibration")].reset_index(drop=True)
    for key in CONFIG_KEYS:
        original_path = MODELS_DIR / f"{key}_logistic_regression.joblib"
        loaded = joblib.load(original_path)
        re_saved = tmp_path / f"{key}_reloaded.joblib"
        joblib.dump(loaded, re_saved, compress=0)
        reloaded = joblib.load(re_saved)
        assert sha256_file(original_path) == metadata["configs"][key]["model_sha256"]
        X_cal, _ = select_features(cal_df, key)
        p1 = loaded.predict_proba(X_cal)[:, 1]
        p2 = reloaded.predict_proba(X_cal)[:, 1]
        assert np.allclose(p1, p2, atol=0, rtol=0)
        assert np.allclose(
            loaded.named_steps["classifier"].coef_,
            reloaded.named_steps["classifier"].coef_,
            atol=0,
            rtol=0,
        )
        assert loaded.named_steps["classifier"].intercept_.tolist() == reloaded.named_steps[
            "classifier"
        ].intercept_.tolist()


def test_no_calibration_or_test_leakage(validated, metadata, summary):
    _, _, merged, _ = validated
    train_df = merged[merged["split"].eq("train")].reset_index(drop=True)
    train_ids = set(train_df["id"])
    cal_ids = set(merged.loc[merged["split"].eq("calibration"), "id"])
    test_ids = set(merged.loc[merged["split"].eq("test"), "id"])
    assert not train_ids & cal_ids
    assert not train_ids & test_ids

    fold_assign = pd.read_csv(LR_RESULTS_DIR / "cv_fold_assignments.csv")
    assert set(fold_assign["id"]) == train_ids
    assert not set(fold_assign["id"]) & cal_ids
    assert not set(fold_assign["id"]) & test_ids
    assert set(fold_assign["y_loss"]) == {0, 1}

    # CV search rows refer only to training-partition observations.
    fold_metrics = pd.read_csv(LR_RESULTS_DIR / "cv_fold_metrics.csv")
    for key in CONFIG_KEYS:
        for (C, cw), group in fold_metrics[fold_metrics["config"].eq(key)].groupby(
            ["C", "class_weight"], dropna=False
        ):
            assert len(group) == 5
            assert group["fold"].tolist() == [0, 1, 2, 3, 4]
            assert int(group["n_valid"].sum()) == len(train_df) == 1215
            assert int(group["n_valid_positive"].sum()) == int(train_df[TARGET_COLUMN].sum()) == 287
            assert int(group["n_valid_groups"].sum()) == train_df[GROUP_COLUMN].nunique() == 1145
            assert int(group["n_train"].sum()) == 4 * len(train_df)
    hyper = pd.read_csv(LR_RESULTS_DIR / "cv_hyperparameter_results.csv")
    assert len(hyper) == 3 * len(C_GRID) * len(CLASS_WEIGHT_GRID)
    assert set(hyper["config"]) == set(CONFIG_KEYS)
    selected = _read_json(LR_RESULTS_DIR / "selected_hyperparameters.json")
    for key in CONFIG_KEYS:
        sel = selected[key]
        assert sel["C"] in C_GRID
        assert sel["class_weight"] in CLASS_WEIGHT_GRID
        # Selected hyperparameters must equal the maximum-mean-AP CV row.
        sub = hyper[hyper["config"].eq(key)].copy()
        sub["cw_key"] = sub["class_weight"].apply(lambda v: 0 if pd.isna(v) else 1)
        sub = sub.sort_values(
            ["mean_average_precision", "mean_roc_auc", "mean_log_loss", "C", "cw_key"],
            ascending=[False, False, True, True, True],
        )
        best = sub.iloc[0]
        assert float(sel["C"]) == pytest.approx(float(best["C"]))
        expected_cw = None if pd.isna(best["class_weight"]) else str(best["class_weight"])
        assert sel["class_weight"] == expected_cw

    # Preprocessing statistics match training-only values (no calibration/test fitting).
    for key in CONFIG_KEYS:
        features = FEATURE_CONFIGS[key]
        model = joblib.load(MODELS_DIR / f"{key}_logistic_regression.joblib")
        numeric = model.named_steps["preprocess"].named_transformers_["numeric"]
        imputer = numeric.named_steps["imputer"]
        scaler = numeric.named_steps["scaler"]
        train_medians = [float(train_df[f].median()) for f in features]
        expected_means = [
            float(train_df[f].fillna(train_df[f].median()).mean()) for f in features
        ]
        expected_scales = [
            float(train_df[f].fillna(train_df[f].median()).std(ddof=0)) for f in features
        ]
        assert list(imputer.statistics_) == pytest.approx(train_medians, rel=1e-12, abs=1e-12)
        assert list(scaler.mean_) == pytest.approx(expected_means, rel=1e-12, abs=1e-12)
        assert list(scaler.scale_) == pytest.approx(expected_scales, rel=1e-12, abs=1e-12)
        assert metadata["configs"][key]["scaler_means"] == pytest.approx(
            dict(zip(features, expected_means)), rel=1e-12, abs=1e-12
        )

    # No test metrics were computed/stored anywhere in summary artifacts.
    assert summary["test_metrics_computed"] is False
    assert summary["test_labels_inspected"] is False
    assert summary["test_locked"] is True
    assert summary["calibration_or_crc_implemented"] is False
    assert "test_metrics" not in summary
    assert metadata["no_test_metrics_computed"] is True
    assert metadata["test_labels_not_inspected"] is True
    for path in LR_RESULTS_DIR.glob("*.json"):
        payload = _read_json(path)
        text = json.dumps(payload).lower()
        assert "test_average_precision" not in text
        assert "test_roc_auc" not in text
        assert "test_f1" not in text
    test_files = list(LR_RESULTS_DIR.glob("*test*metrics*"))
    assert test_files == []


def test_artifact_hashes_manifest_and_report(validated):
    _, dataset_info, _, split_info = validated
    manifest = _read_json(LR_RESULTS_DIR / "run_manifest.json")
    assert len(manifest["artifacts"]) >= 15
    for entry in manifest["artifacts"]:
        path = ROOT / entry["path"]
        assert path.exists(), entry["path"]
        assert sha256_file(path) == entry["sha256"], entry["path"]
        assert path.stat().st_size == entry["size_bytes"]
    hashes = _read_json(LR_RESULTS_DIR / "dataset_and_split_hashes.json")
    assert hashes["dataset"]["sha256"] == EXPECTED_DATASET_SHA
    assert hashes["dataset"]["rows"] == 2431
    assert hashes["split"]["sha256"] == EXPECTED_SPLIT_SHA256
    assert hashes["split"]["rows"] == 2431
    assert hashes["manifests"]["split_metadata"]["sha256"] == sha256_file(SPLIT_METADATA_JSON)
    assert hashes["manifests"]["dataset_manifest"]["sha256"] == dataset_info["manifest_sha256_file"]
    split_hashes = _read_json(LR_RESULTS_DIR / "split_hashes.json")
    assert split_hashes["split_assignment"]["sha256"] == EXPECTED_SPLIT_SHA256
    assert split_hashes["fold_assignments_sha256"] == sha256_file(
        LR_RESULTS_DIR / "cv_fold_assignments.csv"
    )
    # Frozen dataset and split unchanged after pipeline.
    assert sha256_file(OFFICIAL_COHORT_CSV) == EXPECTED_DATASET_SHA
    assert sha256_file(SPLIT_CSV) == EXPECTED_SPLIT_SHA256

    assert LR_REPORT_PATH.exists()
    report = LR_REPORT_PATH.read_text(encoding="utf-8")
    for required in [
        "Phase 2 Logistic Regression Report",
        "2,431",
        "1,838",
        "593",
        "1,215",
        "608",
        "Configuration A",
        "Configuration B",
        "Configuration C",
        "Average Precision",
        "Hyperparameter search results",
        "Each fold's performance",
        "Best configuration",
        "Automated tests",
        "Limitations",
        "Remaining work",
        "no test performance computed or inspected",
    ]:
        assert required in report, required


def test_compute_metrics_toy_and_invalid_probabilities():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.4, 0.6, 0.9])
    metrics = compute_metrics(y, p)
    assert set(metrics) == set(METRIC_NAMES)
    assert all(np.isfinite(v) for v in metrics.values())
    assert metrics["average_precision"] == pytest.approx(1.0)
    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["f1"] == pytest.approx(1.0)
    assert metrics["balanced_accuracy"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        compute_metrics(y, [0.1, 0.2, np.nan, 0.9])
    with pytest.raises(ValueError):
        compute_metrics(y, [0.1, 0.2, 1.2, 0.9])
