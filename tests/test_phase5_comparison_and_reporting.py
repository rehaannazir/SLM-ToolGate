"""Phase 5 comparison, documentation, report, and preservation tests."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import build_final_project_report as bfr  # noqa: E402
import build_phase5_comparison as bpc  # noqa: E402
from gate.gate_config import (  # noqa: E402
    EXPECTED_CALIBRATOR_SHA256,
    EXPECTED_CRC_RESULTS_SHA256,
    EXPECTED_ISOTONIC_SHA256,
    EXPECTED_MODEL_SHA256,
    EXPECTED_PHASE3_MANIFEST_SHA256,
    EXPECTED_PHASE4_MANIFEST_SHA256,
    verify_all_frozen_artifacts,
)
from phase2_common import sha256_file  # noqa: E402
from phase5_common import (  # noqa: E402
    CROSS_MODEL_DIR,
    GROUP_COL,
    PHASE5_COMPARISON_CSV,
    PHASE5_COMPARISON_SUMMARY_JSON,
    SCHEMA_DRIFT_DIR,
    WINDOW_DIR,
    load_split_with_cohort,
)
from phase3_common import OFFICIAL_COHORT_CSV  # noqa: E402


def test_01_frozen_dataset_split_model_and_calibrator_hashes_are_intact() -> None:
    assert sha256_file(OFFICIAL_COHORT_CSV) == (
        "8c9a838c3c285e4ce9ff858ceb1e52536a172e09a4b4cd3eb0c9c17a0fb86abd"
    )
    split_path = ROOT / "data" / "processed" / "phase2_official_ast_split_v1.csv"
    assert sha256_file(split_path) == (
        "787086867b9ff8f9ae34cb68d6a6416472c63e5741cc48bffd3fc5a83ddd25a1"
    )
    assert sha256_file(ROOT / "models" / "lightgbm" / "C_lightgbm.joblib") == EXPECTED_MODEL_SHA256
    assert sha256_file(ROOT / "models" / "phase3" / "selected_calibrator.joblib") == EXPECTED_CALIBRATOR_SHA256
    assert sha256_file(ROOT / "models" / "phase3" / "isotonic_calibrator.joblib") == EXPECTED_ISOTONIC_SHA256
    assert EXPECTED_PHASE3_MANIFEST_SHA256 == (
        "22cfe7b4af588e14ed60a4465a861eb9f177b11a34ec77f94bb26c3d420d69fb"
    )
    assert EXPECTED_PHASE4_MANIFEST_SHA256 == (
        "bb2fe211685fc664b4ec5ca4cf4efbc73d25d2d206a989e159172a0481416876"
    )
    assert EXPECTED_CRC_RESULTS_SHA256 == (
        "5768a655df58c834975ff2c0891e0a4d7616d7bfa41777c7e35ff6197e7e2426"
    )
    verification = verify_all_frozen_artifacts()
    assert verification["gate_inputs"]["dataset_sha256"] == (
        "8c9a838c3c285e4ce9ff858ceb1e52536a172e09a4b4cd3eb0c9c17a0fb86abd"
    )
    assert verification["gate_inputs"]["split_sha256"] == (
        "787086867b9ff8f9ae34cb68d6a6416472c63e5741cc48bffd3fc5a83ddd25a1"
    )
    assert verification["gate_inputs"]["model_sha256"] == EXPECTED_MODEL_SHA256
    assert verification["gate_inputs"]["calibrator_sha256"] == EXPECTED_CALIBRATOR_SHA256
    assert verification["gate_inputs"]["crc_results_sha256"] == EXPECTED_CRC_RESULTS_SHA256
    assert verification["phase2_snapshot"]["unchanged"] is True
    assert verification["phase2_snapshot"]["n_files_checked"] == 71
    assert verification["phase3_manifest"]["all_manifest_artifacts_match"] is True
    assert verification["phase3_manifest"]["n_artifacts_checked"] == 28
    assert verification["phase4_manifest"]["all_manifest_artifacts_match"] is True
    assert verification["phase4_manifest"]["n_artifacts_checked"] == 18
    assert verification["frozen_files_snapshot_count"] == 119


def test_02_frozen_split_has_expected_counts_and_zero_group_overlap() -> None:
    split = load_split_with_cohort()
    assert len(split) == 2431
    counts = split["split"].value_counts().to_dict()
    assert counts == {"train": 1215, "validation": 608, "test": 608}
    group_counts = split.groupby("split")[GROUP_COL].nunique().to_dict()
    assert group_counts == {"train": 1145, "validation": 573, "test": 578}
    positive_counts = split.groupby("split")["y_loss"].sum().astype(int).to_dict()
    assert positive_counts == {"train": 287, "validation": 158, "test": 148}
    sets = {role: set(split.loc[split["split"].eq(role), GROUP_COL]) for role in counts}
    assert sets["train"].isdisjoint(sets["validation"])
    assert sets["train"].isdisjoint(sets["test"])
    assert sets["validation"].isdisjoint(sets["test"])


def test_03_phase5_comparison_table_has_expected_rows_and_valid_metrics() -> None:
    assert PHASE5_COMPARISON_CSV.exists()
    assert PHASE5_COMPARISON_SUMMARY_JSON.exists()
    frame = pd.read_csv(PHASE5_COMPARISON_CSV, float_precision="round_trip")
    assert len(frame) == 13
    assert set(frame["experiment"]) == {
        "A_schema_drift",
        "B_window_recalibration",
        "C_cross_model_llama",
    }
    assert (frame["experiment"].eq("A_schema_drift")).sum() == 4
    assert (frame["experiment"].eq("B_window_recalibration")).sum() == 8
    assert (frame["experiment"].eq("C_cross_model_llama")).sum() == 1
    a = frame[frame["experiment"].eq("A_schema_drift")]
    assert set(a["status"]) == {"completed"}
    b = frame[frame["experiment"].eq("B_window_recalibration")]
    assert set(b["k"].astype(int)) == {50, 100, 200, 400}
    assert set(b["policy"]) == {"frozen_policy", "window_policy"}
    c = frame[frame["experiment"].eq("C_cross_model_llama")].iloc[0]
    assert c["status"] == "blocked"
    assert pd.isna(c["execution_coverage"])
    for col in (
        "execution_coverage",
        "empirical_joint_risk",
        "conditional_failure_rate",
        "group_mean_bounded_loss",
        "evaluation_corrected_bound",
    ):
        values = frame[col].dropna().astype(float)
        assert ((values >= 0.0) & (values <= 1.0)).all(), col
    for col in (
        "realized_group_risk_violation_rate",
        "row_joint_risk_violation_rate",
        "evaluation_bound_violation_rate",
        "conditional_rate_exceeds_alpha_rate",
    ):
        values = frame[col].dropna().astype(float)
        assert ((values >= 0.0) & (values <= 1.0)).all(), col

    summary = json.loads(PHASE5_COMPARISON_SUMMARY_JSON.read_text(encoding="utf-8"))
    assert summary["status"] == "passed"
    assert summary["comparison_rows"] == 13
    assert summary["preservation"]["unchanged"] is True
    for rel, meta in summary["outputs"].items():
        path = ROOT / rel
        assert path.exists() and path.stat().st_size > 0
        assert sha256_file(path) == meta["sha256"], rel


def test_04_required_phase5_figures_are_pngs_and_nonempty() -> None:
    pngs = [
        bpc.SCHEMA_DRIFT_FIGURE,
        bpc.WINDOW_FIGURE,
        bpc.COVERAGE_RISK_FIGURE,
        bpc.CALIBRATION_DRIFT_FIGURE,
    ]
    for path in pngs:
        assert path.exists()
        data = path.read_bytes()
        assert data[:8] == b"\x89PNG\r\n\x1a\n"
        assert len(data) > 20_000, path
    assert bpc.SCHEMA_DRIFT_FIGURE.name == "schema_drift_comparison.png"
    assert bpc.WINDOW_FIGURE.name == "window_recalibration_comparison.png"
    assert bpc.COVERAGE_RISK_FIGURE.name == "coverage_risk_comparison.png"
    assert bpc.CALIBRATION_DRIFT_FIGURE.name == "calibration_drift_comparison.png"


def test_05_optional_cross_model_blocked_and_no_fabricated_outputs() -> None:
    summary = json.loads(
        (CROSS_MODEL_DIR / "cross_model_feasibility.json").read_text(encoding="utf-8")
    )
    assert summary["status"] == "blocked"
    assert summary["experiment_executed"] is False
    assert summary["no_fabricated_llama_features"] is True
    assert len(summary["blockers"]) >= 1
    status = pd.read_csv(CROSS_MODEL_DIR / "cross_model_status.csv")
    assert len(status) == 1
    assert status.iloc[0]["status"] == "blocked"
    assert int(status.iloc[0]["n_predictions_generated"]) == 0
    # No fabricated prediction or feature files should exist.
    files = {p.name for p in CROSS_MODEL_DIR.iterdir() if p.is_file()}
    assert "cross_model_predictions.csv" not in files
    assert "cross_model_features.csv" not in files
    report = (ROOT / "reports" / "phase5" / "CROSS_MODEL_REPORT.md").read_text(
        encoding="utf-8"
    )
    assert "no Llama calls/features were generated" in report
    assert "blocked" in report.lower()


def test_06_final_report_preserves_draft_with_18_sections_and_scopes() -> None:
    assert bfr.FINAL_REPORT_PATH.exists()
    report = bfr.FINAL_REPORT_PATH.read_text(encoding="utf-8")
    headings = re.findall(r"^## (\d+)\. (.+)$", report, flags=re.MULTILINE)
    assert len(headings) == 18
    assert [int(number) for number, _ in headings] == list(range(1, 19))
    assert bfr.DRAFT_PATH.exists()  # existing draft preserved
    draft = bfr.DRAFT_PATH.read_text(encoding="utf-8")
    assert len(draft) > 20_000
    # Key preserved draft content and distinct evidence scopes.
    for phrase in (
        "Grouped CV",
        "Calibration-partition CRC",
        "Locked-test",
        "Phase 5",
        "schema drift",
        "window recalibration",
        "does **not** control the conditional failure rate",
        "500-1,000 repeated random splits",
        "deferred",
        "500-1,000",
        "Llama",
        "no cross-model",
        "No model was retrained",
        "119 frozen files",
    ):
        assert phrase.lower() in report.lower(), phrase
    assert "Phase 5 not started" not in report
    assert "synthetic feature-level" in report.lower()
    assert "199/997" in report
    assert "0.3865" in report and "0.0609" in report
    assert "50, 100, 200, 400" in report
    assert "python src/run_phase5_pipeline.py" in report


def test_07_repository_docs_and_requirements_are_complete_and_safe() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    data_card = (ROOT / "DATA_CARD.md").read_text(encoding="utf-8")
    repro = (ROOT / "REPRODUCIBILITY.md").read_text(encoding="utf-8")
    requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    outline = (ROOT / "reports" / "FINAL_PRESENTATION_OUTLINE.md").read_text(
        encoding="utf-8"
    )
    assert "FINAL_PROJECT_REPORT.md" in readme
    assert "run_phase5_pipeline.py" in readme
    assert "does **not** control the conditional failure rate" in readme.lower()
    assert "licensing and redistribution" in data_card.lower()
    assert "do **not** publicly redistribute" in data_card.lower()
    assert "upstream" in data_card.lower() and "not" in data_card.lower()
    assert "No credentials" in data_card and "API keys" in data_card
    assert "Frozen-artifact integrity" in repro
    assert "20261230" in repro and "20261230" in readme
    for package in ("pandas", "numpy", "scikit-learn", "lightgbm", "matplotlib", "pytest"):
        assert package in requirements
    assert "No credentials" in readme
    assert len(re.findall(r"^\| \d+ \|", outline, flags=re.MULTILINE)) == 12
    assert "schema_drift_comparison.png" in outline
    assert "window_recalibration_comparison.png" in outline
    assert "conditional failure rate" in outline.lower()


def test_08_phase5_pipeline_summary_and_frozen_preservation() -> None:
    pipeline_path = ROOT / "results" / "phase5" / "phase5_pipeline_summary.json"
    assert pipeline_path.exists()
    summary = json.loads(pipeline_path.read_text(encoding="utf-8"))
    assert summary["status"] == "passed"
    assert summary["frozen_preservation"]["unchanged"] is True
    assert summary["frozen_preservation"]["n_files_checked"] == 119
    assert summary["frozen_preservation"]["snapshot_after_count"] == 119
    assert summary["experiments"]["A_schema_drift"]["status"] == "passed"
    assert summary["experiments"]["B_window_recalibration"]["status"] == "passed"
    assert summary["experiments"]["C_cross_model"]["status"] == "blocked"
    assert summary["experiments"]["A_schema_drift"]["actual_qwen_reinference_feasible"] is False
    assert summary["experiments"]["B_window_recalibration"]["total_windows"] == 1000
    assert summary["comparison"]["comparison_rows"] == 13
    assert summary["final_report"]["section_count"] == 18
    assert summary["final_report"]["sha256"] == sha256_file(bfr.FINAL_REPORT_PATH)
    assert summary["phase5_non_claims"]["phase3_repeated_split_requirement_recorded_as_deferred"] is True

    # Phase 5 scripts must not retrain models, refit calibrators, or dump model artifacts.
    phase5_sources = [
        "src/phase5_common.py",
        "src/run_schema_drift_experiment.py",
        "src/run_window_recalibration.py",
        "src/run_cross_model_experiment.py",
        "src/build_phase5_comparison.py",
        "src/build_final_project_report.py",
        "src/run_phase5_pipeline.py",
    ]
    for rel in phase5_sources:
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert ".fit(" not in text, rel
        assert "joblib.dump" not in text, rel
        assert "refit(" not in text, rel

    # Existing frozen files remain unchanged after Phase 5 generation.
    verification = verify_all_frozen_artifacts()
    assert verification["phase2_snapshot"]["unchanged"] is True
    assert verification["phase3_manifest"]["all_manifest_artifacts_match"] is True
    assert verification["phase4_manifest"]["all_manifest_artifacts_match"] is True


def test_09_readiness_report_records_preflight_and_deferred_repeated_split_audit() -> None:
    path = ROOT / "reports" / "phase5" / "PHASE5_READINESS_REPORT.md"
    text = path.read_text(encoding="utf-8")
    for phrase in (
        "135 passed",
        "8c9a838c3c285e4ce9ff858ceb1e52536a172e09a4b4cd3eb0c9c17a0fb86abd",
        "787086867b9ff8f9ae34cb68d6a6416472c63e5741cc48bffd3fc5a83ddd25a1",
        "53f178c177df94aae1e47a4bbe087394f058639d492f25e5787d8506930d88b5",
        "922024cc6138979e9d6c06cc24cdabd288d383ccb0e0860e0d1b11749bd70829",
        "500-1,000 repeated random splits",
        "not completed",
        "deferred",
        "CUDA",
        "no `.safetensors` or pytorch model weights",
        "**does not** replace",
    ):
        assert phrase.lower() in text.lower(), phrase
