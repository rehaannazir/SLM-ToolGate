"""Artifact manifest verification tests (skipped if local artifacts are absent)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for path in (SRC,):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

ARTIFACTS_PRESENT = all(
    (ROOT / relative).exists()
    for relative in [
        "data/processed/phase2_official_ast_v1.csv",
        "models/lightgbm/C_lightgbm.joblib",
        "results/phase3/crc_threshold_results.csv",
    ]
)
pytestmark = pytest.mark.skipif(
    not ARTIFACTS_PRESENT,
    reason="Authorized local frozen benchmark/model/result artifacts are not present; "
    "manifest hash verification requires them.",
)


def test_01_manifest_exists_with_expected_categories_and_frozen_flags() -> None:
    manifest_path = ROOT / "artifacts" / "manifest.json"
    assert manifest_path.exists()
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert data["manifest_version"] == "1.0"
    assert data["hash_algorithm"] == "sha256"
    assert data["entry_count"] == len(data["artifacts"]) > 0
    categories = {item["category"] for item in data["artifacts"]}
    for required in [
        "frozen_phase_1_4",
        "application",
        "application_code",
        "configuration",
        "documentation",
        "notebook",
        "script",
        "test",
        "reference_document",
        "repository_metadata",
    ]:
        assert required in categories, required
    frozen = [item for item in data["artifacts"] if item["frozen"]]
    assert len(frozen) == 119
    paths = {item["path"] for item in data["artifacts"]}
    assert "app.py" in paths
    assert "docs/references/EDA_Original_Report.pdf" in paths
    assert "reports/00_REPOSITORY_AUDIT.md" in paths
    assert "reports/05_EDA_REPORT.md" in paths
    assert "reports/FINAL_EXECUTION_REPORT.md" in paths


def test_02_manifest_all_entries_match_sha256_and_size() -> None:
    from slm_toolgate.integrity import verify_artifact_manifest

    report = verify_artifact_manifest(ROOT / "artifacts" / "manifest.json")
    assert report["ok"] is True, report
    assert report["entries_verified"] == report["entries_total"] > 0


def test_03_repository_checks_pass_with_artifacts() -> None:
    from repo_checks import run_all_checks

    checks = run_all_checks(skip_artifact_checks=False)
    failures = [check for check in checks if not check["ok"]]
    assert not failures, failures
