"""System diagnostics, environment, and documentation catalog services."""
from __future__ import annotations

import importlib.metadata
import platform
import sys
from pathlib import Path
from typing import Any, Dict, List

from ..config.settings import (
    load_crc_config,
    load_features_config,
    load_model_config,
    load_project_config,
    validate_config_consistency,
)
from ..utils.paths import MANIFEST_PATH, resolve_path
from .integrity_service import verify_artifact_manifest, verify_frozen_integrity
from .inference_service import model_information


def package_version(name: str) -> str:
    """Return an installed package version without importing the package."""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def runtime_environment_rows() -> List[List[str]]:
    """Return observed runtime versions for the diagnostics page."""
    packages = [
        ("Streamlit", "streamlit"),
        ("NumPy", "numpy"),
        ("pandas", "pandas"),
        ("scikit-learn", "scikit-learn"),
        ("LightGBM", "lightgbm"),
        ("joblib", "joblib"),
        ("Matplotlib", "matplotlib"),
        ("Plotly", "plotly"),
        ("PyYAML", "pyyaml"),
        ("pytest", "pytest"),
    ]
    rows = [
        ["Python", sys.version.split()[0]],
        ["Platform", platform.platform()],
    ]
    rows.extend([[label, package_version(distribution)] for label, distribution in packages])
    return rows


def dependency_status() -> List[Dict[str, Any]]:
    """Return required runtime dependency availability without importing heavy libs."""
    required = [
        ("streamlit", "streamlit"),
        ("numpy", "numpy"),
        ("pandas", "pandas"),
        ("scikit-learn", "scikit-learn"),
        ("lightgbm", "lightgbm"),
        ("joblib", "joblib"),
        ("matplotlib", "matplotlib"),
        ("plotly", "plotly"),
        ("PyYAML", "pyyaml"),
    ]
    result = []
    for label, distribution in required:
        version = package_version(distribution)
        result.append(
            {
                "name": label,
                "version": version,
                "available": version != "not installed",
            }
        )
    return result


def frozen_artifact_hash_rows() -> List[List[str]]:
    """Return key frozen artifact hashes from configuration (read-only)."""
    info = model_information()
    return [
        ["Official AST cohort", "data/processed/phase2_official_ast_v1.csv", "8c9a838c3c285e4ce99ff858ceb1e52536a172e09a4b4cd3eb0c9c17a0fb86abd"],
        ["Frozen split", "data/processed/phase2_official_ast_split_v1.csv", "787086867b9ff8f9ae34cb68d6a6416472c63e5741cc48bffd3fc5a83ddd25a1"],
        ["LightGBM C model", info["model_path"], info["model_sha256"]],
        ["Platt calibrator", info["calibrator_path"], info["calibrator_sha256"]],
        ["Phase 3 CRC results", "results/phase3/crc_threshold_results.csv", "5768a655df58c834975ff2c0891e0a4d7616d7bfa41777c7e35ff6197e7e2426"],
        ["Phase 3 manifest", "results/phase3/manifest.json", "22cfe7b4af588e14ed60a4465a861eb9f177b11a34ec77f94bb26c3d420d69fb"],
        ["Phase 4 manifest", "results/phase4/test_manifest.json", "bb2fe211685fc664b4ec5ca4cf4efbc73d25d2d206a989e159172a0481416876"],
    ]


def artifact_availability() -> List[Dict[str, Any]]:
    """Check existence of the core local artifacts required by the app."""
    project = load_project_config()
    keys = [
        ("model", "LightGBM C model"),
        ("calibrator", "Platt calibrator"),
        ("crc_results", "Phase 3 CRC results"),
        ("cohort", "Official AST cohort"),
        ("split", "Frozen split"),
        ("phase4_predictions", "Phase 4 locked-test predictions"),
        ("artifact_manifest", "Artifact manifest"),
    ]
    rows = []
    for key, label in keys:
        relative = project["paths"].get(key, "")
        path = resolve_path(relative) if relative else Path("")
        rows.append(
            {
                "key": key,
                "label": label,
                "path": relative,
                "available": bool(relative and path.exists()),
                "size_bytes": path.stat().st_size if relative and path.exists() else None,
            }
        )
    return rows


def documentation_catalog() -> List[List[str]]:
    """Return the documentation map shown on System Diagnostics."""
    return [
        ["`README.md`", "Project home, quick start, architecture, results, and limitations"],
        ["`DATA_CARD.md`", "Dataset facts, governance, licensing, and label provenance"],
        ["`REPRODUCIBILITY.md`", "Frozen protocol reproduction commands, seeds, and hashes"],
        ["`docs/00_DOCUMENTATION_INDEX.md`", "Map of all project documentation and reports"],
        ["`docs/01_INSTALLATION_GUIDE.md`", "Beginner-friendly installation and environment setup"],
        ["`docs/02_TOOLGUARD_USER_GUIDE.md`", "How to use all seven ToolGuard destinations"],
        ["`docs/03_SYSTEM_GUIDE.md`", "Application architecture, modules, and RiskGate boundary"],
        ["`docs/04_DATA_AND_FEATURES.md`", "Dataset, split, feature schema, missingness, and governance"],
        ["`docs/05_REPRODUCIBILITY_AND_TESTING.md`", "Reproduction commands, manifests, tests, and notebooks"],
        ["`docs/06_PRESENTATION_GUIDE.md`", "12-section presentation and demo script"],
        ["`docs/07_TROUBLESHOOTING_AND_FAQ.md`", "Common issues and honest scope answers"],
        ["`reports/UI_AND_ARCHITECTURE_AUDIT.md`", "Pre-redesign UI and architecture audit"],
        ["`reports/UI_REDESIGN_AND_QA.md`", "Visual redesign verification and visual QA log"],
        ["`reports/RESTRUCTURING_CHANGELOG.md`", "What changed, moved, or was cleaned and why"],
        ["`reports/FINAL_REDESIGN_EXECUTION_REPORT.md`", "Final redesign validation and delivery report"],
    ]


def system_status_snapshot() -> Dict[str, Any]:
    """Collect actual availability, config, schema, manifest, and hash status."""
    consistency_error = None
    try:
        config_status = validate_config_consistency()
    except Exception as exc:  # pragma: no cover - corruption path
        config_status = None
        consistency_error = f"{type(exc).__name__}: {exc}"

    features = load_features_config()
    feature_rows = features.get("features", [])
    approved_missing = [
        item["name"]
        for item in feature_rows
        if bool(item.get("approved_structural_missing", False))
    ]
    availability = artifact_availability()
    manifest = verify_artifact_manifest(MANIFEST_PATH)
    frozen = verify_frozen_integrity()
    policy = load_crc_config()["policy"]
    model_config = load_model_config()
    project = load_project_config()
    crc_hashes = {
        key: policy.get(key)
        for key in ("id", "alpha", "lambda", "loss_unit", "rule")
    }
    return {
        "config_ok": config_status is not None,
        "config_detail": config_status,
        "config_error": consistency_error,
        "schema_ok": len(feature_rows) == 18
        and features.get("feature_set", {}).get("count") == 18,
        "feature_count": len(feature_rows),
        "approved_missing": approved_missing,
        "availability": availability,
        "all_core_artifacts_available": all(
            item["available"] for item in availability if item["key"] != "artifact_manifest"
        ),
        "manifest_ok": bool(manifest.get("ok")),
        "manifest_entries_total": manifest.get("entries_total", 0),
        "manifest_entries_verified": manifest.get("entries_verified", 0),
        "frozen_integrity_ok": bool(frozen.get("ok")),
        "frozen_files_verified": frozen.get("result", {}).get(
            "frozen_files_snapshot_count", 0
        ),
        "frozen_duration_ms": frozen.get("duration_ms", 0.0),
        "policy": crc_hashes,
        "model_sha256": model_config["model"]["sha256"],
        "calibrator_sha256": model_config["calibrator"]["sha256"],
        "project_version": project["project"]["version"],
        "project_status": project["project"]["status"],
        "manifest_report": manifest,
        "frozen_report": frozen,
    }
