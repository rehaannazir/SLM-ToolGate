"""Reusable repository, documentation-link, structure, and integrity checks."""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

REQUIRED_PATHS = [
    "app.py",
    "README.md",
    "DATA_CARD.md",
    "REPRODUCIBILITY.md",
    "LICENSE",
    "pyproject.toml",
    "requirements.txt",
    "configs/project.yaml",
    "configs/model.yaml",
    "configs/features.yaml",
    "configs/crc.yaml",
    "src/slm_toolgate/__init__.py",
    "src/slm_toolgate/config/__init__.py",
    "src/slm_toolgate/config/settings.py",
    "src/slm_toolgate/data/__init__.py",
    "src/slm_toolgate/data/data_repository.py",
    "src/slm_toolgate/domain/__init__.py",
    "src/slm_toolgate/domain/schemas.py",
    "src/slm_toolgate/services/__init__.py",
    "src/slm_toolgate/services/dataset_service.py",
    "src/slm_toolgate/services/evaluation_service.py",
    "src/slm_toolgate/services/inference_service.py",
    "src/slm_toolgate/services/integrity_service.py",
    "src/slm_toolgate/services/system_service.py",
    "src/slm_toolgate/services/stage_events.py",
    "src/slm_toolgate/services/live_playground.py",
    "src/slm_toolgate/ui/pages/live_playground.py",
    "scripts/launch_live_playground_colab.py",
    "docs/LIVE_PLAYGROUND_GUIDE.md",
    "docs/LIVE_PLAYGROUND_PRESENTATION_RUNBOOK.md",
    "src/slm_toolgate/analytics/__init__.py",
    "src/slm_toolgate/analytics/metrics.py",
    "src/slm_toolgate/analytics/visualizations.py",
    "src/slm_toolgate/ui/__init__.py",
    "src/slm_toolgate/ui/cache.py",
    "src/slm_toolgate/ui/navigation.py",
    "src/slm_toolgate/ui/state.py",
    "src/slm_toolgate/ui/theme.py",
    "src/slm_toolgate/ui/components/__init__.py",
    "src/slm_toolgate/ui/components/features.py",
    "src/slm_toolgate/ui/components/figures.py",
    "src/slm_toolgate/ui/components/layout.py",
    "src/slm_toolgate/ui/components/result.py",
    "src/slm_toolgate/ui/pages/__init__.py",
    "src/slm_toolgate/ui/pages/dataset_explorer.py",
    "src/slm_toolgate/ui/pages/methodology.py",
    "src/slm_toolgate/ui/pages/model_performance.py",
    "src/slm_toolgate/ui/pages/overview.py",
    "src/slm_toolgate/ui/pages/research_experiments.py",
    "src/slm_toolgate/ui/pages/risk_assessment.py",
    "src/slm_toolgate/ui/pages/system_diagnostics.py",
    "src/slm_toolgate/utils/__init__.py",
    "src/slm_toolgate/utils/formatting.py",
    "src/slm_toolgate/utils/paths.py",
    # Backwards-compatible flat shims
    "src/slm_toolgate/model.py",
    "src/slm_toolgate/metrics.py",
    "src/slm_toolgate/integrity.py",
    "src/slm_toolgate/paths.py",
    "docs/00_DOCUMENTATION_INDEX.md",
    "docs/01_INSTALLATION_GUIDE.md",
    "docs/02_TOOLGUARD_USER_GUIDE.md",
    "docs/03_SYSTEM_GUIDE.md",
    "docs/04_DATA_AND_FEATURES.md",
    "docs/05_REPRODUCIBILITY_AND_TESTING.md",
    "docs/06_PRESENTATION_GUIDE.md",
    "docs/07_TROUBLESHOOTING_AND_FAQ.md",
    "docs/DEVELOPER_ONBOARDING_GUIDE.md",
    "docs/PROJECT_ARCHITECTURE.md",
    "docs/FILE_REFERENCE.md",
    "docs/INSTALLATION_AND_REPRODUCIBILITY.md",
    "docs/RELEASE_AND_VERSIONING.md",
    "docs/references/EDA_Original_Report.pdf",
    "reports/00_REPOSITORY_AUDIT.md",
    "reports/05_EDA_REPORT.md",
    "reports/RESTRUCTURING_CHANGELOG.md",
    "reports/FINAL_EXECUTION_REPORT.md",
    "reports/UI_AND_ARCHITECTURE_AUDIT.md",
    "reports/UI_REDESIGN_AND_QA.md",
    "reports/FINAL_REDESIGN_EXECUTION_REPORT.md",
    "reports/FINAL_PROJECT_REPORT.md",
    "reports/FINAL_PRESENTATION_OUTLINE.md",
    "artifacts/manifest.json",
    "notebooks/01_toolguard_walkthrough.ipynb",
    "notebooks/02_evaluation_evidence_review.ipynb",
    "scripts/run_tests.py",
    "scripts/check_repository.py",
    "scripts/build_artifact_manifest.py",
    "scripts/verify_artifacts.py",
    "scripts/smoke_test_streamlit.py",
    ".github/workflows/python-tests.yml",
    ".streamlit/config.toml",
    # V3 research and operational deliverables
    "RESEARCH_COMPLETION_STATUS.md",
    "reports/V3_PRODUCTION_READINESS_MATRIX.md",
    "reports/FINAL_V3_EXECUTION_REPORT.md",
    "reports/ADVANCEMENT_BASELINE_AUDIT.md",
    "reports/REPEATED_SPLIT_ANALYSIS_REPORT.md",
    "reports/V3_FINAL_GAP_AUDIT.md",
    "reports/v3/STAGE4_QWEN_SCHEMA_DRIFT.md",
    "reports/v3/STAGE5_LLAMA_CROSS_MODEL.md",
    "reports/v3/ADJUDICATION_STATUS.md",
    "reports/v3/FEATURE_EXTRACTION_VERIFICATION.md",
    "reports/v3/END_TO_END_INTEGRATION.md",
    "reports/v3/SLM_RUNTIME_VERIFICATION.md",
    "reports/v3/TOOL_EXECUTION_SECURITY_VERIFICATION.md",
    "reports/v3/RESEARCH_COMPLETION_AUDIT.md",
    "reports/v3/PRODUCTION_ENGINEERING_VERIFICATION.md",
    "reports/FINAL_COMPLETION_AUDIT.md",
    "reports/v3/COMPLETE_FEATURE_VERIFICATION.md",
    "reports/v3/QWEN_RUNTIME_VERIFICATION.md",
    "reports/v3/END_TO_END_PIPELINE_VERIFICATION.md",
    "reports/v3/TOOL_EXECUTION_AND_SECURITY.md",
    "reports/v3/QWEN_SCHEMA_DRIFT_RESULTS.md",
    "reports/v3/HUMAN_ADJUDICATION_COMPLETION.md",
    "reports/v3/DATA_AND_MODEL_PROVENANCE.md",
    "reports/v3/MONITORING_AND_DRIFT_VERIFICATION.md",
    "reports/v3/MODEL_REGISTRY_VERIFICATION.md",
    "reports/v3/SECURITY_CONFIGURATION_AUDIT.md",
    "reports/v3/TOOLGUARD_UI_VERIFICATION.md",
    "reports/v3/PACKAGING_AND_DEPLOYMENT_VERIFICATION.md",
    "src/slm_toolgate/execution/worker.py",
    "configs/runtime_profiles.yaml",
    "src/slm_toolgate/features/__init__.py",
    "src/slm_toolgate/features/extractor.py",
    "src/slm_toolgate/adapters/__init__.py",
    "src/slm_toolgate/adapters/local_hf.py",
    "src/slm_toolgate/adjudication/__init__.py",
    "src/slm_toolgate/execution/__init__.py",
    "src/slm_toolgate/registry/__init__.py",
    "src/slm_toolgate/monitoring/__init__.py",
    "src/slm_toolgate/drift/__init__.py",
    "src/slm_toolgate/security/__init__.py",
    "src/slm_toolgate/research/__init__.py",
    "src/slm_toolgate/services/production_inference.py",
    "src/slm_toolgate/services/v3_service.py",
    "src/run_repeated_split_analysis.py",
    "src/run_qwen_schema_drift.py",
    "src/run_llama_cross_model.py",
    "artifacts/model_registry/registry.json",
    "adjudication/README.md",
    "adjudication/REVIEW_INSTRUCTIONS.md",
    "adjudication/RUBRIC.md",
    "adjudication/templates/pilot_review_template.csv",
    "adjudication/register.csv",
    "Dockerfile",
    "docker-compose.yml",
    ".dockerignore",
    "scripts/healthcheck.py",
    "scripts/validate_project.py",
    "scripts/build_v3_registry.py",
    "scripts/init_adjudication_templates.py",
    "scripts/adjudication_agreement.py",
    "scripts/verify_v3_features.py",
]

FORBIDDEN_NAMES = {
    "package.json",
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "next.config.js",
    "next.config.mjs",
    "vite.config.js",
    "vite.config.ts",
}

FORBIDDEN_DIRS = {"node_modules", ".next", "frontend", "web"}


def check_required_structure(root: Path = ROOT) -> Dict[str, Any]:
    missing = [item for item in REQUIRED_PATHS if not (root / item).exists()]
    return {
        "name": "required_structure",
        "ok": not missing,
        "detail": (
            f"All {len(REQUIRED_PATHS)} required paths present"
            if not missing
            else f"Missing required paths: {missing}"
        ),
    }


def check_no_forbidden_frameworks(root: Path = ROOT) -> Dict[str, Any]:
    found: List[str] = []
    for name in FORBIDDEN_NAMES:
        if list(root.rglob(name)):
            found.append(name)
    for directory in FORBIDDEN_DIRS:
        for path in root.rglob(directory):
            if path.is_dir() and ".git" not in path.parts:
                found.append(str(path.relative_to(root)).replace("\\", "/"))
    app_text = (root / "app.py").read_text(encoding="utf-8", errors="ignore").lower()
    for token in ("import fastapi", "from fastapi", "import flask", "from flask", "import next"):
        if token in app_text:
            found.append(f"app.py contains {token!r}")
    return {
        "name": "no_forbidden_frameworks",
        "ok": not found,
        "detail": (
            "No Node/React/Next/FastAPI/Flask stack detected; Python + Streamlit only"
            if not found
            else f"Forbidden framework indicators: {sorted(set(found))}"
        ),
    }


def _markdown_files_for_link_check(root: Path) -> List[Path]:
    files: List[Path] = []
    for name in ("README.md", "DATA_CARD.md", "REPRODUCIBILITY.md"):
        path = root / name
        if path.exists():
            files.append(path)
    docs_dir = root / "docs"
    if docs_dir.exists():
        files.extend(sorted(docs_dir.rglob("*.md")))
    for name in (
        "00_REPOSITORY_AUDIT.md",
        "05_EDA_REPORT.md",
        "RESTRUCTURING_CHANGELOG.md",
        "FINAL_EXECUTION_REPORT.md",
        "UI_AND_ARCHITECTURE_AUDIT.md",
        "UI_REDESIGN_AND_QA.md",
        "FINAL_REDESIGN_EXECUTION_REPORT.md",
        "GITHUB_RELEASE_AUDIT.md",
        "GITHUB_PUBLICATION_REPORT.md",
        "ADVANCEMENT_BASELINE_AUDIT.md",
        "REPEATED_SPLIT_ANALYSIS_REPORT.md",
        "V3_PRODUCTION_READINESS_MATRIX.md",
        "FINAL_V3_EXECUTION_REPORT.md",
        "V3_FINAL_GAP_AUDIT.md",
    ):
        path = root / "reports" / name
        if path.exists():
            files.append(path)
    for relative in ("RESEARCH_COMPLETION_STATUS.md",):
        path = root / relative
        if path.exists():
            files.append(path)
    for directory in ("reports/v3", "adjudication"):
        target = root / directory
        if target.exists():
            files.extend(sorted(target.rglob("*.md")))
    return sorted(set(files))


def check_docs_links(root: Path = ROOT) -> Dict[str, Any]:
    pattern = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
    broken: List[str] = []
    checked = 0
    for md_path in _markdown_files_for_link_check(root):
        text = md_path.read_text(encoding="utf-8")
        # Ignore links inside fenced code blocks.
        text = re.sub(r"```.*?```", "", text, flags=re.S)
        for target in pattern.findall(text):
            target = target.strip()
            if target.startswith("<") and target.endswith(">"):
                target = target[1:-1]
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            # Remove optional title after whitespace and anchor fragment.
            target = target.split()[0].split("#")[0]
            if not target:
                continue
            target = target.replace("%20", " ")
            if target.startswith("/"):
                resolved = root / target.lstrip("/")
            else:
                resolved = (md_path.parent / target).resolve()
            checked += 1
            if not resolved.exists():
                broken.append(
                    f"{md_path.relative_to(root).as_posix()} -> {target}"
                )
    return {
        "name": "documentation_links",
        "ok": not broken,
        "detail": (
            f"Checked {checked} relative Markdown links across "
            f"{len(_markdown_files_for_link_check(root))} core docs; none broken"
            if not broken
            else f"Broken links: {broken[:20]}"
        ),
    }


def check_no_secrets(root: Path = ROOT) -> Dict[str, Any]:
    suspicious: List[str] = []
    if (root / ".env").exists():
        suspicious.append(".env")
    if (root / ".streamlit" / "secrets.toml").exists():
        suspicious.append(".streamlit/secrets.toml")
    return {
        "name": "no_local_secrets",
        "ok": not suspicious,
        "detail": (
            "No .env or .streamlit/secrets.toml files present"
            if not suspicious
            else f"Secret-like local files present: {suspicious}"
        ),
    }


def _imported_modules(path: Path) -> set[str]:
    import ast

    tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules.add(alias.name.split(".")[0])
                modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module.split(".")[0])
            modules.add(node.module)
    return modules


def check_ui_architecture_boundary(root: Path = ROOT) -> Dict[str, Any]:
    """Ensure the presentation layer never loads models or duplicates policy logic."""
    violations: List[str] = []
    forbidden_import_roots = {"gate", "joblib", "lightgbm"}
    app_path = root / "app.py"
    app_modules = _imported_modules(app_path)
    for bad in sorted(forbidden_import_roots & app_modules):
        violations.append(f"app.py imports forbidden module {bad!r}")
    if ".joblib" in app_path.read_text(encoding="utf-8", errors="ignore"):
        violations.append("app.py references .joblib artifacts")
    ui_dir = root / "src" / "slm_toolgate" / "ui"
    for path in sorted(ui_dir.rglob("*.py")):
        relative = path.relative_to(root).as_posix()
        modules = _imported_modules(path)
        for bad in sorted(forbidden_import_roots & modules):
            violations.append(f"{relative} imports forbidden module {bad!r}")
        text = path.read_text(encoding="utf-8", errors="ignore")
        if ".joblib" in text or "joblib.load" in text:
            violations.append(f"{relative} references model artifact loading directly")
    service_dir = root / "src" / "slm_toolgate" / "services"
    gate_loads = []
    for path in sorted(service_dir.rglob("*.py")):
        text = path.read_text(encoding="utf-8", errors="ignore")
        if "RiskGate.from_artifacts()" in text:
            gate_loads.append(path.name)
    if gate_loads != ["inference_service.py"]:
        violations.append(f"Unexpected RiskGate.from_artifacts() locations: {gate_loads}")
    inference_text = (service_dir / "inference_service.py").read_text(encoding="utf-8")
    if "gate.evaluate(feature_vector)" not in inference_text:
        violations.append("inference_service.py does not call gate.evaluate(feature_vector)")
    return {
        "name": "ui_architecture_boundary",
        "ok": not violations,
        "detail": (
            "UI layer delegates inference to services; only inference_service loads RiskGate"
            if not violations
            else "; ".join(violations)
        ),
    }


def check_config_consistency() -> Dict[str, Any]:
    try:
        from slm_toolgate.config import validate_config_consistency

        result = validate_config_consistency()
        return {
            "name": "config_consistency",
            "ok": True,
            "detail": (
                f"YAML configs match frozen gate: {result['feature_count']} features, "
                f"policy={result['policy_id']}, alpha={result['alpha']}, lambda={result['lambda']}"
            ),
        }
    except Exception as exc:
        return {
            "name": "config_consistency",
            "ok": False,
            "detail": f"{type(exc).__name__}: {exc}",
        }


def check_frozen_integrity() -> Dict[str, Any]:
    try:
        from slm_toolgate.integrity import verify_frozen_integrity

        result = verify_frozen_integrity()
        count = result["result"]["frozen_files_snapshot_count"]
        return {
            "name": "frozen_artifact_integrity",
            "ok": bool(result["ok"]),
            "detail": (
                f"All frozen Phase 1-4 hashes/manifests verified ({count} frozen files; "
                f"{result['duration_ms']:.1f} ms)"
            ),
        }
    except Exception as exc:
        return {
            "name": "frozen_artifact_integrity",
            "ok": False,
            "detail": f"{type(exc).__name__}: {exc}",
        }


def check_manifest_integrity() -> Dict[str, Any]:
    try:
        from slm_toolgate.integrity import verify_artifact_manifest

        result = verify_artifact_manifest()
        return {
            "name": "artifact_manifest",
            "ok": bool(result["ok"]),
            "detail": (
                f"Manifest verified: {result['entries_verified']} / "
                f"{result['entries_total']} entries"
                if result["ok"]
                else f"Manifest failures: missing={result.get('missing')}, "
                f"mismatched={[item['path'] for item in result.get('mismatched', [])]}"
            ),
        }
    except Exception as exc:
        return {
            "name": "artifact_manifest",
            "ok": False,
            "detail": f"{type(exc).__name__}: {exc}",
        }


def run_all_checks(skip_artifact_checks: bool = False) -> List[Dict[str, Any]]:
    checks = [
        check_required_structure(),
        check_no_forbidden_frameworks(),
        check_docs_links(),
        check_no_secrets(),
        check_ui_architecture_boundary(),
        check_config_consistency(),
    ]
    if not skip_artifact_checks:
        checks.extend([check_frozen_integrity(), check_manifest_integrity()])
    return checks
