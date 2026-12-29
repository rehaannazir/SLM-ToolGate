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
    "src/slm_toolgate/config.py",
    "src/slm_toolgate/data.py",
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
    "docs/references/EDA_Original_Report.pdf",
    "reports/00_REPOSITORY_AUDIT.md",
    "reports/05_EDA_REPORT.md",
    "reports/RESTRUCTURING_CHANGELOG.md",
    "reports/FINAL_EXECUTION_REPORT.md",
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
    ):
        path = root / "reports" / name
        if path.exists():
            files.append(path)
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
        check_config_consistency(),
    ]
    if not skip_artifact_checks:
        checks.extend([check_frozen_integrity(), check_manifest_integrity()])
    return checks
