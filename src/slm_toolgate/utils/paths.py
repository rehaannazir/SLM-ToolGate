"""Canonical repository paths used by ToolGuard services and scripts."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = ROOT / "src"
CONFIG_DIR = ROOT / "configs"
DOCS_DIR = ROOT / "docs"
REPORTS_DIR = ROOT / "reports"
SCRIPTS_DIR = ROOT / "scripts"
TESTS_DIR = ROOT / "tests"
NOTEBOOKS_DIR = ROOT / "notebooks"
ARTIFACTS_DIR = ROOT / "artifacts"
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = REPORTS_DIR / "figures"

PROJECT_CONFIG = CONFIG_DIR / "project.yaml"
MODEL_CONFIG = CONFIG_DIR / "model.yaml"
FEATURES_CONFIG = CONFIG_DIR / "features.yaml"
CRC_CONFIG = CONFIG_DIR / "crc.yaml"
MANIFEST_PATH = ARTIFACTS_DIR / "manifest.json"


def resolve_path(relative_or_absolute: str | Path) -> Path:
    """Resolve a repository-relative path to an absolute path."""
    path = Path(relative_or_absolute)
    return path if path.is_absolute() else ROOT / path


def relative_path(path: str | Path) -> str:
    """Return a repository-relative POSIX path when possible."""
    candidate = Path(path).resolve()
    try:
        return candidate.relative_to(ROOT).as_posix()
    except ValueError:
        return candidate.as_posix()
