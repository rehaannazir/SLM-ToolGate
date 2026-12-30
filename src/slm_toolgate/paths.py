"""Backwards-compatible path utility shim.

Canonical implementation: :mod:`slm_toolgate.utils.paths`.
"""
from .utils.paths import (
    ARTIFACTS_DIR,
    CONFIG_DIR,
    CRC_CONFIG,
    DATA_DIR,
    DOCS_DIR,
    FEATURES_CONFIG,
    FIGURES_DIR,
    MANIFEST_PATH,
    MODEL_CONFIG,
    MODELS_DIR,
    NOTEBOOKS_DIR,
    PROJECT_CONFIG,
    REPORTS_DIR,
    RESULTS_DIR,
    ROOT,
    SCRIPTS_DIR,
    SRC_DIR,
    TESTS_DIR,
    relative_path,
    resolve_path,
)

__all__ = [
    "ARTIFACTS_DIR",
    "CONFIG_DIR",
    "CRC_CONFIG",
    "DATA_DIR",
    "DOCS_DIR",
    "FEATURES_CONFIG",
    "FIGURES_DIR",
    "MANIFEST_PATH",
    "MODEL_CONFIG",
    "MODELS_DIR",
    "NOTEBOOKS_DIR",
    "PROJECT_CONFIG",
    "REPORTS_DIR",
    "RESULTS_DIR",
    "ROOT",
    "SCRIPTS_DIR",
    "SRC_DIR",
    "TESTS_DIR",
    "relative_path",
    "resolve_path",
]
