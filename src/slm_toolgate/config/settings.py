"""YAML configuration loading and consistency checks for ToolGuard."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

import yaml

from ..utils.paths import (
    CRC_CONFIG,
    FEATURES_CONFIG,
    MODEL_CONFIG,
    PROJECT_CONFIG,
    resolve_path,
)


@lru_cache(maxsize=None)
def _load_yaml(path: Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Configuration file must contain a mapping: {path}")
    return data


def load_project_config() -> Dict[str, Any]:
    """Load `configs/project.yaml` (read-only)."""
    return _load_yaml(PROJECT_CONFIG)


def load_model_config() -> Dict[str, Any]:
    """Load `configs/model.yaml` (read-only)."""
    return _load_yaml(MODEL_CONFIG)


def load_features_config() -> Dict[str, Any]:
    """Load `configs/features.yaml` (read-only)."""
    return _load_yaml(FEATURES_CONFIG)


def load_crc_config() -> Dict[str, Any]:
    """Load `configs/crc.yaml` (read-only)."""
    return _load_yaml(CRC_CONFIG)


def load_all_configs() -> Dict[str, Dict[str, Any]]:
    """Return all project configuration mappings keyed by file stem."""
    return {
        "project": load_project_config(),
        "model": load_model_config(),
        "features": load_features_config(),
        "crc": load_crc_config(),
    }


def validate_config_consistency() -> Dict[str, Any]:
    """Check that configs mirror the frozen gate constants and artifact paths.

    The authoritative values still live in `src/gate/gate_config.py`; YAML
    files are for presentation and tooling only. Raises `ValueError` on drift.
    """
    from gate.gate_config import (
        APPROVED_MISSING_FEATURES,
        EXPECTED_CALIBRATOR_SHA256,
        EXPECTED_MODEL_SHA256,
        FEATURE_NAMES,
        POLICY_ID,
        POLICY_RULE,
        PRIMARY_ALPHA,
        PRIMARY_LAMBDA,
    )

    project = load_project_config()
    model = load_model_config()
    features = load_features_config()
    crc = load_crc_config()

    model_section = model.get("model", {})
    calibrator_section = model.get("calibrator", {})
    policy = crc.get("policy", {})

    errors: List[str] = []
    if model_section.get("sha256") != EXPECTED_MODEL_SHA256:
        errors.append("configs/model.yaml model sha256 does not match frozen gate")
    if calibrator_section.get("sha256") != EXPECTED_CALIBRATOR_SHA256:
        errors.append(
            "configs/model.yaml calibrator sha256 does not match frozen gate"
        )
    if policy.get("id") != POLICY_ID:
        errors.append("configs/crc.yaml policy id does not match frozen gate")
    if float(policy.get("alpha", -1)) != float(PRIMARY_ALPHA):
        errors.append("configs/crc.yaml alpha does not match frozen policy")
    if float(policy.get("lambda", -1)) != float(PRIMARY_LAMBDA):
        errors.append("configs/crc.yaml lambda does not match frozen threshold")
    if policy.get("rule") != POLICY_RULE:
        errors.append("configs/crc.yaml rule does not match frozen rule")

    feature_names = [item.get("name") for item in features.get("features", [])]
    if tuple(feature_names) != tuple(FEATURE_NAMES):
        errors.append("configs/features.yaml feature order does not match model")
    for item in features.get("features", []):
        name = item.get("name")
        approved = bool(item.get("approved_structural_missing", False))
        if approved != (name in APPROVED_MISSING_FEATURES):
            errors.append(
                f"configs/features.yaml approved missing flag mismatch for {name}"
            )

    if errors:
        raise ValueError("; ".join(errors))

    model_path = resolve_path(project["paths"]["model"])
    calibrator_path = resolve_path(project["paths"]["calibrator"])
    return {
        "consistent": True,
        "model_path": str(model_path),
        "calibrator_path": str(calibrator_path),
        "feature_count": len(feature_names),
        "policy_id": POLICY_ID,
        "alpha": PRIMARY_ALPHA,
        "lambda": PRIMARY_LAMBDA,
    }
