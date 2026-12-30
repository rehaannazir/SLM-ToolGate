"""Configuration package with backwards-compatible exports.

Existing callers importing from ``slm_toolgate.config`` continue to work; the
canonical implementation lives in :mod:`slm_toolgate.config.settings`.
"""
from .settings import (
    load_all_configs,
    load_crc_config,
    load_features_config,
    load_model_config,
    load_project_config,
    validate_config_consistency,
)

__all__ = [
    "load_all_configs",
    "load_crc_config",
    "load_features_config",
    "load_model_config",
    "load_project_config",
    "validate_config_consistency",
]
