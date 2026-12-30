"""Immutable local model registry for the frozen SLM-ToolGate release."""
from .model_registry import (
    DEFAULT_REGISTRY_PATH,
    FROZEN_RELEASE_ID,
    RegistryError,
    RegistryRecord,
    build_default_record,
    load_registry,
    register_record,
    verify_registry,
)

__all__ = [
    "DEFAULT_REGISTRY_PATH",
    "FROZEN_RELEASE_ID",
    "RegistryError",
    "RegistryRecord",
    "build_default_record",
    "load_registry",
    "register_record",
    "verify_registry",
]
