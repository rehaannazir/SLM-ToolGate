"""Backwards-compatible integrity service shim.

Canonical implementation: :mod:`slm_toolgate.services.integrity_service`.
"""
from .domain.schemas import IntegrityCheck
from .services.integrity_service import (
    collect_integrity_checks,
    frozen_snapshot_summary,
    repo_root,
    sha256_file,
    verify_artifact_manifest,
    verify_frozen_integrity,
)

__all__ = [
    "IntegrityCheck",
    "collect_integrity_checks",
    "frozen_snapshot_summary",
    "repo_root",
    "sha256_file",
    "verify_artifact_manifest",
    "verify_frozen_integrity",
]
