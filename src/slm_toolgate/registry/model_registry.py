"""Append-only, hash-verified registry for frozen model releases.

The registry records existing frozen artifacts; it never retrains, refits, or
rewrites model/calibrator/threshold files. Adding a record with an existing ID
is rejected; a new record must use a new ID and writes a new manifest file.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_REGISTRY_DIR = ROOT / "artifacts" / "model_registry"
DEFAULT_REGISTRY_PATH = DEFAULT_REGISTRY_DIR / "registry.json"
FROZEN_RELEASE_ID = "slm-toolgate-v2-frozen-primary"


class RegistryError(RuntimeError):
    """Raised on invalid, duplicate, or tampered registry entries."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class RegistryRecord:
    release_id: str
    version: str
    policy_id: str
    alpha: float
    lambda_value: float
    artifacts: List[Dict[str, Any]]
    feature_schema: Dict[str, Any]
    extraction_status: Dict[str, str] = field(default_factory=dict)
    model_adapter_status: str = "BLOCKED"
    notes: str = ""
    created_at_utc: str = field(default_factory=_utc_now)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "release_id": self.release_id,
            "version": self.version,
            "policy_id": self.policy_id,
            "alpha": float(self.alpha),
            "lambda": float(self.lambda_value),
            "created_at_utc": self.created_at_utc,
            "immutable": True,
            "artifacts": list(self.artifacts),
            "feature_schema": dict(self.feature_schema),
            "extraction_status": dict(self.extraction_status),
            "model_adapter_status": self.model_adapter_status,
            "notes": self.notes,
        }


def _relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def build_default_record(root: Path = ROOT) -> RegistryRecord:
    """Describe the existing frozen release without modifying any artifact."""
    from gate.gate_config import (
        APPROVED_MISSING_FEATURES,
        EXPECTED_CALIBRATOR_SHA256,
        EXPECTED_MODEL_SHA256,
        FEATURE_NAMES,
        POLICY_ID,
        PRIMARY_ALPHA,
        PRIMARY_LAMBDA,
    )
    from slm_toolgate.features.extractor import FEATURE_EXTRACTION_STATUS

    root = Path(root)
    artifact_specs = [
        ("model", "models/lightgbm/C_lightgbm.joblib", EXPECTED_MODEL_SHA256),
        ("calibrator", "models/phase3/selected_calibrator.joblib", EXPECTED_CALIBRATOR_SHA256),
        ("crc_thresholds", "results/phase3/crc_threshold_results.csv", None),
        ("feature_config", "configs/features.yaml", None),
        ("model_config", "configs/model.yaml", None),
        ("crc_config", "configs/crc.yaml", None),
    ]
    artifacts: List[Dict[str, Any]] = []
    for role, relative_path, expected_sha in artifact_specs:
        path = root / relative_path
        if not path.exists():
            raise RegistryError(f"Required frozen artifact missing: {relative_path}")
        actual = _sha256(path)
        if expected_sha is not None and actual != expected_sha:
            raise RegistryError(
                f"Hash mismatch for {relative_path}: expected {expected_sha}, got {actual}"
            )
        artifacts.append(
            {
                "role": role,
                "path": relative_path,
                "size_bytes": path.stat().st_size,
                "sha256": actual,
                "expected_sha256": expected_sha,
                "matches_config": expected_sha is None or actual == expected_sha,
            }
        )
    return RegistryRecord(
        release_id=FROZEN_RELEASE_ID,
        version="2.0.0",
        policy_id=POLICY_ID,
        alpha=float(PRIMARY_ALPHA),
        lambda_value=float(PRIMARY_LAMBDA),
        artifacts=artifacts,
        feature_schema={
            "feature_configuration": "C",
            "feature_count": len(FEATURE_NAMES),
            "feature_names": list(FEATURE_NAMES),
            "approved_missing_features": list(APPROVED_MISSING_FEATURES),
        },
        extraction_status=dict(FEATURE_EXTRACTION_STATUS),
        model_adapter_status="BLOCKED_QWEN_WEIGHTS_MISSING_LOCALLY",
        notes=(
            "Frozen research release registered read-only for V3 packaging under the "
            "single-model Qwen/Qwen2.5-3B-Instruct scope. No retraining, refitting, or "
            "threshold changes. All 18 Configuration C feature definitions are COMPLETE. "
            "Live Qwen schema-drift re-inference remains blocked because local model "
            "weights are absent; Llama cross-model work is deferred for this release."
        ),
    )


def load_registry(path: Path = DEFAULT_REGISTRY_PATH) -> Dict[str, Any]:
    path = Path(path)
    if not path.exists():
        return {"registry_version": "1.0", "entries": []}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("entries", []), list):
        raise RegistryError(f"Malformed registry file: {path}")
    return data


def save_registry(path: Path, data: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def register_record(
    record: RegistryRecord,
    path: Path = DEFAULT_REGISTRY_PATH,
    *,
    allow_existing_identical: bool = False,
) -> Dict[str, Any]:
    registry = load_registry(path)
    entries = registry.setdefault("entries", [])
    payload = record.as_dict()
    existing = next(
        (entry for entry in entries if entry.get("release_id") == record.release_id), None
    )
    if existing is not None:
        # ``created_at_utc`` is generated at record construction; ignore it
        # when deciding whether an explicitly allowed re-registration is the
        # same immutable release record.
        comparable_existing = {
            key: value for key, value in existing.items() if key != "created_at_utc"
        }
        comparable_payload = {
            key: value for key, value in payload.items() if key != "created_at_utc"
        }
        if allow_existing_identical and comparable_existing == comparable_payload:
            return registry
        raise RegistryError(
            f"Registry entry {record.release_id!r} already exists; registry is append-only"
        )
    entries.append(payload)
    registry["updated_at_utc"] = _utc_now()
    save_registry(path, registry)
    return registry


def verify_registry(path: Path = DEFAULT_REGISTRY_PATH) -> Dict[str, Any]:
    path = Path(path)
    if not path.exists():
        return {
            "ok": False,
            "error": f"Registry file does not exist: {path}",
            "entries_verified": 0,
            "entries_total": 0,
        }
    registry = load_registry(path)
    entries = registry.get("entries", [])
    failures: List[Dict[str, str]] = []
    verified = 0
    for entry in entries:
        release_id = str(entry.get("release_id", ""))
        if not release_id:
            failures.append({"release_id": "", "error": "missing release_id"})
            continue
        entry_ok = True
        for artifact in entry.get("artifacts", []):
            artifact_path = ROOT / str(artifact.get("path", ""))
            if not artifact_path.exists():
                failures.append(
                    {"release_id": release_id, "error": f"missing {artifact.get('path')}"}
                )
                entry_ok = False
                continue
            actual = _sha256(artifact_path)
            if actual != artifact.get("sha256"):
                failures.append(
                    {
                        "release_id": release_id,
                        "error": f"hash mismatch {artifact.get('path')}",
                    }
                )
                entry_ok = False
            expected = artifact.get("expected_sha256")
            if expected is not None and actual != expected:
                failures.append(
                    {
                        "release_id": release_id,
                        "error": f"frozen expected hash mismatch {artifact.get('path')}",
                    }
                )
                entry_ok = False
        if entry_ok:
            verified += 1
    return {
        "ok": not failures and len(entries) > 0,
        "entries_verified": verified,
        "entries_total": len(entries),
        "failures": failures,
        "path": _relative(path),
    }
