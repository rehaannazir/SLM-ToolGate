"""Read-only integrity checks for frozen research artifacts and manifests."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List

from .paths import MANIFEST_PATH, ROOT, relative_path, resolve_path


@dataclass
class IntegrityCheck:
    """Result of one integrity check."""

    name: str
    label: str
    status: str
    detail: str
    duration_ms: float

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_frozen_integrity() -> Dict[str, Any]:
    """Run the frozen Phase 1-4 verification implemented by the gate package.

    Reuses `gate.gate_config.verify_all_frozen_artifacts` instead of
    reimplementing hash expectations.
    """
    from gate.gate_config import verify_all_frozen_artifacts

    start = time.perf_counter()
    result = verify_all_frozen_artifacts()
    return {
        "ok": True,
        "duration_ms": round((time.perf_counter() - start) * 1000.0, 3),
        "result": result,
    }


def collect_integrity_checks() -> List[IntegrityCheck]:
    """Run each frozen verification step separately and report status.

    Never raises for an integrity failure; failures are captured so the UI and
    scripts can show an explicit failed status instead of silently continuing.
    """
    from gate.gate_config import (
        verify_gate_frozen_inputs,
        verify_phase2_snapshot,
        verify_phase3_manifest,
        verify_phase4_manifest,
    )

    checks = [
        ("gate_inputs", "Frozen model, calibrator, CRC and feature schema", verify_gate_frozen_inputs),
        ("phase2_snapshot", "Phase 2 artifact snapshot (71 files)", verify_phase2_snapshot),
        ("phase3_manifest", "Phase 3 manifest artifacts (28 files)", verify_phase3_manifest),
        ("phase4_manifest", "Phase 4 manifest and generated hashes", verify_phase4_manifest),
    ]
    results: List[IntegrityCheck] = []
    for name, label, function in checks:
        start = time.perf_counter()
        try:
            detail = function()
            status = "passed"
            summary = json.dumps(detail, sort_keys=True)
        except Exception as exc:  # pragma: no cover - failure path is environment dependent
            status = "failed"
            summary = f"{type(exc).__name__}: {exc}"
        duration_ms = round((time.perf_counter() - start) * 1000.0, 3)
        results.append(
            IntegrityCheck(
                name=name,
                label=label,
                status=status,
                detail=summary,
                duration_ms=duration_ms,
            )
        )
    return results


def verify_artifact_manifest(
    manifest_path: str | Path = MANIFEST_PATH,
) -> Dict[str, Any]:
    """Verify every entry in `artifacts/manifest.json`.

    Returns a structured report. Missing files or hash/size mismatches are
    listed and cause `ok` to be false.
    """
    path = Path(manifest_path)
    if not path.exists():
        return {
            "ok": False,
            "manifest_path": relative_path(path),
            "entries_total": 0,
            "entries_verified": 0,
            "missing": [],
            "mismatched": [],
            "error": "manifest file not found",
        }
    data = json.loads(path.read_text(encoding="utf-8"))
    entries = data.get("artifacts", [])
    missing: List[str] = []
    mismatched: List[Dict[str, Any]] = []
    verified = 0
    for entry in entries:
        rel = entry["path"]
        target = resolve_path(rel)
        if not target.exists():
            missing.append(rel)
            continue
        actual_sha = sha256_file(target)
        actual_size = target.stat().st_size
        if actual_sha != entry.get("sha256") or actual_size != int(
            entry.get("size_bytes", -1)
        ):
            mismatched.append(
                {
                    "path": rel,
                    "expected_sha256": entry.get("sha256"),
                    "actual_sha256": actual_sha,
                    "expected_size_bytes": entry.get("size_bytes"),
                    "actual_size_bytes": actual_size,
                }
            )
            continue
        verified += 1
    return {
        "ok": not missing and not mismatched,
        "manifest_path": relative_path(path),
        "manifest_version": data.get("manifest_version"),
        "generated_at_utc": data.get("generated_at_utc"),
        "entries_total": len(entries),
        "entries_verified": verified,
        "missing": missing,
        "mismatched": mismatched,
    }


def frozen_snapshot_summary() -> Dict[str, int]:
    """Return counts of frozen artifacts by scope without modifying anything."""
    from gate.gate_config import snapshot_frozen_artifacts

    snapshot = snapshot_frozen_artifacts()
    return {"frozen_files_snapshot_count": len(snapshot)}


def repo_root() -> Path:
    """Expose repository root for scripts."""
    return ROOT
