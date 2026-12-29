"""Frozen configuration and preservation checks for the offline RiskGate.

All values are read or verified against existing Phase 2/3/4 artifacts.  No
artifact is modified, no model/calibrator is fitted, and no threshold is
selected here.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

import pandas as pd

from phase2_common import (
    FEATURE_BOUNDS,
    FEATURE_CONFIG_C,
    OFFICIAL_COHORT_CSV,
    ROOT,
    sha256_file,
)
from phase3_common import (
    EXPECTED_DATASET_SHA256,
    EXPECTED_FOLD_ASSIGNMENTS_SHA256,
    EXPECTED_LIGHTGBM_C_MODEL_SHA256,
    EXPECTED_SPLIT_METADATA_SHA256,
    EXPECTED_SPLIT_SHA256,
    LIGHTGBM_FEATURE_LISTS_JSON,
    collect_phase2_paths,
    compare_snapshots,
    load_split_roles,
    read_json,
    snapshot_phase2_artifacts,
    verify_frozen_hashes,
    write_json,
)

from .schemas import GATE_VERSION, GateConfig

# ---------------------------------------------------------------------------
# Frozen gate inputs and primary policy constants
# ---------------------------------------------------------------------------
GATE_DIR = ROOT / "results" / "gate"
GATE_MODEL_PATH = ROOT / "models" / "lightgbm" / "C_lightgbm.joblib"
GATE_CALIBRATOR_PATH = ROOT / "models" / "phase3" / "selected_calibrator.joblib"
GATE_CALIBRATOR_METADATA_PATH = (
    ROOT / "results" / "phase3" / "selected_calibrator_metadata.json"
)
GATE_CRC_RESULTS_PATH = ROOT / "results" / "phase3" / "crc_threshold_results.csv"
PHASE3_MANIFEST_PATH = ROOT / "results" / "phase3" / "manifest.json"
PHASE2_SNAPSHOT_PATH = ROOT / "results" / "phase3" / "phase2_artifact_snapshot.json"
PHASE4_MANIFEST_PATH = ROOT / "results" / "phase4" / "test_manifest.json"
PHASE4_HASHES_PATH = ROOT / "results" / "phase4" / "test_hashes.json"

EXPECTED_MODEL_SHA256 = EXPECTED_LIGHTGBM_C_MODEL_SHA256
EXPECTED_CALIBRATOR_SHA256 = (
    "922024cc6138979e9d6c06cc24cdabd288d383ccb0e0860e0d1b11749bd70829"
)
EXPECTED_ISOTONIC_SHA256 = (
    "7b1af98692a803330c134281f682c263650967a2e13f3c2c90799b2ab5b7931b"
)
EXPECTED_PHASE3_MANIFEST_SHA256 = (
    "22cfe7b4af588e14ed60a4465a861eb9f177b11a34ec77f94bb26c3d420d69fb"
)
EXPECTED_PHASE4_MANIFEST_SHA256 = (
    "bb2fe211685fc664b4ec5ca4cf4efbc73d25d2d206a989e159172a0481416876"
)
EXPECTED_CRC_RESULTS_SHA256 = (
    "5768a655df58c834975ff2c0891e0a4d7616d7bfa41777c7e35ff6197e7e2426"
)

PRIMARY_ALPHA = 0.05
GROUP_LOSS_UNIT = "near_duplicate_groups"
PRIMARY_LAMBDA = 0.17501723653727247
POLICY_ID = "group_crc_alpha_0.05"
POLICY_RULE = "execute iff calibrated p_fail <= frozen lambda; otherwise abstain/escalate"
POLICY_DESCRIPTION = (
    "Frozen Phase 3 group-level conformal risk control policy at alpha=0.05 "
    "(loss unit: near_duplicate_groups); execute iff Platt-calibrated "
    "p_fail <= frozen lambda."
)

# Exact 18 Configuration C feature names, in the order used by the fitted model.
FEATURE_NAMES: Tuple[str, ...] = tuple(FEATURE_CONFIG_C)
if len(FEATURE_NAMES) != 18 or len(set(FEATURE_NAMES)) != 18:
    raise RuntimeError("Configuration C must contain exactly 18 unique features")

# Only these three features had approved structural missingness in the frozen
# cohort.  The fitted pipeline's SimpleImputer(strategy="median") is allowed to
# handle missing values for them; all other missing values are rejected.
APPROVED_MISSING_FEATURES: Tuple[str, ...] = (
    "schema_complexity",
    "argument_count_ratio",
    "query_tool_cosine",
)

# Count-like features must be supplied as integral numeric values.
INTEGRAL_FEATURES: Tuple[str, ...] = (
    "prompt_token_len",
    "gen_token_len",
    "num_available_tools",
    "num_pred_calls",
)

FROZEN_DIRS: Tuple[Path, ...] = (
    ROOT / "results" / "phase3",
    ROOT / "models" / "phase3",
    ROOT / "reports" / "phase3",
    ROOT / "results" / "phase4",
    ROOT / "reports" / "phase4",
)


def _rel(path: Path) -> str:
    return str(Path(path).resolve().relative_to(ROOT.resolve())).replace("\\", "/")


def verify_gate_frozen_inputs() -> Dict[str, Any]:
    """Verify all hashes/definitions the gate depends on; never modify them."""
    frozen = verify_frozen_hashes()
    model_sha = sha256_file(GATE_MODEL_PATH)
    if model_sha != EXPECTED_MODEL_SHA256:
        raise ValueError(
            f"Frozen LightGBM C model hash mismatch: {model_sha} != "
            f"{EXPECTED_MODEL_SHA256}"
        )
    calibrator_sha = sha256_file(GATE_CALIBRATOR_PATH)
    if calibrator_sha != EXPECTED_CALIBRATOR_SHA256:
        raise ValueError(
            "Frozen Platt calibrator hash mismatch: "
            f"{calibrator_sha} != {EXPECTED_CALIBRATOR_SHA256}"
        )
    crc_sha = sha256_file(GATE_CRC_RESULTS_PATH)
    if crc_sha != EXPECTED_CRC_RESULTS_SHA256:
        raise ValueError(
            f"Frozen CRC threshold results hash mismatch: {crc_sha} != "
            f"{EXPECTED_CRC_RESULTS_SHA256}"
        )

    feature_lists = read_json(LIGHTGBM_FEATURE_LISTS_JSON)
    if tuple(feature_lists.get("C", [])) != FEATURE_NAMES:
        raise ValueError("LightGBM Configuration C feature list changed")

    calibrator_meta = read_json(GATE_CALIBRATOR_METADATA_PATH)
    if calibrator_meta.get("selected_method") != "platt":
        raise ValueError("Selected calibrator is not the frozen Platt calibrator")
    meta_sha = calibrator_meta.get("selected_calibrator", {}).get("model_sha256")
    if meta_sha != calibrator_sha:
        raise ValueError("Calibrator metadata hash does not match frozen calibrator")

    crc = pd.read_csv(GATE_CRC_RESULTS_PATH, float_precision="round_trip")
    required = {
        "loss_unit",
        "alpha",
        "lambda_selected",
        "zero_coverage_fallback",
    }
    if not required.issubset(crc.columns):
        raise ValueError(
            f"CRC threshold table missing columns: {sorted(required - set(crc.columns))}"
        )
    mask = crc["loss_unit"].astype(str).eq(GROUP_LOSS_UNIT) & (
        (crc["alpha"].astype(float) - PRIMARY_ALPHA).abs() <= 1e-12
    )
    if int(mask.sum()) != 1:
        raise ValueError("Expected exactly one frozen primary group CRC row")
    row = crc.loc[mask].iloc[0]
    if bool(row["zero_coverage_fallback"]):
        raise ValueError("Primary frozen group CRC row uses zero-coverage fallback")
    lam = float(row["lambda_selected"])
    if lam != PRIMARY_LAMBDA:
        raise ValueError(
            f"Frozen primary lambda mismatch: {lam!r} != {PRIMARY_LAMBDA!r}"
        )

    return {
        "dataset_sha256": frozen["dataset_sha256"],
        "split_sha256": frozen["split_sha256"],
        "split_metadata_sha256": frozen["split_metadata_sha256"],
        "fold_assignments_sha256": frozen["fold_assignments_sha256"],
        "model_sha256": model_sha,
        "calibrator_sha256": calibrator_sha,
        "crc_results_sha256": crc_sha,
        "feature_list_count": len(FEATURE_NAMES),
        "alpha": PRIMARY_ALPHA,
        "lambda": lam,
        "loss_unit": GROUP_LOSS_UNIT,
        "policy": POLICY_ID,
    }


def load_gate_config() -> GateConfig:
    """Build the frozen gate configuration after verifying artifact hashes."""
    verified = verify_gate_frozen_inputs()
    return GateConfig(
        alpha=PRIMARY_ALPHA,
        lambda_value=float(verified["lambda"]),
        policy=POLICY_ID,
        loss_unit=GROUP_LOSS_UNIT,
        rule=POLICY_RULE,
        feature_names=FEATURE_NAMES,
        approved_missing_features=APPROVED_MISSING_FEATURES,
        integral_features=INTEGRAL_FEATURES,
        model_path=GATE_MODEL_PATH,
        calibrator_path=GATE_CALIBRATOR_PATH,
        model_sha256=EXPECTED_MODEL_SHA256,
        calibrator_sha256=EXPECTED_CALIBRATOR_SHA256,
        gate_version=GATE_VERSION,
    )


def verify_phase3_manifest() -> Dict[str, Any]:
    manifest_sha = sha256_file(PHASE3_MANIFEST_PATH)
    if manifest_sha != EXPECTED_PHASE3_MANIFEST_SHA256:
        raise ValueError(
            f"Phase 3 manifest hash mismatch: {manifest_sha} != "
            f"{EXPECTED_PHASE3_MANIFEST_SHA256}"
        )
    manifest = read_json(PHASE3_MANIFEST_PATH)
    artifacts = manifest.get("artifacts", [])
    failures: List[str] = []
    for item in artifacts:
        path = ROOT / item["path"]
        if not path.exists():
            failures.append(f"missing:{item['path']}")
            continue
        if sha256_file(path) != item["sha256"]:
            failures.append(f"sha256:{item['path']}")
        if path.stat().st_size != int(item["size_bytes"]):
            failures.append(f"size:{item['path']}")
    if failures:
        raise ValueError(f"Phase 3 artifact verification failed: {failures[:5]}")
    return {
        "manifest_sha256": manifest_sha,
        "n_artifacts_checked": len(artifacts),
        "all_manifest_artifacts_match": True,
    }


def verify_phase4_manifest() -> Dict[str, Any]:
    manifest_sha = sha256_file(PHASE4_MANIFEST_PATH)
    if manifest_sha != EXPECTED_PHASE4_MANIFEST_SHA256:
        raise ValueError(
            f"Phase 4 manifest hash mismatch: {manifest_sha} != "
            f"{EXPECTED_PHASE4_MANIFEST_SHA256}"
        )
    manifest = read_json(PHASE4_MANIFEST_PATH)
    artifacts = manifest.get("artifacts", [])
    failures: List[str] = []
    for item in artifacts:
        path = ROOT / item["path"]
        if not path.exists():
            failures.append(f"missing:{item['path']}")
            continue
        if sha256_file(path) != item["sha256"]:
            failures.append(f"sha256:{item['path']}")
        if path.stat().st_size != int(item["size_bytes"]):
            failures.append(f"size:{item['path']}")
    if failures:
        raise ValueError(f"Phase 4 artifact verification failed: {failures[:5]}")
    hashes = read_json(PHASE4_HASHES_PATH)
    generated = hashes.get("generated_artifacts", {})
    for rel_path, expected_sha in generated.items():
        path = ROOT / rel_path
        if not path.exists() or sha256_file(path) != expected_sha:
            failures.append(f"generated:{rel_path}")
    if failures:
        raise ValueError(f"Phase 4 generated-hash verification failed: {failures[:5]}")
    return {
        "manifest_sha256": manifest_sha,
        "n_artifacts_checked": len(artifacts),
        "n_generated_hashes_checked": len(generated),
        "all_manifest_artifacts_match": True,
    }


def verify_phase2_snapshot() -> Dict[str, Any]:
    expected = read_json(PHASE2_SNAPSHOT_PATH)
    current = snapshot_phase2_artifacts()
    comparison = compare_snapshots(expected, current)
    if not comparison["unchanged"]:
        raise ValueError(
            f"Phase 2 artifacts differ from frozen snapshot: {comparison}"
        )
    return {
        **comparison,
        "snapshot_sha256": sha256_file(PHASE2_SNAPSHOT_PATH),
        "n_files_checked": len(expected),
    }


def collect_frozen_artifact_paths() -> List[Path]:
    """Collect Phase 2/3/4 frozen files (excluding new gate/comparison outputs)."""
    paths: Dict[str, Path] = {_rel(path): path for path in collect_phase2_paths()}
    for root in FROZEN_DIRS:
        if not root.exists():
            continue
        for path in sorted(root.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                paths[_rel(path)] = path
    return [paths[key] for key in sorted(paths)]


def snapshot_frozen_artifacts() -> Dict[str, Dict[str, Any]]:
    snapshot: Dict[str, Dict[str, Any]] = {}
    for path in collect_frozen_artifact_paths():
        snapshot[_rel(path)] = {
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        }
    return snapshot


def verify_all_frozen_artifacts() -> Dict[str, Any]:
    """Run every read-only frozen-input/preservation verification."""
    gate_inputs = verify_gate_frozen_inputs()
    phase2 = verify_phase2_snapshot()
    phase3 = verify_phase3_manifest()
    phase4 = verify_phase4_manifest()
    return {
        "gate_inputs": gate_inputs,
        "phase2_snapshot": phase2,
        "phase3_manifest": phase3,
        "phase4_manifest": phase4,
        "frozen_files_snapshot_count": len(snapshot_frozen_artifacts()),
    }


__all__ = [
    "APPROVED_MISSING_FEATURES",
    "EXPECTED_CALIBRATOR_SHA256",
    "EXPECTED_CRC_RESULTS_SHA256",
    "EXPECTED_ISOTONIC_SHA256",
    "EXPECTED_MODEL_SHA256",
    "EXPECTED_PHASE3_MANIFEST_SHA256",
    "EXPECTED_PHASE4_MANIFEST_SHA256",
    "FEATURE_BOUNDS",
    "FEATURE_NAMES",
    "GATE_CALIBRATOR_METADATA_PATH",
    "GATE_CALIBRATOR_PATH",
    "GATE_CRC_RESULTS_PATH",
    "GATE_DIR",
    "GATE_MODEL_PATH",
    "GROUP_LOSS_UNIT",
    "INTEGRAL_FEATURES",
    "POLICY_DESCRIPTION",
    "POLICY_ID",
    "POLICY_RULE",
    "PRIMARY_ALPHA",
    "PRIMARY_LAMBDA",
    "collect_frozen_artifact_paths",
    "load_gate_config",
    "snapshot_frozen_artifacts",
    "verify_all_frozen_artifacts",
    "verify_gate_frozen_inputs",
    "verify_phase2_snapshot",
    "verify_phase3_manifest",
    "verify_phase4_manifest",
]
