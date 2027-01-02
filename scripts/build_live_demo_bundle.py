"""Build a source-only Colab bundle for the live Qwen end-to-end demo.

The bundle contains project source, configs, the demo runner/notebook, and the
minimal frozen processed artifacts required by the frozen RiskGate input-hash
verification and the clearly labelled frozen replay scenario. It deliberately
excludes raw upstream benchmark bundles, Qwen weights, MiniLM weights, and all
other local model/report artifacts.

Model weights are prepared separately in the GPU runtime with pinned revisions
(see ``docs/LIVE_QWEN_INTEGRATION.md``).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
import zipfile
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# Minimal frozen artifacts required by gate.gate_config.verify_gate_frozen_inputs
# (called by ProductionInferenceService) plus the frozen cohort for replay.
FROZEN_REQUIRED_FILES = [
    "data/processed/phase2_official_ast_v1.csv",
    "data/processed/phase2_official_ast_split_v1.csv",
    "results/phase2/split_metadata.json",
    "results/phase2/lightgbm/fold_assignments.csv",
    "results/phase2/lightgbm/feature_lists.json",
    "models/lightgbm/C_lightgbm.joblib",
    "models/phase3/selected_calibrator.joblib",
    "results/phase3/selected_calibrator_metadata.json",
    "results/phase3/crc_threshold_results.csv",
]

TOP_LEVEL_SOURCE_FILES = [
    "src/audit_common.py",
    "src/phase2_common.py",
    "src/phase3_common.py",
    "src/phase3_probability_calibration.py",
    "src/phase5_common.py",
]

EXPLICIT_FILES = [
    "app.py",
    "pyproject.toml",
    "configs/crc.yaml",
    "configs/features.yaml",
    "configs/model.yaml",
    "configs/project.yaml",
    "configs/runtime_profiles.yaml",
    "scripts/run_live_demo.py",
    "scripts/launch_live_playground_colab.py",
    "scripts/diagnose_live_playground.py",
    "scripts/build_live_demo_bundle.py",
    "notebooks/04_SLM-ToolGate_Live_Qwen_Demo.ipynb",
    "docs/LIVE_QWEN_INTEGRATION.md",
    "docs/PRESENTATION_DEMO_RUNBOOK.md",
    "docs/LIVE_PLAYGROUND_GUIDE.md",
    "docs/LIVE_PLAYGROUND_PRESENTATION_RUNBOOK.md",
    "docs/KNOWN_LIMITATIONS.md",
]

SOURCE_PACKAGE_DIRS = [
    "src/slm_toolgate",
    "src/gate",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_bundle_files() -> List[str]:
    files: List[str] = []
    for relative in TOP_LEVEL_SOURCE_FILES + EXPLICIT_FILES + FROZEN_REQUIRED_FILES:
        path = ROOT / relative
        if path.exists() and path.is_file():
            files.append(relative)
    for directory in SOURCE_PACKAGE_DIRS:
        for path in sorted((ROOT / directory).rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            files.append(path.relative_to(ROOT).as_posix())
    return sorted(set(files))


def build_bundle(output_path: Path) -> Dict[str, object]:
    from gate.gate_config import verify_gate_frozen_inputs

    missing_frozen = [
        relative for relative in FROZEN_REQUIRED_FILES if not (ROOT / relative).is_file()
    ]
    if missing_frozen:
        raise FileNotFoundError(
            f"Missing required frozen artifacts for live demo bundle: {missing_frozen}"
        )
    gate_inputs = verify_gate_frozen_inputs()
    files = collect_bundle_files()
    entries: List[Dict[str, object]] = []
    for relative in files:
        path = ROOT / relative
        entries.append(
            {
                "path": relative,
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    manifest = {
        "bundle_format": "slm-toolgate-live-demo-bundle",
        "bundle_version": 1,
        "built_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "purpose": (
            "Source + minimal frozen processed artifacts for the pinned Qwen live "
            "end-to-end notebook demo and the interactive Live Playground "
            "Streamlit route in a GPU runtime; labels frozen replay explicitly."
        ),
        "pinned_models_not_included": {
            "qwen_model_id": "Qwen/Qwen2.5-3B-Instruct",
            "qwen_revision": "aa8e72537993ba99e69dfaafa59ed015b17504d1",
            "embedding_model_id": "sentence-transformers/all-MiniLM-L6-v2",
            "embedding_revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
            "note": (
                "Download pinned revisions explicitly inside the GPU runtime; "
                "no model weights are bundled."
            ),
        },
        "content_flags": {
            "contains_qwen_weights": False,
            "contains_minilm_weights": False,
            "contains_raw_upstream_benchmark_bundle": False,
            "contains_processed_frozen_cohort_and_split": True,
        },
        "frozen_gate_input_verification": {
            "verified": True,
            "model_sha256": gate_inputs["model_sha256"],
            "calibrator_sha256": gate_inputs["calibrator_sha256"],
            "crc_results_sha256": gate_inputs["crc_results_sha256"],
            "dataset_sha256": gate_inputs["dataset_sha256"],
            "split_sha256": gate_inputs["split_sha256"],
            "alpha": gate_inputs["alpha"],
            "lambda": gate_inputs["lambda"],
            "policy": gate_inputs["policy"],
            "feature_count": gate_inputs["feature_list_count"],
        },
        "files": entries,
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_bytes = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode(
        "utf-8"
    )
    with zipfile.ZipFile(
        output_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as archive:
        for entry in entries:
            relative = str(entry["path"])
            archive.write(ROOT / relative, arcname=relative)
        archive.writestr("LIVE_DEMO_BUNDLE_MANIFEST.json", manifest_bytes)
    return {
        "bundle_path": str(output_path),
        "bundle_size_bytes": output_path.stat().st_size,
        "file_count": len(entries),
        "manifest_entries": len(entries),
        "frozen_gate_input_verification": manifest["frozen_gate_input_verification"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default=str(ROOT / "results" / "live_demo" / "presentation_bundle.zip"),
        help="Output zip path (default: results/live_demo/presentation_bundle.zip).",
    )
    args = parser.parse_args(argv)
    result = build_bundle(Path(args.output))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
