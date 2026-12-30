"""Build `artifacts/manifest.json` for the local ToolGuard repository.

The manifest records SHA-256 and byte sizes for frozen research artifacts,
supporting outputs, the preserved EDA PDF, application code, configs, docs,
notebooks, and scripts. It never modifies the artifacts it hashes.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from slm_toolgate.integrity import sha256_file  # noqa: E402
from slm_toolgate.paths import MANIFEST_PATH, relative_path  # noqa: E402

# Phase 5A summary embeds host-specific `disk_free_gb` and is rewritten by the
# existing reproducibility test (`run_schema_drift_experiment()`), so its bytes
# are not stable across test runs or machines. It is intentionally excluded
# from the deterministic artifact manifest; deterministic Phase 5A outputs
# (metrics, rows, predictions, mapping, transformed schemas) remain covered.
NON_DETERMINISTIC_MANIFEST_EXCLUSIONS = {
    "results/phase5/schema_drift/schema_drift_summary.json",
}


def _files_under(relative_dir: str, patterns: Iterable[str]) -> List[Path]:
    base = ROOT / relative_dir
    if not base.exists():
        return []
    found = set()
    for pattern in patterns:
        found.update(path for path in base.rglob(pattern) if path.is_file())
    return sorted(
        path
        for path in found
        if "__pycache__" not in path.parts and "ipynb_checkpoints" not in path.parts
    )


def collect_manifest_entries() -> List[Dict[str, object]]:
    from gate.gate_config import snapshot_frozen_artifacts

    entries: Dict[str, Dict[str, object]] = {}

    def add(path: Path, category: str, description: str, frozen: bool = False) -> None:
        resolved = Path(path)
        if not resolved.exists() or not resolved.is_file():
            return
        rel = relative_path(resolved)
        if rel in NON_DETERMINISTIC_MANIFEST_EXCLUSIONS:
            return
        # Never downgrade an already-recorded frozen artifact when the same
        # file also matches a later report/figure category glob.
        if rel in entries and entries[rel].get("frozen"):
            return
        entries[rel] = {
            "path": rel,
            "category": category,
            "description": description,
            "frozen": frozen,
            "size_bytes": resolved.stat().st_size,
            "sha256": sha256_file(resolved),
        }

    # 1. Frozen Phase 1-4 artifacts (authoritative snapshot from gate).
    for rel in sorted(snapshot_frozen_artifacts()):
        add(ROOT / rel, "frozen_phase_1_4", "Frozen Phase 1-4 research artifact", True)

    # 2. Supporting Weeks 7-8 and Phase 5 outputs/reports/figures.
    for path in _files_under("results/gate", ["*"]):
        add(path, "weeks_7_8_replay", "Offline RiskGate replay output")
    for path in _files_under("results/comparison", ["*"]):
        add(path, "weeks_7_8_comparison", "Consolidated comparison output")
    for path in _files_under("results/phase5", ["*.csv", "*.json", "*.jsonl", "*.md"]):
        add(path, "phase5_exploratory", "Phase 5 exploratory output")
    for path in _files_under("results/v3", ["*.csv", "*.json", "*.jsonl", "*.md"]):
        add(path, "v3_isolated_output", "Isolated V3 research or operational output")
    for path in _files_under("reports", ["*.md", "*.csv", "*.png"]):
        add(path, "report_output", "Research report, table, or figure")
    for path in _files_under("adjudication", ["*.md", "*.csv"]):
        add(path, "v3_adjudication", "V3 human adjudication infrastructure (no invented labels)")
    add(
        ROOT / "artifacts" / "model_registry" / "registry.json",
        "v3_model_registry",
        "Immutable hash-verified V3 model registry",
    )

    # 3. Preserved reference material.
    add(
        ROOT / "docs" / "references" / "EDA_Original_Report.pdf",
        "reference_document",
        "Original supplied EDA PDF, preserved unmodified",
    )
    add(
        ROOT / "docs" / "references" / "EDA_Extracted_Text.txt",
        "reference_document",
        "UTF-8 text extracted from the EDA PDF for accessibility/search",
    )

    # 4. Application, configuration, documentation, notebooks, and scripts.
    add(ROOT / "app.py", "application", "ToolGuard Streamlit application")
    for path in _files_under("src/slm_toolgate", ["*.py"]):
        add(path, "application_code", "ToolGuard service module")
    for path in _files_under("src/gate", ["*.py"]):
        add(path, "application_code", "Frozen RiskGate implementation")
    for path in _files_under("configs", ["*.yaml", "*.yml"]):
        add(path, "configuration", "Project configuration")
    for path in _files_under("docs", ["*.md", "*.csv"]):
        add(path, "documentation", "Project documentation or artifact inventory")
    for path in _files_under("notebooks", ["*.ipynb"]):
        add(path, "notebook", "Executable analysis notebook")
    for path in _files_under("scripts", ["*.py"]):
        add(path, "script", "Validation, manifest, or test helper script")
    for path in _files_under("tests", ["*.py"]):
        add(path, "test", "Pytest test module")
    for name in [
        "README.md",
        "VERSION_HISTORY.md",
        "CHANGELOG.md",
        "DATA_CARD.md",
        "REPRODUCIBILITY.md",
        "LICENSE",
        "pyproject.toml",
        "requirements.txt",
        "pytest.ini",
        ".gitignore",
        ".gitattributes",
        ".dockerignore",
        ".github/workflows/python-tests.yml",
        ".streamlit/config.toml",
        "Dockerfile",
        "docker-compose.yml",
        "RESEARCH_COMPLETION_STATUS.md",
    ]:
        add(ROOT / name, "repository_metadata", "Repository metadata or configuration")

    return [entries[key] for key in sorted(entries)]


def build_manifest(output_path: Path = MANIFEST_PATH) -> Dict[str, object]:
    entries = collect_manifest_entries()
    manifest: Dict[str, object] = {
        "manifest_version": "1.0",
        "project": "SLM-ToolGate / ToolGuard",
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hash_algorithm": "sha256",
        "entry_count": len(entries),
        "categories": sorted({str(item["category"]) for item in entries}),
        "artifacts": entries,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=MANIFEST_PATH,
        help="Manifest output path (default: artifacts/manifest.json)",
    )
    args = parser.parse_args()
    manifest = build_manifest(args.output)
    categories = ", ".join(manifest["categories"])
    print(
        f"Wrote {relative_path(args.output)} with {manifest['entry_count']} entries "
        f"across categories: {categories}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
