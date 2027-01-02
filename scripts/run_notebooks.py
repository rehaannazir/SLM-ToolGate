"""Execute project notebooks in temporary copies and fail on any cell error."""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
OFFLINE_NOTEBOOKS = (
    "01_toolguard_walkthrough.ipynb",
    "02_evaluation_evidence_review.ipynb",
)
LIVE_NOTEBOOKS = (
    "03_SLM-ToolGate_Qwen25_3B_Runtime_Preflight.ipynb",
    "04_SLM-ToolGate_Live_Qwen_Demo.ipynb",
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--timeout",
        type=int,
        default=240,
        help="Per-cell execution timeout in seconds",
    )
    parser.add_argument(
        "--include-live",
        action="store_true",
        help=(
            "Also execute GPU notebooks 03/04. Requires CUDA and pinned weights; "
            "do not use on a CPU-only host."
        ),
    )
    args = parser.parse_args()
    selected_names = OFFLINE_NOTEBOOKS + (LIVE_NOTEBOOKS if args.include_live else ())
    notebook_paths = [
        ROOT / "notebooks" / name
        for name in selected_names
        if (ROOT / "notebooks" / name).exists()
    ]
    if not notebook_paths:
        print("[FAIL] No configured notebooks found under notebooks/")
        return 1
    failed = 0
    with tempfile.TemporaryDirectory(prefix="slm_toolgate_nb_") as temp_dir:
        for notebook_path in notebook_paths:
            temp_copy = Path(temp_dir) / notebook_path.name
            shutil.copy2(notebook_path, temp_copy)
            try:
                with temp_copy.open("r", encoding="utf-8") as handle:
                    notebook = nbformat.read(handle, as_version=4)
                client = NotebookClient(
                    notebook,
                    timeout=args.timeout,
                    kernel_name="python3",
                    resources={"metadata": {"path": str(ROOT)}},
                )
                client.execute(cwd=str(ROOT))
                code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
                errors = [
                    output
                    for cell in code_cells
                    for output in cell.get("outputs", [])
                    if output.get("output_type") == "error"
                ]
                if errors:
                    raise RuntimeError(f"{len(errors)} error outputs found")
                print(
                    f"[PASS] executed {notebook_path.relative_to(ROOT).as_posix()} "
                    f"({len(code_cells)} code cells, 0 errors)"
                )
            except Exception as exc:
                failed += 1
                print(
                    f"[FAIL] {notebook_path.relative_to(ROOT).as_posix()}: "
                    f"{type(exc).__name__}: {exc}"
                )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
