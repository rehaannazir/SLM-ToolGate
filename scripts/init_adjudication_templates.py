"""Generate blank adjudication pilot template/register from local locked-test inputs.

No ground-truth labels are read into the output. Question previews are
truncated; only local authorized artifacts are used.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from slm_toolgate.adjudication import AdjudicationService  # noqa: E402
from slm_toolgate.adjudication.schemas import TEMPLATE_COLUMNS  # noqa: E402


def _preview_question(question_json: str) -> str:
    try:
        parsed = json.loads(question_json)
    except Exception:
        return str(question_json)[:160]
    texts = []

    def walk(node):
        if isinstance(node, dict) and "content" in node:
            texts.append(str(node["content"]))
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(parsed)
    text = " ".join(texts)
    return text[:160].replace("\n", " ").strip()


def _tool_names(tools_json: str) -> str:
    try:
        tools = json.loads(tools_json)
        return "; ".join(str(tool.get("name", "")) for tool in tools if isinstance(tool, dict))
    except Exception:
        return ""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-size", type=int, default=40)
    parser.add_argument("--seed", type=int, default=20261230)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    raw_path = ROOT / "data" / "raw" / "BFCL_ML_Project_V5_2" / "BFCL_Qwen25_V5_2_ALL_3975_COMPLETE.csv"
    predictions_path = ROOT / "results" / "phase4" / "test_evaluation_predictions.csv"
    if not raw_path.exists() or not predictions_path.exists():
        print("[BLOCKED] local raw master or locked-test predictions unavailable")
        return 2
    import pandas as pd

    service = AdjudicationService(ROOT)
    template_path = service.template_path("pilot_review_template.csv")
    register_path = ROOT / "adjudication" / "register.csv"
    if template_path.exists() and not args.overwrite:
        print(f"[COMPLETE] template already exists: {template_path}")
        return 0
    predictions = pd.read_csv(predictions_path, usecols=["id"])
    ids = predictions["id"].astype(str).tolist()
    raw = pd.read_csv(raw_path, low_memory=False)
    raw = raw.loc[raw["id"].astype(str).isin(set(ids))].copy()
    # Deterministic stratified sample across category_short where available.
    import numpy as np

    rng = np.random.default_rng(args.seed)
    selected = []
    if "category_short" in raw.columns:
        for _, group in raw.groupby("category_short", sort=True):
            indices = list(group.index)
            if not indices:
                continue
            count = max(1, round(args.pilot_size * len(indices) / len(raw)))
            chosen = rng.choice(indices, size=min(count, len(indices)), replace=False)
            selected.extend(chosen.tolist())
    selected = sorted(set(selected))[: args.pilot_size]
    if len(selected) < args.pilot_size:
        remaining = [idx for idx in raw.index if idx not in set(selected)]
        extra = rng.choice(remaining, size=min(args.pilot_size - len(selected), len(remaining)), replace=False)
        selected.extend(extra.tolist())
    rows = []
    for idx in selected:
        row = raw.loc[idx]
        rows.append(
            {
                "item_id": str(row.get("id", "")),
                "model_id": str(row.get("model_id", "") or ""),
                "category_short": str(row.get("category_short", "") or ""),
                "question_preview": _preview_question(str(row.get("question_json", ""))),
                "tool_names": _tool_names(str(row.get("tools_json", ""))) if "tools_json" in raw.columns else "",
                "reviewer_id": "",
                "schema_name_correct": "",
                "arguments_grounded": "",
                "is_executable": "",
                "overall_label": "",
                "confidence": "",
                "notes": "",
            }
        )
    template_path.parent.mkdir(parents=True, exist_ok=True)
    with template_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=TEMPLATE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    with register_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["item_id", "category_short", "assigned_reviewers", "label_rows", "status"])
        for row in rows:
            writer.writerow([row["item_id"], row["category_short"], "", "0", "UNASSIGNED"])
    print(
        f"[COMPLETE] wrote {len(rows)} blank pilot rows to "
        f"{template_path.relative_to(ROOT)} and register {register_path.relative_to(ROOT)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
