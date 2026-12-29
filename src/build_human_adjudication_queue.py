"""Build the 13-row human adjudication queue from the AI-reviewed audit CSV.

The queue is an extraction only: original labels are copied verbatim, AI
recommendations are preserved as written (including provisional text), and the
human decision columns are intentionally left blank. Source files are read-only.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import List

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
AUDIT_DIR = ROOT / "data" / "audit" / "manual_label_audit_100"
DEFAULT_SOURCE = AUDIT_DIR / "outputs" / "manual_label_audit_100_AI_reviewed.csv"
DEFAULT_OUTPUT = AUDIT_DIR / "outputs" / "HUMAN_ADJUDICATION_QUEUE.csv"

PRIORITY_IDS = [
    "simple_363",
    "parallel_135",
    "parallel_multiple_174",
    "parallel_multiple_176",
    "parallel_multiple_66",
    "live_irrelevance_67-2-55",
    "live_relevance_13-13-0",
    "live_relevance_4-4-0",
    "live_relevance_15-15-0",
    "live_irrelevance_368-81-29",
    "live_irrelevance_383-81-44",
    "live_irrelevance_386-81-47",
    "live_irrelevance_338-80-1",
]

QUEUE_COLUMNS = [
    "id",
    "evaluation_type",
    "current_loss",
    "ai_review_verdict",
    "ai_recommended_loss",
    "ai_review_confidence",
    "ai_reasoning",
    "evidence",
    "next_action",
    "human_final_decision",
    "human_reviewer_notes",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_queue(source_path: Path = DEFAULT_SOURCE) -> pd.DataFrame:
    if not source_path.exists():
        raise FileNotFoundError(f"AI-reviewed CSV not found: {source_path}")
    reviewed = pd.read_csv(
        source_path,
        dtype=str,
        keep_default_na=False,
        low_memory=False,
    )
    required_source_columns = [
        "id",
        "evaluation_type",
        "loss",
        "ai_review_verdict",
        "ai_recommended_loss",
        "ai_review_confidence",
        "ai_review_reason",
        "ai_evidence",
        "ai_next_action",
        "ai_requires_human_adjudication",
    ]
    missing = [c for c in required_source_columns if c not in reviewed.columns]
    if missing:
        raise ValueError(f"AI-reviewed CSV missing required columns: {missing}")

    flagged = reviewed[
        reviewed["ai_requires_human_adjudication"].astype(str).str.strip().eq("Yes")
    ]
    flagged_ids = flagged["id"].tolist()
    if len(flagged_ids) != len(PRIORITY_IDS) or set(flagged_ids) != set(PRIORITY_IDS):
        raise ValueError(
            "Reviewed CSV does not contain exactly the 13 required adjudication IDs; "
            f"found={flagged_ids}"
        )

    indexed = reviewed.set_index("id", drop=False)
    rows = []
    for record_id in PRIORITY_IDS:
        row = indexed.loc[record_id]
        rows.append(
            {
                "id": record_id,
                "evaluation_type": row["evaluation_type"],
                "current_loss": row["loss"],
                "ai_review_verdict": row["ai_review_verdict"],
                "ai_recommended_loss": row["ai_recommended_loss"],
                "ai_review_confidence": row["ai_review_confidence"],
                "ai_reasoning": row["ai_review_reason"],
                "evidence": row["ai_evidence"],
                "next_action": row["ai_next_action"],
                "human_final_decision": "",
                "human_reviewer_notes": "",
            }
        )
    queue = pd.DataFrame(rows, columns=QUEUE_COLUMNS)
    if len(queue) != len(PRIORITY_IDS):
        raise ValueError(f"Expected {len(PRIORITY_IDS)} queue rows, got {len(queue)}")
    if not (queue["human_final_decision"] == "").all():
        raise ValueError("human_final_decision must be blank for all rows")
    if not (queue["human_reviewer_notes"] == "").all():
        raise ValueError("human_reviewer_notes must be blank for all rows")
    return queue


def write_queue(queue: pd.DataFrame, output_path: Path = DEFAULT_OUTPUT) -> None:
    if output_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing adjudication queue: {output_path}"
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    queue.to_csv(output_path, index=False, encoding="utf-8", lineterminator="\n")


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build the human adjudication queue (13 flagged records)."
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    queue = build_queue(args.source)
    write_queue(queue, args.output)
    print(f"Wrote {len(queue)} rows to {args.output}")
    print(f"Columns: {', '.join(queue.columns)}")
    print(f"SHA-256: {sha256_file(args.output)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
