"""Compute inter-rater agreement from local adjudication labels and write a report."""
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

from slm_toolgate.adjudication import AdjudicationService, agreement_summary  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=ROOT / "reports" / "v3" / "ADJUDICATION_STATUS.md")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    service = AdjudicationService(ROOT)
    rows = []
    source_files = []
    for path in service.all_label_files():
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                if str(row.get("overall_label", "")).strip():
                    rows.append(row)
        source_files.append(path.name)
    summary = agreement_summary(rows)
    summary["label_files"] = source_files
    report = f"""# V3 Adjudication Status Report

**Status:** `{summary['status']}`

- Human label files found: {len(source_files)} ({', '.join(source_files) or 'none'})
- Non-empty label rows: {summary['n_label_rows']}
- Reviewers: {summary['n_reviewers']}
- Items with labels: {summary['n_items_with_labels']}
- Krippendorff alpha (nominal): {summary['krippendorff_alpha_nominal'].get('krippendorff_alpha')}
- Pairwise Cohen kappa: {json.dumps(summary['pairwise_cohen_kappa'], sort_keys=True)}

{summary['note']}

No human labels were fabricated. Adjudication infrastructure (schemas,
templates, rubric, instructions, validation, agreement tooling, and register)
is implemented and tested; real human adjudication results remain blocked on
authorized reviewer participation.
"""
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report, encoding="utf-8")
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"[{summary['status']}] label rows={summary['n_label_rows']}; report={args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
