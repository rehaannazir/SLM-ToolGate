"""Label loading, validation, template generation, and agreement reporting."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional

from .agreement import cohen_kappa, krippendorff_alpha_nominal
from .schemas import (
    AdjudicationLabel,
    AdjudicationValidationError,
    LABEL_COLUMNS,
    TEMPLATE_COLUMNS,
    empty_template_row,
    parse_optional_bool,
    parse_optional_float,
)


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def validate_label_rows(rows: Iterable[Mapping[str, Any]]) -> List[AdjudicationLabel]:
    labels: List[AdjudicationLabel] = []
    for index, row in enumerate(rows, start=2):
        if not str(row.get("overall_label", "")).strip():
            # Blank template rows are allowed to remain unlabelled.
            continue
        label = AdjudicationLabel(
            item_id=str(row.get("item_id", "")).strip(),
            reviewer_id=str(row.get("reviewer_id", "")).strip(),
            overall_label=str(row.get("overall_label", "")).strip().upper(),
            schema_name_correct=parse_optional_bool(row.get("schema_name_correct")),
            arguments_grounded=parse_optional_bool(row.get("arguments_grounded")),
            is_executable=parse_optional_bool(row.get("is_executable")),
            confidence=parse_optional_float(row.get("confidence")),
            notes=str(row.get("notes", "") or ""),
        )
        try:
            label.validate()
        except AdjudicationValidationError as exc:
            raise AdjudicationValidationError(f"row {index}: {exc}") from exc
        labels.append(label)
    return labels


def load_labels(path: Path) -> List[AdjudicationLabel]:
    path = Path(path)
    if not path.exists():
        return []
    return validate_label_rows(_read_csv(path))


def save_labels(path: Path, labels: Iterable[AdjudicationLabel]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    validated = list(labels)
    for label in validated:
        label.validate()
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=LABEL_COLUMNS)
        writer.writeheader()
        for label in validated:
            row = label.as_dict()
            writer.writerow({column: row.get(column, "") for column in LABEL_COLUMNS})


def build_review_template(records: Iterable[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    for record in records:
        rows.append(
            empty_template_row(
                item_id=str(record.get("id", record.get("item_id", ""))),
                model_id=str(record.get("model_id", "") or ""),
                category_short=str(record.get("category_short", "") or ""),
                question_preview=str(record.get("question_preview", "") or ""),
                tool_names=str(record.get("tool_names", "") or ""),
            )
        )
    return rows


def write_template(path: Path, records: Optional[Iterable[Mapping[str, Any]]] = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = build_review_template(records or [])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=TEMPLATE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def agreement_summary(rows: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
    raw_rows = list(rows)
    labels = validate_label_rows(raw_rows)
    label_dicts = [label.as_dict() for label in labels]
    reviewers = sorted({label.reviewer_id for label in labels})
    items = sorted({label.item_id for label in labels})
    pairwise: Dict[str, Any] = {}
    for left_index, left in enumerate(reviewers):
        for right in reviewers[left_index + 1 :]:
            map_left = {
                label.item_id: label.overall_label
                for label in labels
                if label.reviewer_id == left
            }
            map_right = {
                label.item_id: label.overall_label
                for label in labels
                if label.reviewer_id == right
            }
            pairwise[f"{left}__vs__{right}"] = cohen_kappa(map_left, map_right)
    return {
        "status": "COMPLETE" if labels else "BLOCKED",
        "n_label_rows": len(label_dicts),
        "n_reviewers": len(reviewers),
        "reviewers": reviewers,
        "n_items_with_labels": len(items),
        "pairwise_cohen_kappa": pairwise,
        "krippendorff_alpha_nominal": krippendorff_alpha_nominal(label_dicts),
        "note": (
            "No labels yet."
            if not labels
            else "Agreement is descriptive for the available reviewer subset only."
        ),
    }


class AdjudicationService:
    """Filesystem-backed adjudication label service (offline, local only)."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.template_dir = self.root / "adjudication" / "templates"
        self.labels_dir = self.root / "adjudication" / "labels"

    def template_path(self, name: str = "pilot_review_template.csv") -> Path:
        return self.template_dir / name

    def labels_path(self, reviewer_id: str) -> Path:
        safe = "".join(ch for ch in reviewer_id if ch.isalnum() or ch in {"-", "_"})
        return self.labels_dir / f"{safe or 'unassigned'}.csv"

    def load_reviewer_labels(self, reviewer_id: str) -> List[AdjudicationLabel]:
        return load_labels(self.labels_path(reviewer_id))

    def save_reviewer_labels(
        self, reviewer_id: str, labels: Iterable[AdjudicationLabel]
    ) -> Path:
        path = self.labels_path(reviewer_id)
        save_labels(path, labels)
        return path

    def all_label_files(self) -> List[Path]:
        if not self.labels_dir.exists():
            return []
        return sorted(self.labels_dir.glob("*.csv"))
