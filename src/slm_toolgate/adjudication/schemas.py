"""Typed record schema for human adjudication."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Mapping, Optional

VALID_LABELS = ("CORRECT", "INCORRECT", "UNCERTAIN", "ABSTAIN")

TEMPLATE_COLUMNS = [
    "item_id",
    "model_id",
    "category_short",
    "question_preview",
    "tool_names",
    "reviewer_id",
    "schema_name_correct",
    "arguments_grounded",
    "is_executable",
    "overall_label",
    "confidence",
    "notes",
]

LABEL_COLUMNS = [
    "item_id",
    "reviewer_id",
    "overall_label",
    "schema_name_correct",
    "arguments_grounded",
    "is_executable",
    "confidence",
    "notes",
]


class AdjudicationValidationError(ValueError):
    """Raised when adjudication rows violate the frozen template schema."""


def _blank(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and value != value:
        return True
    return str(value).strip() == ""


@dataclass(frozen=True)
class AdjudicationLabel:
    item_id: str
    reviewer_id: str
    overall_label: str
    schema_name_correct: Optional[bool] = None
    arguments_grounded: Optional[bool] = None
    is_executable: Optional[bool] = None
    confidence: Optional[float] = None
    notes: str = ""

    def validate(self) -> None:
        if _blank(self.item_id):
            raise AdjudicationValidationError("item_id is required")
        if _blank(self.reviewer_id):
            raise AdjudicationValidationError("reviewer_id is required")
        if self.overall_label not in VALID_LABELS:
            raise AdjudicationValidationError(
                f"overall_label must be one of {VALID_LABELS}, got {self.overall_label!r}"
            )
        if self.confidence is not None:
            if not (0.0 <= float(self.confidence) <= 1.0):
                raise AdjudicationValidationError(
                    "confidence must be within [0, 1] when provided"
                )

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


def empty_template_row(
    item_id: str,
    model_id: str = "",
    category_short: str = "",
    question_preview: str = "",
    tool_names: str = "",
) -> Dict[str, Any]:
    return {
        "item_id": str(item_id),
        "model_id": model_id,
        "category_short": category_short,
        "question_preview": question_preview,
        "tool_names": tool_names,
        "reviewer_id": "",
        "schema_name_correct": "",
        "arguments_grounded": "",
        "is_executable": "",
        "overall_label": "",
        "confidence": "",
        "notes": "",
    }


def parse_optional_bool(value: Any) -> Optional[bool]:
    if _blank(value):
        return None
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y"}:
        return True
    if text in {"false", "0", "no", "n"}:
        return False
    raise AdjudicationValidationError(f"Cannot parse boolean value {value!r}")


def parse_optional_float(value: Any) -> Optional[float]:
    if _blank(value):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise AdjudicationValidationError(f"Cannot parse confidence {value!r}") from exc
    if not (0.0 <= numeric <= 1.0):
        raise AdjudicationValidationError("confidence must be within [0, 1]")
    return numeric
