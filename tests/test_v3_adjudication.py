"""V3 human adjudication infrastructure tests (no fabricated labels)."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def test_pilot_template_is_blank_and_present() -> None:
    template = ROOT / "adjudication" / "templates" / "pilot_review_template.csv"
    register = ROOT / "adjudication" / "register.csv"
    if not template.exists():
        pytest.skip("adjudication template not generated locally")
    with template.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 40
    assert all(row["item_id"] for row in rows)
    for label_field in (
        "reviewer_id",
        "schema_name_correct",
        "arguments_grounded",
        "is_executable",
        "overall_label",
        "confidence",
        "notes",
    ):
        assert all(row[label_field] == "" for row in rows)
    with register.open("r", encoding="utf-8", newline="") as handle:
        register_rows = list(csv.DictReader(handle))
    assert len(register_rows) == 40
    assert all(row["status"] == "UNASSIGNED" for row in register_rows)
    assert all(row["label_rows"] == "0" for row in register_rows)


def test_no_prefilled_reviewer_label_files_exist_in_baseline() -> None:
    labels_dir = ROOT / "adjudication" / "labels"
    if not labels_dir.exists():
        pytest.skip("adjudication directory absent")
    csv_files = list(labels_dir.glob("*.csv"))
    assert csv_files == []


def test_validate_label_rows_skips_blanks_and_accepts_valid_rows() -> None:
    from slm_toolgate.adjudication import validate_label_rows
    from slm_toolgate.adjudication.schemas import AdjudicationLabel

    blank = {"item_id": "x", "overall_label": "", "reviewer_id": ""}
    valid = {
        "item_id": "item_1",
        "reviewer_id": "reviewer_a",
        "overall_label": "correct",
        "schema_name_correct": "true",
        "arguments_grounded": "yes",
        "is_executable": "1",
        "confidence": "0.9",
        "notes": "supported by request",
    }
    labels = validate_label_rows([blank, valid])
    assert len(labels) == 1
    assert labels[0].overall_label == "CORRECT"
    assert labels[0].schema_name_correct is True
    assert labels[0].arguments_grounded is True
    assert labels[0].is_executable is True
    assert labels[0].confidence == pytest.approx(0.9)

    bad_label = AdjudicationLabel(
        item_id="item_1", reviewer_id="r", overall_label="MAYBE"
    )
    with pytest.raises(ValueError):
        validate_label_rows([{**valid, "overall_label": "MAYBE"}])
    with pytest.raises(ValueError):
        bad_label.validate()
    with pytest.raises(ValueError):
        validate_label_rows([{**valid, "confidence": "1.5"}])
    with pytest.raises(ValueError):
        validate_label_rows([{**valid, "reviewer_id": ""}])
    with pytest.raises(ValueError):
        validate_label_rows([{**valid, "schema_name_correct": "perhaps"}])


def test_save_and_load_labels_round_trip(tmp_path: Path) -> None:
    from slm_toolgate.adjudication import AdjudicationLabel, load_labels, save_labels

    labels = [
        AdjudicationLabel(
            item_id="item_1",
            reviewer_id="rev_1",
            overall_label="INCORRECT",
            schema_name_correct=False,
            arguments_grounded=False,
            is_executable=True,
            confidence=0.75,
            notes="fabricated city",
        ),
        AdjudicationLabel(
            item_id="item_2", reviewer_id="rev_1", overall_label="ABSTAIN"
        ),
    ]
    path = tmp_path / "rev_1.csv"
    save_labels(path, labels)
    loaded = load_labels(path)
    assert [label.as_dict() for label in loaded] == [label.as_dict() for label in labels]
    assert load_labels(tmp_path / "missing.csv") == []


def test_reviewer_path_is_sanitized(tmp_path: Path) -> None:
    from slm_toolgate.adjudication import AdjudicationService

    service = AdjudicationService(tmp_path)
    path = service.labels_path("../../evil name")
    assert path.parent == tmp_path / "adjudication" / "labels"
    assert ".." not in path.name
    assert path.suffix == ".csv"


def test_cohen_kappa_perfect_agreement_and_chance() -> None:
    from slm_toolgate.adjudication import cohen_kappa, percentage_agreement

    perfect = cohen_kappa(
        {"a": "CORRECT", "b": "INCORRECT", "c": "CORRECT"},
        {"a": "CORRECT", "b": "INCORRECT", "c": "CORRECT"},
    )
    assert perfect["n_items"] == 3
    assert perfect["observed_agreement"] == 1.0
    assert perfect["cohen_kappa"] == pytest.approx(1.0)

    chance = cohen_kappa({"a": "CORRECT", "b": "INCORRECT"}, {"a": "INCORRECT", "b": "CORRECT"})
    assert chance["observed_agreement"] == 0.0
    assert chance["cohen_kappa"] == pytest.approx(-1.0)

    half = cohen_kappa(
        {"a": "X", "b": "Y"}, {"a": "X", "b": "X"}, labels=["X", "Y"]
    )
    assert half["observed_agreement"] == 0.5
    assert half["cohen_kappa"] == pytest.approx(0.0)

    none = cohen_kappa({"a": "X"}, {})
    assert none["n_items"] == 0
    assert none["cohen_kappa"] is None
    assert percentage_agreement([(1, 1), (1, 2)]) == 0.5
    assert percentage_agreement([]) is None


def test_krippendorff_alpha_nominal_known_cases() -> None:
    from slm_toolgate.adjudication import krippendorff_alpha_nominal

    perfect_rows = [
        {"item_id": "1", "reviewer_id": "r1", "overall_label": "CORRECT"},
        {"item_id": "1", "reviewer_id": "r2", "overall_label": "CORRECT"},
        {"item_id": "2", "reviewer_id": "r1", "overall_label": "INCORRECT"},
        {"item_id": "2", "reviewer_id": "r2", "overall_label": "INCORRECT"},
    ]
    perfect = krippendorff_alpha_nominal(perfect_rows)
    assert perfect["n_units"] == 2
    assert perfect["krippendorff_alpha"] == pytest.approx(1.0)

    mixed_rows = [
        {"item_id": "1", "reviewer_id": "r1", "overall_label": "CORRECT"},
        {"item_id": "1", "reviewer_id": "r2", "overall_label": "CORRECT"},
        {"item_id": "2", "reviewer_id": "r1", "overall_label": "CORRECT"},
        {"item_id": "2", "reviewer_id": "r2", "overall_label": "INCORRECT"},
    ]
    mixed = krippendorff_alpha_nominal(mixed_rows)
    assert mixed["krippendorff_alpha"] == pytest.approx(0.0)

    single = krippendorff_alpha_nominal(
        [{"item_id": "1", "reviewer_id": "r1", "overall_label": "CORRECT"}]
    )
    assert single["n_units"] == 0
    assert single["krippendorff_alpha"] is None


def test_agreement_summary_empty_is_blocked_and_populated_is_complete() -> None:
    from slm_toolgate.adjudication import agreement_summary

    empty = agreement_summary([])
    assert empty["status"] == "BLOCKED"
    assert empty["n_label_rows"] == 0
    assert empty["pairwise_cohen_kappa"] == {}

    rows = [
        {"item_id": "1", "reviewer_id": "r1", "overall_label": "CORRECT"},
        {"item_id": "1", "reviewer_id": "r2", "overall_label": "CORRECT"},
        {"item_id": "2", "reviewer_id": "r1", "overall_label": "INCORRECT"},
        {"item_id": "2", "reviewer_id": "r2", "overall_label": "INCORRECT"},
    ]
    summary = agreement_summary(rows)
    assert summary["status"] == "COMPLETE"
    assert summary["n_label_rows"] == 4
    assert summary["n_reviewers"] == 2
    assert summary["n_items_with_labels"] == 2
    assert summary["pairwise_cohen_kappa"]["r1__vs__r2"]["cohen_kappa"] == pytest.approx(1.0)
    assert summary["krippendorff_alpha_nominal"]["krippendorff_alpha"] == pytest.approx(1.0)


def test_adjudication_status_report_is_honestly_blocked() -> None:
    report = ROOT / "reports" / "v3" / "ADJUDICATION_STATUS.md"
    if not report.exists():
        pytest.skip("adjudication status report not generated locally")
    text = report.read_text(encoding="utf-8")
    assert "`BLOCKED`" in text
    assert "No human labels were fabricated" in text
    for doc in ("README.md", "REVIEW_INSTRUCTIONS.md", "RUBRIC.md"):
        assert (ROOT / "adjudication" / doc).exists()
