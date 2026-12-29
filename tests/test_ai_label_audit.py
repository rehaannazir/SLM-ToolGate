"""Tests for integrated AI-assisted manual label audit artifacts.

These tests verify preservation, validation, queue construction, and policy
documentation only. They do not train models, calibrate probabilities, execute
CRC, or modify any source/audit data.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from build_human_adjudication_queue import (  # noqa: E402
    PRIORITY_IDS,
    QUEUE_COLUMNS,
    build_queue,
)
from validate_ai_label_audit import (  # noqa: E402
    DEFAULT_ORIGINAL,
    DEFAULT_REGISTER,
    DEFAULT_REVIEWED,
    DEFAULT_REVIEWED_XLSX,
    EXPECTED_HUMAN_REVIEW_COLUMNS,
    validate_all,
)

AUDIT_DIR = ROOT / "data" / "audit" / "manual_label_audit_100"
INPUT = AUDIT_DIR / "input" / "manual_label_audit_100.csv"
OUTPUTS = AUDIT_DIR / "outputs"
REVIEWED = OUTPUTS / "manual_label_audit_100_AI_reviewed.csv"
REVIEWED_XLSX = OUTPUTS / "manual_label_audit_100_AI_reviewed.xlsx"
REGISTER = OUTPUTS / "label_correction_register_AI.csv"
QUEUE = OUTPUTS / "HUMAN_ADJUDICATION_QUEUE.csv"
REPORTS = ROOT / "reports" / "audits"
VALIDATION_JSON = ROOT / "results" / "ai_label_audit_validation.json"
PRIOR_SAMPLE = ROOT / "data" / "processed" / "manual_label_audit_100.csv"
STAGING_OUTPUT = AUDIT_DIR / "output"

EXPECTED_AI_COLUMNS = [
    "ai_review_verdict",
    "ai_recommended_loss",
    "ai_review_confidence",
    "ai_requires_human_adjudication",
    "ai_review_scope",
    "ai_review_reason",
    "ai_evidence",
    "ai_next_action",
]
EXPECTED_QUEUE_COLUMNS = [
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
EXPECTED_EXCEL_SHEETS = {
    "Summary",
    "Review_Decisions",
    "Original_Source",
    "Adjudication_Register",
    "Methodology",
}
KNOWN_SHA256 = {
    INPUT: "be0d628eff31f2fd7e8fc2aac94f9be36de4e4f3238cbaf60eb05b389b21afbe",
    REVIEWED: "ecbe922873be5694ff17587258538d15da970905b04853e6000b786c0f6d7103",
    REVIEWED_XLSX: "55a4490c70fbe15287776eeadeb600c6ea016cf66c7caf37c31ff5ba9748545e",
    REGISTER: "714b7f52c93103deb75bfde29f39e78d9f7e54e9f440cbf44710d8e21f02c1ca",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_exact(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False, low_memory=False)


def test_required_integrated_files_exist_and_hashes_preserved():
    required = [
        INPUT,
        REVIEWED,
        REVIEWED_XLSX,
        REGISTER,
        QUEUE,
        REPORTS / "AI_ASSISTED_MANUAL_LABEL_AUDIT_REPORT.md",
        REPORTS / "LABEL_POLICY_DECISIONS.md",
        REPORTS / "PHASE_2_READINESS_REPORT.md",
        ROOT / "src" / "validate_ai_label_audit.py",
        ROOT / "src" / "build_human_adjudication_queue.py",
        VALIDATION_JSON,
    ]
    missing = [str(p.relative_to(ROOT)) for p in required if not p.exists()]
    assert not missing, f"Missing integrated audit artifacts: {missing}"
    for path in (INPUT, REVIEWED, REVIEWED_XLSX, REGISTER):
        assert path.stat().st_size > 0
    for path, expected in KNOWN_SHA256.items():
        assert sha256_file(path) == expected, f"Hash changed for {path}"

    # The input copy must be byte-identical to the prior Phase 1 sample.
    assert sha256_file(INPUT) == sha256_file(PRIOR_SAMPLE)
    assert INPUT == DEFAULT_ORIGINAL
    assert REVIEWED == DEFAULT_REVIEWED
    assert REVIEWED_XLSX == DEFAULT_REVIEWED_XLSX
    assert REGISTER == DEFAULT_REGISTER

    # Supplied staging copies remained untouched and match the integrated copies.
    for name, canonical in [
        ("manual_label_audit_100_AI_reviewed.csv", REVIEWED),
        ("manual_label_audit_100_AI_reviewed.xlsx", REVIEWED_XLSX),
        ("label_correction_register_AI.csv", REGISTER),
    ]:
        staging = STAGING_OUTPUT / name
        assert staging.exists()
        assert sha256_file(staging) == sha256_file(canonical)


def test_validation_script_passes_all_eleven_checks_without_modifying_sources():
    before = {p: sha256_file(p) for p in (INPUT, REVIEWED, REVIEWED_XLSX, REGISTER)}
    result = validate_all()
    after = {p: sha256_file(p) for p in (INPUT, REVIEWED, REVIEWED_XLSX, REGISTER)}
    assert before == after

    assert result["passed"] is True
    assert result["n_checks"] == 11
    assert result["n_passed"] == 11
    assert result["n_failed"] == 0
    assert [c["check_id"] for c in result["checks"]] == [f"V{i:02d}" for i in range(1, 12)]
    assert all(c["passed"] for c in result["checks"])
    assert result["traceability"]["integrated_input_matches_prior_processed_sample"] is True

    # Persisted JSON validation report matches a fresh run on the core checks.
    persisted = json.loads(VALIDATION_JSON.read_text(encoding="utf-8"))
    assert persisted["passed"] is True
    assert persisted["n_checks"] == 11
    assert persisted["source_files"]["original_input"]["sha256"] == KNOWN_SHA256[INPUT]


def test_original_reviewed_csv_and_register_invariants():
    original = read_exact(INPUT)
    reviewed = read_exact(REVIEWED)
    register = read_exact(REGISTER)

    assert original.shape == (100, 58)
    assert reviewed.shape == (100, 66)
    assert original["evaluation_type"].value_counts().to_dict() == {"AST": 85, "RELEVANCE": 15}
    assert original["id"].nunique() == 100
    assert list(reviewed.columns[:58]) == list(original.columns)
    assert list(reviewed.columns[58:]) == EXPECTED_AI_COLUMNS
    assert original["id"].tolist() == reviewed["id"].tolist()
    assert original.values.tolist() == reviewed[original.columns].values.tolist()

    # All original human-review fields remain blank in both files.
    for frame in (original, reviewed):
        assert all(c in frame.columns for c in EXPECTED_HUMAN_REVIEW_COLUMNS)
        for col in EXPECTED_HUMAN_REVIEW_COLUMNS:
            assert (frame[col].astype(str).str.strip() == "").all(), col

    # No labels were changed; AI recommendations remain supplementary columns.
    assert original["loss"].tolist() == reviewed["loss"].tolist()
    assert original["label_correct"].tolist() == reviewed["label_correct"].tolist()

    yes = reviewed["ai_requires_human_adjudication"].str.strip().eq("Yes")
    assert int(yes.sum()) == 13
    assert set(reviewed.loc[yes, "id"]) == set(PRIORITY_IDS)

    assert len(register) == 9
    assert register["id"].is_unique
    assert set(register["id"]).issubset(set(original["id"]))
    reviewed_by_id = reviewed.set_index("id", drop=False)
    for _, row in register.iterrows():
        for col in register.columns:
            assert row[col] == reviewed_by_id.loc[row["id"], col]


def test_excel_workbook_sheets_and_row_consistency():
    xl = pd.ExcelFile(REVIEWED_XLSX)
    assert set(xl.sheet_names) == EXPECTED_EXCEL_SHEETS

    original = read_exact(INPUT)
    reviewed = read_exact(REVIEWED)
    register = read_exact(REGISTER)
    decisions = pd.read_excel(REVIEWED_XLSX, sheet_name="Review_Decisions", dtype=str, keep_default_na=False)
    source = pd.read_excel(REVIEWED_XLSX, sheet_name="Original_Source", dtype=str, keep_default_na=False)
    adjudication = pd.read_excel(REVIEWED_XLSX, sheet_name="Adjudication_Register", dtype=str, keep_default_na=False)
    summary = pd.read_excel(REVIEWED_XLSX, sheet_name="Summary", dtype=str, keep_default_na=False)
    methodology = pd.read_excel(REVIEWED_XLSX, sheet_name="Methodology", dtype=str, keep_default_na=False)

    assert len(decisions) == 100 and decisions["id"].tolist() == reviewed["id"].tolist()
    assert len(source) == 100 and source["id"].tolist() == original["id"].tolist()
    assert source.shape[1] == original.shape[1]
    assert len(adjudication) == 9 and set(adjudication["id"]) == set(register["id"])
    assert len(summary) > 0 and len(methodology) > 0


def test_human_adjudication_queue_preserves_labels_and_blank_decisions():
    reviewed = read_exact(REVIEWED)
    original = read_exact(INPUT)
    queue = read_exact(QUEUE)
    built = build_queue()

    assert list(queue.columns) == EXPECTED_QUEUE_COLUMNS
    assert QUEUE_COLUMNS == EXPECTED_QUEUE_COLUMNS
    assert queue.shape == (13, 11)
    assert queue["id"].tolist() == PRIORITY_IDS
    assert pd.testing.assert_frame_equal(queue, built, check_dtype=False) is None
    assert queue["evaluation_type"].value_counts().to_dict() == {"RELEVANCE": 8, "AST": 5}

    rev = reviewed.set_index("id")
    orig = original.set_index("id")
    for _, row in queue.iterrows():
        rid = row["id"]
        assert row["evaluation_type"] == orig.loc[rid, "evaluation_type"]
        assert row["current_loss"] == orig.loc[rid, "loss"]
        assert row["current_loss"] == rev.loc[rid, "loss"]
        assert row["ai_review_verdict"] == rev.loc[rid, "ai_review_verdict"]
        assert row["ai_recommended_loss"] == rev.loc[rid, "ai_recommended_loss"]
        assert row["ai_review_confidence"] == rev.loc[rid, "ai_review_confidence"]
        assert row["ai_reasoning"] == rev.loc[rid, "ai_review_reason"]
        assert row["evidence"] == rev.loc[rid, "ai_evidence"]
        assert row["next_action"] == rev.loc[rid, "ai_next_action"]
        assert row["human_final_decision"] == ""
        assert row["human_reviewer_notes"] == ""

    # No automatic label changes: unresolved and incomplete labels stay as stored.
    by_id = queue.set_index("id")
    assert by_id.loc["simple_363", "current_loss"] == "1.0"
    assert by_id.loc["simple_363", "ai_recommended_loss"] == ""
    for rid in [
        "live_irrelevance_368-81-29",
        "live_irrelevance_383-81-44",
        "live_irrelevance_386-81-47",
    ]:
        assert by_id.loc[rid, "current_loss"] == ""
    assert by_id.loc["live_irrelevance_67-2-55", "current_loss"] == "1.0"
    assert by_id.loc["live_irrelevance_67-2-55", "ai_recommended_loss"] == "0"


def test_policy_and_phase2_documents_cover_required_decisions():
    policy = (REPORTS / "LABEL_POLICY_DECISIONS.md").read_text(encoding="utf-8")
    readiness = (REPORTS / "PHASE_2_READINESS_REPORT.md").read_text(encoding="utf-8")

    for needle in [
        "simple_363",
        "live_irrelevance_67-2-55",
        "live_relevance_13-13-0",
        "live_relevance_4-4-0",
        "live_irrelevance_368-81-29",
        "live_irrelevance_383-81-44",
        "live_irrelevance_386-81-47",
        "12 sampled rows",
        "4 of 12",
        "8 of 12",
        "not a human annotation study",
    ]:
        assert needle.lower() in policy.lower(), needle

    for needle in [
        "Experiment A",
        "Experiment B",
        "Experiment C",
        "23-feature",
        "group_id_near_0.9",
        "random_state=42",
        "50% train / 25% calibration / 25% test",
        "not executed",
        "forbidden",
        "RELEVANCE is excluded",
        "1,838",
        "594",
        "2,329",
    ]:
        assert needle.lower() in readiness.lower(), needle
