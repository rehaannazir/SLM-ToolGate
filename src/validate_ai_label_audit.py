"""Read-only validation of integrated AI-assisted manual label audit artifacts.

Validates the original 100-row sample, the AI-reviewed CSV, the correction
register, and the Excel workbook against the required audit-integration
contract. The script never modifies source audit artifacts; it only writes a
JSON validation summary when requested.

Run:
    py -3.13 src/validate_ai_label_audit.py
    py -3.13 src/validate_ai_label_audit.py --report results/ai_label_audit_validation.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
AUDIT_DIR = ROOT / "data" / "audit" / "manual_label_audit_100"
DEFAULT_ORIGINAL = AUDIT_DIR / "input" / "manual_label_audit_100.csv"
DEFAULT_REVIEWED = AUDIT_DIR / "outputs" / "manual_label_audit_100_AI_reviewed.csv"
DEFAULT_REVIEWED_XLSX = AUDIT_DIR / "outputs" / "manual_label_audit_100_AI_reviewed.xlsx"
DEFAULT_REGISTER = AUDIT_DIR / "outputs" / "label_correction_register_AI.csv"
DEFAULT_REPORT = ROOT / "results" / "ai_label_audit_validation.json"
PRIOR_SAMPLE = ROOT / "data" / "processed" / "manual_label_audit_100.csv"

EXPECTED_ORIGINAL_ROWS = 100
EXPECTED_ORIGINAL_COLS = 58
EXPECTED_AST_ROWS = 85
EXPECTED_RELEVANCE_ROWS = 15
EXPECTED_REGISTER_ROWS = 9
EXPECTED_HUMAN_ADJUDICATION_YES = 13
EXPECTED_AI_REVIEW_COLUMNS = [
    "ai_review_verdict",
    "ai_recommended_loss",
    "ai_review_confidence",
    "ai_requires_human_adjudication",
    "ai_review_scope",
    "ai_review_reason",
    "ai_evidence",
    "ai_next_action",
]
EXPECTED_HUMAN_REVIEW_COLUMNS = [
    "reviewer_id",
    "review_date",
    "review_status",
    "question_understandable_complete",
    "tools_sufficient_valid_schema",
    "response_truncated_or_malformed",
    "parsed_calls_correct",
    "current_label_verified",
    "recommended_label_correct",
    "recommended_loss",
    "error_category",
    "confidence_1_to_5",
    "requires_senior_adjudication",
    "reviewer_notes",
    "evidence_for_correction",
]
EXPECTED_EXCEL_SHEETS = [
    "Summary",
    "Review_Decisions",
    "Original_Source",
    "Adjudication_Register",
    "Methodology",
]
EXPECTED_ADJUDICATION_IDS = {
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
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv_exact(path: Path) -> pd.DataFrame:
    """Read CSV preserving literal cells as strings (including empty cells)."""
    return pd.read_csv(path, dtype=str, keep_default_na=False, low_memory=False)


def _check(check_id: str, passed: bool, name: str, details: Dict[str, Any]) -> Dict[str, Any]:
    return {"check_id": check_id, "name": name, "passed": bool(passed), "details": details}


def validate_all(
    original_path: Path = DEFAULT_ORIGINAL,
    reviewed_path: Path = DEFAULT_REVIEWED,
    reviewed_xlsx_path: Path = DEFAULT_REVIEWED_XLSX,
    register_path: Path = DEFAULT_REGISTER,
    prior_sample_path: Path = PRIOR_SAMPLE,
) -> Dict[str, Any]:
    """Run all required validation checks without modifying source files."""
    paths = {
        "original_input": Path(original_path),
        "ai_reviewed_csv": Path(reviewed_path),
        "ai_reviewed_xlsx": Path(reviewed_xlsx_path),
        "correction_register_csv": Path(register_path),
    }
    for label, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(f"Required audit artifact missing ({label}): {path}")

    original = read_csv_exact(paths["original_input"])
    reviewed = read_csv_exact(paths["ai_reviewed_csv"])
    register = read_csv_exact(paths["correction_register_csv"])

    checks: List[Dict[str, Any]] = []

    # 1. Original sample contains exactly 100 records.
    checks.append(_check(
        "V01",
        len(original) == EXPECTED_ORIGINAL_ROWS,
        "Original sample contains exactly 100 records",
        {
            "rows": int(len(original)),
            "expected_rows": EXPECTED_ORIGINAL_ROWS,
            "unique_ids": int(original["id"].nunique()) if "id" in original.columns else None,
            "duplicate_ids": original["id"].duplicated().sum().item() if "id" in original.columns else None,
        },
    ))

    # 2. Exactly 85 AST and 15 RELEVANCE records.
    eval_counts = original["evaluation_type"].value_counts().to_dict() if "evaluation_type" in original.columns else {}
    checks.append(_check(
        "V02",
        int(eval_counts.get("AST", 0)) == EXPECTED_AST_ROWS
        and int(eval_counts.get("RELEVANCE", 0)) == EXPECTED_RELEVANCE_ROWS
        and int(len(original)) == EXPECTED_AST_ROWS + EXPECTED_RELEVANCE_ROWS,
        "Original sample has 85 AST and 15 RELEVANCE records",
        {"evaluation_type_counts": {str(k): int(v) for k, v in eval_counts.items()}},
    ))

    # 3. Original CSV has 58 columns.
    checks.append(_check(
        "V03",
        original.shape[1] == EXPECTED_ORIGINAL_COLS,
        "Original CSV has 58 columns",
        {"n_columns": int(original.shape[1]), "expected_columns": EXPECTED_ORIGINAL_COLS},
    ))

    # 4. AI-reviewed CSV contains same 100 records in same order.
    same_ids = (
        len(reviewed) == EXPECTED_ORIGINAL_ROWS
        and len(original) == len(reviewed)
        and "id" in original.columns
        and "id" in reviewed.columns
        and original["id"].tolist() == reviewed["id"].tolist()
    )
    same_sample_order = (
        "sample_order" in original.columns
        and "sample_order" in reviewed.columns
        and original["sample_order"].tolist() == reviewed["sample_order"].tolist()
    )
    checks.append(_check(
        "V04",
        same_ids and same_sample_order,
        "AI-reviewed CSV contains the same 100 records in the same order",
        {
            "reviewed_rows": int(len(reviewed)),
            "ids_same_order": bool(same_ids),
            "sample_order_same_order": bool(same_sample_order),
            "first_5_ids": reviewed["id"].head(5).tolist() if "id" in reviewed.columns else None,
            "last_5_ids": reviewed["id"].tail(5).tolist() if "id" in reviewed.columns else None,
        },
    ))

    # 5. Every original column and cell is preserved exactly.
    original_columns_preserved = (
        reviewed.shape[1] >= original.shape[1]
        and list(reviewed.columns[: original.shape[1]]) == list(original.columns)
    )
    if original_columns_preserved:
        left = original.fillna("").astype(str).to_numpy()
        right = reviewed[original.columns].fillna("").astype(str).to_numpy()
        cells_equal = bool((left == right).all())
        mismatch_cells = int((left != right).sum())
        mismatch_rows = int((left != right).any(axis=1).sum())
    else:
        cells_equal = False
        mismatch_cells = None
        mismatch_rows = None
    checks.append(_check(
        "V05",
        bool(original_columns_preserved and cells_equal),
        "Every original column and cell is preserved exactly in the AI-reviewed CSV",
        {
            "original_columns_preserved_at_front": bool(original_columns_preserved),
            "all_cells_identical": bool(cells_equal),
            "mismatch_cells": mismatch_cells,
            "mismatch_rows": mismatch_rows,
            "n_original_columns": int(original.shape[1]),
            "n_reviewed_columns": int(reviewed.shape[1]),
        },
    ))

    # 6. Eight additional columns contain AI review information.
    added_columns = list(reviewed.columns[original.shape[1]:]) if reviewed.shape[1] > original.shape[1] else []
    added_exact = added_columns == EXPECTED_AI_REVIEW_COLUMNS
    ai_nonempty = {
        col: int((reviewed[col].astype(str).str.strip() != "").sum()) if col in reviewed.columns else 0
        for col in EXPECTED_AI_REVIEW_COLUMNS
    }
    # Core review fields should be populated for all 100 rows; recommended loss
    # may be blank where the AI recommends keeping a record unlabeled/missing.
    core_fields_nonempty = all(
        ai_nonempty[c] == EXPECTED_ORIGINAL_ROWS
        for c in EXPECTED_AI_REVIEW_COLUMNS
        if c != "ai_recommended_loss"
    )
    checks.append(_check(
        "V06",
        bool(
            len(added_columns) == 8
            and added_exact
            and reviewed.shape[1] == original.shape[1] + 8
            and core_fields_nonempty
        ),
        "Eight additional AI review columns are present and populated",
        {
            "n_added_columns": int(len(added_columns)),
            "added_columns": added_columns,
            "added_columns_match_expected": bool(added_exact),
            "nonempty_counts_by_column": ai_nonempty,
            "core_fields_populated_for_all_100": bool(core_fields_nonempty),
            "ai_recommended_loss_may_be_blank_for_keep_missing_policy": True,
        },
    ))

    # 7. Original human-review fields remain blank in original and reviewed CSV.
    missing_human_cols_original = [c for c in EXPECTED_HUMAN_REVIEW_COLUMNS if c not in original.columns]
    missing_human_cols_reviewed = [c for c in EXPECTED_HUMAN_REVIEW_COLUMNS if c not in reviewed.columns]
    original_human_blank = (
        not missing_human_cols_original
        and bool((original[EXPECTED_HUMAN_REVIEW_COLUMNS].astype(str).apply(lambda s: s.str.strip() == "")).all().all())
    )
    reviewed_human_blank = (
        not missing_human_cols_reviewed
        and bool((reviewed[EXPECTED_HUMAN_REVIEW_COLUMNS].astype(str).apply(lambda s: s.str.strip() == "")).all().all())
    )
    checks.append(_check(
        "V07",
        bool(original_human_blank and reviewed_human_blank),
        "Original human-review fields remain blank",
        {
            "human_review_columns": EXPECTED_HUMAN_REVIEW_COLUMNS,
            "original_all_blank": bool(original_human_blank),
            "reviewed_all_blank": bool(reviewed_human_blank),
            "missing_in_original": missing_human_cols_original,
            "missing_in_reviewed": missing_human_cols_reviewed,
        },
    ))

    # 8. Correction register contains 9 records.
    checks.append(_check(
        "V08",
        len(register) == EXPECTED_REGISTER_ROWS,
        "Correction register contains 9 records",
        {
            "rows": int(len(register)),
            "expected_rows": EXPECTED_REGISTER_ROWS,
            "unique_ids": int(register["id"].nunique()) if "id" in register.columns else None,
            "columns": register.columns.tolist(),
        },
    ))

    # 9. All correction-register IDs exist in original sample (and AI fields align).
    if "id" in register.columns and "id" in original.columns and "id" in reviewed.columns:
        missing_register_ids = sorted(set(register["id"]) - set(original["id"]))
        register_unique = bool(register["id"].is_unique)
        reviewed_index = reviewed.set_index("id")
        register_matches_reviewed = True
        mismatch_details: List[Dict[str, str]] = []
        for _, row in register.iterrows():
            rid = row["id"]
            for col in register.columns:
                if col not in reviewed_index.columns:
                    continue
                if str(row[col]) != str(reviewed_index.loc[rid, col]):
                    register_matches_reviewed = False
                    mismatch_details.append({
                        "id": str(rid),
                        "column": str(col),
                        "register_value": str(row[col]),
                        "reviewed_value": str(reviewed_index.loc[rid, col]),
                    })
    else:
        missing_register_ids = ["MISSING_ID_COLUMN"]
        register_unique = False
        register_matches_reviewed = False
        mismatch_details = []
    checks.append(_check(
        "V09",
        bool(not missing_register_ids and register_unique and register_matches_reviewed),
        "All correction-register IDs exist in the original sample and agree with reviewed fields",
        {
            "register_ids": register["id"].tolist() if "id" in register.columns else [],
            "missing_ids_in_original": missing_register_ids,
            "register_ids_unique": bool(register_unique),
            "register_fields_match_reviewed_rows": bool(register_matches_reviewed),
            "field_mismatches": mismatch_details[:20],
        },
    ))

    # 10. Exactly 13 records marked ai_requires_human_adjudication = Yes.
    if "ai_requires_human_adjudication" in reviewed.columns:
        yes_mask = reviewed["ai_requires_human_adjudication"].astype(str).str.strip().str.lower().eq("yes")
        yes_rows = reviewed.loc[yes_mask]
        yes_ids = yes_rows["id"].tolist()
        yes_count = int(yes_mask.sum())
        ids_exact = set(yes_ids) == EXPECTED_ADJUDICATION_IDS and len(yes_ids) == len(EXPECTED_ADJUDICATION_IDS)
        yes_counts = reviewed["ai_requires_human_adjudication"].astype(str).str.strip().value_counts().to_dict()
    else:
        yes_count = 0
        yes_ids = []
        ids_exact = False
        yes_counts = {}
    checks.append(_check(
        "V10",
        bool(yes_count == EXPECTED_HUMAN_ADJUDICATION_YES and ids_exact),
        "Exactly 13 records are marked ai_requires_human_adjudication = Yes",
        {
            "yes_count": yes_count,
            "expected_yes_count": EXPECTED_HUMAN_ADJUDICATION_YES,
            "value_counts": {str(k): int(v) for k, v in yes_counts.items()},
            "yes_ids_in_sample_order": yes_ids,
            "matches_expected_priority_ids": bool(ids_exact),
            "expected_priority_ids": sorted(EXPECTED_ADJUDICATION_IDS),
        },
    ))

    # 11. Excel workbook contains required sheets (plus basic consistency checks).
    excel_file = pd.ExcelFile(paths["ai_reviewed_xlsx"])
    sheet_names = excel_file.sheet_names
    required_sheets_present = set(EXPECTED_EXCEL_SHEETS).issubset(set(sheet_names))
    excel_details: Dict[str, Any] = {
        "sheet_names": sheet_names,
        "required_sheets": EXPECTED_EXCEL_SHEETS,
        "required_sheets_present": bool(required_sheets_present),
        "extra_sheets": sorted(set(sheet_names) - set(EXPECTED_EXCEL_SHEETS)),
    }
    workbook_consistency = True
    try:
        summary = pd.read_excel(paths["ai_reviewed_xlsx"], sheet_name="Summary", dtype=str, keep_default_na=False)
        review_decisions = pd.read_excel(paths["ai_reviewed_xlsx"], sheet_name="Review_Decisions", dtype=str, keep_default_na=False)
        original_source = pd.read_excel(paths["ai_reviewed_xlsx"], sheet_name="Original_Source", dtype=str, keep_default_na=False)
        adjudication_register = pd.read_excel(paths["ai_reviewed_xlsx"], sheet_name="Adjudication_Register", dtype=str, keep_default_na=False)
        methodology = pd.read_excel(paths["ai_reviewed_xlsx"], sheet_name="Methodology", dtype=str, keep_default_na=False)
        workbook_consistency = bool(
            len(summary) > 0
            and len(methodology) > 0
            and len(review_decisions) == len(reviewed)
            and len(original_source) == len(original)
            and len(adjudication_register) == len(register)
            and review_decisions["id"].tolist() == reviewed["id"].tolist()
            and original_source["id"].tolist() == original["id"].tolist()
            and set(adjudication_register["id"]) == set(register["id"])
            and original_source.shape[1] == original.shape[1]
        )
        excel_details.update({
            "summary_shape": list(summary.shape),
            "methodology_shape": list(methodology.shape),
            "review_decisions_shape": list(review_decisions.shape),
            "original_source_shape": list(original_source.shape),
            "adjudication_register_shape": list(adjudication_register.shape),
            "row_and_id_consistency": bool(workbook_consistency),
        })
    except Exception as exc:  # pragma: no cover - surfaced in validation report
        workbook_consistency = False
        excel_details["workbook_read_error"] = repr(exc)
    checks.append(_check(
        "V11",
        bool(required_sheets_present and workbook_consistency),
        "Excel workbook contains the five required sheets and consistent row/ID content",
        excel_details,
    ))

    # Traceability of integrated input copy vs prior processed sample (read-only).
    traceability: Dict[str, Any] = {}
    if Path(prior_sample_path).exists():
        traceability = {
            "prior_processed_sample": str(Path(prior_sample_path).relative_to(ROOT)) if Path(prior_sample_path).is_relative_to(ROOT) else str(prior_sample_path),
            "integrated_input_matches_prior_processed_sample": sha256_file(paths["original_input"]) == sha256_file(Path(prior_sample_path)),
        }

    return {
        "validation_version": "1.0",
        "scope": "AI-assisted manual label audit integration validation (read-only source access)",
        "passed": all(c["passed"] for c in checks),
        "n_checks": len(checks),
        "n_passed": sum(1 for c in checks if c["passed"]),
        "n_failed": sum(1 for c in checks if not c["passed"]),
        "checks": checks,
        "source_files": {
            label: {
                "path": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
            }
            for label, path in paths.items()
        },
        "traceability": traceability,
    }


def print_summary(result: Dict[str, Any]) -> None:
    print(f"AI label audit validation: {'PASS' if result['passed'] else 'FAIL'} "
          f"({result['n_passed']}/{result['n_checks']} checks passed)")
    for check in result["checks"]:
        mark = "PASS" if check["passed"] else "FAIL"
        print(f"  [{mark}] {check['check_id']} - {check['name']}")
        if not check["passed"]:
            print(f"         details: {json.dumps(check['details'], ensure_ascii=False)}")


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate AI-assisted manual label audit artifacts (read-only).")
    parser.add_argument("--original", type=Path, default=DEFAULT_ORIGINAL)
    parser.add_argument("--reviewed", type=Path, default=DEFAULT_REVIEWED)
    parser.add_argument("--reviewed-xlsx", type=Path, default=DEFAULT_REVIEWED_XLSX)
    parser.add_argument("--register", type=Path, default=DEFAULT_REGISTER)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--no-report", action="store_true", help="Do not write the JSON validation summary.")
    args = parser.parse_args(argv)

    result = validate_all(
        original_path=args.original,
        reviewed_path=args.reviewed,
        reviewed_xlsx_path=args.reviewed_xlsx,
        register_path=args.register,
    )
    print_summary(result)
    if not args.no_report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Wrote validation report: {args.report}")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
