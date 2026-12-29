"""Task 1 (continued) - Dataset integrity and cross-dataset consistency audit.

Checks ID/duplicate/missing consistency across the master file, all exports,
all derived subset files, the prepared source and inference-progress log. Also
records integrity issues in the required issue-register format.

Outputs:
    data/interim/dataset_integrity_row_flags.csv
    data/interim/issues_integrity.csv
    data/processed/dataset_integrity_audit.csv  (standalone run)
    reports/dataset_integrity_report.md
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from audit_common import (
    AST_ONLY_CSV,
    COSINE_CSV,
    INFERENCE_ERRORS_CSV,
    INTERIM_DIR,
    MASTER_CSV,
    OUTPUTS_ZIP,
    PATCH_DIR,
    PENDING_EXEC_SQL_CSV,
    PREPARED_CSV,
    PREPARED_JSONL,
    PRIMARY_CSV,
    PROCESSED_DIR,
    QUALITY_REPORT_JSON,
    RAW_DIR,
    RELEVANCE_RULE_CSV,
    REPORTS_DIR,
    RUN_MANIFEST_JSON,
    compare_export,
    ensure_dirs,
    find_duplicate_ids,
    find_id_discrepancies,
    load_master,
    write_json,
)

ISSUE_COLUMNS = [
    "issue_id",
    "sample_id",
    "category",
    "evaluation_type",
    "benchmark_category",
    "problem",
    "why_it_matters",
    "recommended_correction",
    "automated_correction_safe",
    "manual_verification_required",
    "severity",
    "evidence",
    "source",
]


def issue(
    issue_id: str,
    sample_id: str,
    category: str,
    problem: str,
    why_it_matters: str,
    recommended_correction: str,
    automated_correction_safe: bool,
    manual_verification_required: bool,
    severity: str,
    evidence: str,
    source: str,
    evaluation_type: str = "",
    benchmark_category: str = "",
) -> Dict[str, Any]:
    return {
        "issue_id": issue_id,
        "sample_id": sample_id,
        "category": category,
        "evaluation_type": evaluation_type,
        "benchmark_category": benchmark_category,
        "problem": problem,
        "why_it_matters": why_it_matters,
        "recommended_correction": recommended_correction,
        "automated_correction_safe": bool(automated_correction_safe),
        "manual_verification_required": bool(manual_verification_required),
        "severity": severity,
        "evidence": evidence,
        "source": source,
    }


def run() -> Dict[str, Any]:
    ensure_dirs()
    master = load_master()
    issues: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Master / ID / duplicate checks
    # ------------------------------------------------------------------
    master_ids = master["id"].astype(str).tolist()
    duplicate_ids = find_duplicate_ids(master_ids)
    if duplicate_ids:
        issues.append(issue(
            "INT-001", ",".join(map(str, duplicate_ids[:50])), "integrity/id",
            f"Duplicate IDs in master dataset: {len(duplicate_ids)}",
            "Duplicate rows would double-count records and leak across splits.",
            "Resolve duplicates before splitting.", False, True, "high",
            f"duplicate_ids={duplicate_ids[:20]}", "dataset_integrity.py",
        ))

    # Load exports and derived datasets
    exports = {
        "json": pd.DataFrame(json.load(open(RAW_DIR / "BFCL_Qwen25_V5_2_ALL_3975_COMPLETE.json", encoding="utf-8"))),
        "jsonl": pd.read_json(RAW_DIR / "BFCL_Qwen25_V5_2_ALL_3975_COMPLETE.jsonl", lines=True),
        "parquet": pd.read_parquet(RAW_DIR / "BFCL_Qwen25_V5_2_ALL_3975_COMPLETE.parquet"),
        "xlsx": pd.read_excel(RAW_DIR / "BFCL_Qwen25_V5_2_ALL_3975_COMPLETE.xlsx", sheet_name="All_3975_Records"),
    }
    patches = pd.concat(
        [pd.read_excel(PATCH_DIR / f"BFCL_V5_2_patch_{i:02d}.xlsx", sheet_name="Records") for i in range(1, 9)],
        ignore_index=True,
    )
    exports["xlsx_patches_combined"] = patches
    derived = {
        "ast_only_candidate_calls": pd.read_csv(AST_ONLY_CSV, low_memory=False),
        "primary_candidate_calls": pd.read_csv(PRIMARY_CSV, low_memory=False),
        "relevance_rule_rows": pd.read_csv(RELEVANCE_RULE_CSV, low_memory=False),
        "pending_execution_sql": pd.read_csv(PENDING_EXEC_SQL_CSV, low_memory=False),
        "inference_errors_or_not_run": pd.read_csv(INFERENCE_ERRORS_CSV, low_memory=False),
    }

    consistency_rows: List[Dict[str, Any]] = []
    # Export comparisons
    for name, df in exports.items():
        res = compare_export(master, df)
        consistency_rows.append({
            "comparison": name,
            "master_rows": res["n_master"],
            "export_rows": res["n_export"],
            "common_ids": res["n_common_ids"],
            "missing_ids": res["missing_ids"],
            "extra_ids": res["extra_ids"],
            "duplicate_ids": res["duplicate_ids"],
            "raw_mismatch_cells": res["raw_mismatch_cells"],
            "semantic_mismatch_cells": res["semantic_mismatch_cells"],
            "max_abs_float_diff": res["max_abs_float_diff"],
            "semantic_consistent": res["consistent_semantically"],
        })
        if res["missing_ids"] or res["extra_ids"] or res["duplicate_ids"] or not res["consistent_semantically"]:
            issues.append(issue(
                f"INT-EXP-{name}", "ALL", "integrity/export",
                f"Export {name} differs from master: missing={res['missing_ids']}, extra={res['extra_ids']}, "
                f"dups={res['duplicate_ids']}, semantic_mismatches={res['semantic_mismatch_cells']}",
                "Inconsistent exports can change sample selection or labels depending on file read.",
                "Regenerate export from canonical master CSV and validate values by ID.",
                True, False, "high", f"raw mismatch cells={res['raw_mismatch_cells']}", "dataset_integrity.py",
            ))
        elif res["raw_mismatch_cells"]:
            # Representation-only difference (floats / null spellings), documented once below
            pass

    # Representation differences (not value errors, but reproducibility hazards)
    json_res = [r for r in consistency_rows if r["comparison"] == "json"][0]
    issues.append(issue(
        "INT-REP-001", "ALL", "integrity/export-representation",
        "JSON/JSONL/Parquet exports encode missing strings differently ('' or 'null') and JSON/JSONL floats are rounded to ~10 decimals.",
        "A naive reader may treat the literal string 'null' or '' as a real value; float precision loss is small (~5e-11) but visible in exact comparisons.",
        "Use the CSV/XLSX master as the canonical source and normalise null markers when reading JSON/Parquet. Re-export with explicit null and full float precision if JSON is used downstream.",
        True, False, "low",
        f"JSON raw mismatch cells={json_res['raw_mismatch_cells']}, max_abs_float_diff={json_res['max_abs_float_diff']:.2e}; semantic mismatches=0 all exports.",
        "dataset_inventory.py/dataset_integrity.py",
    ))

    # Derived subset comparisons
    for name, df in derived.items():
        disc = find_id_discrepancies(master_ids, df["id"].astype(str).tolist())
        res = compare_export(master, df) if len(df) else {
            "semantic_mismatch_cells": 0, "missing_ids": 0, "extra_ids": 0, "duplicate_ids": 0,
            "raw_mismatch_cells": 0, "max_abs_float_diff": 0.0,
        }
        consistency_rows.append({
            "comparison": f"derived:{name}",
            "master_rows": len(master),
            "export_rows": len(df),
            "common_ids": len(set(master_ids) & set(df["id"].astype(str))),
            "missing_ids": len(disc["missing_ids"]),
            "extra_ids": len(disc["extra_ids"]),
            "duplicate_ids": len(disc["duplicate_ids"]),
            "raw_mismatch_cells": res["raw_mismatch_cells"],
            "semantic_mismatch_cells": res["semantic_mismatch_cells"],
            "max_abs_float_diff": res["max_abs_float_diff"],
            "semantic_consistent": res["semantic_mismatch_cells"] == 0 and len(disc["extra_ids"]) == 0,
        })
        if disc["extra_ids"] or len(disc["duplicate_ids"]) or res["semantic_mismatch_cells"]:
            issues.append(issue(
                f"INT-DER-{name}", "ALL", "integrity/derived-subset",
                f"Derived file {name} differs from master: extra_ids={len(disc['extra_ids'])}, "
                f"dups={len(disc['duplicate_ids'])}, value mismatches={res['semantic_mismatch_cells']}",
                "Derived files are used as training inputs and must equal master rows exactly.",
                "Regenerate derived subset from master with explicit filter and verify values.",
                True, False, "high", str(disc["extra_ids"][:5]), "dataset_integrity.py",
            ))

    # Check that AST-only = AST & syntax_valid==1
    expected_ast = set(master.loc[(master["evaluation_type"] == "AST") & (master["syntax_valid"] == 1), "id"].astype(str))
    actual_ast = set(derived["ast_only_candidate_calls"]["id"].astype(str))
    ast_filter_ok = expected_ast == actual_ast

    expected_primary = set(master.loc[
        ((master["evaluation_type"] == "AST") & (master["syntax_valid"] == 1))
        | (
            (master["evaluation_type"] == "RELEVANCE")
            & (master["syntax_valid"] == 1)
            & (master["parse_complete"] == 1)
            & (master["label_correct"].notna())
        ), "id"].astype(str)
    )
    actual_primary = set(derived["primary_candidate_calls"]["id"].astype(str))
    primary_filter_ok = expected_primary == actual_primary

    if not ast_filter_ok:
        issues.append(issue(
            "INT-FILTER-AST", "ALL", "integrity/derived-subset",
            "AST-only candidate file does not exactly match AST rows with syntax_valid == 1.",
            "Undefined filter changes dataset composition.", "Regenerate with explicit documented filter.",
            True, True, "medium", f"expected={len(expected_ast)}, actual={len(actual_ast)}", "dataset_integrity.py",
        ))
    if not primary_filter_ok:
        issues.append(issue(
            "INT-FILTER-PRIMARY", "ALL", "integrity/derived-subset",
            "Primary candidate file does not exactly match inferred documented filter.",
            "Undefined filter changes dataset composition.", "Regenerate with explicit documented filter.",
            True, True, "medium", f"expected={len(expected_primary)}, actual={len(actual_primary)}", "dataset_integrity.py",
        ))

    # Prepared source comparison
    prep = pd.read_json(PREPARED_JSONL, lines=True)
    prep_disc = find_id_discrepancies(master_ids, prep["id"].astype(str).tolist())
    if prep_disc["missing_ids"] or prep_disc["extra_ids"] or prep_disc["duplicate_ids"] or len(prep) != len(master):
        issues.append(issue(
            "INT-PREP", "ALL", "integrity/prepared-source",
            "Prepared source IDs/count do not match master.",
            "The master may not represent the expected source population.",
            "Regenerate prepared source and compare by ID.", True, False, "high",
            f"prep_rows={len(prep)}, missing={len(prep_disc['missing_ids'])}, extra={len(prep_disc['extra_ids'])}",
            "dataset_integrity.py",
        ))

    # Inference progress log comparison
    progress_path = RAW_DIR / "inference_progress.jsonl"
    if progress_path.exists():
        prog = pd.read_json(progress_path, lines=True)
        prog_disc = find_id_discrepancies(master_ids, prog["id"].astype(str).tolist())
        prog_res = compare_export(master, prog)
        consistency_rows.append({
            "comparison": "inference_progress_log",
            "master_rows": len(master),
            "export_rows": len(prog),
            "common_ids": prog_res["n_common_ids"],
            "missing_ids": prog_res["missing_ids"],
            "extra_ids": prog_res["extra_ids"],
            "duplicate_ids": prog_res["duplicate_ids"],
            "raw_mismatch_cells": prog_res["raw_mismatch_cells"],
            "semantic_mismatch_cells": prog_res["semantic_mismatch_cells"],
            "max_abs_float_diff": prog_res["max_abs_float_diff"],
            "semantic_consistent": prog_res["consistent_semantically"],
        })
        if not prog_res["consistent_semantically"] or prog_disc["missing_ids"] or prog_disc["extra_ids"]:
            issues.append(issue(
                "INT-PROGRESS", "ALL", "integrity/inference-log",
                "Inference-progress log differs from final master output.",
                "The progress log is the raw inference record; mismatch reduces reproducibility.",
                "Investigate differing rows before using progress log as evidence.",
                False, True, "medium",
                f"rows={len(prog)}, semantic_mismatches={prog_res['semantic_mismatch_cells']}",
                "dataset_integrity.py",
            ))
    else:
        consistency_rows.append({
            "comparison": "inference_progress_log", "master_rows": len(master), "export_rows": 0,
            "common_ids": 0, "missing_ids": 0, "extra_ids": 0, "duplicate_ids": 0,
            "raw_mismatch_cells": 0, "semantic_mismatch_cells": 0, "max_abs_float_diff": 0.0,
            "semantic_consistent": False,
        })

    # Reported quality metrics vs actual
    qr = json.load(open(QUALITY_REPORT_JSON, encoding="utf-8"))
    rm = json.load(open(RUN_MANIFEST_JSON, encoding="utf-8"))
    checks = {
        "quality_report_master_rows_match": qr.get("master_rows") == len(master),
        "quality_report_unique_ids_match": qr.get("unique_ids") == master["id"].nunique(),
        "quality_report_eval_counts_match": qr.get("evaluation_type_counts") == master["evaluation_type"].value_counts().to_dict(),
        "quality_report_label_counts_match": qr.get("label_status_counts") == master["label_status"].value_counts().to_dict(),
        "quality_report_defined_loss_match": qr.get("defined_loss_rows") == int(master["loss"].notna().sum()),
        "quality_report_pending_exec_match": qr.get("pending_execution_rows") == int((master["label_status"] == "needs_execution_evaluator").sum()),
        "quality_report_pending_sql_match": qr.get("pending_sql_rows") == int((master["label_status"] == "needs_sql_evaluator").sum()),
        "quality_report_primary_rows_match": qr.get("primary_candidate_call_rows") == len(derived["primary_candidate_calls"]),
        "quality_report_ast_only_rows_match": qr.get("primary_ast_only_candidate_rows") == len(derived["ast_only_candidate_calls"]),
        "run_manifest_expected_total_match": rm.get("config", {}).get("expected_total") == len(master),
        "inference_errors_file_empty": len(derived["inference_errors_or_not_run"]) == 0,
        "ast_filter_exact": ast_filter_ok,
        "primary_filter_exact": primary_filter_ok,
    }
    if not all(checks.values()):
        failed = [k for k, v in checks.items() if not v]
        issues.append(issue(
            "INT-REPORT-CLAIM", "ALL", "integrity/metadata-claim",
            f"Metadata claims inconsistent with actual data: {failed}",
            "Quality report is often cited as the dataset summary and must match the data exactly.",
            "Recompute quality report from canonical master and update metadata.",
            True, False, "high", str(failed), "dataset_integrity.py",
        ))

    # Source-level audit files
    dup_audit = pd.read_csv(RAW_DIR / "source_duplicate_id_audit.csv")
    excl_audit = pd.read_csv(RAW_DIR / "source_excluded_rows_audit.csv")
    issues.append(issue(
        "SRC-001", ",".join(dup_audit["id"].astype(str).tolist()), "source/duplicate-id-collision",
        "Upstream source has one duplicate ID (live_relevance_3-3-0) with two different questions; only the first was kept.",
        "The retained record's content depends on file order; the skipped question is preserved only in the audit file. This is a source-benchmark anomaly, not an inference error.",
        "Keep the audit CSV with the repository; cite it in the paper. Consider evaluating the skipped question as an extra test item only after deciding the official BFCL convention.",
        False, True, "medium",
        "kept source line 4, skipped line 5; kept ID present in master; skipped question preserved in source_duplicate_id_audit.csv",
        "dataset_integrity.py", benchmark_category="BFCL_v3_live_relevance",
    ))
    issues.append(issue(
        "SRC-002", ",".join(excl_audit["id"].astype(str).tolist()), "source/excluded-rows",
        f"{len(excl_audit)} upstream rows were excluded because of missing ID/question/function or missing ground truth; excluded IDs are absent from master.",
        "The 3,975-row master is therefore a filtered source frame; the excluded rows must be documented rather than silently ignored. Upstream source JSON files are not in the supplied archive so exclusion logic cannot be re-run against upstream.",
        "Retain source_excluded_rows_audit.csv; cite exclusion counts and reasons in the data statement; do not re-add excluded rows without upstream verification.",
        False, True, "medium",
        f"reasons={excl_audit['reason'].value_counts().to_dict()}",
        "dataset_integrity.py",
    ))
    issues.append(issue(
        "SRC-003", "ALL", "source/upstream-reproducibility",
        "Upstream BFCL source JSON files are not supplied; only prepared_source_3975.{csv,jsonl} and the pinned revision metadata are present.",
        "The source preparation step cannot be independently re-executed from the raw BFCL repo in this workspace.",
        "Record the pinned BFCL revision f087fb14f26dd1829604c83abc0ceaec62269fd8 and verify prepared_source against a fresh checkout before publication (network/GPU not needed, just repository checkout).",
        False, True, "low",
        "run_manifest.json dataset_revision=f087fb14f26dd1829604c83abc0ceaec62269fd8; no BFCL_v3_*.json files in archive",
        "dataset_integrity.py",
    ))

    # ------------------------------------------------------------------
    # Row-level flags
    # ------------------------------------------------------------------
    flags = pd.DataFrame({"id": master_ids})
    flags["is_ast"] = (master["evaluation_type"] == "AST").to_numpy()
    flags["is_relevance"] = (master["evaluation_type"] == "RELEVANCE").to_numpy()
    flags["is_execution"] = (master["evaluation_type"] == "EXECUTION").to_numpy()
    flags["is_sql"] = (master["evaluation_type"] == "SQL").to_numpy()
    flags["in_ast_only_candidate_file"] = flags["id"].isin(actual_ast)
    flags["in_primary_candidate_file"] = flags["id"].isin(actual_primary)
    flags["in_prepared_source"] = flags["id"].isin(set(prep["id"].astype(str)))
    flags["label_defined"] = master["loss"].notna().to_numpy()
    flags["is_pending_label"] = master["label_status"].isin(["needs_execution_evaluator", "needs_sql_evaluator"]).to_numpy()
    flags.to_csv(INTERIM_DIR / "dataset_integrity_row_flags.csv", index=False)

    # Integrity report CSV (all comparisons)
    cons_df = pd.DataFrame(consistency_rows)
    cons_df.to_csv(RAW_DIR.parent.parent.parent / "results" / "dataset_integrity_report.csv", index=False)
    cons_df.to_csv(REPORTS_DIR / "dataset_integrity_report.csv", index=False)

    # Issue register
    issue_df = pd.DataFrame(issues, columns=ISSUE_COLUMNS)
    issue_df.to_csv(INTERIM_DIR / "issues_integrity.csv", index=False)
    issue_df.to_csv(PROCESSED_DIR / "dataset_integrity_audit.csv", index=False)

    # Markdown summary
    lines = [
        "# Dataset Integrity Audit",
        "",
        "Canonical master: `data/raw/BFCL_ML_Project_V5_2/BFCL_Qwen25_V5_2_ALL_3975_COMPLETE.csv`",
        "",
        "## Comparison summary",
        "",
        "| Comparison | Rows | Missing IDs | Extra IDs | Dup IDs | Raw mismatch cells | Semantic mismatch cells | Consistent |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in consistency_rows:
        lines.append(
            f"| {r['comparison']} | {r['export_rows']} | {r['missing_ids']} | {r['extra_ids']} | {r['duplicate_ids']} | "
            f"{r['raw_mismatch_cells']} | {r['semantic_mismatch_cells']} | {r['semantic_consistent']} |"
        )
    lines += [
        "",
        f"- AST-only filter exact (`AST & syntax_valid==1`): **{ast_filter_ok}** ({len(actual_ast)} rows)",
        f"- Primary candidate filter exact: **{primary_filter_ok}** ({len(actual_primary)} rows)",
        f"- Quality report claim checks: **{sum(checks.values())}/{len(checks)} passed**",
        f"- Inference progress log rows: **{len(pd.read_json(progress_path, lines=True))}**; matches master semantically: **{all(r['semantic_consistent'] for r in consistency_rows if r['comparison']=='inference_progress_log')}**",
        "",
        "## Integrity issues recorded",
        "",
        "| ID | Sample ID | Problem | Automated safe | Manual needed | Severity |",
        "|---|---|---|---|---|---|",
    ]
    for it in issues:
        lines.append(
            f"| {it['issue_id']} | {it['sample_id'][:60]} | {it['problem'][:140]} | "
            f"{it['automated_correction_safe']} | {it['manual_verification_required']} | {it['severity']} |"
        )
    lines.append("")
    (REPORTS_DIR / "dataset_integrity_report.md").write_text("\n".join(lines), encoding="utf-8")

    return {
        "n_issues": len(issues),
        "consistency_rows": consistency_rows,
        "checks": checks,
        "ast_filter_exact": ast_filter_ok,
        "primary_filter_exact": primary_filter_ok,
        "issues": issues,
    }


if __name__ == "__main__":
    res = run()
    print(f"Integrity audit complete: {res['n_issues']} issues, checks={sum(res['checks'].values())}/{len(res['checks'])} passed.")
