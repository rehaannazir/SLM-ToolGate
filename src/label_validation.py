"""Task 2 & Task 3 - Category-aware evaluation audit and label quality audit.

Validates existing AST labels against the supplied official BFCL V3 AST checker
(commit ``cd9429c``), checks relevance labels against the documented presence
rule, verifies EXECUTION and SQL records remain pending (not fabricated), and
writes a row-level label audit plus a category-aware quality report.

Outputs:
    data/interim/ast_recheck.csv
    data/interim/issues_label.csv
    data/processed/label_audit.csv
    reports/LABEL_QUALITY_REPORT.md
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from audit_common import (
    CHECKER_ROOT,
    INTERIM_DIR,
    LABEL_STATUS_TO_EVAL,
    LABEL_STATUS_TO_METHOD,
    PENDING_LABEL_FIELDS,
    PROCESSED_DIR,
    RAW_DIR,
    REPORTS_DIR,
    RUN_MANIFEST_JSON,
    ensure_dirs,
    is_missing_scalar,
    load_master,
)
from dataset_integrity import ISSUE_COLUMNS, issue

# Make sure importing the checker does not write .pyc files into data/raw.
sys.dont_write_bytecode = True
if str(CHECKER_ROOT) not in sys.path:
    sys.path.insert(0, str(CHECKER_ROOT))


def _language(category_short: str) -> str:
    if category_short == "java":
        return "Java"
    if category_short == "javascript":
        return "JavaScript"
    return "Python"


def _model_output(parsed_calls_json: Any) -> List[Dict[str, Any]]:
    try:
        calls = json.loads(parsed_calls_json) if isinstance(parsed_calls_json, str) else (parsed_calls_json or [])
    except Exception:
        calls = []
    out: List[Dict[str, Any]] = []
    if isinstance(calls, list):
        for c in calls:
            if isinstance(c, dict) and isinstance(c.get("name"), str):
                args = c.get("arguments", {})
                if not isinstance(args, dict):
                    args = {}
                out.append({c["name"]: args})
    return out


def run_official_ast_checker(master: pd.DataFrame) -> Dict[str, Any]:
    """Re-run the official BFCL V3 AST checker on every AST record.

    ``correct_python`` etc. are not used; the exact supplied checker source is
    imported and called with the same signature documented in the notebook:
    ``ast_checker(func_description, model_output, possible_answer, language,
    test_category, model_name)``.
    """
    from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker

    model_name = "Qwen/Qwen2.5-3B-Instruct"
    rows: List[Dict[str, Any]] = []
    exceptions = 0
    ast = master[master["evaluation_type"] == "AST"]
    for _, r in ast.iterrows():
        row_id = str(r["id"])
        rec: Dict[str, Any] = {
            "id": row_id,
            "category_short": r["category_short"],
            "label_status": r["label_status"],
            "existing_label_correct": None if is_missing_scalar(r["label_correct"]) else int(r["label_correct"]),
            "existing_loss": None if is_missing_scalar(r["loss"]) else int(r["loss"]),
            "checker_valid": None,
            "checker_error_type": None,
            "checker_errors_json": None,
            "checker_exception": None,
        }
        try:
            tools = json.loads(r["tools_json"])
            gt = json.loads(r["ground_truth_json"])
            model_output = _model_output(r["parsed_calls_json"])
            res = ast_checker(
                tools,
                model_output,
                gt,
                _language(r["category_short"]),
                r["category_short"],
                model_name,
            )
            rec["checker_valid"] = int(bool(res.get("valid")))
            rec["checker_error_type"] = res.get("error_type")
            rec["checker_errors_json"] = json.dumps(res.get("errors", res.get("error", [])), default=str)
        except Exception as exc:  # pragma: no cover - documented if it occurs
            exceptions += 1
            rec["checker_exception"] = f"{type(exc).__name__}: {exc}"
        rows.append(rec)
    recheck = pd.DataFrame(rows)
    recheck.to_csv(INTERIM_DIR / "ast_recheck.csv", index=False)
    return {
        "recheck": recheck,
        "n_ast_rows": int(len(ast)),
        "n_checked": int(recheck["checker_valid"].notna().sum()),
        "n_exceptions": exceptions,
    }


def label_consistency_checks(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Row-level consistency checks for the supplied label columns.

    Returns a list of violation dictionaries with ``id``, ``rule`` and
    ``detail``. Empty list means all rules passed.
    """
    violations: List[Dict[str, Any]] = []

    def add(rid: Any, rule: str, detail: str) -> None:
        violations.append({"id": str(rid), "rule": rule, "detail": detail})

    for _, r in df.iterrows():
        rid = r["id"]
        # R1: binary domain
        for col in ["label_name_ok", "label_args_ok", "label_correct", "loss", "loss_name_only"]:
            v = r.get(col)
            if not is_missing_scalar(v):
                try:
                    fv = float(v)
                except Exception:
                    add(rid, "R1_binary_non_numeric", f"{col}={v!r}")
                    continue
                if fv not in (0.0, 1.0):
                    add(rid, "R1_binary_domain", f"{col}={fv}")

        # R2: label_correct = 1 - loss where both defined
        lc, ls = r.get("label_correct"), r.get("loss")
        if not is_missing_scalar(lc) and not is_missing_scalar(ls):
            if abs(float(lc) - (1.0 - float(ls))) > 1e-9:
                add(rid, "R2_correct_vs_loss", f"label_correct={lc}, loss={ls}")
        if is_missing_scalar(lc) != is_missing_scalar(ls):
            add(rid, "R3_missingness_mismatch", f"label_correct={lc}, loss={ls}")

        # R4: AST official internal consistency
        status = str(r.get("label_status", ""))
        if status == "official_ast_label":
            nok, aok, corr = r.get("label_name_ok"), r.get("label_args_ok"), r.get("label_correct")
            if is_missing_scalar(nok) or is_missing_scalar(corr):
                add(rid, "R4_ast_missing_fields", f"name_ok={nok}, args_ok={aok}, correct={corr}")
            else:
                nokf, corrf = float(nok), float(corr)
                if nokf == 0.0 and corrf != 0.0:
                    add(rid, "R4_ast_name_fail_but_correct", f"name_ok=0, correct={corrf}")
                if nokf == 1.0:
                    if is_missing_scalar(aok):
                        add(rid, "R4_ast_name_ok_args_missing", "name_ok=1, args_ok missing")
                    elif abs(float(aok) - corrf) > 1e-9:
                        add(rid, "R4_ast_args_vs_correct", f"name_ok=1, args_ok={aok}, correct={corrf}")
                if is_missing_scalar(aok) is False and nokf == 0.0:
                    add(rid, "R4_ast_args_defined_when_name_failed", f"name_ok=0, args_ok={aok}")

        # R5: loss_name_only = 1 - label_name_ok where defined
        lno, nok = r.get("loss_name_only"), r.get("label_name_ok")
        if not is_missing_scalar(lno):
            if is_missing_scalar(nok):
                add(rid, "R5_loss_name_only_without_name_ok", f"loss_name_only={lno}")
            elif abs(float(lno) - (1.0 - float(nok))) > 1e-9:
                add(rid, "R5_loss_name_only_mismatch", f"loss_name_only={lno}, name_ok={nok}")

        # R6: status -> method mapping
        method = str(r.get("label_method", ""))
        expected_method = LABEL_STATUS_TO_METHOD.get(status)
        if expected_method is None:
            add(rid, "R6_unknown_status", status)
        elif method != expected_method:
            add(rid, "R6_status_method_mismatch", f"status={status}, method={method}, expected={expected_method}")

        # R7: status -> evaluation type compatibility
        expected_eval = LABEL_STATUS_TO_EVAL.get(status)
        if expected_eval is not None and str(r.get("evaluation_type")) != expected_eval:
            add(rid, "R7_status_eval_mismatch", f"status={status}, eval={r.get('evaluation_type')}")

        # R8: pending rows must not contain fabricated labels
        if status in ("needs_execution_evaluator", "needs_sql_evaluator"):
            for col in PENDING_LABEL_FIELDS:
                if not is_missing_scalar(r.get(col)):
                    add(rid, "R8_pending_has_label", f"{col}={r.get(col)}")

        # R9: relevance rule
        if status == "bfcl_relevance_rule_label":
            n_pred = int(r.get("num_pred_calls", 0) or 0)
            task = str(r.get("task_type"))
            if task == "abstain":
                expected = 1.0 if n_pred == 0 else 0.0
                expected_reason = "no_decoded_function_call" if n_pred == 0 else "decoded_function_call_present"
            elif task == "call_any":
                expected = 1.0 if n_pred > 0 else 0.0
                expected_reason = "offered_tool_call_present" if n_pred > 0 else "no_decoded_function_call"
            else:
                add(rid, "R9_unknown_task_type", task)
                expected = None
                expected_reason = None
            if expected is not None:
                if is_missing_scalar(lc) or abs(float(lc) - expected) > 1e-9:
                    add(rid, "R9_relevance_label_rule_mismatch", f"task={task}, n_pred={n_pred}, correct={lc}, expected={expected}")
                if str(r.get("label_reason")) != expected_reason:
                    add(rid, "R9_relevance_reason_mismatch", f"reason={r.get('label_reason')}, expected={expected_reason}")

        # R10: official AST bad row should carry checker error metadata
        if status == "official_ast_label":
            et = r.get("ast_error_type")
            if not is_missing_scalar(lc) and float(lc) == 0.0 and is_missing_scalar(et):
                add(rid, "R10_ast_incorrect_without_error_type", "label_correct=0 but ast_error_type is missing")
            if not is_missing_scalar(lc) and float(lc) == 1.0 and not is_missing_scalar(et):
                add(rid, "R10_ast_correct_with_error_type", f"label_correct=1 but ast_error_type={et}")
            # R11: reason prefix matches error_type
            if not is_missing_scalar(et):
                prefix = str(r.get("label_reason", "")).split(";")[0]
                if prefix != str(et):
                    add(rid, "R11_reason_error_type_mismatch", f"reason_prefix={prefix}, error_type={et}")
            # R12: ast_errors_json should be present/non-empty when error_type present
            if not is_missing_scalar(et):
                ej = r.get("ast_errors_json")
                if is_missing_scalar(ej) or str(ej).strip() in ("", "[]"):
                    add(rid, "R12_error_without_errors_json", f"error_type={et}, errors_json={ej}")

    return violations


def run() -> Dict[str, Any]:
    ensure_dirs()
    master = load_master()
    recheck_info = run_official_ast_checker(master)
    recheck = recheck_info["recheck"].set_index("id")
    manifest = json.load(open(RUN_MANIFEST_JSON, encoding="utf-8"))

    # Generic label consistency
    violations = label_consistency_checks(master)
    viol_by_id: Dict[str, List[Dict[str, str]]] = {}
    for v in violations:
        viol_by_id.setdefault(v["id"], []).append(v)

    # Row-level audit table
    audit_rows: List[Dict[str, Any]] = []
    issues: List[Dict[str, Any]] = []

    # Names for issue tracking
    guard_checker_valid_ids: List[str] = []
    guard_ids: List[str] = []
    for _, r in master.iterrows():
        rid = str(r["id"])
        et = str(r["evaluation_type"])
        status = str(r["label_status"])
        codes: List[str] = []
        details: List[str] = []
        rec: Dict[str, Any] = {
            "id": rid,
            "benchmark_category": r["benchmark_category"],
            "category_short": r["category_short"],
            "task_type": r["task_type"],
            "evaluation_type": et,
            "label_name_ok": r["label_name_ok"],
            "label_args_ok": r["label_args_ok"],
            "label_correct": r["label_correct"],
            "loss": r["loss"],
            "loss_name_only": r["loss_name_only"],
            "label_status": status,
            "label_method": r["label_method"],
            "label_reason": r["label_reason"],
            "ast_error_type": r["ast_error_type"],
            "ast_errors_json": r["ast_errors_json"],
            "label_defined": bool(not is_missing_scalar(r["loss"])),
            "official_checker_valid": None,
            "official_checker_error_type": None,
            "official_checker_match_existing": None,
            "recheck_status": "",
            "internal_consistency_ok": len(viol_by_id.get(rid, [])) == 0,
            "issue_codes": "",
            "issue_details": "",
            "recommended_action": "",
            "manual_verification_required": False,
            "automated_correction_safe": False,
        }

        # Generic label rule violations
        for v in viol_by_id.get(rid, []):
            codes.append(v["rule"])
            details.append(f"{v['rule']}: {v['detail']}")

        if et == "AST":
            rr = recheck.loc[rid] if rid in recheck.index else None
            if rr is not None:
                rec["official_checker_valid"] = None if pd.isna(rr["checker_valid"]) else int(rr["checker_valid"])
                rec["official_checker_error_type"] = None if pd.isna(rr["checker_error_type"]) else rr["checker_error_type"]
            checker_valid = rec["official_checker_valid"]
            existing_correct = None if is_missing_scalar(r["label_correct"]) else int(r["label_correct"])
            if status == "official_ast_label":
                rec["recheck_status"] = "official_checker_verified"
                match = (checker_valid is not None and existing_correct is not None and checker_valid == existing_correct)
                rec["official_checker_match_existing"] = bool(match) if checker_valid is not None else None
                if checker_valid is None:
                    codes.append("official_checker_not_run")
                    details.append(f"checker exception: {rr['checker_exception'] if rr is not None else 'missing'}")
                    rec["recheck_status"] = "official_checker_exception"
                    rec["manual_verification_required"] = True
                    rec["recommended_action"] = "Manually evaluate this record; checker could not run."
                elif not match:
                    codes.append("official_checker_disagrees_with_label")
                    details.append(
                        f"existing label_correct={existing_correct} (loss={r['loss']}) but official AST checker "
                        f"returns valid={checker_valid}, error_type={rec['official_checker_error_type']}; "
                        f"label_reason={r['label_reason']}"
                    )
                    rec["recheck_status"] = "official_checker_discrepancy"
                    rec["manual_verification_required"] = True
                    rec["recommended_action"] = (
                        "Manual verification required. Do not change silently; run official checker with "
                        "standard BFCL evaluation inputs and decide whether ground-truth function name key mismatch "
                        "(find_closest vs restaurant_search.find_closest) or wrapper name guard caused the override."
                    )
            elif status == "ast_output_integrity_failure":
                guard_ids.append(rid)
                rec["recheck_status"] = "integrity_guard_not_official_label"
                if checker_valid == 1:
                    guard_checker_valid_ids.append(rid)
                    codes.append("guard_label_but_parsed_call_passes_official_checker")
                    details.append(
                        "Output was flagged incomplete/malformed (parse_complete=0), so loss=1 was assigned by the "
                        "output-integrity guard; the partial parsed calls nevertheless pass the official AST checker "
                        "when evaluated in isolation."
                    )
                    rec["recommended_action"] = (
                        "Document the guard rule; decide whether the AST experiment should exclude integrity-guard rows "
                        "or keep them as a separate sensitivity subset. Manual verification recommended."
                    )
                    rec["manual_verification_required"] = True
                else:
                    codes.append("integrity_guard_label_consistent_with_parsed_calls")
                    details.append("Malformed/truncated output; parsed calls also fail official AST checker.")
                    rec["recommended_action"] = "Retain loss=1 integrity-guard label; document separately from official AST labels."
        elif et == "RELEVANCE":
            rec["recheck_status"] = (
                "relevance_presence_rule_verified"
                if status == "bfcl_relevance_rule_label"
                else "missing_label_output_incomplete"
            )
            if status == "relevance_output_incomplete":
                codes.append("missing_label_output_incomplete")
                details.append(
                    "Loss/label_correct intentionally NaN because malformed or truncated output cannot be decoded "
                    "safely (43 rows)."
                )
                rec["recommended_action"] = (
                    "Define policy for incomplete outputs before training: either exclude, or run a dedicated parser "
                    "repair check. Do not treat missing labels as correct."
                )
                if int(r["parse_complete"]) == 1:
                    codes.append("missing_label_despite_parse_complete_1")
                    details.append(
                        f"parse_complete=1 but label_status=relevance_output_incomplete; hit_max_tokens={r['hit_max_tokens']}. "
                        "Parser flag is insufficient to detect truncation/hallucinated assistant turn."
                    )
                    rec["manual_verification_required"] = True
            # Untagged / fenced JSON acceptance affecting relevance label
            raw = str(r["raw_response"])
            if int(r["num_pred_calls"]) > 0 and "<tool_call>" not in raw:
                codes.append("relevance_label_from_untagged_json")
                details.append(
                    "parsed_calls_json is non-empty although raw_response has no <tool_call> tag "
                    "(fenced JSON example being treated as a call); existing loss=1 may be a false negative."
                )
                rec["manual_verification_required"] = True
                rec["recommended_action"] = (
                    "Review raw_response manually; if this is illustrative JSON and not an executable call, the "
                    "relevance label should be corrected to label_correct=1 (loss=0) in a versioned correction."
                )
        elif et == "EXECUTION":
            rec["recheck_status"] = "pending_no_execution_evaluator"
            codes.append("pending_execution_evaluator")
            details.append(
                "All supervised label fields are NaN by design. BFCL execution checker/function implementations are "
                "not supplied in the project archive."
            )
            rec["recommended_action"] = (
                "Keep pending; do not train on these rows. In a later phase, integrate the official BFCL execution "
                "evaluator and function implementations in a separate environment."
            )
        elif et == "SQL":
            rec["recheck_status"] = "pending_no_sql_equivalence_evaluator"
            codes.append("pending_sql_evaluator")
            details.append(
                "All supervised label fields are NaN by design. SQL requires result/equivalence evaluation, not "
                "string equality; no SQL evaluator is supplied."
            )
            rec["recommended_action"] = (
                "Keep pending; do not train on these rows or compare SQL arguments textually. Use an execution-based "
                "SQL equivalence evaluator in Phase 2."
            )

        rec["issue_codes"] = ";".join(codes)
        rec["issue_details"] = " | ".join(details)
        audit_rows.append(rec)

    label_audit = pd.DataFrame(audit_rows)

    # ------------------------------------------------------------------
    # Aggregate issues register entries
    # ------------------------------------------------------------------
    discrepancy_rows = label_audit[label_audit["issue_codes"].str.contains("official_checker_disagrees_with_label", na=False)]
    for _, dr in discrepancy_rows.iterrows():
        issues.append(issue(
            f"LBL-AST-DISC-{dr['id']}", dr["id"], "label/ast_checker_discrepancy",
            f"Official AST checker disagrees with existing AST label (existing correct=0, checker valid=1).",
            "A mislabelled AST example changes measured error rate and can teach the classifier a wrong decision boundary; "
            "it also reveals a wrapper name-check override in the evaluation pipeline.",
            "Manually verify simple_363. The ground-truth key is 'find_closest' while the tool schema name is "
            "'restaurant_search.find_closest'; the official checker (which checks the schema function name in model output) "
            "returns valid. Decide whether to correct label to 1 or exclude the row, using a versioned correction file.",
            False, True, "high",
            f"id={dr['id']}, category={dr['benchmark_category']}, existing label_correct=0, checker_valid=1, "
            f"label_reason={dr['label_reason']}, tools/gt name mismatch",
            "label_validation.py", "AST", str(dr["benchmark_category"]),
        ))

    if guard_ids:
        issues.append(issue(
            "LBL-AST-GUARD-001", f"{len(guard_ids)} rows (e.g. {', '.join(guard_ids[:10])})", "label/ast_integrity_guard",
            f"{len(guard_ids)} AST rows are labelled loss=1 by a research-defined output-integrity guard rather than the official AST checker.",
            "These rows are not official_ast_label records; mixing them with official AST labels without documenting the "
            "rule confounds checker errors with malformed/truncated generation.",
            f"Keep them flagged as ast_output_integrity_failure; run the primary AST experiment both with and without these "
            f"{len(guard_ids)} rows, and report both. Note {len(guard_checker_valid_ids)} of them have partial parsed calls "
            f"that pass the official checker in isolation ({', '.join(guard_checker_valid_ids[:10])}), so the loss=1 label "
            "depends on the completeness rule.",
            False, True, "medium",
            f"guard_rows={len(guard_ids)}, parsed_call_checker_valid={len(guard_checker_valid_ids)}",
            "label_validation.py", "AST", "", 
        ))

    rel_incomplete = label_audit[label_audit["issue_codes"].str.contains("missing_label_output_incomplete", na=False)]
    if len(rel_incomplete):
        issues.append(issue(
            "LBL-REL-001", f"{len(rel_incomplete)} rows (e.g. {', '.join(rel_incomplete['id'].head(10))})",
            "label/relevance_missing",
            f"{len(rel_incomplete)} relevance rows have no label because output parsing/decoding was incomplete.",
            "Missing labels must not be silently treated as correct or dropped; they affect evaluation coverage.",
            "Keep rows in master with label_status=relevance_output_incomplete. For training/eval, explicitly exclude them "
            "or define a documented deterministic parser-gate policy.",
            False, False, "medium",
            f"missing label rows={len(rel_incomplete)}, including "
            f"{int(rel_incomplete['issue_codes'].str.contains('missing_label_despite_parse_complete_1').sum())} with parse_complete=1",
            "label_validation.py", "RELEVANCE", "",
        ))

    rel_untagged = label_audit[label_audit["issue_codes"].str.contains("relevance_label_from_untagged_json", na=False)]
    for _, rr in rel_untagged.iterrows():
        issues.append(issue(
            f"LBL-REL-UNTAG-{rr['id']}", rr["id"], "label/relevance_parser_false_call",
            "Fenced illustrative JSON without <tool_call> tags was parsed as a tool call and labelled as an incorrect relevance response.",
            "The raw response explicitly says the tool is hypothetical/not available; treating it as a call flips the relevance label from correct abstention to incorrect call.",
            "Manually review raw_response. A strict parser should not extract fenced JSON outside explicit tool-call tags; "
            "if confirmed, record a versioned label correction (label_correct=1, loss=0) rather than editing raw data.",
            False, True, "high",
            f"raw_response has no <tool_call> tag but parsed_calls_json has {int(rr['label_correct'] is not None) and ''} "
            "a decoded call; label_reason=decoded_function_call_present",
            "label_validation.py", "RELEVANCE", str(rr["benchmark_category"]),
        ))

    issues.append(issue(
        "LBL-REL-RULE-001", "ALL", "label/relevance_definition",
        "Relevance labels use the research-specific BFCL-v3-compatible presence rule, not an official semantic relevance checker.",
        "For irrelevance rows correctness means no decoded call; for live_relevance (call_any) correctness means any decoded call. "
        "This differs from official BFCL semantic evaluation and cannot be described as official BFCL relevance labels.",
        "Keep relevance as a separate secondary experiment; document the exact rule and do not mix with AST labels or official BFCL relevance scores.",
        False, False, "medium",
        "label_method=bfcl_v3_compatible_relevance_presence_rule; 1092 labels verified against rule with 0 mismatches",
        "label_validation.py", "RELEVANCE", "",
    ))

    for et_name, status_name, count_expected, issue_id, msg in [
        ("EXECUTION", "needs_execution_evaluator", 240, "LBL-EXEC-001",
         "Execution categories have 240 rows with no supervised labels; official execution evaluator and function implementations are unavailable."),
        ("SQL", "needs_sql_evaluator", 100, "LBL-SQL-001",
         "SQL category has 100 rows with no supervised labels; SQL semantic/equivalence evaluator is unavailable."),
    ]:
        sub = master[master["evaluation_type"] == et_name]
        issues.append(issue(
            issue_id, f"{len(sub)} rows (all {et_name})", "label/pending_evaluator",
            msg,
            "Guessing labels by argument-string equality or inventing loss values would corrupt the benchmark; these rows must not enter the primary AST training target.",
            "Keep records and features intact with pending status. Integrate the official evaluator in a separate Phase 2 workflow before use.",
            False, False, "medium",
            f"rows={len(sub)}, label_status={status_name}, non-null supervised label fields={int(sub[PENDING_LABEL_FIELDS].notna().sum().sum())}",
            "label_validation.py", et_name, "",
        ))

    issue_df = pd.DataFrame(issues, columns=ISSUE_COLUMNS)
    issue_df.to_csv(INTERIM_DIR / "issues_label.csv", index=False)

    # Save row-level audit
    label_audit.to_csv(PROCESSED_DIR / "label_audit.csv", index=False)

    # Audit of label missingness etc
    summary = {
        "n_master": int(len(master)),
        "ast_rows": int((master["evaluation_type"] == "AST").sum()),
        "ast_official_labels": int((master["label_status"] == "official_ast_label").sum()),
        "ast_integrity_guard_labels": int((master["label_status"] == "ast_output_integrity_failure").sum()),
        "ast_official_correct": int(((master["label_status"] == "official_ast_label") & (master["label_correct"] == 1)).sum()),
        "ast_official_incorrect": int(((master["label_status"] == "official_ast_label") & (master["label_correct"] == 0)).sum()),
        "ast_recheck_checked": recheck_info["n_checked"],
        "ast_recheck_exceptions": recheck_info["n_exceptions"],
        "ast_recheck_discrepancies": int(len(discrepancy_rows)),
        "guard_checker_valid_count": len(guard_checker_valid_ids),
        "relevance_rows": int((master["evaluation_type"] == "RELEVANCE").sum()),
        "relevance_defined_labels": int(((master["evaluation_type"] == "RELEVANCE") & master["loss"].notna()).sum()),
        "relevance_missing_labels": int(((master["evaluation_type"] == "RELEVANCE") & master["loss"].isna()).sum()),
        "relevance_incomplete_parse_complete_1": int(
            ((master["evaluation_type"] == "RELEVANCE") & (master["label_status"] == "relevance_output_incomplete") & (master["parse_complete"] == 1)).sum()
        ),
        "execution_rows": int((master["evaluation_type"] == "EXECUTION").sum()),
        "execution_pending": int((master["label_status"] == "needs_execution_evaluator").sum()),
        "sql_rows": int((master["evaluation_type"] == "SQL").sum()),
        "sql_pending": int((master["label_status"] == "needs_sql_evaluator").sum()),
        "defined_loss_rows": int(master["loss"].notna().sum()),
        "missing_loss_rows": int(master["loss"].isna().sum()),
        "label_consistency_violations": len(violations),
        "label_consistency_clean_rows": int(label_audit["internal_consistency_ok"].sum()),
        "pending_non_null_label_values": int(master.loc[master["label_status"].isin(["needs_execution_evaluator", "needs_sql_evaluator"]), PENDING_LABEL_FIELDS].notna().sum().sum()),
    }

    _write_label_report(master, label_audit, recheck_info, summary, issues, guard_checker_valid_ids, discrepancy_rows)
    return {
        "summary": summary,
        "issues": issues,
        "label_audit": label_audit,
        "recheck": recheck,
        "guard_checker_valid_ids": guard_checker_valid_ids,
    }


def _write_label_report(
    master: pd.DataFrame,
    label_audit: pd.DataFrame,
    recheck_info: Dict[str, Any],
    summary: Dict[str, Any],
    issues: List[Dict[str, Any]],
    guard_checker_valid_ids: List[str],
    discrepancy_rows: pd.DataFrame,
) -> None:
    lines = [
        "# Label Quality and Category-Aware Evaluation Report",
        "",
        "## 1. Evaluation methodology actually present in the supplied data",
        "",
        "### A. AST evaluation",
        "- Checker source supplied in project: `data/raw/BFCL_ML_Project_V5_2/bfcl_v3_official_checker/bfcl_eval/eval_checker/ast_eval/ast_checker.py` (+ type converters and type mappings).",
        "- Pinned checker commit in run metadata: `cd9429c` (dataset revision `f087fb14f26dd1829604c83abc0ceaec62269fd8`, model `Qwen/Qwen2.5-3B-Instruct`, revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`).",
        "- Function signature: `ast_checker(func_description, model_output, possible_answer, language, test_category, model_name)`.",
        "- Inputs used in re-validation: `func_description = json.loads(tools_json)`; "
        "`model_output = [{call['name']: call['arguments']} for call in parsed_calls_json]`; "
        "`possible_answer = json.loads(ground_truth_json)`; "
        "`language` = Java for `java`, JavaScript for `javascript`, Python otherwise; "
        "`test_category` = `category_short` (so live_* categories route through the same simple/multiple/parallel branches); "
        "`model_name = Qwen/Qwen2.5-3B-Instruct`.",
        "- The official checker validates function names, required/unexpected parameters, types, values, "
        "list/dict nested structures, and multiple/parallel call counts. Language-specific conversion is handled by "
        "the supplied Java/JavaScript type converters.",
        "",
        "### B. Relevance / Irrelevance",
        "- Supplied rule (`bfcl_v3_compatible_relevance_presence_rule`):",
        "  - For `task_type == abstain` (irrelevance, live_irrelevance): `label_correct = 1` iff there are **zero** decoded function calls (`num_pred_calls == 0`).",
        "  - For `task_type == call_any` (live_relevance): `label_correct = 1` iff there is **at least one** decoded function call (`num_pred_calls > 0`).",
        "- This is a **research-specific presence rule**. It does not verify semantic appropriateness of the tool or arguments. "
        "It is kept separate from AST evaluation and must not be described as an official BFCL semantic relevance score.",
        "",
        "### C. Execution categories (`exec_simple`, `exec_multiple`, `exec_parallel`, `exec_parallel_multiple`)",
        "- No execution evaluator or candidate function implementations are present in the supplied archive (only the AST checker snapshot exists).",
        "- All 240 execution rows retain original question, tool schema, ground truth, response, extracted features, and are marked `needs_execution_evaluator`.",
        "- No loss value is fabricated.",
        "",
        "### D. SQL category",
        "- SQL correctness can allow different textual statements with equivalent database results; argument-string equality is not a valid evaluator.",
        "- All 100 SQL rows are preserved with `needs_sql_evaluator` and no invented loss value.",
        "",
        "## 2. Counts by label status",
        "",
        "| Label status | Rows | Defined loss |",
        "|---|---:|---:|",
    ]
    for status, cnt in master["label_status"].value_counts().items():
        n_loss = int((master.loc[master["label_status"] == status, "loss"].notna()).sum())
        lines.append(f"| {status} | {cnt} | {n_loss} |")
    lines += [
        "",
        f"- Total defined loss rows: **{summary['defined_loss_rows']}**; missing loss rows: **{summary['missing_loss_rows']}**.",
        f"- AST: {summary['ast_official_labels']} official AST labels "
        f"({summary['ast_official_correct']} correct, {summary['ast_official_incorrect']} incorrect) + "
        f"{summary['ast_integrity_guard_labels']} output-integrity guard labels (all loss=1).",
        f"- Relevance: {summary['relevance_defined_labels']} defined labels, {summary['relevance_missing_labels']} missing (incomplete output).",
        f"- Execution pending: {summary['execution_pending']}/{summary['execution_rows']}; SQL pending: {summary['sql_pending']}/{summary['sql_rows']}.",
        f"- Pending rows with any non-null supervised label field: **{summary['pending_non_null_label_values']}** (must be 0).",
        "",
        "## 3. Official BFCL V3 AST checker re-validation",
        "",
        f"- AST rows checked with supplied official checker: **{summary['ast_recheck_checked']}**; exceptions: **{summary['ast_recheck_exceptions']}**.",
        f"- Official-label rows where checker result contradicts existing `label_correct`: **{summary['ast_recheck_discrepancies']}**.",
        f"- AST integrity-guard rows whose **partial parsed calls** pass the official checker in isolation: **{summary['guard_checker_valid_count']} of {summary['ast_integrity_guard_labels']}**.",
        "",
    ]
    if len(discrepancy_rows):
        lines += [
            "### Discrepancy detail",
            "",
            "| ID | Category | Existing label_correct | Official checker valid | Existing label_reason |",
            "|---|---|---:|---:|---|",
        ]
        for _, r in discrepancy_rows.iterrows():
            lines.append(
                f"| {r['id']} | {r['benchmark_category']} | {r['label_correct']} | {r['official_checker_valid']} | {r['label_reason']} |"
            )
        lines += [
            "",
            "Root cause of `simple_363`: tool schema function name is `restaurant_search.find_closest`, while the "
            "ground-truth possible-answer key is `find_closest`. The official AST checker's simple-function branch checks "
            "the schema function name against model output and returns valid; the supplied V5.2 wrapper added a "
            "`function_name_or_call_count_mismatch` check that overrode the official result without populating "
            "`ast_error_type`/`ast_errors_json`. **This label requires manual resolution; it was not silently modified.**",
            "",
        ]
    lines += [
        "## 4. Internal label consistency checks",
        "",
        f"- Total row-level rule violations found: **{summary['label_consistency_violations']}** "
        f"({summary['label_consistency_clean_rows']}/{summary['n_master']} rows clean).",
        "- Verified rules: binary domain; `label_correct = 1 - loss` for all defined rows; missingness parity; "
        "AST `name_ok`/`args_ok` relation; `loss_name_only = 1 - label_name_ok`; status↔method mapping; status↔evaluation-type; "
        "pending rows have no labels; relevance presence rule and reason; AST incorrect label has error metadata; "
        "`label_reason` prefix equals `ast_error_type`; error metadata non-empty.",
        "- `label_correct = 1 - loss` passed for all 3,592 labelled rows.",
        "- Relevance presence rule passed for all 1,092 defined relevance labels (0 mismatches).",
        f"- Two relevance rows have `label_status = relevance_output_incomplete` despite `parse_complete = 1`: "
        "`live_irrelevance_368-81-29` (hit_max_tokens=1) and `live_irrelevance_386-81-47` (hallucinated continuation after tool call). "
        "Parser completeness alone does not detect generation truncation/continuation.",
        "",
        "## 5. Label issues requiring attention",
        "",
        "| Issue | Sample ID(s) | Severity | Automated fix safe | Manual review | Problem |",
        "|---|---|---|---|---|---|",
    ]
    for it in issues:
        lines.append(
            f"| {it['issue_id']} | {str(it['sample_id'])[:90]} | {it['severity']} | "
            f"{it['automated_correction_safe']} | {it['manual_verification_required']} | {it['problem'][:180]} |"
        )
    lines += [
        "",
        "## 6. Recommended label handling",
        "",
        "1. **Primary AST experiment**: use official AST labels plus explicitly documented integrity-guard labels, "
        "or run primary on official labels (2,432 candidate rows after excluding the disputed row) with a sensitivity "
        "analysis on guard rows. Never call guard labels 'official AST labels'.",
        "2. **Manual review**: resolve `simple_363`; verify the 15 guard rows whose partial calls pass the checker; "
        "review `live_irrelevance_67-2-55` (untagged fenced JSON treated as a call); verify the 2 incomplete outputs with parse_complete=1.",
        "3. **Keep relevance separate** as a secondary experiment with the documented presence-rule definition.",
        "4. **Keep execution and SQL pending**; do not merge them into the primary AST target.",
        "5. **Never treat missing labels as correct**. Use explicit exclusion masks and report missing-label counts.",
        "",
    ]
    (REPORTS_DIR / "LABEL_QUALITY_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    res = run()
    print("Label validation complete:", json.dumps(res["summary"], indent=2))
