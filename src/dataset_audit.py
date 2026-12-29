"""Task 10 - Consolidated dataset audit orchestrator (Phase 1 only).

Runs every audit stage in order, builds the leakage-safe AST candidate table and
crosswalk, assembles the issue register, produces the Excel quality summary,
Markdown reports, NEXT_STEPS and SHA-256 manifest, and executes the pytest suite
by default (no model training, no label fabrication, no original file edits).

Run:
    py -3.13 src/dataset_audit.py            # full audit + pytest + manifest
    py -3.13 src/dataset_audit.py --skip-tests

Outputs (in addition to stage outputs):
    data/processed/primary_ast_dataset_candidate.csv
    data/processed/primary_ast_dataset_candidate_crosswalk.csv
    data/processed/primary_ast_dataset_candidate_manifest.json
    results/dataset_quality_summary.xlsx
    results/dataset_audit_manifest.json
    results/issue_register.csv
    results/pytest_results.txt (when tests run)
    reports/DATASET_AUDIT_REPORT.md
    reports/NEXT_STEPS.md
    reports/figures/*.png
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from audit_common import (
    FEATURE_COLUMNS,
    FIGURES_DIR,
    FORBIDDEN_FEATURE_COLUMNS,
    INTERIM_DIR,
    MASTER_CSV,
    PARSER_INTEGRITY_FEATURES,
    PROCESSED_DIR,
    RAW_DIR,
    REDUCED_FEATURE_COLUMNS,
    REPORTS_DIR,
    RESULTS_DIR,
    ROOT as PROJECT_ROOT,
    ensure_dirs,
    load_master,
    sha256_file,
    validate_feature_target_separation,
    write_json,
)
from dataset_integrity import ISSUE_COLUMNS

STATUS = "B CONDITIONALLY READY — SPECIFIC CORRECTIONS REQUIRED"

CANDIDATE_CSV = PROCESSED_DIR / "primary_ast_dataset_candidate.csv"
CANDIDATE_CROSSWALK = PROCESSED_DIR / "primary_ast_dataset_candidate_crosswalk.csv"
CANDIDATE_MANIFEST = PROCESSED_DIR / "primary_ast_dataset_candidate_manifest.json"
SUMMARY_XLSX = RESULTS_DIR / "dataset_quality_summary.xlsx"
AUDIT_MANIFEST = RESULTS_DIR / "dataset_audit_manifest.json"
ISSUE_REGISTER = RESULTS_DIR / "issue_register.csv"
ISSUE_REGISTER_MIRROR = PROCESSED_DIR / "issue_register.csv"
PYTEST_RESULTS_TXT = RESULTS_DIR / "pytest_results.txt"
REPORT_PATH = REPORTS_DIR / "DATASET_AUDIT_REPORT.md"
NEXT_STEPS_PATH = REPORTS_DIR / "NEXT_STEPS.md"

CANDIDATE_METADATA_COLUMNS = [
    "category_short",
    "group_id",
    "group_id_exact",
    "group_id_near_0.9",
    "group_size_exact",
    "group_size_near_0.9",
]
CANDIDATE_COLUMNS = FEATURE_COLUMNS + ["y_loss"] + CANDIDATE_METADATA_COLUMNS

STAGES: List[Tuple[str, str]] = [
    ("inventory", "dataset_inventory"),
    ("integrity", "dataset_integrity"),
    ("label_validation", "label_validation"),
    ("parser_audit", "parser_audit"),
    ("feature_audit", "feature_audit"),
    ("leakage_audit", "leakage_audit"),
    ("manual_sampling", "manual_sampling"),
]


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except Exception:
        return str(path)


def _hash_if_exists(path: Path) -> str | None:
    return sha256_file(path) if path.exists() else None


# ---------------------------------------------------------------------------
# Stage execution
# ---------------------------------------------------------------------------
def run_stages() -> List[Dict[str, Any]]:
    """Run every audit module in the required order.

    Modules are imported and executed directly, so the whole pipeline is
    reproducible with one command. Original data are only read.
    """
    ensure_dirs()
    stage_log: List[Dict[str, Any]] = []
    for name, module_name in STAGES:
        t0 = time.perf_counter()
        print(f"[audit] running {name} ({module_name}) ...", flush=True)
        module = importlib.import_module(module_name)
        module.run()
        elapsed = time.perf_counter() - t0
        stage_log.append({"stage": name, "module": module_name, "status": "ok", "seconds": round(elapsed, 3)})
        print(f"[audit] {name} done in {elapsed:.1f}s", flush=True)
    return stage_log


# ---------------------------------------------------------------------------
# Candidate dataset + crosswalk
# ---------------------------------------------------------------------------
def build_candidate(master: pd.DataFrame) -> Dict[str, Any]:
    """Build the primary AST dataset candidate (no IDs/labels/raw text as X).

    Filter: evaluation_type == 'AST' AND syntax_valid == 1 (n=2,465).
    Columns: 23 supplied numeric features + y_loss + metadata columns used only
    for grouping/stratification (category_short, group ids and group sizes).
    A separate crosswalk maps row order back to master IDs for traceability.
    """
    ast = master[(master["evaluation_type"] == "AST") & (master["syntax_valid"] == 1)].copy()
    ast = ast.reset_index(drop=True)
    if len(ast) != 2465:
        raise AssertionError(f"Expected 2,465 AST candidate rows, got {len(ast)}")
    if ast["loss"].isna().any():
        raise AssertionError("AST candidate rows must all have defined loss")

    groups_path = INTERIM_DIR / "ast_candidate_group_assignments.csv"
    if not groups_path.exists():
        raise FileNotFoundError(f"Missing group assignments: {groups_path}")
    groups = pd.read_csv(groups_path, dtype={"id": str})
    if len(groups) != len(ast) or set(groups["id"]) != set(ast["id"].astype(str)):
        raise AssertionError("AST candidate group assignments do not match candidate rows")
    groups = groups.set_index("id")
    for col in ["qnorm_hash", "group_id", "group_id_exact", "group_id_near_0.9", "group_size_exact", "group_size_near_0.9"]:
        if col not in groups.columns:
            raise AssertionError(f"Missing column {col} in group assignments")
    ast["qnorm_hash"] = ast["id"].astype(str).map(groups["qnorm_hash"])
    ast["group_id"] = ast["id"].astype(str).map(groups["group_id"])
    ast["group_id_exact"] = ast["id"].astype(str).map(groups["group_id_exact"])
    ast["group_id_near_0.9"] = ast["id"].astype(str).map(groups["group_id_near_0.9"])
    ast["group_size_exact"] = ast["id"].astype(str).map(groups["group_size_exact"]).astype(int)
    ast["group_size_near_0.9"] = ast["id"].astype(str).map(groups["group_size_near_0.9"]).astype(int)

    cand = pd.DataFrame(index=ast.index)
    for col in FEATURE_COLUMNS:
        cand[col] = pd.to_numeric(ast[col], errors="coerce")
    cand["y_loss"] = ast["loss"].astype(int)
    cand["category_short"] = ast["category_short"].astype(str)
    cand["group_id"] = ast["group_id"].astype(str)
    cand["group_id_exact"] = ast["group_id_exact"].astype(str)
    cand["group_id_near_0.9"] = ast["group_id_near_0.9"].astype(str)
    cand["group_size_exact"] = ast["group_size_exact"].astype(int)
    cand["group_size_near_0.9"] = ast["group_size_near_0.9"].astype(int)
    cand = cand[CANDIDATE_COLUMNS].reset_index(drop=True)

    # Hard separation checks before writing.
    forbidden_except_metadata = set(FORBIDDEN_FEATURE_COLUMNS) - {"category_short"}
    unexpected = set(cand.columns) & forbidden_except_metadata
    if unexpected:
        raise AssertionError(f"Forbidden columns present in candidate: {sorted(unexpected)}")
    violations = validate_feature_target_separation(CANDIDATE_COLUMNS, FEATURE_COLUMNS)
    if violations:
        raise AssertionError(f"Feature/target separation violations: {violations}")
    if int(cand["y_loss"].sum()) != 627 or len(cand) != 2465:
        raise AssertionError("Unexpected candidate outcome counts")
    if not cand["y_loss"].isin([0, 1]).all():
        raise AssertionError("y_loss must be binary")

    # Verify feature values are unchanged from master (NaN preserved as NaN).
    for col in FEATURE_COLUMNS:
        a = pd.to_numeric(ast[col], errors="coerce").to_numpy(dtype=float)
        b = cand[col].to_numpy(dtype=float)
        if not np.allclose(a, b, rtol=0, atol=0, equal_nan=True):
            raise AssertionError(f"Feature values changed in candidate: {col}")

    cand.to_csv(CANDIDATE_CSV, index=False, encoding="utf-8")

    crosswalk = pd.DataFrame({
        "candidate_row_index": np.arange(len(ast), dtype=int),
        "id": ast["id"].astype(str),
        "evaluation_type": ast["evaluation_type"].astype(str),
        "benchmark_category": ast["benchmark_category"].astype(str),
        "category_short": ast["category_short"].astype(str),
        "task_type": ast["task_type"].astype(str),
        "label_status": ast["label_status"].astype(str),
        "label_method": ast["label_method"].astype(str),
        "label_correct": ast["label_correct"].astype(int),
        "loss": ast["loss"].astype(int),
        "label_reason": ast["label_reason"].fillna(""),
        "ast_error_type": ast["ast_error_type"].fillna(""),
        "normalized_question_sha256_16": ast["qnorm_hash"].astype(str),
        "group_id": ast["group_id"].astype(str),
        "group_id_exact": ast["group_id_exact"].astype(str),
        "group_id_near_0.9": ast["group_id_near_0.9"].astype(str),
        "group_size_exact": ast["group_size_exact"].astype(int),
        "group_size_near_0.9": ast["group_size_near_0.9"].astype(int),
        "is_integrity_guard": (ast["label_status"] == "ast_output_integrity_failure"),
        "is_disputed_label": (ast["id"].astype(str) == "simple_363"),
    })
    crosswalk.to_csv(CANDIDATE_CROSSWALK, index=False, encoding="utf-8")

    # Ensure critical priority/edge-case IDs are in the crosswalk (they are AST
    # candidate rows; live_irrelevance rows are relevance and not in this file).
    ast_ids = set(ast["id"].astype(str))
    manifest = {
        "path": rel(CANDIDATE_CSV),
        "crosswalk_path": rel(CANDIDATE_CROSSWALK),
        "rows": int(len(cand)),
        "columns": list(CANDIDATE_COLUMNS),
        "n_columns": int(len(CANDIDATE_COLUMNS)),
        "n_features": len(FEATURE_COLUMNS),
        "features": list(FEATURE_COLUMNS),
        "reduced_features": list(REDUCED_FEATURE_COLUMNS),
        "parser_integrity_features": list(PARSER_INTEGRITY_FEATURES),
        "metadata_columns": list(CANDIDATE_METADATA_COLUMNS),
        "target": "y_loss",
        "target_definition": "1 - label_correct; equals master loss for all included AST rows",
        "filter": "evaluation_type == 'AST' AND syntax_valid == 1",
        "included_rows": int(len(cand)),
        "positives_y_loss_1": int(cand["y_loss"].sum()),
        "negatives_y_loss_0": int((cand["y_loss"] == 0).sum()),
        "loss_prevalence": float(cand["y_loss"].mean()),
        "included_label_status_counts": ast["label_status"].value_counts().to_dict(),
        "included_category_counts": ast["category_short"].value_counts().to_dict(),
        "excluded_ast_rows": int((master["evaluation_type"] == "AST").sum() - len(cand)),
        "excluded_ast_reason": "syntax_valid == 0 (no decodable tool call; all those AST rows have loss=1)",
        "excluded_ast_label_status_counts": master.loc[
            (master["evaluation_type"] == "AST") & (master["syntax_valid"] != 1), "label_status"
        ].value_counts().to_dict(),
        "included_disputed_rows": ["simple_363"] if "simple_363" in ast_ids else [],
        "included_integrity_guard_rows": int((ast["label_status"] == "ast_output_integrity_failure").sum()),
        "official_only_clean_alternative_rows": int(
            ((ast["label_status"] == "official_ast_label") & (ast["id"] != "simple_363")).sum()
        ),
        "group_summary": {
            "n_exact_groups": int(ast["group_id_exact"].nunique()),
            "n_near_0.9_groups": int(ast["group_id_near_0.9"].nunique()),
            "n_exact_groups_gt1": int((ast.groupby("group_id_exact").size() > 1).sum()),
            "rows_in_exact_groups_gt1": int(ast.groupby("group_id_exact").size().loc[lambda s: s > 1].sum()),
            "n_near_0.9_groups_gt1": int((ast.groupby("group_id_near_0.9").size() > 1).sum()),
            "rows_in_near_0.9_groups_gt1": int(ast.groupby("group_id_near_0.9").size().loc[lambda s: s > 1].sum()),
            "max_group_size_exact": int(ast["group_size_exact"].max()),
            "max_group_size_near_0.9": int(ast["group_size_near_0.9"].max()),
            "group_id_equals_near_0.9": bool((ast["group_id"] == ast["group_id_near_0.9"]).all()),
        },
        "forbidden_columns_checked": list(FORBIDDEN_FEATURE_COLUMNS),
        "forbidden_overlap_with_features": [],
        "separation_violations": violations,
        "feature_target_note": (
            "X contains the 23 supplied numeric features (including parser/rubric proxies flagged in the leakage audit). "
            "For deployable models use the documented reduced/pre-generation feature sets; this file preserves the full audited feature set."
        ),
        "sha256": sha256_file(CANDIDATE_CSV),
        "crosswalk_sha256": sha256_file(CANDIDATE_CROSSWALK),
        "created_utc": utc_now(),
    }
    write_json(CANDIDATE_MANIFEST, manifest)
    return manifest


# ---------------------------------------------------------------------------
# Issue register
# ---------------------------------------------------------------------------
def build_issue_register() -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    for stem in ["integrity", "label", "parser", "feature", "leakage"]:
        path = INTERIM_DIR / f"issues_{stem}.csv"
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        df["stage"] = stem
        frames.append(df)
    issues = pd.concat(frames, ignore_index=True)
    for col in ISSUE_COLUMNS:
        if col not in issues.columns:
            raise AssertionError(f"Issue register missing column: {col}")
    required = [
        "sample_id", "category", "problem", "why_it_matters", "recommended_correction",
        "automated_correction_safe", "manual_verification_required",
    ]
    for col in required:
        if (issues[col].astype(str).str.strip() == "").any():
            raise AssertionError(f"Issue register has empty {col}")
    for col in ["automated_correction_safe", "manual_verification_required"]:
        if not issues[col].isin(["True", "False"]).all():
            raise AssertionError(f"Issue register {col} must be boolean strings True/False")
    severity_order = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}
    issues["_sev"] = issues["severity"].map(severity_order).fillna(9)
    issues = issues.sort_values(["_sev", "issue_id"]).drop(columns="_sev").reset_index(drop=True)
    issues = issues[ISSUE_COLUMNS + ["stage"]]
    issues.to_csv(ISSUE_REGISTER, index=False, encoding="utf-8")
    issues.to_csv(ISSUE_REGISTER_MIRROR, index=False, encoding="utf-8")
    return issues


# ---------------------------------------------------------------------------
# Context / factual summary for workbooks and reports
# ---------------------------------------------------------------------------
def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False)


def collect_context(master: pd.DataFrame) -> Dict[str, Any]:
    inventory = _load_json(RESULTS_DIR / "dataset_inventory.json")
    feature_metrics = _load_json(INTERIM_DIR / "feature_metrics.json")
    leakage_metrics = _load_json(INTERIM_DIR / "leakage_metrics.json")
    manual_manifest = _load_json(INTERIM_DIR / "manual_sampling_manifest.json")
    candidate_manifest = _load_json(CANDIDATE_MANIFEST)

    label_audit = _read_csv(PROCESSED_DIR / "label_audit.csv")
    parser_audit = _read_csv(PROCESSED_DIR / "parser_audit.csv")
    recheck = _read_csv(INTERIM_DIR / "ast_recheck.csv")
    feature_quality = _read_csv(RESULTS_DIR / "feature_quality_report.csv")
    gate_rules = _read_csv(INTERIM_DIR / "leakage_gate_rules.csv")
    auc = _read_csv(INTERIM_DIR / "leakage_feature_target_auc.csv")
    classification = _read_csv(INTERIM_DIR / "leakage_feature_classification.csv")
    issues = pd.read_csv(ISSUE_REGISTER, keep_default_na=False, low_memory=False)
    manual_sample = pd.read_csv(PROCESSED_DIR / "manual_label_audit_100.csv", keep_default_na=False, low_memory=False)
    manual_manifest_live = _load_json(INTERIM_DIR / "manual_sampling_manifest.json")

    ast = master[master["evaluation_type"] == "AST"].copy()
    ast_cand = ast[ast["syntax_valid"] == 1].copy()
    ast_off = ast[ast["label_status"] == "official_ast_label"]
    ast_guard = ast[ast["label_status"] == "ast_output_integrity_failure"]
    rel = master[master["evaluation_type"] == "RELEVANCE"].copy()
    rel_lab = rel[rel["loss"].notna()]
    exec_rows = master[master["evaluation_type"] == "EXECUTION"]
    sql_rows = master[master["evaluation_type"] == "SQL"]

    parsed_mismatch = parser_audit[
        ~parser_audit["parsed_calls_equal_to_independent"].astype(bool)
    ]
    flag_cols = [
        "num_pred_calls_matches_independent",
        "syntax_valid_matches_independent",
        "tool_call_attempted_matches_independent",
        "malformed_blocks_matches_independent",
        "parse_complete_matches_independent",
    ]
    any_flag_mask = pd.Series(False, index=parser_audit.index)
    for c in flag_cols:
        any_flag_mask |= ~parser_audit[c].astype(bool)
    flag_mismatch = parser_audit[any_flag_mask]

    official_ast = recheck[recheck["label_status"] == "official_ast_label"]
    recheck_disc = official_ast[official_ast["checker_valid"] != official_ast["existing_label_correct"].astype(int)]
    guard_checker_valid = recheck[
        (recheck["label_status"] == "ast_output_integrity_failure") & (recheck["checker_valid"] == 1)
    ]

    parser_counts = {
        "parsed_call_mismatch_rows": int(len(parsed_mismatch)),
        "parsed_call_mismatch_ids": parsed_mismatch["id"].tolist(),
        "flag_mismatch_rows": int(len(flag_mismatch)),
        "flag_mismatch_ids": flag_mismatch["id"].tolist(),
        "flag_mismatch_each": {c: int((~parser_audit[c].astype(bool)).sum()) for c in flag_cols},
        "unclosed_blocks": int(parser_audit["ind_unclosed_blocks"].sum()),
        "unclosed_rows": int((parser_audit["ind_unclosed_blocks"] > 0).sum()),
        "stray_close_tag_rows": int((parser_audit["ind_stray_close_tag"] > 0).sum()),
        "malformed_json_blocks": int(parser_audit["ind_malformed_json_blocks"].sum()),
        "malformed_json_rows": int((parser_audit["ind_malformed_json_blocks"] > 0).sum()),
        "malformed_schema_blocks": int(parser_audit["ind_malformed_schema_blocks"].sum()),
        "malformed_schema_rows": int((parser_audit["ind_malformed_schema_blocks"] > 0).sum()),
        "ind_malformed_rows": int((parser_audit["ind_malformed_blocks"] > 0).sum()),
        "ds_malformed_rows": int((parser_audit["dataset_malformed_tool_blocks"] > 0).sum()),
        "parse_complete_0_rows": int((parser_audit["dataset_parse_complete"] == 0).sum()),
        "parse_complete_equals_malformed": bool(
            ((parser_audit["dataset_parse_complete"] == 0) == (parser_audit["dataset_malformed_tool_blocks"] > 0)).all()
        ),
        "fenced_json_without_tool_tag_rows": int(parser_audit["fenced_json_without_tool_tag"].astype(bool).sum()),
        "parsed_calls_without_tool_tag_rows": int(parser_audit["parsed_calls_without_tool_tag"].astype(bool).sum()),
        "hallucinated_role_turn_rows": int(parser_audit["has_hallucinated_role_turn"].astype(bool).sum()),
        "im_start_rows": int(parser_audit["has_im_start_continuation"].astype(bool).sum()),
        "hit_max_tokens_rows": int(parser_audit["dataset_hit_max_tokens"].fillna(0).astype(int).sum()),
        "hit_max_tokens_by_eval": parser_audit.loc[parser_audit["dataset_hit_max_tokens"].fillna(0).astype(int) == 1, "evaluation_type"].value_counts().to_dict(),
        "empty_args_rows": int((parser_audit["parsed_calls_empty_args_count"] > 0).sum()),
        "parameters_alias_rows": int((parser_audit["ind_parameters_alias_calls"] > 0).sum()),
    }

    facts: Dict[str, Any] = {
        "files_inspected": int(inventory["n_files_inspected"]),
        "master_rows": int(len(master)),
        "master_columns": int(master.shape[1]),
        "unique_ids": int(master["id"].nunique()),
        "duplicate_ids": int(master["id"].duplicated().sum()),
        "evaluation_type_counts": {str(k): int(v) for k, v in master["evaluation_type"].value_counts().items()},
        "label_status_counts": {str(k): int(v) for k, v in master["label_status"].value_counts().items()},
        "defined_loss_rows": int(master["loss"].notna().sum()),
        "missing_loss_rows": int(master["loss"].isna().sum()),
        "ast_rows": int(len(ast)),
        "ast_official_rows": int(len(ast_off)),
        "ast_official_correct": int((ast_off["label_correct"] == 1).sum()),
        "ast_official_incorrect": int((ast_off["label_correct"] == 0).sum()),
        "ast_guard_rows": int(len(ast_guard)),
        "ast_guard_all_loss1": bool((ast_guard["loss"] == 1).all()),
        "ast_guard_checker_valid_partial": int(len(guard_checker_valid)),
        "ast_candidate_rows": int(len(ast_cand)),
        "ast_candidate_positive": int((ast_cand["loss"] == 1).sum()),
        "ast_candidate_negative": int((ast_cand["loss"] == 0).sum()),
        "ast_candidate_prevalence": float(ast_cand["loss"].mean()),
        "ast_candidate_official_rows": int((ast_cand["label_status"] == "official_ast_label").sum()),
        "ast_candidate_guard_rows": int((ast_cand["label_status"] == "ast_output_integrity_failure").sum()),
        "ast_excluded_syntax_invalid_rows": int((ast["syntax_valid"] != 1).sum()),
        "ast_excluded_syntax_invalid_loss1": int((ast.loc[ast["syntax_valid"] != 1, "loss"] == 1).sum()),
        "relevance_rows": int(len(rel)),
        "relevance_labelled": int(len(rel_lab)),
        "relevance_missing": int(rel["loss"].isna().sum()),
        "relevance_correct": int((rel_lab["label_correct"] == 1).sum()),
        "relevance_loss1": int((rel_lab["loss"] == 1).sum()),
        "relevance_abstain_labelled": int(((rel_lab["task_type"] == "abstain")).sum()),
        "relevance_call_any_labelled": int(((rel_lab["task_type"] == "call_any")).sum()),
        "execution_rows": int(len(exec_rows)),
        "sql_rows": int(len(sql_rows)),
        "pending_label_non_null_any_field": int(
            pd.concat([
                exec_rows,
                sql_rows,
                rel[rel["label_status"] == "relevance_output_incomplete"],
            ])[["label_name_ok", "label_args_ok", "label_correct", "loss", "loss_name_only"]].notna().any(axis=1).sum()
        ),
        "ast_recheck_rows": int(len(recheck)),
        "ast_recheck_exceptions": int(recheck["checker_exception"].notna().sum()),
        "ast_recheck_discrepancy_rows": int(len(recheck_disc)),
        "ast_recheck_discrepancy_ids": recheck_disc["id"].tolist(),
        "ast_guard_checker_valid_ids": guard_checker_valid["id"].tolist(),
        "internal_rule_violations": int((~label_audit["internal_consistency_ok"].astype(bool)).sum()),
        "recheck": recheck,
        "label_audit": label_audit,
        "parser_counts": parser_counts,
        "feature_metrics": feature_metrics,
        "leakage_metrics": leakage_metrics,
        "manual_manifest": manual_manifest,
        "manual_manifest_live": manual_manifest_live,
        "candidate_manifest": candidate_manifest,
        "feature_quality": feature_quality,
        "gate_rules": gate_rules,
        "auc": auc,
        "classification": classification,
        "issues": issues,
        "manual_sample": manual_sample,
        "inventory": inventory,
        "master": master,
        "ast": ast,
        "ast_cand": ast_cand,
        "recheck_disc": recheck_disc,
        "guard_checker_valid": guard_checker_valid,
    }
    return facts


# ---------------------------------------------------------------------------
# Excel quality summary
# ---------------------------------------------------------------------------
def _safe_excel_cell(value: Any) -> Any:
    if isinstance(value, str) and len(value) > 32000:
        return value[:32000] + " ... [truncated for Excel cell limit]"
    return value


def _write_table(writer: pd.ExcelWriter, df: pd.DataFrame, sheet: str, wrap_cols: Tuple[str, ...] = ()) -> None:
    out = df.copy()
    for c in out.columns:
        out[c] = out[c].map(_safe_excel_cell)
    out.to_excel(writer, sheet_name=sheet, index=False)
    ws = writer.sheets[sheet]
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    header_fill = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(color="FFFFFF", bold=True)
    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.freeze_panes = "A2"
    if len(out) > 0 and len(out.columns) > 0:
        ws.auto_filter.ref = ws.dimensions
    for idx, col in enumerate(out.columns, start=1):
        letter = get_column_letter(idx)
        try:
            lens = out[col].astype(str).str.len().fillna(0)
            max_len = int(max([len(str(col))] + lens.tolist())) if len(lens) else len(str(col))
        except Exception:
            max_len = 20
        width = min(max(10, max_len + 2), 70)
        if col in wrap_cols:
            width = min(max(width, 30), 60)
            for row in ws.iter_rows(min_row=2, min_col=idx, max_col=idx):
                for cell in row:
                    cell.alignment = Alignment(wrap_text=True, vertical="top")
        ws.column_dimensions[letter].width = width


def _overview_rows(ctx: Dict[str, Any], test_results: Dict[str, Any] | None) -> List[Dict[str, Any]]:
    fm = ctx["feature_metrics"]
    lm = ctx["leakage_metrics"]
    pc = ctx["parser_counts"]
    inv = ctx["inventory"]
    rows: List[List[Any]] = []

    def add(section: str, metric: str, value: Any, note: str = "") -> None:
        rows.append([section, metric, value, note])

    add("Inputs", "Files inspected in data/raw", ctx["files_inspected"], "All original files retained unchanged")
    add("Inputs", "Master CSV rows x columns", f"{ctx['master_rows']} x {ctx['master_columns']}", "BFCL_Qwen25_V5_2_ALL_3975_COMPLETE.csv")
    add("Inputs", "Unique IDs / duplicate IDs", f"{ctx['unique_ids']} / {ctx['duplicate_ids']}", "No missing or duplicate master IDs")
    add("Inputs", "Semantic export consistency", "5/5 True", "JSON, JSONL, Parquet, XLSX, XLSX patches agree semantically with master CSV")
    add("Inputs", "ZIP members matching loose files", inv.get("zip_internal_members_match_loose_files"), "All 26 members match SHA-256")
    add("Inputs", "Source excluded upstream rows", int(inv.get("source_audits", {}).get("excluded_rows_audit_rows", 5)), "Documented in source_excluded_rows_audit.csv; absent from master")
    add("Inputs", "Source duplicate-ID collisions", 1, "live_relevance_3-3-0; one copy kept in master")
    add("Inputs", "Upstream BFCL source JSON supplied", "No (unverified)", "Only prepared_source_3975.{csv,jsonl} and pinned revision metadata supplied")

    add("Labels", "AST rows", ctx["ast_rows"], "official_ast_label + ast_output_integrity_failure")
    add("Labels", "AST official checker labels", ctx["ast_official_rows"], f"correct={ctx['ast_official_correct']}, incorrect={ctx['ast_official_incorrect']}")
    add("Labels", "AST integrity-guard labels", ctx["ast_guard_rows"], "research output-integrity guard, all loss=1; not official checker labels")
    add("Labels", "AST guard rows whose partial parsed calls pass official checker", ctx["ast_guard_checker_valid_partial"], "Manual review needed")
    add("Labels", "AST checker revalidation rows / exceptions", f"{ctx['ast_recheck_rows']} / {ctx['ast_recheck_exceptions']}", "Supplied checker commit cd9429c")
    add("Labels", "AST checker discrepancies vs existing official label", ctx["ast_recheck_discrepancy_rows"], "simple_363 (existing loss=1, checker valid=1)")
    add("Labels", "Label consistency rule violations", ctx["internal_rule_violations"], "Only simple_363")
    add("Labels", "Defined loss rows (all master)", ctx["defined_loss_rows"], "AST 2500 + relevance 1092")
    add("Labels", "Missing loss rows (all master)", ctx["missing_loss_rows"], "EXECUTION 240 + SQL 100 + incomplete relevance 43")
    add("Labels", "AST candidate rows (syntax_valid==1)", ctx["ast_candidate_rows"], f"y_loss=1: {ctx['ast_candidate_positive']}, y_loss=0: {ctx['ast_candidate_negative']}, prevalence={ctx['ast_candidate_prevalence']:.4f}")
    add("Labels", "AST candidate provenance", f"official={ctx['ast_candidate_official_rows']}, guard={ctx['ast_candidate_guard_rows']}", "Guard rows included in primary candidate; documented")
    add("Labels", "AST rows excluded from candidate (syntax_valid==0)", ctx["ast_excluded_syntax_invalid_rows"], f"all excluded rows loss=1: {ctx['ast_excluded_syntax_invalid_loss1']}")
    add("Labels", "Relevance labelled / missing", f"{ctx['relevance_labelled']} / {ctx['relevance_missing']}", f"defined: correct={ctx['relevance_correct']}, loss=1={ctx['relevance_loss1']}; 43 output_incomplete")
    add("Labels", "Relevance task types (labelled)", f"abstain={ctx['relevance_abstain_labelled']}, call_any={ctx['relevance_call_any_labelled']}", "Research presence-rule labels, not official semantic relevance")
    add("Labels", "EXECUTION pending rows", ctx["execution_rows"], "No execution evaluator supplied; labels remain missing")
    add("Labels", "SQL pending rows", ctx["sql_rows"], "No SQL equivalence evaluator supplied; labels remain missing")
    add("Labels", "Pending/undefined rows with non-null supervised fields", ctx["pending_label_non_null_any_field"], "Must be 0; no labels fabricated")

    add("Parser", "Dataset vs independent decoded calls", "4431 vs 4430", "1 row parsed_calls mismatch: live_irrelevance_67-2-55")
    add("Parser", "Rows with any parser-flag mismatch", pc["flag_mismatch_rows"], f"IDs: {pc['flag_mismatch_ids']}; including parse_complete mismatch live_irrelevance_31-2-19")
    add("Parser", "parse_complete==0 vs malformed_tool_blocks>0", f"{pc['parse_complete_0_rows']} / {pc['ds_malformed_rows']} rows", f"Equivalent: {pc['parse_complete_equals_malformed']}; independent malformed rows={pc['ind_malformed_rows']}")
    add("Parser", "Unclosed <tool_call> blocks", f"{pc['unclosed_blocks']} blocks / {pc['unclosed_rows']} rows", "Generation truncation/malformation")
    add("Parser", "Malformed JSON blocks", f"{pc['malformed_json_blocks']} blocks / {pc['malformed_json_rows']} rows", "Non-call schema blocks: " + str(pc["malformed_schema_blocks"]) + " blocks / " + str(pc["malformed_schema_rows"]) + " rows")
    add("Parser", "Stray closing tags / fenced JSON without tag", f"{pc['stray_close_tag_rows']} / {pc['fenced_json_without_tool_tag_rows']}", f"parsed calls without <tool_call> tag: {pc['parsed_calls_without_tool_tag_rows']} row (live_irrelevance_67-2-55)")
    add("Parser", "Hallucinated role continuations", pc["hallucinated_role_turn_rows"], f"any <|im_start|>: {pc['im_start_rows']} rows")
    add("Parser", "hit_max_tokens==1 rows", pc["hit_max_tokens_rows"], f"by evaluation type: {pc['hit_max_tokens_by_eval']}")
    add("Parser", "Empty arguments {} rows / parameters alias rows", f"{pc['empty_args_rows']} / {pc['parameters_alias_rows']}", "Literal empty args in raw; alias row live_multiple_1014-243-0")

    add("Features", "Candidate numeric features audited", fm["n_features"], "All 23 supplied numeric columns")
    add("Features", "Semantic bounds failures", fm["n_semantic_bounds_failures"], "23/23 features pass bounds; no infinities")
    add("Features", "Structurally missing rows (cosine/schema_complexity/argument_count_ratio)", fm["n_structural_missing_rows"], "Exact = 800 zero-call rows + 41 calls with no schema match")
    add("Features", "AST candidate missing schema/cosine rows", fm["structural_missingness"]["ast_candidate_missing_schema_rows"], "All 6 have name_in_schema_frac=0 and loss=1")
    add("Features", "High-correlation pairs |r|>=0.7 / >=0.9", f"{fm['n_high_corr_pairs_070']} / {fm['n_high_corr_pairs_090']}", "Collinearity diagnostic only; no features removed")
    add("Features", "Reduced feature set size", len(REDUCED_FEATURE_COLUMNS), "Excludes 5 parser-integrity indicators")

    add("Leakage", "Forbidden non-feature columns", len(FORBIDDEN_FEATURE_COLUMNS), "All classified in leakage_feature_classification.csv")
    add("Leakage", "Feature/forbidden overlap", len(lm["feature_forbidden_overlap"]), str(lm["feature_forbidden_overlap"]))
    add("Leakage", "Deterministic gate rules (AST all + candidate scopes)", lm["deterministic_gate_count"], "Rules with zero loss=0 rows (100% precision for loss=1)")
    add("Leakage", "AST candidate normalized-question duplicate groups", int(lm["ast_candidate_duplicate_composition"]["n_duplicate_groups"]), f"{lm['ast_candidate_duplicate_composition']['rows_in_duplicate_groups']} rows; all differ in offered tools")
    add("Leakage", "AST candidate near-duplicate groups (TF-IDF cosine >=0.90)", int(lm["near_duplicate_stats_ast_candidate"]["0.9"]["n_groups"]), f"multi-row groups={lm['near_duplicate_stats_ast_candidate']['0.9']['groups_gt1']}; max size={lm['near_duplicate_stats_ast_candidate']['0.9']['max_group_size']}")
    add("Leakage", "Cross-evaluation-type duplicate prompt groups", lm["cross_eval_duplicate_prompts"]["n_groups_spanning_eval_types"], f"{lm['cross_eval_duplicate_prompts']['rows_in_cross_eval_groups']} rows; combinations={lm['cross_eval_duplicate_prompts']['eval_type_combinations']}")
    add("Leakage", "Relevance single-feature AUC (num_pred_calls)", round(lm["relevance_rule"]["auc_num_pred_calls"], 4), "Relevance label is a function of parser call presence")

    add("Manual audit", "Sample rows (random_state=42)", ctx["manual_manifest"]["n_rows"], "AST=85, RELEVANCE=15; deterministic stratified sample")
    add("Manual audit", "Forced priority IDs present", len(ctx["manual_manifest"]["forced_priority_present"]), ", ".join(ctx["manual_manifest"]["forced_priority_present"]))
    add("Manual audit", "Human review columns blank", ctx["manual_manifest"]["human_columns_all_empty"], f"{len(ctx['manual_manifest']['human_review_columns'])} human columns left empty")
    add("Manual audit", "Sample SHA-256", ctx["manual_manifest"]["sample_sha256"], "Reproduce with src/manual_sampling.py")
    add("Manual audit", "Completed manual review rows", 0, "No manual review results were fabricated")

    add("Candidate file", "Rows x columns", f"{ctx['candidate_manifest']['rows']} x {ctx['candidate_manifest']['n_columns']}", f"23 features + y_loss + {len(CANDIDATE_METADATA_COLUMNS)} grouping metadata columns")
    add("Candidate file", "Positive / negative / prevalence", f"{ctx['candidate_manifest']['positives_y_loss_1']} / {ctx['candidate_manifest']['negatives_y_loss_0']} / {ctx['candidate_manifest']['loss_prevalence']:.6f}", "No IDs, raw text, ground truth, or label columns in X")
    add("Candidate file", "Exact / near-0.9 group counts", f"{ctx['candidate_manifest']['group_summary']['n_exact_groups']} / {ctx['candidate_manifest']['group_summary']['n_near_0.9_groups']}", "Grouped split required in Phase 2; no split executed here")
    add("Candidate file", "Candidate SHA-256", ctx["candidate_manifest"]["sha256"], "Crosswalk SHA-256: " + ctx["candidate_manifest"]["crosswalk_sha256"])

    sev_counts = ctx["issues"]["severity"].value_counts().to_dict()
    add("Issues", "Total issue records", len(ctx["issues"]), f"severity={sev_counts}")
    add("Issues", "Issues requiring manual verification", int((ctx["issues"]["manual_verification_required"].astype(str) == "True").sum()), "Tracked in results/issue_register.csv")
    add("Issues", "Automated-safe corrections", int((ctx["issues"]["automated_correction_safe"].astype(str) == "True").sum()), "Documentation/flag/schema corrections only; no originals modified")

    add("Tests", "pytest status", "pending" if test_results is None else ("PASS" if test_results.get("returncode") == 0 else "FAIL"), "run py -3.13 -m pytest -q")
    if test_results is not None:
        add("Tests", "pytest summary", test_results.get("summary", ""), f"exit_code={test_results.get('returncode')}, passed={test_results.get('passed')}, failed={test_results.get('failed')}, errors={test_results.get('errors')}")
    add("Decision", "Readiness status", STATUS, "Phase 1 audit complete; specific corrections and human review required before Phase 2 training")
    return [{"Section": r[0], "Metric": r[1], "Value": r[2], "Notes": r[3]} for r in rows]


def _build_quality_summary_xlsx(ctx: Dict[str, Any], test_results: Dict[str, Any] | None) -> Dict[str, Any]:
    fm = ctx["feature_metrics"]
    lm = ctx["leakage_metrics"]
    inv = ctx["inventory"]
    pc = ctx["parser_counts"]
    overview = pd.DataFrame(_overview_rows(ctx, test_results))

    files_df = pd.DataFrame([
        {
            "path": f.get("path"),
            "file_name": f.get("file_name"),
            "role": f.get("role"),
            "extension": f.get("extension"),
            "size_bytes": f.get("size_bytes"),
            "record_count": f.get("record_count"),
            "n_columns": len(f.get("columns") or []),
            "sha256": f.get("sha256"),
            "notes": f.get("notes", ""),
        }
        for f in inv["files"]
    ])
    export_rows = []
    for name, v in inv["export_consistency"].items():
        export_rows.append({
            "export": name,
            "rows": v.get("n_export"),
            "missing_ids": v.get("missing_ids"),
            "extra_ids": v.get("extra_ids"),
            "duplicate_ids": v.get("duplicate_ids"),
            "raw_mismatch_cells": v.get("raw_mismatch_cells"),
            "semantic_mismatch_cells": v.get("semantic_mismatch_cells"),
            "max_abs_float_diff": v.get("max_abs_float_diff"),
            "consistent_semantically": v.get("consistent_semantically"),
            "missing_columns": v.get("missing_columns"),
        })
    export_df = pd.DataFrame(export_rows)

    label_status = ctx["master"]["label_status"].value_counts().rename_axis("label_status").reset_index(name="rows")
    eval_counts = ctx["master"]["evaluation_type"].value_counts().rename_axis("evaluation_type").reset_index(name="rows")
    ast_cat = pd.crosstab(ctx["ast"]["category_short"], ctx["ast"]["label_status"]).reset_index()
    ast_cat["rows"] = ast_cat.drop(columns=["category_short"]).sum(axis=1)
    ast_cat = ast_cat.merge(
        pd.crosstab(ctx["ast"]["category_short"], ctx["ast"]["label_correct"]).reset_index().rename(columns={0.0: "official_incorrect", 1.0: "official_correct"}),
        on="category_short", how="left",
    )
    rel_cat = pd.crosstab([ctx["master"].loc[ctx["master"]["evaluation_type"] == "RELEVANCE", "category_short"], ctx["master"].loc[ctx["master"]["evaluation_type"] == "RELEVANCE", "task_type"]], ctx["master"].loc[ctx["master"]["evaluation_type"] == "RELEVANCE", "label_status"]).reset_index()
    rel_task = ctx["master"][ctx["master"]["evaluation_type"] == "RELEVANCE"].groupby(["task_type", "label_status"])["loss"].agg(["count", "sum"]).reset_index()

    parser_findings = pd.DataFrame([
        {"metric": "rows", "value": ctx["master_rows"], "note": "master rows"},
        {"metric": "dataset decoded calls", "value": 4431, "note": "sum(num_pred_calls)"},
        {"metric": "independent decoded calls", "value": 4430, "note": "independent <tool_call> parser"},
        {"metric": "parsed_calls mismatch rows", "value": pc["parsed_call_mismatch_rows"], "note": ", ".join(pc["parsed_call_mismatch_ids"])},
        {"metric": "flag mismatch rows (any of 5 flags)", "value": pc["flag_mismatch_rows"], "note": ", ".join(pc["flag_mismatch_ids"])},
        {"metric": "parse_complete==0 rows", "value": pc["parse_complete_0_rows"], "note": "equals malformed_tool_blocks>0"},
        {"metric": "independent malformed rows", "value": pc["ind_malformed_rows"], "note": "vs dataset 150"},
        {"metric": "unclosed blocks", "value": pc["unclosed_blocks"], "note": f"{pc['unclosed_rows']} rows"},
        {"metric": "stray closing tags", "value": pc["stray_close_tag_rows"], "note": "rows"},
        {"metric": "malformed JSON blocks", "value": pc["malformed_json_blocks"], "note": f"{pc['malformed_json_rows']} rows"},
        {"metric": "malformed schema packs", "value": pc["malformed_schema_blocks"], "note": f"{pc['malformed_schema_rows']} rows"},
        {"metric": "fenced JSON without <tool_call> tag", "value": pc["fenced_json_without_tool_tag_rows"], "note": f"parsed as call in {pc['parsed_calls_without_tool_tag_rows']} row"},
        {"metric": "hallucinated role turns", "value": pc["hallucinated_role_turn_rows"], "note": f"any <|im_start|>: {pc['im_start_rows']}"},
        {"metric": "hit_max_tokens==1", "value": pc["hit_max_tokens_rows"], "note": str(pc["hit_max_tokens_by_eval"])},
        {"metric": "empty arguments rows", "value": pc["empty_args_rows"], "note": "literal arguments={}"},
        {"metric": "parameters alias rows", "value": pc["parameters_alias_rows"], "note": "live_multiple_1014-243-0"},
    ])

    duplicates = []
    for scope, d in lm["duplicate_stats"].items():
        duplicates.append({
            "scope": scope,
            "rows": d["rows"],
            "unique_normalized_questions": d["unique_normalized_questions"],
            "duplicate_extra_rows": d["duplicate_extra_rows"],
            "exact_json_duplicate_extra_rows": d["exact_json_duplicate_extra_rows"],
            "groups_gt1": d["groups_with_gt1"],
            "rows_in_groups_gt1": d["rows_in_groups_gt1"],
            "max_group_size": d["max_group_size"],
        })
    near_rows = []
    for k, d in lm["near_duplicate_stats_ast_candidate"].items():
        near_rows.append({"threshold": d["threshold"], **{kk: vv for kk, vv in d.items() if kk != "threshold"}})
    duplicates_df = pd.DataFrame(duplicates)
    near_df = pd.DataFrame(near_rows)
    dup_comp_df = pd.DataFrame([{"metric": k, "value": v} for k, v in lm["ast_candidate_duplicate_composition"].items()])
    cross_df = pd.DataFrame([{"metric": k, "value": str(v)} for k, v in lm["cross_eval_duplicate_prompts"].items()])

    ms = ctx["manual_sample"]
    manual_summary = pd.DataFrame([
        {"metric": "n_rows", "value": len(ms)},
        {"metric": "random_state", "value": ctx["manual_manifest"]["random_state"]},
        {"metric": "evaluation_type_counts", "value": str(ctx["manual_manifest"]["evaluation_type_counts"])},
        {"metric": "stratum_counts", "value": str(ctx["manual_manifest"]["stratum_counts"])},
        {"metric": "forced_priority_ids", "value": ", ".join(ctx["manual_manifest"]["forced_priority_ids"])},
        {"metric": "human_review_columns", "value": ", ".join(ctx["manual_manifest"]["human_review_columns"])},
        {"metric": "human_columns_all_empty", "value": ctx["manual_manifest"]["human_columns_all_empty"]},
        {"metric": "sample_sha256", "value": ctx["manual_manifest"]["sample_sha256"]},
    ])
    human_cols = ctx["manual_manifest"]["human_review_columns"]
    manual_rows = ms[[
        "sample_order", "id", "sampling_stratum", "priority_case", "audit_issue_hint",
        "evaluation_type", "category_short", "task_type", "label_status", "label_correct", "loss",
    ] + human_cols].copy()

    cand_schema = []
    feature_desc = ctx["feature_quality"].set_index("feature")["description"].to_dict() if "description" in ctx["feature_quality"].columns else {}
    for c in CANDIDATE_COLUMNS:
        if c == "y_loss":
            role, allowed, note = "target", False, "Binary loss target = 1 - label_correct"
        elif c == "category_short":
            role, allowed, note = "grouping/stratification metadata", False, "Not allowed as ML feature; retained for split diagnostics"
        elif c in CANDIDATE_METADATA_COLUMNS:
            role, allowed, note = "grouping/stratification metadata", False, "Not allowed as ML feature; grouped split/CV only"
        else:
            role, allowed, note = "numeric feature", True, feature_desc.get(c, "")
            if c in PARSER_INTEGRITY_FEATURES:
                note = (note + " | parser-integrity indicator; excluded from reduced set").strip(" |")
        cand_schema.append({"column": c, "role": role, "allowed_as_feature": allowed, "note": note})
    cand_schema_df = pd.DataFrame(cand_schema)

    counts_rows = [
        {"item": "master rows", "value": ctx["master_rows"]},
        {"item": "master columns", "value": ctx["master_columns"]},
        {"item": "AST rows", "value": ctx["ast_rows"]},
        {"item": "AST candidate rows", "value": ctx["ast_candidate_rows"]},
        {"item": "AST candidate positives", "value": ctx["ast_candidate_positive"]},
        {"item": "AST candidate negatives", "value": ctx["ast_candidate_negative"]},
        {"item": "AST candidate prevalence", "value": ctx["ast_candidate_prevalence"]},
        {"item": "AST candidate official-only rows (excl. disputed simple_363)", "value": ctx["candidate_manifest"]["official_only_clean_alternative_rows"]},
        {"item": "Relevance labelled rows", "value": ctx["relevance_labelled"]},
        {"item": "Relevance missing rows", "value": ctx["relevance_missing"]},
        {"item": "EXECUTION pending rows", "value": ctx["execution_rows"]},
        {"item": "SQL pending rows", "value": ctx["sql_rows"]},
        {"item": "Total defined loss rows", "value": ctx["defined_loss_rows"]},
        {"item": "Total missing loss rows", "value": ctx["missing_loss_rows"]},
        {"item": "Candidate exact groups", "value": ctx["candidate_manifest"]["group_summary"]["n_exact_groups"]},
        {"item": "Candidate near-0.9 groups", "value": ctx["candidate_manifest"]["group_summary"]["n_near_0.9_groups"]},
        {"item": "Issues total", "value": len(ctx["issues"])},
    ]
    counts_df = pd.DataFrame(counts_rows)

    test_df = pd.DataFrame(
        [{"metric": k, "value": str(v)} for k, v in (test_results or {"status": "not run / pending"}).items()]
    )

    with pd.ExcelWriter(SUMMARY_XLSX, engine="openpyxl") as writer:
        _write_table(writer, overview, "Overview", wrap_cols=("Notes",))
        _write_table(writer, files_df, "Inventory_Files")
        _write_table(writer, export_df, "Export_Consistency")
        _write_table(writer, label_status, "Label_Status")
        _write_table(writer, eval_counts, "Evaluation_Types")
        _write_table(writer, ast_cat, "AST_Category_Quality")
        _write_table(writer, rel_cat, "Relevance_Category")
        _write_table(writer, rel_task, "Relevance_TaskType")
        _write_table(writer, parser_findings, "Parser_Findings")
        _write_table(writer, ctx["feature_quality"], "Feature_Quality")
        _write_table(writer, ctx["gate_rules"], "Leakage_Gates")
        _write_table(writer, ctx["auc"], "Leakage_AUC")
        _write_table(writer, ctx["classification"], "Column_Classification")
        _write_table(writer, duplicates_df, "Duplicate_Summary", wrap_cols=("scope",))
        _write_table(writer, near_df, "Near_Duplicate_Summary")
        _write_table(writer, dup_comp_df, "AST_Duplicate_Composition")
        _write_table(writer, cross_df, "CrossEval_Duplicates")
        _write_table(writer, manual_summary, "Manual_Sample_Summary", wrap_cols=("value",))
        _write_table(writer, manual_rows, "Manual_Sample_Rows", wrap_cols=("audit_issue_hint",))
        _write_table(writer, ctx["issues"], "Issues", wrap_cols=("problem", "why_it_matters", "recommended_correction", "evidence", "sample_id"))
        _write_table(writer, cand_schema_df, "Candidate_Schema", wrap_cols=("note",))
        _write_table(writer, counts_df, "Planned_Counts")
        _write_table(writer, test_df, "Test_Results")

    # Plain-text key summary for audit/report generation convenience.
    meta = {
        "path": rel(SUMMARY_XLSX),
        "sheets": [
            "Overview", "Inventory_Files", "Export_Consistency", "Label_Status", "Evaluation_Types",
            "AST_Category_Quality", "Relevance_Category", "Relevance_TaskType", "Parser_Findings",
            "Feature_Quality", "Leakage_Gates", "Leakage_AUC", "Column_Classification",
            "Duplicate_Summary", "Near_Duplicate_Summary", "AST_Duplicate_Composition",
            "CrossEval_Duplicates", "Manual_Sample_Summary", "Manual_Sample_Rows", "Issues",
            "Candidate_Schema", "Planned_Counts", "Test_Results",
        ],
        "sha256": sha256_file(SUMMARY_XLSX),
        "created_utc": utc_now(),
    }
    write_json(INTERIM_DIR / "quality_summary_workbook_manifest.json", meta)
    return meta


# Compatibility wrapper for callers that expect both names.
def build_quality_summary_xlsx(ctx: Dict[str, Any], test_results: Dict[str, Any] | None) -> Dict[str, Any]:
    return _build_quality_summary_xlsx(ctx, test_results)


# ---------------------------------------------------------------------------
# pytest execution
# ---------------------------------------------------------------------------
def run_pytest() -> Dict[str, Any]:
    cmd = [sys.executable, "-m", "pytest", "-q"]
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    elapsed = time.perf_counter() - t0
    out = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    PYTEST_RESULTS_TXT.write_text(
        f"command: {' '.join(cmd)}\nreturncode: {proc.returncode}\nseconds: {elapsed:.2f}\n\n{out}\n",
        encoding="utf-8",
    )
    summary = ""
    for line in reversed(out.strip().splitlines()):
        if re.search(r"\b(passed|failed|error|errors|skipped|no tests ran)\b", line):
            summary = line.strip()
            break
    def count(label: str) -> int:
        m = re.search(rf"(\d+) {label}", summary)
        return int(m.group(1)) if m else 0
    passed = count("passed")
    failed = count("failed")
    errors = count("error") + count("errors")
    skipped = count("skipped")
    return {
        "command": " ".join(cmd),
        "returncode": int(proc.returncode),
        "summary": summary,
        "passed": passed,
        "failed": failed,
        "errors": errors,
        "skipped": skipped,
        "seconds": round(elapsed, 2),
        "results_file": rel(PYTEST_RESULTS_TXT),
        "run_at_utc": utc_now(),
    }


# ---------------------------------------------------------------------------
# Markdown helpers
# ---------------------------------------------------------------------------
def _md_cell(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, float) and np.isnan(x):
        return "NaN"
    s = str(x).replace("|", "\\|").replace("\n", " ").strip()
    return s


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(_md_cell(c) for c in cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(_md_cell(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def _issue_counts_md(issues: pd.DataFrame) -> str:
    grp = issues.groupby(["stage", "severity"]).size().reset_index(name="issues")
    sev_order = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}
    stage_order = {"integrity": 0, "label": 1, "parser": 2, "feature": 3, "leakage": 4}
    grp["_s"] = grp["stage"].map(stage_order).fillna(9)
    grp["_sev"] = grp["severity"].map(sev_order).fillna(9)
    grp = grp.sort_values(["_s", "_sev"]).drop(columns=["_s", "_sev"])
    return _md_table(grp)


# ---------------------------------------------------------------------------
# NEXT_STEPS.md
# ---------------------------------------------------------------------------
def write_next_steps(ctx: Dict[str, Any], test_results: Dict[str, Any] | None) -> str:
    status = STATUS
    tests_line = (
        f"Latest automated tests: exit_code={test_results.get('returncode')}; {test_results.get('summary', '')} "
        f"(`{test_results.get('results_file')}`)."
        if test_results is not None else
        "Automated tests were not run in this invocation (`--skip-tests`); rerun with tests before any Phase 2 work."
    )
    lines = [
        "# Phase 2 Next Steps — Exact Actions",
        "",
        f"**Readiness decision from Phase 1:** `{status}`",
        "",
        "Phase 1 is an audit only: no model was trained, no Platt/isotonic calibration or CRC was implemented, Qwen was not run or changed, original data were not deleted or overwritten, and no manual review results or labels were fabricated. " + tests_line,
        "",
        "## 0. Do not start model training until the Phase 2 entry gate passes",
        "",
        "- [ ] Project owner reads `reports/DATASET_AUDIT_REPORT.md` and confirms the readiness decision.",
        "- [ ] Human reviewer completes the 100-row sample in `data/processed/manual_label_audit_100.csv` using `reports/MANUAL_AUDIT_GUIDE.md`; all 15 human columns are currently blank.",
        "- [ ] Resolve the 5 forced priority cases first: `simple_363`, `live_multiple_1014-243-0`, `live_irrelevance_67-2-55`, `live_irrelevance_368-81-29`, `live_irrelevance_386-81-47` (see Section 1).",
        "",
        "## 1. Human label adjudication (blocking)",
        "",
        "1. **Resolve `simple_363` (AST, simple).** Existing `label_correct=0`/`loss=1` conflicts with the supplied official AST checker (`valid=1`); schema function is `restaurant_search.find_closest` while ground truth key is `find_closest`, and the existing wrapper added `function_name_or_call_count_mismatch` without `ast_error_type`. Decide the authoritative label and record the evidence in a new versioned correction register. Do not edit raw files.",
        "2. **Decide the integrity-guard policy for the 50 AST rows with `label_status=ast_output_integrity_failure`.** These are research-defined `loss=1` labels based on malformed/unparsed output, not official AST checker failures. 15 of 50 partial parsed calls pass the official checker in isolation. Review the 12 guard rows included in the manual sample (4 checker-valid + 8 other). Decide whether the primary target keeps guard rows (currently 33 guard rows are in the 2,465-row candidate) or uses official labels only (2,432 rows; 2,431 after resolving `simple_363`).",
        "3. **Resolve `live_irrelevance_67-2-55` (RELEVANCE).** Raw response has only a fenced JSON example and no `<tool_call>` tag, but the parser produced one call and the row is labelled `loss=1`. Decide whether this is a parser false positive that changes the relevance label, or a parser-contract correction. Keep the row; do not silently drop it.",
        "4. **Review the 2 relevance rows with `relevance_output_incomplete` but `parse_complete=1`:** `live_irrelevance_368-81-29` and `live_irrelevance_386-81-47`. Document whether their missing labels should remain missing or receive a rule-defined label after fixing parser/truncation handling.",
        "5. **Review `live_multiple_1014-243-0`** (uses `parameters` key instead of `arguments`; parser silently accepts) and `live_irrelevance_257-56-0` (stray `</tool_call>`), plus any other disagreement found across the 100-row sample. Escalate ambiguous or high-impact rows to senior adjudication and record `error_category`, evidence quotes, reviewer confidence, and second-reviewer status.",
        "6. **Produce a versioned correction register** (for example `data/processed/label_corrections_v2.csv`) listing every accepted correction with ID, old label, new label, evidence, reviewer, date, and whether the change is automated-safe. Never overwrite `data/raw/` files. Keep unresolved rows explicitly unresolved.",
        "7. **Manual sample reporting:** report exact agreement counts and Wilson 95% CIs from the completed 100-row sample; do not describe sample agreement as 'all labels correct' and do not extrapolate the sample error rate as an official BFCL error rate.",
        "",
        "## 2. Freeze leakage-safe feature sets (blocking for modeling claims)",
        "",
        "1. Keep the 23 supplied feature columns intact in the audited candidate, but define and version explicit experiment feature sets:",
        "   - **Full supplied set (23):** diagnostic/audit only; contains parser-integrity gates and AST rubric proxies.",
        "   - **Reduced supplied set (18):** excludes `syntax_valid`, `tool_call_attempted`, `malformed_tool_blocks`, `parse_complete`, `hit_max_tokens`; still contains rubric/availability proxies and must not be called deployment-safe.",
        "   - **Pre-generation set (2 in supplied data):** `prompt_token_len`, `num_available_tools`; category metadata only for stratification/grouping, never X. If `schema_complexity` is wanted pre-generation, recompute it from `tools_json` before model output rather than using the output-dependent column, which is missing for zero-call/name-mismatch rows.",
        "   - **Post-generation label-free set:** pre-generation features + token uncertainty/length features (`mean_log_prob`, `min_token_prob`, `mean_entropy`, `max_entropy`, `mean_margin`, `gen_token_len`) with explicit handling of call-span uncertainties; exclude all schema-alignment/rubric proxies and parser-integrity gates from the primary deployable claim.",
        "2. Preserve `NaN` in structural missingness. Do not zero-impute as the only analysis and do not silently drop rows. If imputation is tested, fit inside training/CV folds only and report missingness indicators separately.",
        "3. Run ablation tables for every feature set (full 23, reduced 18, pre-generation, post-generation label-free). Report `syntax_valid==1` candidate results alongside the official-only clean subset and guard-included subset using the same group key.",
        "4. Do not report full-feature or rubric-proxy performance as deployable selective-execution performance; clearly separate diagnostic upper bounds from label-free generalization results.",
        "",
        "## 3. Create the grouped split manifest (blocking for valid evaluation/CRC)",
        "",
        "1. Use `group_id_near_0.9` from the candidate (`2,329` near-duplicate groups, `128` multi-row groups, `264` rows in multi-row groups, max size `3`); this is a conservative coarsening of the `2,343` exact normalized-question groups (including the `118` exact-duplicate groups). Prefix `group_id` equals `group_id_near_0.9`.",
        "2. Generate a deterministic grouped split (`random_state=42`, target 50% train / 25% validation / 25% test by rows) at whole-group level; allocate groups with approximate stratification by `category_short` and `y_loss` where possible (`StratifiedGroupKFold`/`GroupShuffleSplit`). Verify at minimum: zero `group_id_near_0.9` overlap across splits; report rows, positives, prevalence, and category counts per split; record the exact split assignment manifest.",
        "3. Keep conformal calibration separate from test evaluation: either a dedicated calibration split or cross-conformal folds, with all preprocessing/imputation/feature selection fit only inside training/calibration folds. Fix the split and feature set before looking at test performance.",
        "4. Run the official-only clean subset (2,431 rows after `simple_363` resolution), the official-only 2,432-row candidate, and the guard-included 2,465-row candidate sensitivity analyses using the same split logic and compare; never compare numbers across incompatible label definitions without stating the difference.",
        "5. Do not merge AST and relevance labels. `21` normalized question groups (`51` rows) span `AST|RELEVANCE`; relevance is a separate secondary task and the relevance label is a deterministic function of parser call presence (AUC 0.987 for `num_pred_calls`). Use only pre-generation features for any relevance analysis and state that the presence rule is not an official semantic relevance score.",
        "",
        "## 4. Phase 2 modeling and evaluation sequence (only after Sections 1-3 pass)",
        "",
        "1. Start with simple, pre-specified baselines (for example logistic regression / shallow tree baselines) on the frozen pre-generation and post-generation label-free feature sets; use grouped CV/validation as specified in the split manifest. Do not use IDs, raw text, ground truth, or label fields as features.",
        "2. Report calibration/ranking diagnostics and subgroup metrics by `category_short` and outcome; report counts and confidence intervals, not only point AUC/accuracy.",
        "3. Only after the split and feature sets are frozen, implement risk-control experiments (for example conformal risk control with a pre-specified loss and risk level) on calibration data and evaluate on untouched test groups. Do not tune the risk-control procedure on test.",
        "4. Add sensitivity analyses for guard rows, semantic quality of relevance label definition, missingness/imputation, and collinearity/reduced feature sets. Keep all results traceable to the split manifest and data version.",
        "5. **EXECUTION (240 rows) and SQL (100 rows)** remain out of scope until a real execution/SQL-equivalence evaluator is supplied. Do not fabricate labels for them. Keep them in the audit master only.",
        "6. **Source provenance:** upstream BFCL source JSON files were not supplied; only prepared source files and pinned revision metadata (`f087fb14f26dd1829604c83abc0ceaec62269fd8`, checker commit `cd9429c`) are available. Document this limitation and obtain upstream source metadata if external reproducibility claims are needed.",
        "",
        "## 5. Commands and acceptance checks for Phase 2 entry",
        "",
        "```powershell",
        "$env:PYTHONIOENCODING = \"utf-8\"",
        "cd \"C:\\Users\\User\\Desktop\\Semester 5\\SLM-ToolGate\"",
        "& \"C:\\Users\\User\\AppData\\Local\\Programs\\Python\\Python313\\python.exe\" src\\dataset_audit.py",
        "& \"C:\\Users\\User\\AppData\\Local\\Programs\\Python\\Python313\\python.exe\" -m pytest -q",
        "```",
        "",
        "- [ ] `reports/DATASET_AUDIT_REPORT.md` and all six required audit reports reviewed.",
        "- [ ] Completed manual audit CSV received; forced priority rows adjudicated; correction register versioned.",
        "- [ ] Feature-set and label-definition decisions signed off (guard policy, `simple_363`, relevance rule).",
        "- [ ] Grouped split manifest generated and validated for zero group overlap; test set untouched.",
        "- [ ] No original files modified; SHA-256 manifest reproduced; pytest suite passes.",
        "- [ ] Phase 2 results labeled as diagnostic vs deployable according to feature set and label source.",
        "",
    ]
    text = "\n".join(lines)
    NEXT_STEPS_PATH.write_text(text, encoding="utf-8")
    return text


# ---------------------------------------------------------------------------
# Consolidated audit report
# ---------------------------------------------------------------------------
def write_report(ctx: Dict[str, Any], test_results: Dict[str, Any] | None) -> str:
    fm = ctx["feature_metrics"]
    lm = ctx["leakage_metrics"]
    pc = ctx["parser_counts"]
    inv = ctx["inventory"]
    cand = ctx["candidate_manifest"]
    man = ctx["manual_manifest"]
    fq = ctx["feature_quality"]
    issues = ctx["issues"]

    test_txt = (
        f"Command `{test_results['command']}` exited with code **{test_results['returncode']}** "
        f"in {test_results['seconds']}s; summary: `{test_results['summary']}` "
        f"(passed={test_results['passed']}, failed={test_results['failed']}, errors={test_results['errors']}, skipped={test_results['skipped']}). "
        f"Full output: `{test_results['results_file']}`."
        if test_results is not None else
        "Tests were not run in this invocation (`--skip-tests`); run `py -3.13 -m pytest -q` before relying on this report."
    )
    test_status = (
        "PASS" if test_results is not None and test_results.get("returncode") == 0
        else ("FAIL" if test_results is not None else "NOT RUN")
    )

    eval_df = ctx["master"]["evaluation_type"].value_counts().rename_axis("evaluation_type").reset_index(name="rows")
    ls_df = ctx["master"]["label_status"].value_counts().rename_axis("label_status").reset_index(name="rows")
    ls_df["label_method"] = ls_df["label_status"].map({
        "official_ast_label": "official_bfcl_v3_ast_checker",
        "ast_output_integrity_failure": "official_bfcl_v3_ast_plus_output_integrity_guard",
        "bfcl_relevance_rule_label": "bfcl_v3_compatible_relevance_presence_rule",
        "relevance_output_incomplete": "bfcl_v3_compatible_relevance_presence_rule",
        "needs_execution_evaluator": "pending_bfcl_execution_evaluator",
        "needs_sql_evaluator": "pending_sql_equivalence_evaluator",
    })
    ast_cat = pd.crosstab(ctx["ast"]["category_short"], ctx["ast"]["label_correct"]).reset_index()
    ast_cat = ast_cat.rename(columns={0.0: "loss_1_incorrect", 1.0: "loss_0_correct"})
    ast_cat["rows"] = ast_cat["loss_1_incorrect"] + ast_cat["loss_0_correct"]

    export_df = pd.DataFrame([
        {
            "Export": k, "Rows": v.get("n_export"), "Missing IDs": v.get("missing_ids"),
            "Extra IDs": v.get("extra_ids"), "Dup IDs": v.get("duplicate_ids"),
            "Raw mismatch cells": v.get("raw_mismatch_cells"), "Semantic mismatch cells": v.get("semantic_mismatch_cells"),
            "Max float diff": f"{v.get('max_abs_float_diff', 0):.2e}", "Semantically consistent": v.get("consistent_semantically"),
        }
        for k, v in inv["export_consistency"].items()
    ])

    miss_cols = [
        "feature", "family", "n_missing", "missing_pct", "ast_candidate_missing",
        "ast_pearson_with_loss", "semantic_bounds_ok", "leakage_risk", "in_reduced_feature_set",
    ]
    miss_df = fq.loc[fq["n_missing"] > 0, miss_cols].copy()
    miss_df["n_missing"] = miss_df["n_missing"].astype(int)
    miss_df["ast_candidate_missing"] = miss_df["ast_candidate_missing"].astype(int)
    miss_df["ast_pearson_with_loss"] = miss_df["ast_pearson_with_loss"].map(lambda x: f"{x:.3f}" if pd.notna(x) else "NA")
    miss_df["missing_pct"] = miss_df["missing_pct"].map(lambda x: f"{x:.2f}%")

    near_df = pd.DataFrame([
        {
            "Cosine threshold": d["threshold"], "Pairs >= threshold": d["pairs"],
            "Groups": d["n_groups"], "Groups >1": d["groups_gt1"],
            "Rows in groups >1": d["rows_in_groups_gt1"], "Max group size": d["max_group_size"],
        }
        for d in lm["near_duplicate_stats_ast_candidate"].values()
    ])

    gate_df = ctx["gate_rules"]
    det_gates = gate_df[gate_df["deterministic_subset"] == True]  # noqa: E712
    det_ast_cand = det_gates[det_gates["scope"] == "AST_candidate_syntax_valid"]

    prio_rows = [
        {
            "Priority case / group": "`simple_363`",
            "Role in audit": "AST official label=0, checker valid=1; schema `restaurant_search.find_closest` vs ground-truth key `find_closest`; wrapper added mismatch without error metadata.",
            "Required human action": "Adjudicate authoritative label; record evidence; do not silently change raw data.",
        },
        {
            "Priority case / group": "50 AST guard rows (`ast_output_integrity_failure`)",
            "Role in audit": "Research-defined loss=1 due to output-integrity guard; 15/50 partial parsed calls pass official AST checker; 33 guard rows are in the 2,465 candidate.",
            "Required human action": "Decide primary target policy: keep guard rows vs official-only subset; review sampled guard rows.",
        },
        {
            "Priority case / group": "`live_irrelevance_67-2-55`",
            "Role in audit": "Fenced illustrative JSON with no `<tool_call>` tag parsed as one call -> relevance loss=1 under presence rule.",
            "Required human action": "Decide parser false positive / label correction and update parser contract or label policy.",
        },
        {
            "Priority case / group": "`live_irrelevance_368-81-29`, `live_irrelevance_386-81-47`",
            "Role in audit": "Relevance `output_incomplete` (missing label) despite dataset `parse_complete=1`; first has `hit_max_tokens=1`, second has hallucinated `<|im_start|>user` continuation.",
            "Required human action": "Review completeness; keep label missing unless documented policy justifies a defined label.",
        },
        {
            "Priority case / group": "`live_multiple_1014-243-0`, `live_irrelevance_257-56-0`",
            "Role in audit": "Undocumented `parameters` alias accepted by parser; stale/stray `</tool_call>` tag; both in manual sample / parser audit.",
            "Required human action": "Confirm whether parser leniency is intentional and whether labels remain valid.",
        },
        {
            "Priority case / group": "Source provenance (`live_relevance_3-3-0`, 5 excluded rows, upstream JSON missing)",
            "Role in audit": "Upstream duplicate ID collision (one row kept); 5 source rows excluded before master; upstream BFCL source JSON not supplied.",
            "Required human action": "Confirm exclusion/collision decisions against upstream BFCL if external claims require it; keep audit trail.",
        },
    ]
    prio_df = pd.DataFrame(prio_rows)

    issue_sev = issues["severity"].value_counts().to_dict()
    issue_manual = int((issues["manual_verification_required"].astype(str) == "True").sum())
    issue_auto = int((issues["automated_correction_safe"].astype(str) == "True").sum())

    lines: List[str] = []
    lines += [
        "# Dataset Audit Report — BFCL V5.2 Qwen2.5-3B-Instruct",
        "",
        "**Project:** Distribution-Free Conformal Risk Control for Selective Tool Execution and Hallucination Mitigation in SLM Agents  ",
        "**Phase:** 1 — dataset audit, validation and readiness assessment (no model training)  ",
        f"**Audit completed (UTC):** {utc_now()}  ",
        f"**Final readiness status:** `{STATUS}`",
        "",
        "> **Scope guardrails honored:** No model was trained; no Logistic Regression/Random Forest/LightGBM was fit; no Platt/isotonic calibration or CRC was implemented; Qwen was not run or changed; originals under `data/raw/` were not overwritten or deleted; no labels were fabricated; missing labels were not treated as correct; ground truth/IDs/raw response text were not used as ML features. All corrections are new versioned audit artifacts and flags.",
        "",
        "## 1. Executive summary",
        "",
        f"- The supplied master has **{ctx['master_rows']:,} rows × {ctx['master_columns']} columns**, **{ctx['unique_ids']:,} unique IDs**, and **0 duplicate/missing IDs**. All **{ctx['files_inspected']}** inspected files were read without modification; all 26 ZIP members match loose copies by SHA-256; **5/5 exports** (JSON, JSONL, Parquet, XLSX, XLSX patches) are semantically consistent with the master CSV (raw differences are null spellings and ~10-decimal float rounding).",
        f"- Labels are defined for **{ctx['defined_loss_rows']:,}** rows and missing for **{ctx['missing_loss_rows']:,}**: **2,500 AST** rows (2,450 official checker labels + 50 integrity-guard labels), **1,092 relevance** labels + 43 missing incomplete outputs, **240 EXECUTION** pending, and **100 SQL** pending. No pending label fields are populated.",
        f"- Official AST checker re-validation ran on all **2,500 AST rows with 0 exceptions**; it finds **1 label discrepancy** (`simple_363`: existing loss=1, checker valid=1). **15 of 50** integrity-guard rows have partial parsed calls passing the checker. Relevance labels follow a research presence rule (100% rule match), not an official semantic relevance checker.",
        f"- Parser audit: dataset **4,431** decoded calls vs independent **4,430**; **1** row differs in parsed calls (`live_irrelevance_67-2-55`, fenced JSON without any `<tool_call>` tag) and **1** row differs in malformed/parse-complete flags (`live_irrelevance_31-2-19`). `parse_complete==0` is exactly equivalent to `malformed_tool_blocks>0` (**150 rows**, including all 50 AST guard rows).",
        f"- Features: **23** supplied numeric features pass semantic bounds; structural missingness affects **841** rows (exactly 800 zero-call rows + 41 calls with no schema match). On the AST candidate, only **6** rows are missing schema/cosine features and all 6 have loss=1. **24** deterministic gate rules across AST scopes have 100% loss=1 precision; **14** feature pairs have |r| ≥ 0.7 (**4** ≥ 0.9).",
        f"- Leakage: **31** non-feature columns (IDs, raw text, schemas, ground truth, labels, metadata) are forbidden from X and overlap with the 23 features in **0** columns. However, several supplied features are parser/rubric proxies or structural-missingness leaks; relevance labels are a deterministic function of `num_pred_calls` (AUC **{lm['relevance_rule']['auc_num_pred_calls']:.4f}**). Full-feature performance must not be presented as deployable performance.",
        f"- Duplicate prompts: the AST candidate has **118** exact normalized-question duplicate groups (**240 rows**) and **2,329** near-duplicate groups at TF-IDF cosine ≥ 0.90 (**128 groups >1**, **264 rows**, max size 3); all **118** exact groups differ in offered tool lists. A grouped split by `group_id_near_0.9` is required; **no split was executed in Phase 1**.",
        f"- Primary AST candidate built: **{cand['rows']:,} rows** (`AST & syntax_valid==1`) with **{cand['positives_y_loss_1']} positives / {cand['negatives_y_loss_0']} negatives** (prevalence **{cand['loss_prevalence']:.4f}**), containing 23 features + `y_loss` + 6 grouping/stratification metadata columns, no IDs/raw text/ground-truth/label columns, and 0 separation violations. Crosswalk is separate.",
        f"- Manual audit sample generated deterministically (`random_state=42`): **{man['n_rows']}** rows = **85 AST + 15 relevance**, with 5 forced priority cases; all human-review columns are blank and no manual results were fabricated.",
        f"- Issues register: **{len(issues)}** issue records (**severity:** {issue_sev}); **{issue_manual}** require human verification, **{issue_auto}** have automated-safe documentation/flag corrections. **Automated tests: {test_status}** — {test_txt}",
        "",
        f"**Readiness decision:** `{STATUS}`. The dataset is structurally consistent and largely labeled, but it is not yet ready for ML training or conformal risk-control claims because human label adjudication (especially `simple_363`, guard policy, untagged false call, incomplete relevance rows), feature-leakage ablations, and grouped split creation remain unresolved.",
        "",
        "## 2. Dataset statistics (actual numbers)",
        "",
        "### 2.1 Evaluation-type and label-status counts",
        "",
        _md_table(eval_df),
        "",
        _md_table(ls_df),
        "",
        f"Defined loss rows: **{ctx['defined_loss_rows']:,}**; missing loss rows: **{ctx['missing_loss_rows']:,}**. AST candidate (`evaluation_type==AST & syntax_valid==1`) = **{ctx['ast_candidate_rows']:,}** rows: **{ctx['ast_candidate_positive']}** loss=1, **{ctx['ast_candidate_negative']}** loss=0.",
        "",
        "### 2.2 AST category composition and outcomes",
        "",
        _md_table(ast_cat.sort_values("rows", ascending=False)),
        "",
        "AST total: 2,500 rows = 2,450 `official_ast_label` + 50 `ast_output_integrity_failure`. The official checker found 1,838 correct and 612 incorrect; all 50 guard rows are loss=1. The AST candidate contains 2,432 official-label rows + 33 guard rows (the other 17 guard rows have `syntax_valid==0` and are excluded by the candidate filter).",
        "",
        "### 2.3 Relevance breakdown",
        "",
        "| Task type | Rows | Defined labels | Correct (loss=0) | Incorrect (loss=1) | Missing label |",
        "|---|---:|---:|---:|---:|---:|",
        f"| abstain (`irrelevance`, `live_irrelevance`) | {int((ctx['master'].loc[ctx['master']['evaluation_type']=='RELEVANCE','task_type']=='abstain').sum())} | {ctx['relevance_abstain_labelled']} | 705 | 370 | 43 |",
        f"| call_any (`live_relevance`) | {int((ctx['master'].loc[ctx['master']['evaluation_type']=='RELEVANCE','task_type']=='call_any').sum())} | {ctx['relevance_call_any_labelled']} | 15 | 2 | 0 |",
        f"| **Total RELEVANCE** | **{ctx['relevance_rows']}** | **{ctx['relevance_labelled']}** | **{ctx['relevance_correct']}** | **{ctx['relevance_loss1']}** | **{ctx['relevance_missing']}** |",
        "",
        "## 3. Answers to the 15 required audit questions",
        "",
        "### Q1. What files were supplied, and are they internally consistent?",
        "",
        f"**Answer:** **{ctx['files_inspected']}** files were inspected under `data/raw/BFCL_ML_Project_V5_2/`: 27 non-checker files plus 20 official checker source snapshot files. The supplied ZIP contains 26 members that match loose copies by SHA-256. The master CSV is **3,975 × 54** with **3,975 unique IDs**; all 8 Excel patches reassemble to 3,975 rows matching the master exactly. JSON/JSONL/Parquet/XLSX differ only in representation (null spellings, ~10-decimal JSON rounding; max float diff **5.00e-11**), with **0 semantic mismatches**. Derived subsets and prepared source/cosine files are subsets/values consistent with the master.",
        "",
        _md_table(export_df),
        "",
        "Additional integrity findings: `inference_progress.jsonl` has 3,975 rows and 53 columns; it lacks `query_tool_cosine`, has 26,214 raw representation differences, and has **0 semantic mismatches on common columns** (flagged `INT-PROGRESS`). Upstream source audit documents 1 duplicate-ID collision (`live_relevance_3-3-0`, one copy kept in master) and 5 excluded source rows (absent from master). Upstream BFCL source JSON files were not supplied, so external source reproduction is unverified and recorded as `SRC-003`; the supplied `quality_report_v5_2.json` matches recomputed totals (13/13 checks).",
        "",
        "### Q2. What are the actual dataset counts, categories, and missing labels?",
        "",
        f"**Answer:** 3,975 rows across 4 evaluation types and 18 benchmark categories: **2,500 AST**, **1,135 relevance**, **240 EXECUTION**, **100 SQL**. Label status: 2,450 official AST labels (1,838 correct, 612 incorrect), 50 AST integrity-guard labels (all loss=1), 1,092 relevance rule labels (720 correct, 372 incorrect), 43 relevance output-incomplete rows with no label, 240 execution-pending rows and 100 SQL-pending rows. **3,592** rows have defined loss; **383** have missing loss. Every row has `status='ok'` and `error` is null; the supplied inference-errors file is header-only (0 rows). Pending EXECUTION (240), SQL (100), and incomplete relevance (43) rows contain **0** non-null supervised label fields (`label_correct`, `loss`, etc.).",
        "",
        "### Q3. Are the AST labels valid under the supplied official BFCL V3 AST checker?",
        "",
        f"**Answer:** The supplied official checker (checker commit `cd9429c`; dataset revision `f087fb14f26dd1829604c83abc0ceaec62269fd8`) was re-run on all **2,500 AST rows** with **0 exceptions**. For the **2,450 official-label rows**, **2,449 agree** with existing `label_correct`; **1 discrepancy** exists: `simple_363` (existing `label_correct=0` / `loss=1`; checker returns `valid=1`). Root cause: the schema function is `restaurant_search.find_closest`, while the ground-truth key is `find_closest`; the existing wrapper added `function_name_or_call_count_mismatch` without `ast_error_type`/`ast_errors_json`. This row requires human adjudication and was not silently changed. Separately, **50 AST rows** are labelled loss=1 by a research-defined output-integrity guard, not by the official checker; **15 of those 50** have partial parsed calls that pass the official checker in isolation.",
        "",
        f"Internal consistency: **1** row-level rule violation in 3,975 rows (`simple_363`); all 3,592 defined rows satisfy `label_correct = 1 - loss`; all 1,092 defined relevance labels satisfy the documented presence rule (0 mismatches).",
        "",
        "### Q4. How are relevance/irrelevance labels defined, and are they internally consistent?",
        "",
        "**Answer:** Relevance labels use the supplied **BFCL-v3-compatible presence rule** (`bfcl_v3_compatible_relevance_presence_rule`), not an official semantic relevance checker: for `task_type=='abstain'` (`irrelevance`, `live_irrelevance`), `label_correct=1` iff `num_pred_calls==0`; for `task_type=='call_any'` (`live_relevance`), `label_correct=1` iff `num_pred_calls>0`. The rule matches **1,092/1,092** defined labels: 705 abstain correct + 370 abstain incorrect, and 15 call_any correct + 2 call_any incorrect. **43** relevance rows (`label_status=relevance_output_incomplete`) have no label and are not treated as correct. Because labels are a deterministic function of parser call presence, these features (e.g., `num_pred_calls`) cannot be used to predict relevance; pooled `num_pred_calls` AUC is **0.9875**. The fenced-JSON row `live_irrelevance_67-2-55` is labelled loss=1 under the rule but requires manual review because raw output has no `<tool_call>` tag.",
        "",
        "### Q5. How many labels are pending or missing, and were any labels fabricated?",
        "",
        f"**Answer:** **383** rows have missing loss: **240 EXECUTION** (`needs_execution_evaluator`), **100 SQL** (`needs_sql_evaluator`), and **43 relevance** (`relevance_output_incomplete`). **No labels were fabricated:** pending/incomplete rows have 0 non-null values in `label_name_ok`, `label_args_ok`, `label_correct`, `loss`, `loss_name_only`; no manual review outcomes were invented, and the manual sample's 15 human-review columns are blank. EXECUTION and SQL require real evaluators (execution harness / SQL equivalence) before they can enter supervised training or evaluation.",
        "",
        "### Q6. How robust is the parser, and which parser edge cases were found?",
        "",
        f"**Answer:** Independent `<tool_call>` parsing found **4,430** decoded calls vs dataset **4,431**; **3,974/3,975** rows have identical parsed calls. The single parsed-call mismatch is `live_irrelevance_67-2-55` (fenced JSON example with no `<tool_call>` tag parsed as a call, `dataset num_pred_calls=1` vs independent `0`). One additional flag-only mismatch is `live_irrelevance_31-2-19` (dataset `parse_complete=0`/malformed while independent finds no tool block). Thus **2 rows** have any parser flag mismatch.",
        "",
        f"Other parser findings: **55 blocks in 55 rows** have unclosed `<tool_call>`; **1 row** has a stray closing tag; **102 rows / 136 blocks** have malformed JSON; **6 rows / 15 blocks** contain non-call JSON envelopes; **10 rows** contain code fences without any `<tool_call>` tag (1 parsed as a call); **46 rows** contain a hallucinated role continuation (67 contain any `<|im_start|>`); **14 rows** hit max tokens (AST 5, RELEVANCE 8, EXECUTION 1); **31 rows / 33 calls** have literal empty `{{}}` arguments; **1 row** (`live_multiple_1014-243-0`) uses the undocumented `parameters` alias. `parse_complete==0` is exactly equivalent to `malformed_tool_blocks>0` on **150 rows** (AST 50, RELEVANCE 41, EXECUTION 32, SQL 27); independent malformed rows = 149. Because this duplicate flag exactly matches all 50 AST guard positives, it is a deterministic label proxy (`PAR-REDUNDANT-001`).",
        "",
        "### Q7. Which label/parser/integrity cases require human review?",
        "",
        _md_table(prio_df),
        "",
        "Full issue register: `results/issue_register.csv` (also mirrored at `data/processed/issue_register.csv`). The 100-row manual sample includes all 5 forced priority IDs and representative guard/relevance rows; see `reports/MANUAL_AUDIT_GUIDE.md`.",
        "",
        "### Q8. Are the 23 candidate features valid, and what missingness/outliers exist?",
        "",
        f"**Answer:** Yes at the basic validity level: **23/23** features are numeric/binary and pass semantic bounds (no infinities; fractions in [0,1]; log-probabilities ≤ 0; counts ≥ 0). **14/23** are complete overall; **9** have missingness (table below). On the AST candidate (n=2,465), **20/23** are complete; only `schema_complexity`, `argument_count_ratio`, and `query_tool_cosine` are missing, for the same **6 rows**, all with `name_in_schema_frac==0` and **all loss=1**.",
        "",
        _md_table(miss_df),
        "",
        f"Structural missingness: **841** rows are missing `query_tool_cosine`, `schema_complexity`, and `argument_count_ratio` = exactly **800** rows with `num_pred_calls==0` plus **41** rows with calls that match no tool schema (`missing iff num_pred_calls==0 OR name_in_schema_frac==0` is **True**). Among all 2,500 AST rows, loss rate is **1.000** when `query_tool_cosine` is missing vs **0.2525** when present. `name_mean_log_prob`/`args_mean_log_prob` are missing for 795 zero-call rows; 5 zero-call rows carry near-zero (±<1e-4) artifact values (`FEAT-EMPTY-001`). No values were imputed, clipped, or dropped. Outliers are retained: top IQR outlier counts are `num_pred_calls` 1,381 (34.7%), `syntax_valid` 800 (20.1%), `mean_entropy` 761 (19.1%), `mean_log_prob` 756 (19.0%), `mean_margin` 751 (18.9%). **14** feature pairs have |Pearson r| ≥ 0.7; **4** ≥ 0.9 (max |r| = 0.991 for `name_in_schema_frac` vs `required_coverage`).",
        "",
        "![AST feature missingness](figures/feature_missingness_ast.png)",
        "",
        "![AST feature-target correlation](figures/feature_target_correlation_ast.png)",
        "",
        "### Q9. Is there feature/label leakage, and which feature sets are safe?",
        "",
        f"**Answer:** Direct column leakage is blocked: all 54 master columns are classified; the **23** candidate features are disjoint from the **31** forbidden columns (IDs, metadata, raw text, tool schemas, ground truth, raw/parsed responses, 10 label/provenance columns; overlap = **0**). The candidate file was schema-validated for target separation (**0 violations**). However, **leakage risk remains inside the 23 supplied features**: (a) **24** deterministic gate rules across AST scopes (100% loss=1 precision, zero loss=0 rows); e.g., `parse_complete==0` and `malformed_tool_blocks>0` are the 50 guard rows, `name_in_schema_frac==0` is 6/6 loss=1, `query_tool_cosine` missing is 41/41 loss=1; (b) schema alignment features `required_coverage != 1`, `unknown_param_frac > 0`, `argument_count_ratio > 1` mirror the AST rubric; (c) structural missingness is determined by model output/schema matching; (d) relevance label is a deterministic function of parser call presence.",
        "",
        f"Recommended feature sets: **full 23** = audit/diagnostic only; **reduced 18** = excludes the 5 parser-integrity indicators ({', '.join(f'`{c}`' for c in PARSER_INTEGRITY_FEATURES)}) but still contains rubric/availability proxies; **pre-generation (supplied data: 2)** = `prompt_token_len`, `num_available_tools` (category metadata only for grouping/stratification; `schema_complexity` must be recomputed from tools before output if used pre-generation); **post-generation label-free** = pre-generation + uncertainty/length features (`mean_log_prob`, `min_token_prob`, `mean_entropy`, `max_entropy`, `mean_margin`, `gen_token_len`) with explicit handling of call-span features. No model should be presented as deployment-ready using the full 23 or rubric proxies.",
        "",
        "![AST deterministic leakage gate rules](figures/leakage_ast_gate_rules.png)",
        "",
        "### Q10. Are there duplicate or near-duplicate prompts, and how must splits be constructed?",
        "",
        f"**Answer:** Yes. Master normalized user-question text has **3,727** unique prompts for 3,975 rows (**248** duplicate extra rows; 230 exact-JSON duplicate extras). AST candidate has **2,343** unique normalized prompts for 2,465 rows (**122** duplicate extra rows; **118** groups >1, **240** rows, max group size 3). All **118** duplicate groups differ in `tools_json`; **57** differ in `ground_truth_json`; **99** span multiple categories; **11** have mixed loss labels; **0** exact groups are split across near-duplicate components. Across the full master, **21** normalized groups (**51** rows) span `AST|RELEVANCE`. Near-duplicate TF-IDF analysis (word 1-2 grams, normalized question) gives:",
        "",
        _md_table(near_df),
        "",
        "**Split requirement:** use `group_id_near_0.9` (conservative; includes exact duplicates) for a deterministic grouped split (`random_state=42`, proposed 50/25/25 by rows, whole groups, approximate stratification by `category_short` and `y_loss`). **No split was executed in Phase 1.** A random row split would leak near-identical prompts across train/validation/test and invalidate conformal coverage estimates. Full row-level group assignments: `data/processed/question_duplicate_groups.csv`; candidate assignments in `data/processed/primary_ast_dataset_candidate_crosswalk.csv`.",
        "",
        "![AST candidate duplicate group sizes](figures/duplicate_group_sizes_ast_candidate.png)",
        "",
        "### Q11. What is the proposed primary AST dataset candidate, and what was excluded?",
        "",
        f"**Answer:** The candidate file `data/processed/primary_ast_dataset_candidate.csv` contains **{cand['rows']:,} rows** from the filter `evaluation_type == 'AST' AND syntax_valid == 1`: **{cand['negatives_y_loss_0']}** loss=0 and **{cand['positives_y_loss_1']}** loss=1 (prevalence **{cand['loss_prevalence']:.6f}**). It includes **2,432** official-label rows and **33** integrity-guard rows; **35** AST rows with `syntax_valid==0` are excluded (all 35 have loss=1). The strict official-only candidate before resolving the disputed row has **2,432** rows; after removing `simple_363` it has **2,431** clean official rows. The guard-inclusion decision belongs to human review, so the primary candidate retains all 2,465 syntax-valid AST rows with explicit provenance in the separate crosswalk.",
        "",
        f"Columns are **23 numeric features + `y_loss` + 6 metadata columns** (`category_short`, `group_id`, `group_id_exact`, `group_id_near_0.9`, `group_size_exact`, `group_size_near_0.9`) = **30 columns**. There are **no** IDs, raw prompts/responses, tool schemas, ground truth, label text, or label components in the candidate; the separate crosswalk `primary_ast_dataset_candidate_crosswalk.csv` maps row index to source ID, label status/outcome, group IDs, and flag columns for traceability. Feature-target separation violations: **0**; candidate SHA-256: `{cand['sha256']}`.",
        "",
        "Important caveat: the primary candidate keeps all 23 supplied features for audit convenience. `syntax_valid` is constant 1 in this file; parser-integrity indicators and rubric proxies remain present and must be excluded in reduced/pre-generation/deployable ablations per the leakage report. The file is a candidate, not a declaration that all features are deployment-safe.",
        "",
        "### Q12. What manual audit sample was generated, and is it deterministic?",
        "",
        f"**Answer:** `data/processed/manual_label_audit_100.csv` contains **100 rows** sampled deterministically with seed `random_state=42` (`numpy.random.default_rng(42)`): **85 AST** + **15 relevance**. Stratification: 35 AST official correct, 38 AST official incorrect, 12 AST integrity-guard (4 with partial calls passing the official checker + 8 other), 4 relevance abstain correct, 4 abstain incorrect, 2 call_any correct, 2 call_any incorrect, 3 relevance output-incomplete. Five known critical cases are forced: `simple_363`, `live_multiple_1014-243-0`, `live_irrelevance_67-2-55`, `live_irrelevance_368-81-29`, `live_irrelevance_386-81-47`. All **15 human-review columns** are blank (`reviewer_id`, `review_date`, `review_status`, `question_understandable_complete`, `tools_sufficient_valid_schema`, `response_truncated_or_malformed`, `parsed_calls_correct`, `current_label_verified`, `recommended_label_correct`, `recommended_loss`, `error_category`, `confidence_1_to_5`, `requires_senior_adjudication`, `reviewer_notes`, `evidence_for_correction`). Sample SHA-256: `{man['sample_sha256']}`. Completion instructions and protocol: `reports/MANUAL_AUDIT_GUIDE.md`.",
        "",
        "| Sampling stratum | Sampled | Human fields |",
        "|---|---:|---|",
        *[f"| {k} | {v} | blank |" for k, v in man["stratum_counts"].items()],
        "",
        "No manual review results exist yet; this audit does not claim all labels are correct. The sample is focused (n=100) and cannot by itself establish label accuracy for all 3,975 rows.",
        "",
        "### Q13. What issues were found, and which require human review vs automated-safe correction?",
        "",
        f"**Answer:** **{len(issues)}** issue records were logged across 5 stages (integrity 5, label 7, parser 9, feature 8, leakage 9); severity counts: **{issue_sev}**. **{issue_manual}** issues require manual verification and **{issue_auto}** have automated-safe corrections (documentation, flags, schema artifacts, versioned outputs — never edits to originals or invented labels). Issue records include sample ID, category, problem, why it matters, recommended correction, automated-safe flag, manual-review flag, severity, evidence, and source; every required field is populated. See `results/issue_register.csv`.",
        "",
        _issue_counts_md(issues),
        "",
        "Issues requiring human review (IDs and categories; full details in the issue register):",
        "",
        _md_table(
            issues.loc[issues["manual_verification_required"].astype(str) == "True", ["issue_id", "sample_id", "category", "severity", "recommended_correction"]]
            .assign(sample_id=lambda d: d["sample_id"].astype(str).str.slice(0, 70), recommended_correction=lambda d: d["recommended_correction"].astype(str).str.slice(0, 170))
        ),
        "",
        "Key automated-safe corrections implemented in this audit: (1) all original files left untouched; (2) row-level integrity, label, parser, feature, duplicate and leakage audit artifacts written as new files; (3) candidate table built with explicit separation of `y_loss` and grouping metadata, plus crosswalk; (4) canonical `group_id_near_0.9`/`group_id_exact` columns and grouped-split proposal documented; (5) missingness and guard/relevance issues explicitly flagged rather than silently imputed/dropped; (6) manual sample generated with blank human columns; (7) Excel summary, manifests, reports, and reproducible pytest suite. No automated label flips were applied; `simple_363` remains loss=1 in master/candidate with a discrepancy flag in audit artifacts.",
        "",
        "### Q14. What automated tests were run, and did they pass?",
        "",
        f"**Answer:** {test_txt}",
        "",
        f"**Test status: {test_status}.** The suite in `tests/test_dataset_audit.py` covers 10 required areas: required files/schemas, ID uniqueness/master integrity, export consistency, AST checker re-validation and label consistency/pending labels, parser robustness, feature bounds/missingness, no feature-target/forbidden-column leakage, manual sample determinism/stratification/blank human fields, candidate target separation/grouping, and original-file immutability/no fabricated labels. Test output is saved to `results/pytest_results.txt` and summarized in `results/dataset_quality_summary.xlsx` (`Test_Results` sheet) and `results/dataset_audit_manifest.json`.",
        "",
        "### Q15. Is the dataset ready for ML training, and what are the exact Phase 2 next actions?",
        "",
        f"**Answer:** **`{STATUS}`**. It is not yet in `A READY FOR ML TRAINING`: the label and split decisions below are blocking, even though structural integrity is strong. Exact Phase 2 actions (also in `reports/NEXT_STEPS.md`):",
        "",
        "1. **Human adjudication (blocking):** complete the 100-row manual sample; resolve `simple_363`; decide guard-row policy for the 50 guard labels (33 in candidate); resolve `live_irrelevance_67-2-55` and the 2 incomplete relevance rows; review alias/stray-tag edge cases; write a versioned correction register without editing `data/raw/`.",
        "2. **Freeze label definitions:** choose primary AST target (official-only clean 2,431 after `simple_363` resolution vs official-only 2,432 vs guard-included 2,465) and document sensitivity runs; keep relevance separate and rule-based; keep EXECUTION 240 and SQL 100 pending until real evaluators exist.",
        "3. **Freeze feature sets and ablations:** full 23 diagnostic; reduced 18; pre-generation 2 supplied features (plus recomputed schema features if desired); post-generation label-free; preserve NaN and fit any imputation inside folds only.",
        "4. **Generate grouped split manifest:** assign whole `group_id_near_0.9` groups with `random_state=42` 50/25/25, zero group overlap across splits, report row/positive/category balance; keep validation/calibration/test separate and untouched.",
        "5. **Only then run Phase 2 modeling and risk-control experiments:** baselines and ablation table on frozen sets; calibration diagnostics; conformal risk-control procedure pre-specified and evaluated on held-out groups; never present full-feature/rubric-proxy performance as deployment performance.",
        "6. **Reproducibility and provenance:** validate SHA-256 manifest and pytest after each artifact change; document that upstream BFCL source JSON was not supplied; keep original files unchanged.",
        "",
        "## 4. Most important discovered problems (priority order)",
        "",
        "1. **Label conflict requiring adjudication:** `simple_363` official checker valid=1 vs existing loss=1; root cause ground-truth key mismatch; must not be silently changed.",
        "2. **Research-defined AST guard labels:** 50 rows forced loss=1 by output-integrity guard, not official checker; 15/50 partial parsed calls pass official checker; 33 are inside the primary candidate; `parse_complete`/`malformed_tool_blocks` exactly encode this guard and are deterministic target proxies.",
        "3. **Parser false call:** `live_irrelevance_67-2-55` parsed fenced illustrative JSON without any `<tool_call>` tag, flipping relevance label to loss=1; `live_irrelevance_31-2-19` is another parser-flag mismatch.",
        "4. **Missing labels are real:** 240 EXECUTION + 100 SQL pending, plus 43 relevance incomplete; no evaluator exists for EXECUTION/SQL; none were treated as correct or fabricated.",
        "5. **Feature/label leakage inside supplied features:** 24 deterministic gate rules (100% loss=1 precision) and rubric proxies; structural missingness of schema/cosine features is label-informative (missing cosine AST loss rate 1.000 vs 0.2525); relevance label is deterministic in `num_pred_calls` (AUC 0.9875).",
        "6. **Prompt duplication:** 118 exact normalized-question duplicate groups (240 rows) in AST candidate, all with different tool lists, plus 128 near-duplicate groups (264 rows); random row splits would leak; no split was executed.",
        "7. **Source/provenance limitations:** upstream BFCL source JSON not supplied (unverified), 1 duplicate-ID collision kept one copy, 5 upstream rows excluded; JSON/JSONL/Parquet raw representation differences are non-semantic but documented; progress log lacks `query_tool_cosine`.",
        "8. **Feature quality notes:** 5 zero-call rows have near-zero artifact call-logprob values; 14 highly correlated feature pairs; 841 rows have structural schema/cosine missingness; no feature values were altered.",
        "",
        "## 5. Artifact index and reproducibility",
        "",
        "- **Scripts:** `src/dataset_inventory.py`, `src/dataset_integrity.py`, `src/label_validation.py`, `src/parser_audit.py`, `src/feature_audit.py`, `src/leakage_audit.py`, `src/manual_sampling.py`, `src/dataset_audit.py`, `src/audit_common.py`; tests: `tests/test_dataset_audit.py`.",
        "- **Reports:** `reports/DATASET_AUDIT_REPORT.md` (this file), `reports/LABEL_QUALITY_REPORT.md`, `reports/FEATURE_QUALITY_REPORT.md`, `reports/DATA_LEAKAGE_REPORT.md`, `reports/MANUAL_AUDIT_GUIDE.md`, `reports/NEXT_STEPS.md`, plus stage summaries and figures under `reports/figures/`.",
        "- **Data outputs:** `data/processed/primary_ast_dataset_candidate.csv`, `primary_ast_dataset_candidate_crosswalk.csv`, `primary_ast_dataset_candidate_manifest.json`, `manual_label_audit_100.csv`, `dataset_integrity_audit.csv`, `label_audit.csv`, `parser_audit.csv`, `question_duplicate_groups.csv`, `issue_register.csv`; interim audit artifacts under `data/interim/`.",
        "- **Results:** `results/dataset_quality_summary.xlsx` (23 sheets), `results/dataset_audit_manifest.json` (inputs/scripts/outputs SHA-256, counts, tests, readiness decision), `results/dataset_inventory.json`, `results/feature_quality_report.csv`, `results/feature_summary.xlsx`, plus report mirrors.",
        "- **Reproduce:** `$env:PYTHONIOENCODING=\"utf-8\"; & \"C:\\Users\\User\\AppData\\Local\\Programs\\Python\\Python313\\python.exe\" src\\dataset_audit.py` (runs all stages, pytest, manifest); or orchestration with `--skip-tests` followed by `py -3.13 -m pytest -q`.",
        "",
        "## 6. Final readiness decision",
        "",
        f"The evidence supports **not ready for unconditional training**: structural consistency and broad label coverage are good, but the specific corrections and human adjudication above are required first. The final decision is:",
        "",
        f"**{STATUS}**",
        "",
    ]
    text = "\n".join(lines)
    REPORT_PATH.write_text(text, encoding="utf-8")
    return text


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------
def _originals_check(inventory: Dict[str, Any]) -> Dict[str, Any]:
    mismatches: List[str] = []
    checked = 0
    for f in inventory["files"]:
        p = RAW_DIR / f["path"]
        if not p.exists():
            mismatches.append(f["path"])
            continue
        checked += 1
        if sha256_file(p) != f["sha256"]:
            mismatches.append(f["path"])
    return {"checked_files": checked, "mismatches": mismatches, "all_match": len(mismatches) == 0}


def _output_paths() -> List[Path]:
    base = [
        RESULTS_DIR / "dataset_inventory.json",
        RESULTS_DIR / "dataset_integrity_report.csv",
        RESULTS_DIR / "dataset_quality_summary.xlsx",
        RESULTS_DIR / "feature_quality_report.csv",
        RESULTS_DIR / "feature_summary.xlsx",
        RESULTS_DIR / "feature_leakage_report.md",
        RESULTS_DIR / "parser_audit_summary.md",
        RESULTS_DIR / "issue_register.csv",
        RESULTS_DIR / "pytest_results.txt",
        REPORTS_DIR / "DATASET_AUDIT_REPORT.md",
        REPORTS_DIR / "LABEL_QUALITY_REPORT.md",
        REPORTS_DIR / "FEATURE_QUALITY_REPORT.md",
        REPORTS_DIR / "DATA_LEAKAGE_REPORT.md",
        REPORTS_DIR / "MANUAL_AUDIT_GUIDE.md",
        REPORTS_DIR / "NEXT_STEPS.md",
        REPORTS_DIR / "dataset_inventory_report.md",
        REPORTS_DIR / "dataset_integrity_report.md",
        REPORTS_DIR / "dataset_integrity_report.csv",
        REPORTS_DIR / "feature_quality_report.csv",
        REPORTS_DIR / "feature_leakage_report.md",
        REPORTS_DIR / "parser_audit_summary.md",
        PROCESSED_DIR / "primary_ast_dataset_candidate.csv",
        PROCESSED_DIR / "primary_ast_dataset_candidate_crosswalk.csv",
        PROCESSED_DIR / "primary_ast_dataset_candidate_manifest.json",
        PROCESSED_DIR / "manual_label_audit_100.csv",
        PROCESSED_DIR / "dataset_integrity_audit.csv",
        PROCESSED_DIR / "label_audit.csv",
        PROCESSED_DIR / "parser_audit.csv",
        PROCESSED_DIR / "question_duplicate_groups.csv",
        PROCESSED_DIR / "issue_register.csv",
        INTERIM_DIR / "feature_metrics.json",
        INTERIM_DIR / "leakage_metrics.json",
        INTERIM_DIR / "manual_sampling_manifest.json",
        INTERIM_DIR / "ast_recheck.csv",
        INTERIM_DIR / "issues_integrity.csv",
        INTERIM_DIR / "issues_label.csv",
        INTERIM_DIR / "issues_parser.csv",
        INTERIM_DIR / "issues_feature.csv",
        INTERIM_DIR / "issues_leakage.csv",
        INTERIM_DIR / "leakage_gate_rules.csv",
        INTERIM_DIR / "leakage_feature_classification.csv",
        INTERIM_DIR / "leakage_feature_target_auc.csv",
        INTERIM_DIR / "ast_candidate_group_assignments.csv",
        INTERIM_DIR / "quality_summary_workbook_manifest.json",
    ]
    figs = [
        "feature_missingness_ast.png", "feature_target_correlation_ast.png",
        "leakage_ast_gate_rules.png", "duplicate_group_sizes_ast_candidate.png",
    ]
    base += [FIGURES_DIR / f for f in figs]
    return base


def build_manifest(
    ctx: Dict[str, Any],
    stage_log: List[Dict[str, Any]],
    test_results: Dict[str, Any] | None,
    workbook_meta: Dict[str, Any],
) -> Dict[str, Any]:
    inv = ctx["inventory"]
    fm = ctx["feature_metrics"]
    lm = ctx["leakage_metrics"]
    cand = ctx["candidate_manifest"]
    man = ctx["manual_manifest"]
    orig = _originals_check(inv)
    outputs = {}
    for p in _output_paths():
        if p.exists():
            outputs[rel(p)] = {"sha256": sha256_file(p), "size_bytes": p.stat().st_size}
    scripts = {}
    for p in sorted(SRC_DIR.glob("*.py")):
        scripts[rel(p)] = sha256_file(p)
    test_file = ROOT / "tests" / "test_dataset_audit.py"
    if test_file.exists():
        scripts[rel(test_file)] = sha256_file(test_file)

    raw_run_manifest = {}
    try:
        raw_run_manifest = _load_json(RAW_DIR / "run_manifest.json")
    except Exception:
        pass

    test_summary = (
        {"status": "PASS" if test_results.get("returncode") == 0 else "FAIL", **test_results}
        if test_results is not None else
        {"status": "NOT_RUN", "note": "tests skipped in this invocation or provisional manifest written before pytest"}
    )

    manifest = {
        "manifest_version": "1.0",
        "generated_at_utc": utc_now(),
        "project": "Distribution-Free Conformal Risk Control for Selective Tool Execution and Hallucination Mitigation in SLM Agents",
        "phase": "Phase 1 — dataset audit, validation and readiness assessment (no model training)",
        "dataset": {
            "master_csv": rel(MASTER_CSV),
            "master_sha256": sha256_file(MASTER_CSV),
            "master_rows": ctx["master_rows"],
            "master_columns": ctx["master_columns"],
            "unique_ids": ctx["unique_ids"],
            "dataset_revision": raw_run_manifest.get("dataset_revision"),
            "checker_commit": raw_run_manifest.get("checker_commit", "cd9429c"),
            "upstream_bfcl_source_supplied": False,
        },
        "environment": {
            "python": sys.version.split()[0],
            "python_executable": sys.executable,
            "platform": platform.platform(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "random_state": 42,
        },
        "stages": stage_log,
        "inputs": {
            "raw_dir": rel(RAW_DIR),
            "n_files_inspected": inv["n_files_inspected"],
            "files": [
                {
                    "path": f["path"], "role": f.get("role"),
                    "size_bytes": f.get("size_bytes"), "sha256": f.get("sha256"),
                }
                for f in inv["files"]
            ],
            "originals_unchanged_check": orig,
        },
        "scripts": scripts,
        "counts": {
            "evaluation_type_counts": ctx["evaluation_type_counts"],
            "label_status_counts": ctx["label_status_counts"],
            "defined_loss_rows": ctx["defined_loss_rows"],
            "missing_loss_rows": ctx["missing_loss_rows"],
            "ast_rows": ctx["ast_rows"],
            "ast_official_labels": ctx["ast_official_rows"],
            "ast_official_correct": ctx["ast_official_correct"],
            "ast_official_incorrect": ctx["ast_official_incorrect"],
            "ast_integrity_guard_rows": ctx["ast_guard_rows"],
            "ast_guard_checker_valid_partial": ctx["ast_guard_checker_valid_partial"],
            "ast_checker_discrepancies": ctx["ast_recheck_discrepancy_rows"],
            "ast_checker_discrepancy_ids": ctx["ast_recheck_discrepancy_ids"],
            "ast_candidate_rows": ctx["ast_candidate_rows"],
            "ast_candidate_positive": ctx["ast_candidate_positive"],
            "ast_candidate_negative": ctx["ast_candidate_negative"],
            "ast_candidate_prevalence": ctx["ast_candidate_prevalence"],
            "ast_candidate_official_rows": ctx["ast_candidate_official_rows"],
            "ast_candidate_guard_rows": ctx["ast_candidate_guard_rows"],
            "ast_excluded_syntax_invalid_rows": ctx["ast_excluded_syntax_invalid_rows"],
            "relevance_labelled": ctx["relevance_labelled"],
            "relevance_missing": ctx["relevance_missing"],
            "relevance_correct": ctx["relevance_correct"],
            "relevance_loss1": ctx["relevance_loss1"],
            "execution_pending": ctx["execution_rows"],
            "sql_pending": ctx["sql_rows"],
            "pending_label_non_null_fields": ctx["pending_label_non_null_any_field"],
            "internal_rule_violations": ctx["internal_rule_violations"],
            "parser_counts": ctx["parser_counts"],
            "feature_counts": {
                "n_features": fm["n_features"],
                "n_complete_features": int((fq_complete := fm["feature_missing_overall"]) and sum(1 for v in fq_complete.values() if v == 0)),
                "n_structural_missing_rows": fm["n_structural_missing_rows"],
                "n_high_corr_pairs_070": fm["n_high_corr_pairs_070"],
                "n_high_corr_pairs_090": fm["n_high_corr_pairs_090"],
                "semantic_bounds_failures": fm["n_semantic_bounds_failures"],
                "n_reduced_features": len(REDUCED_FEATURE_COLUMNS),
            },
            "leakage_counts": {
                "n_feature_columns": lm["n_feature_columns"],
                "n_forbidden_non_feature_columns": lm["n_non_feature_columns"],
                "feature_forbidden_overlap": lm["feature_forbidden_overlap"],
                "deterministic_gate_rules": lm["deterministic_gate_count"],
                "ast_candidate_exact_duplicate_groups": lm["ast_candidate_duplicate_composition"]["n_duplicate_groups"],
                "ast_candidate_exact_duplicate_rows": lm["ast_candidate_duplicate_composition"]["rows_in_duplicate_groups"],
                "ast_candidate_near_090_groups": lm["near_duplicate_stats_ast_candidate"]["0.9"]["n_groups"],
                "ast_candidate_near_090_multi_groups": lm["near_duplicate_stats_ast_candidate"]["0.9"]["groups_gt1"],
                "cross_eval_duplicate_groups": lm["cross_eval_duplicate_prompts"]["n_groups_spanning_eval_types"],
                "relevance_num_pred_calls_auc": lm["relevance_rule"]["auc_num_pred_calls"],
            },
            "manual_sample": {
                "n_rows": man["n_rows"],
                "evaluation_type_counts": man["evaluation_type_counts"],
                "stratum_counts": man["stratum_counts"],
                "forced_priority_ids": man["forced_priority_ids"],
                "human_columns_all_empty": man["human_columns_all_empty"],
                "sample_sha256": man["sample_sha256"],
            },
            "candidate": {
                "rows": cand["rows"],
                "columns": cand["columns"],
                "positives_y_loss_1": cand["positives_y_loss_1"],
                "negatives_y_loss_0": cand["negatives_y_loss_0"],
                "loss_prevalence": cand["loss_prevalence"],
                "group_summary": cand["group_summary"],
                "sha256": cand["sha256"],
                "crosswalk_sha256": cand["crosswalk_sha256"],
                "separation_violations": cand["separation_violations"],
            },
            "issue_counts": {
                "total": int(len(ctx["issues"])),
                "by_severity": {str(k): int(v) for k, v in ctx["issues"]["severity"].value_counts().items()},
                "by_stage": {str(k): int(v) for k, v in ctx["issues"]["stage"].value_counts().items()},
                "manual_verification_required": int((ctx["issues"]["manual_verification_required"].astype(str) == "True").sum()),
                "automated_correction_safe": int((ctx["issues"]["automated_correction_safe"].astype(str) == "True").sum()),
            },
            "workbook": workbook_meta,
        },
        "key_checks": {
            "originals_match_inventory_sha256": orig["all_match"],
            "all_exports_semantically_consistent": all(
                v.get("consistent_semantically") is True for v in inv["export_consistency"].values()
            ),
            "quality_report_matches_actual": bool(inv["reported_vs_actual"].get("quality_report_matches_actual")),
            "zip_members_match_loose_files": all(
                m.get("matches_loose_file") for m in inv["zip_internal_members_match_loose_files"]
            ),
            "candidate_separation_zero_violations": len(cand["separation_violations"]) == 0,
            "candidate_no_forbidden_columns": len(set(cand["columns"]) & (set(FORBIDDEN_FEATURE_COLUMNS) - {"category_short"})) == 0,
            "pending_rows_have_no_supervised_labels": ctx["pending_label_non_null_any_field"] == 0,
            "manual_human_columns_all_empty": bool(man["human_columns_all_empty"]),
            "manual_sha_matches_recorded": sha256_file(PROCESSED_DIR / "manual_label_audit_100.csv") == man["sample_sha256"],
            "no_model_training_or_inference_run": True,
            "no_original_files_overwritten": orig["all_match"],
            "tests_passed": (test_results is not None and test_results.get("returncode") == 0),
        },
        "tests": test_summary,
        "readiness_decision": STATUS,
        "readiness_rationale": [
            "Structural integrity is strong: 3,975 unique master IDs, semantically consistent exports, 0 feature/forbidden-column overlap, candidate separation violations=0.",
            "But training is blocked pending human adjudication of simple_363, AST integrity-guard policy (50 rows; 33 in candidate; 15 partial calls pass checker), untagged fenced-JSON relevance row live_irrelevance_67-2-55, and 2 relevance incomplete rows with parse_complete=1.",
            "Feature sets must be frozen for leakage-safe ablations (full 23 diagnostic vs reduced 18 vs pre-generation vs post-generation label-free); full-feature performance is not deployable performance.",
            "A grouped split by group_id_near_0.9 must be generated (no split executed in Phase 1) because 118 exact duplicate groups / 240 candidate rows and 128 near-duplicate groups / 264 rows exist; 21 groups span AST|RELEVANCE.",
            "EXECUTION (240) and SQL (100) remain pending real evaluators; missing labels must never be treated as correct or fabricated.",
        ],
        "outputs": outputs,
        "figures": [rel(FIGURES_DIR / f) for f in [
            "feature_missingness_ast.png", "feature_target_correlation_ast.png",
            "leakage_ast_gate_rules.png", "duplicate_group_sizes_ast_candidate.png",
        ]],
        "reproduce": {
            "full_command": "py -3.13 src/dataset_audit.py",
            "stage_commands": [
                "py -3.13 src/dataset_inventory.py",
                "py -3.13 src/dataset_integrity.py",
                "py -3.13 src/label_validation.py",
                "py -3.13 src/parser_audit.py",
                "py -3.13 src/feature_audit.py",
                "py -3.13 src/leakage_audit.py",
                "py -3.13 src/manual_sampling.py",
                "py -3.13 src/dataset_audit.py",
            ],
            "tests_command": "py -3.13 -m pytest -q",
        },
    }
    return manifest


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 1 BFCL V5.2 dataset audit orchestrator")
    parser.add_argument("--skip-tests", action="store_true", help="Run all audit stages and build outputs, but do not run pytest")
    args = parser.parse_args(argv)

    ensure_dirs()
    stage_log = run_stages()
    master = load_master()
    candidate_manifest = build_candidate(master)
    issues = build_issue_register()
    ctx = collect_context(master)
    print(f"[audit] candidate rows={candidate_manifest['rows']}, positives={candidate_manifest['positives_y_loss_1']}, issues={len(issues)}", flush=True)

    # Provisional outputs so pytest can validate file existence/schema while
    # the final manifest/report include the test results themselves.
    wb_meta = _build_quality_summary_xlsx(ctx, None)
    write_next_steps(ctx, None)
    write_report(ctx, None)
    write_json(AUDIT_MANIFEST, build_manifest(ctx, stage_log, None, wb_meta))

    if args.skip_tests:
        print("[audit] --skip-tests specified: final manifest/report retain pending test status", flush=True)
        print(f"[audit] readiness decision: {STATUS}")
        return 0

    test_results = run_pytest()
    print(f"[audit] pytest: {test_results['summary']} (exit {test_results['returncode']})", flush=True)
    wb_meta = _build_quality_summary_xlsx(ctx, test_results)
    write_next_steps(ctx, test_results)
    write_report(ctx, test_results)
    manifest = build_manifest(ctx, stage_log, test_results, wb_meta)
    write_json(AUDIT_MANIFEST, manifest)
    print(f"[audit] manifest: {rel(AUDIT_MANIFEST)}", flush=True)
    print(f"[audit] readiness decision: {STATUS}", flush=True)
    return int(test_results["returncode"])


if __name__ == "__main__":
    raise SystemExit(main())


