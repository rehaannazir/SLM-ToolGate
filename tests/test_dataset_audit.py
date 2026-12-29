"""Automated tests for the Phase 1 BFCL V5.2 dataset audit.

These tests validate the audit artifacts and invariants only. They never train a
model, never edit original data, and never fabricate labels or manual review
results.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from audit_common import (  # noqa: E402
    FEATURE_COLUMNS,
    FORBIDDEN_FEATURE_COLUMNS,
    PARSER_INTEGRITY_FEATURES,
    REDUCED_FEATURE_COLUMNS,
    validate_feature_target_separation,
)

RAW = ROOT / "data" / "raw" / "BFCL_ML_Project_V5_2"
MASTER = RAW / "BFCL_Qwen25_V5_2_ALL_3975_COMPLETE.csv"
PROCESSED = ROOT / "data" / "processed"
INTERIM = ROOT / "data" / "interim"
REPORTS = ROOT / "reports"
RESULTS = ROOT / "results"

CANDIDATE_METADATA = [
    "category_short",
    "group_id",
    "group_id_exact",
    "group_id_near_0.9",
    "group_size_exact",
    "group_size_near_0.9",
]
CANDIDATE_EXPECTED_COLUMNS = FEATURE_COLUMNS + ["y_loss"] + CANDIDATE_METADATA
HUMAN_COLUMNS = [
    "reviewer_id", "review_date", "review_status", "question_understandable_complete",
    "tools_sufficient_valid_schema", "response_truncated_or_malformed", "parsed_calls_correct",
    "current_label_verified", "recommended_label_correct", "recommended_loss", "error_category",
    "confidence_1_to_5", "requires_senior_adjudication", "reviewer_notes", "evidence_for_correction",
]
STATUS = "B CONDITIONALLY READY — SPECIFIC CORRECTIONS REQUIRED"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@pytest.fixture(scope="module")
def master() -> pd.DataFrame:
    df = pd.read_csv(MASTER, low_memory=False)
    df["id"] = df["id"].astype(str)
    return df


@pytest.fixture(scope="module")
def candidate() -> pd.DataFrame:
    return pd.read_csv(PROCESSED / "primary_ast_dataset_candidate.csv", low_memory=False)


@pytest.fixture(scope="module")
def crosswalk() -> pd.DataFrame:
    return pd.read_csv(PROCESSED / "primary_ast_dataset_candidate_crosswalk.csv", low_memory=False)


@pytest.fixture(scope="module")
def label_audit() -> pd.DataFrame:
    return pd.read_csv(PROCESSED / "label_audit.csv", low_memory=False)


@pytest.fixture(scope="module")
def parser_audit() -> pd.DataFrame:
    return pd.read_csv(PROCESSED / "parser_audit.csv", low_memory=False)


# ---------------------------------------------------------------------------
# 1. Required files and schemas
# ---------------------------------------------------------------------------
def test_required_files_and_schemas():
    required = [
        "src/dataset_inventory.py", "src/dataset_integrity.py", "src/label_validation.py",
        "src/parser_audit.py", "src/feature_audit.py", "src/leakage_audit.py",
        "src/manual_sampling.py", "src/dataset_audit.py", "src/audit_common.py",
        "tests/test_dataset_audit.py",
        "reports/DATASET_AUDIT_REPORT.md", "reports/LABEL_QUALITY_REPORT.md",
        "reports/FEATURE_QUALITY_REPORT.md", "reports/DATA_LEAKAGE_REPORT.md",
        "reports/MANUAL_AUDIT_GUIDE.md", "reports/NEXT_STEPS.md",
        "reports/dataset_inventory_report.md", "reports/dataset_integrity_report.md",
        "reports/dataset_integrity_report.csv", "reports/feature_quality_report.csv",
        "reports/parser_audit_summary.md", "reports/feature_leakage_report.md",
        "results/dataset_inventory.json", "results/dataset_integrity_report.csv",
        "results/feature_quality_report.csv", "results/feature_summary.xlsx",
        "results/feature_leakage_report.md", "results/parser_audit_summary.md",
        "results/dataset_quality_summary.xlsx", "results/dataset_audit_manifest.json",
        "results/issue_register.csv",
        "data/processed/manual_label_audit_100.csv",
        "data/processed/dataset_integrity_audit.csv",
        "data/processed/label_audit.csv", "data/processed/parser_audit.csv",
        "data/processed/primary_ast_dataset_candidate.csv",
        "data/processed/primary_ast_dataset_candidate_crosswalk.csv",
        "reports/figures/feature_missingness_ast.png",
        "reports/figures/feature_target_correlation_ast.png",
        "reports/figures/leakage_ast_gate_rules.png",
        "reports/figures/duplicate_group_sizes_ast_candidate.png",
    ]
    missing = [p for p in required if not (ROOT / p).exists()]
    assert not missing, f"Missing required audit artifacts: {missing}"
    for p in required:
        assert (ROOT / p).stat().st_size > 0, f"Empty artifact: {p}"

    # Candidate schema and absence of forbidden columns.
    cand = pd.read_csv(PROCESSED / "primary_ast_dataset_candidate.csv", nrows=2)
    assert list(cand.columns) == CANDIDATE_EXPECTED_COLUMNS
    assert len(cand.columns) == 30
    assert set(FEATURE_COLUMNS) & set(FORBIDDEN_FEATURE_COLUMNS) == set()
    assert set(CANDIDATE_EXPECTED_COLUMNS) & (set(FORBIDDEN_FEATURE_COLUMNS) - {"category_short"}) == set()

    # Required issue record fields.
    issue_cols = pd.read_csv(RESULTS / "issue_register.csv", nrows=1).columns.tolist()
    for col in [
        "issue_id", "sample_id", "category", "problem", "why_it_matters",
        "recommended_correction", "automated_correction_safe",
        "manual_verification_required", "severity",
    ]:
        assert col in issue_cols

    # Excel workbook has key sheets.
    xl = pd.ExcelFile(RESULTS / "dataset_quality_summary.xlsx")
    for sheet in ["Overview", "Feature_Quality", "Leakage_Gates", "Issues", "Candidate_Schema", "Test_Results"]:
        assert sheet in xl.sheet_names


# ---------------------------------------------------------------------------
# 2. Master, ID uniqueness and derived-subset relationships
# ---------------------------------------------------------------------------
def test_master_ids_and_derived_subsets(master):
    assert master.shape == (3975, 54)
    assert master["id"].nunique() == 3975
    assert master["id"].notna().all()
    assert int(master["id"].duplicated().sum()) == 0
    assert master["evaluation_type"].value_counts().to_dict() == {"AST": 2500, "RELEVANCE": 1135, "EXECUTION": 240, "SQL": 100}
    assert set(master.columns) == set(FEATURE_COLUMNS) | set(FORBIDDEN_FEATURE_COLUMNS)
    assert master["status"].eq("ok").all()
    assert master["error"].isna().all()

    inv = json.loads((RESULTS / "dataset_inventory.json").read_text(encoding="utf-8"))
    master_ids = set(master["id"].astype(str))
    expected = {
        "BFCL_V5_2_AST_only_candidate_calls.csv": 2465,
        "BFCL_V5_2_primary_candidate_calls.csv": 2850,
        "BFCL_V5_2_relevance_rule_rows.csv": 1135,
        "BFCL_V5_2_pending_execution_sql_evaluation.csv": 340,
        "BFCL_V5_2_inference_errors_or_not_run.csv": 0,
    }
    for name, rows in expected.items():
        info = inv["derived_subsets"][name]
        assert info["rows"] == rows
        assert info["ids_subset_of_master"] is True
        assert info["duplicate_ids"] == []
        df = pd.read_csv(RAW / name, low_memory=False)
        assert len(df) == rows
        if rows:
            assert set(df["id"].astype(str)).issubset(master_ids)
            assert df["id"].is_unique


# ---------------------------------------------------------------------------
# 3. Export consistency and source provenance
# ---------------------------------------------------------------------------
def test_export_consistency_and_source_checks():
    inv = json.loads((RESULTS / "dataset_inventory.json").read_text(encoding="utf-8"))
    assert inv["zip_internal_members_match_loose_files"]
    assert all(m["matches_loose_file"] for m in inv["zip_internal_members_match_loose_files"])
    for name in ["json", "jsonl", "parquet", "xlsx", "xlsx_patches_combined"]:
        e = inv["export_consistency"][name]
        assert e["n_export"] == 3975
        assert e["missing_ids"] == 0 and e["extra_ids"] == 0 and e["duplicate_ids"] == 0
        assert e["semantic_mismatch_cells"] == 0
        assert e["consistent_semantically"] is True
    assert inv["reported_vs_actual"]["quality_report_matches_actual"] is True
    assert inv["prepared_source"]["missing_ids"] == 0 and inv["prepared_source"]["extra_ids"] == 0
    assert inv["prepared_source"]["semantic_value_mismatches_vs_master"] == {}
    assert inv["query_tool_cosine"]["matches_master_column_for_common_ids"] is True
    assert inv["source_audits"]["duplicate_id_audit_rows"] == 1
    assert inv["source_audits"]["excluded_rows_audit_rows"] == 5
    assert inv["source_audits"]["excluded_ids_present_in_master"] == []
    # Upstream source is explicitly absent (not claimed verified).
    assert not (RAW / "BFCL_v3_simple.json").exists()
    # Master file hash matches inventory.
    master_entry = next(f for f in inv["files"] if f["path"] == "BFCL_Qwen25_V5_2_ALL_3975_COMPLETE.csv")
    assert sha256_file(MASTER) == master_entry["sha256"]


# ---------------------------------------------------------------------------
# 4. AST checker re-validation, label consistency and pending labels
# ---------------------------------------------------------------------------
def test_ast_recheck_and_label_consistency(master, label_audit):
    assert len(label_audit) == 3975
    assert label_audit["label_status"].value_counts().to_dict() == {
        "official_ast_label": 2450,
        "bfcl_relevance_rule_label": 1092,
        "needs_execution_evaluator": 240,
        "needs_sql_evaluator": 100,
        "ast_output_integrity_failure": 50,
        "relevance_output_incomplete": 43,
    }
    assert int(label_audit["loss"].notna().sum()) == 3592
    assert int(label_audit["loss"].isna().sum()) == 383
    defined = label_audit["loss"].notna()
    assert (label_audit.loc[defined, "label_correct"].notna()).all()
    assert np.allclose(
        label_audit.loc[defined, "label_correct"].astype(float)
        + label_audit.loc[defined, "loss"].astype(float),
        1.0,
    )
    assert (label_audit.loc[~defined, "label_correct"].isna()).all()

    # Recheck all 2,500 AST rows with the supplied official checker.
    recheck = pd.read_csv(INTERIM / "ast_recheck.csv", low_memory=False)
    assert len(recheck) == 2500
    assert int(recheck["checker_exception"].notna().sum()) == 0
    off = recheck[recheck["label_status"] == "official_ast_label"]
    guard = recheck[recheck["label_status"] == "ast_output_integrity_failure"]
    assert len(off) == 2450 and len(guard) == 50
    disc = off[off["checker_valid"].astype(int) != off["existing_label_correct"].astype(int)]
    assert disc["id"].tolist() == ["simple_363"]
    assert int(disc.iloc[0]["existing_label_correct"]) == 0
    assert int(disc.iloc[0]["checker_valid"]) == 1
    assert (guard["existing_loss"] == 1).all()
    assert int((guard["checker_valid"] == 1).sum()) == 15

    # Internal consistency: only simple_363 fails a rule.
    bad = label_audit[~label_audit["internal_consistency_ok"].astype(bool)]
    assert bad["id"].tolist() == ["simple_363"]
    codes = bad["issue_codes"].astype(str).iloc[0]
    assert ("simple_363" in codes) or ("DISCREPANCY" in codes.upper()) or ("DISAGREES" in codes.upper()) or ("CHECKER" in codes.upper())

    # Relevance labels follow the documented presence rule on all defined rows.
    rel = label_audit[(label_audit["evaluation_type"] == "RELEVANCE") & (label_audit["loss"].notna())].copy()
    assert len(rel) == 1092
    m = master.set_index("id").loc[rel["id"]].reset_index()
    abstain = m["task_type"] == "abstain"
    call_any = m["task_type"] == "call_any"
    assert (m.loc[abstain, "label_correct"].astype(int) == (m.loc[abstain, "num_pred_calls"] == 0).astype(int)).all()
    assert (m.loc[call_any, "label_correct"].astype(int) == (m.loc[call_any, "num_pred_calls"] > 0).astype(int)).all()
    # Incomplete relevance rows remain missing, not treated as correct.
    incomplete = master[master["label_status"] == "relevance_output_incomplete"]
    assert len(incomplete) == 43
    assert incomplete["label_correct"].isna().all() and incomplete["loss"].isna().all()
    two_parse_complete = incomplete[incomplete["parse_complete"] == 1]["id"].tolist()
    assert sorted(two_parse_complete) == ["live_irrelevance_368-81-29", "live_irrelevance_386-81-47"]

    # Pending exec/SQL rows have no supervised labels.
    for et, n in [("EXECUTION", 240), ("SQL", 100)]:
        sub = master[master["evaluation_type"] == et]
        assert len(sub) == n
        for col in ["label_name_ok", "label_args_ok", "label_correct", "loss", "loss_name_only"]:
            assert sub[col].isna().all(), f"{et} {col} contains fabricated labels"


# ---------------------------------------------------------------------------
# 5. Parser robustness / independent parser audit
# ---------------------------------------------------------------------------
def test_parser_audit(parser_audit):
    assert len(parser_audit) == 3975
    parsed_mismatch = parser_audit[~parser_audit["parsed_calls_equal_to_independent"].astype(bool)]
    assert parsed_mismatch["id"].tolist() == ["live_irrelevance_67-2-55"]
    flag_cols = [
        "num_pred_calls_matches_independent", "syntax_valid_matches_independent",
        "tool_call_attempted_matches_independent", "malformed_blocks_matches_independent",
        "parse_complete_matches_independent",
    ]
    any_flag = pd.Series(False, index=parser_audit.index)
    for c in flag_cols:
        assert int((~parser_audit[c].astype(bool)).sum()) == 1
        any_flag |= ~parser_audit[c].astype(bool)
    assert set(parser_audit.loc[any_flag, "id"]) == {"live_irrelevance_67-2-55", "live_irrelevance_31-2-19"}
    assert int(parser_audit["dataset_num_pred_calls"].sum()) == 4431
    assert int(parser_audit["ind_valid_blocks"].sum()) == 4430

    eq = (parser_audit["dataset_parse_complete"] == 0) == (parser_audit["dataset_malformed_tool_blocks"] > 0)
    assert bool(eq.all())
    assert int((parser_audit["dataset_parse_complete"] == 0).sum()) == 150
    assert int((parser_audit["dataset_malformed_tool_blocks"] > 0).sum()) == 150
    assert int((parser_audit["ind_malformed_blocks"] > 0).sum()) == 149
    assert int((parser_audit["ind_unclosed_blocks"] > 0).sum()) == 55
    assert int(parser_audit["ind_unclosed_blocks"].sum()) == 55
    assert int((parser_audit["ind_stray_close_tag"] > 0).sum()) == 1
    assert int((parser_audit["ind_malformed_json_blocks"] > 0).sum()) == 102
    assert int(parser_audit["ind_malformed_json_blocks"].sum()) == 136
    assert int((parser_audit["ind_malformed_schema_blocks"] > 0).sum()) == 6
    assert int(parser_audit["ind_malformed_schema_blocks"].sum()) == 15
    assert int((parser_audit["fenced_json_without_tool_tag"].astype(bool)).sum()) == 10
    assert int((parser_audit["parsed_calls_without_tool_tag"].astype(bool)).sum()) == 1
    assert int((parser_audit["has_hallucinated_role_turn"].astype(bool)).sum()) == 46
    assert int((parser_audit["has_im_start_continuation"].astype(bool)).sum()) == 67
    assert int(parser_audit["dataset_hit_max_tokens"].fillna(0).astype(int).sum()) == 14
    assert int((parser_audit["parsed_calls_empty_args_count"] > 0).sum()) == 31
    assert int((parser_audit["ind_parameters_alias_calls"] > 0).sum()) == 1
    assert parser_audit.loc[parser_audit["ind_parameters_alias_calls"] > 0, "id"].tolist() == ["live_multiple_1014-243-0"]


# ---------------------------------------------------------------------------
# 6. Feature quality, bounds, missingness and summaries
# ---------------------------------------------------------------------------
def test_feature_quality_and_missingness():
    fq = pd.read_csv(RESULTS / "feature_quality_report.csv")
    assert len(fq) == 23
    assert set(fq["feature"]) == set(FEATURE_COLUMNS)
    assert fq["semantic_bounds_ok"].astype(bool).all()
    assert int(fq["n_inf"].sum()) == 0
    miss = dict(zip(fq["feature"], fq["n_missing"].astype(int)))
    expected_missing = {
        "name_mean_log_prob": 795, "args_mean_log_prob": 795,
        "name_in_schema_frac": 800, "required_coverage": 800,
        "unknown_param_frac": 800, "arg_grounding_frac": 800,
        "schema_complexity": 841, "argument_count_ratio": 841, "query_tool_cosine": 841,
    }
    for col in FEATURE_COLUMNS:
        assert miss[col] == expected_missing.get(col, 0), col
    ast_miss = dict(zip(fq["feature"], fq["ast_candidate_missing"].astype(int)))
    for col in FEATURE_COLUMNS:
        assert ast_miss[col] == (6 if col in {"schema_complexity", "argument_count_ratio", "query_tool_cosine"} else 0), col

    fm = json.loads((INTERIM / "feature_metrics.json").read_text(encoding="utf-8"))
    assert fm["n_features"] == 23 and fm["n_structural_missing_rows"] == 841
    assert fm["n_high_corr_pairs_070"] == 14 and fm["n_high_corr_pairs_090"] == 4
    assert fm["n_semantic_bounds_failures"] == 0
    sm = fm["structural_missingness"]
    assert sm["query_tool_cosine_missing_total"] == 841
    assert sm["query_tool_cosine_missing_with_zero_calls"] == 800
    assert sm["query_tool_cosine_missing_with_calls"] == 41
    assert sm["query_tool_cosine_missing_iff_zero_calls_or_no_name_match"] is True
    assert sm["query_tool_cosine_missing_ast_loss_rate"] == 1.0
    assert sm["ast_candidate_missing_schema_rows"] == 6
    assert sm["ast_candidate_missing_schema_all_name_mismatch"] is True
    assert sm["ast_candidate_missing_schema_loss_all_one"] is True
    assert REDUCED_FEATURE_COLUMNS == [c for c in FEATURE_COLUMNS if c not in PARSER_INTEGRITY_FEATURES]

    xl = pd.ExcelFile(RESULTS / "feature_summary.xlsx")
    for sheet in ["Feature_Quality", "Summary_Stats", "Missingness_By_Evaluation", "AST_Target_Correlations", "Feature_Schema"]:
        assert sheet in xl.sheet_names


# ---------------------------------------------------------------------------
# 7. Leakage audit: features vs forbidden columns and deterministic gates
# ---------------------------------------------------------------------------
def test_leakage_audit(candidate):
    cls = pd.read_csv(INTERIM / "leakage_feature_classification.csv")
    assert len(cls) == 54
    assert int(cls["feature_allowed"].astype(bool).sum()) == 23
    assert int((~cls["feature_allowed"].astype(bool)).sum()) == 31
    assert set(cls.loc[cls["feature_allowed"].astype(bool), "column"]) == set(FEATURE_COLUMNS)
    assert set(FEATURE_COLUMNS) & set(FORBIDDEN_FEATURE_COLUMNS) == set()
    assert validate_feature_target_separation(CANDIDATE_EXPECTED_COLUMNS, FEATURE_COLUMNS) == []

    lm = json.loads((INTERIM / "leakage_metrics.json").read_text(encoding="utf-8"))
    assert lm["n_master_columns"] == 54 and lm["n_feature_columns"] == 23 and lm["n_non_feature_columns"] == 31
    assert lm["feature_forbidden_overlap"] == []
    assert lm["candidate_separation_violations"] == []
    assert lm["deterministic_gate_count"] == 24
    assert abs(lm["relevance_rule"]["auc_num_pred_calls"] - 0.9874831989247311) < 1e-9
    assert lm["relevance_rule"]["rule_accuracy_abstain"] == 1.0
    assert lm["relevance_rule"]["rule_accuracy_call_any"] == 1.0
    dup_comp = lm["ast_candidate_duplicate_composition"]
    assert dup_comp["n_duplicate_groups"] == 118
    assert dup_comp["rows_in_duplicate_groups"] == 240
    assert dup_comp["groups_with_different_tools_json"] == 118
    assert dup_comp["near_0.9_groups_gt1"] == 128
    assert dup_comp["near_0.9_rows_in_groups_gt1"] == 264
    assert dup_comp["exact_groups_split_across_near_components"] == 0
    assert lm["near_duplicate_stats_ast_candidate"]["0.9"]["n_groups"] == 2329
    assert lm["cross_eval_duplicate_prompts"]["n_groups_spanning_eval_types"] == 21
    assert lm["cross_eval_duplicate_prompts"]["rows_in_cross_eval_groups"] == 51

    gates = pd.read_csv(INTERIM / "leakage_gate_rules.csv")
    row = gates[(gates["scope"] == "AST_all") & (gates["rule"] == "parse_complete == 0")].iloc[0]
    assert int(row["n_matching"]) == 50 and float(row["loss_rate_in_matching"]) == 1.0 and bool(row["deterministic_subset"]) is True
    row2 = gates[(gates["scope"] == "AST_candidate_syntax_valid") & (gates["rule"] == "parse_complete == 0")].iloc[0]
    assert int(row2["n_matching"]) == 33 and float(row2["loss_rate_in_matching"]) == 1.0
    assert (gates["deterministic_subset"].astype(bool)).sum() == 24

    auc = pd.read_csv(INTERIM / "leakage_feature_target_auc.csv")
    rel_auc = auc[(auc["scope"] == "RELEVANCE_labelled") & (auc["feature"] == "num_pred_calls")]
    assert abs(float(rel_auc["single_feature_auc"].iloc[0]) - 0.9874831989247311) < 1e-9
    cand_auc = auc[(auc["scope"] == "AST_candidate_syntax_valid") & (auc["feature"] == "mean_entropy")]
    assert abs(float(cand_auc["single_feature_auc"].iloc[0]) - 0.827) < 0.002

    # Candidate has no forbidden columns; metadata only for grouping.
    cand_cols = set(candidate.columns)
    assert cand_cols == set(CANDIDATE_EXPECTED_COLUMNS)
    assert set(candidate.columns) & (set(FORBIDDEN_FEATURE_COLUMNS) - {"category_short"}) == set()
    assert "id" not in cand_cols and "raw_response" not in cand_cols and "loss" not in cand_cols


# ---------------------------------------------------------------------------
# 8. Manual sample determinism, stratification and blank human columns
# ---------------------------------------------------------------------------
def test_manual_sample_determinism_and_blank_columns(tmp_path):
    path = PROCESSED / "manual_label_audit_100.csv"
    before = path.read_bytes()
    h_before = hashlib.sha256(before).hexdigest()
    man = json.loads((INTERIM / "manual_sampling_manifest.json").read_text(encoding="utf-8"))
    assert man["sample_sha256"] == h_before
    assert man["n_rows"] == 100 and man["random_state"] == 42
    assert man["evaluation_type_counts"] == {"AST": 85, "RELEVANCE": 15}
    assert man["human_columns_all_empty"] is True
    assert set(man["forced_priority_present"]) == {
        "simple_363", "live_multiple_1014-243-0", "live_irrelevance_67-2-55",
        "live_irrelevance_368-81-29", "live_irrelevance_386-81-47",
    }

    sample = pd.read_csv(path, keep_default_na=False, low_memory=False)
    assert len(sample) == 100
    assert sample["id"].is_unique
    assert sample["evaluation_type"].value_counts().to_dict() == {"AST": 85, "RELEVANCE": 15}
    assert sample["sampling_stratum"].value_counts().to_dict() == man["stratum_counts"]
    assert int(sample["priority_case"].astype(str).eq("True").sum()) == 5
    for pid in man["forced_priority_ids"]:
        assert pid in set(sample["id"])
    for col in HUMAN_COLUMNS:
        assert col in sample.columns
        assert (sample[col].astype(str).str.strip() == "").all(), f"Human column {col} is not blank"
    assert all(abs(v) < 1e-3 for v in [0.0])  # no-op guard to keep checks deterministic

    # Deterministic reproduction: rerun the sampler into a temp path and verify
    # byte-identical output without rewriting the canonical sample (which may be
    # open in a spreadsheet application during human review).
    import manual_sampling
    reproduced_path = tmp_path / "manual_label_audit_100.csv"
    m2 = manual_sampling.run(output_path=reproduced_path, write_auxiliary=False)
    after = path.read_bytes()
    assert reproduced_path.read_bytes() == before
    assert after == before
    assert m2["sample_sha256"] == h_before
    assert m2["stratum_counts"] == man["stratum_counts"]


# ---------------------------------------------------------------------------
# 9. Candidate target separation, labels, grouping and crosswalk alignment
# ---------------------------------------------------------------------------
def test_candidate_schema_target_and_grouping(master, candidate, crosswalk):
    assert len(candidate) == 2465
    assert len(crosswalk) == 2465
    assert candidate.columns.tolist() == CANDIDATE_EXPECTED_COLUMNS
    assert candidate["y_loss"].notna().all()
    assert candidate["y_loss"].isin([0, 1]).all()
    assert int(candidate["y_loss"].sum()) == 627
    assert int((candidate["y_loss"] == 0).sum()) == 1838
    assert abs(float(candidate["y_loss"].mean()) - 627 / 2465) < 1e-12
    assert candidate["group_id"].notna().all() and candidate["group_id_near_0.9"].notna().all()
    assert (candidate["group_id"] == candidate["group_id_near_0.9"]).all()
    assert crosswalk["candidate_row_index"].tolist() == list(range(2465))
    assert crosswalk["id"].is_unique and len(crosswalk) == 2465
    assert set(crosswalk["id"]).issubset(set(master["id"]))
    assert crosswalk["is_disputed_label"].astype(bool).sum() == 1
    assert crosswalk.loc[crosswalk["is_disputed_label"].astype(bool), "id"].tolist() == ["simple_363"]
    assert int(crosswalk["is_integrity_guard"].astype(bool).sum()) == 33

    # Candidate filter and target exactly match the selected master rows.
    selected = master[(master["evaluation_type"] == "AST") & (master["syntax_valid"] == 1)]
    assert len(selected) == 2465
    assert set(selected["id"]) == set(crosswalk["id"])
    aligned = master.set_index("id").loc[crosswalk["id"]].reset_index()
    assert np.array_equal(aligned["loss"].astype(int).to_numpy(), candidate["y_loss"].astype(int).to_numpy())
    assert np.array_equal(aligned["category_short"].astype(str).to_numpy(), candidate["category_short"].astype(str).to_numpy())
    for col in FEATURE_COLUMNS:
        a = pd.to_numeric(aligned[col], errors="coerce").to_numpy(dtype=float)
        b = pd.to_numeric(candidate[col], errors="coerce").to_numpy(dtype=float)
        assert np.allclose(a, b, rtol=0, atol=1e-12, equal_nan=True), f"Candidate feature differs from master: {col}"
    # Group columns agree with crosswalk.
    for col in ["group_id", "group_id_exact", "group_id_near_0.9", "group_size_exact", "group_size_near_0.9"]:
        assert (candidate[col].astype(str).to_numpy() == crosswalk[col].astype(str).to_numpy()).all(), col
    # Group membership consistency: the near-0.9 connected components are a
    # coarsening of exact normalized-question groups (each exact group lies in
    # one near component; near components may merge several exact groups).
    chk = crosswalk.groupby("group_id_exact")["group_id_near_0.9"].nunique()
    assert int((chk > 1).sum()) == 0
    near_multi = crosswalk.groupby("group_id_near_0.9")["group_id_exact"].nunique()
    assert int((near_multi > 1).sum()) == 13
    near_sizes = crosswalk.groupby("group_id_near_0.9")["candidate_row_index"].size()
    assert (crosswalk["group_size_near_0.9"] == crosswalk["group_id_near_0.9"].map(near_sizes)).all()
    exact_sizes = crosswalk.groupby("group_id_exact")["candidate_row_index"].size()
    assert (crosswalk["group_size_exact"] == crosswalk["group_id_exact"].map(exact_sizes)).all()
    # No ID/raw/ground-truth/label columns in candidate.
    for forbidden in ["id", "sample_key", "question_json", "tools_json", "ground_truth_json", "raw_response", "parsed_calls_json", "label_correct", "loss", "label_status", "label_reason"]:
        assert forbidden not in candidate.columns


# ---------------------------------------------------------------------------
# 10. No fabricated labels, original immutability, issue register completeness
# ---------------------------------------------------------------------------
def test_no_fabricated_labels_original_files_unchanged_and_issue_register():
    inv = json.loads((RESULTS / "dataset_inventory.json").read_text(encoding="utf-8"))
    mismatches = []
    for f in inv["files"]:
        p = RAW / f["path"]
        if not p.exists() or sha256_file(p) != f["sha256"]:
            mismatches.append(f["path"])
    assert not mismatches, f"Original raw files changed or missing: {mismatches}"

    master = pd.read_csv(MASTER, low_memory=False)
    pending = master[master["evaluation_type"].isin(["EXECUTION", "SQL"]) | (master["label_status"] == "relevance_output_incomplete")]
    assert len(pending) == 383
    for col in ["label_name_ok", "label_args_ok", "label_correct", "loss", "loss_name_only"]:
        assert pending[col].isna().all()

    issues = pd.read_csv(RESULTS / "issue_register.csv", keep_default_na=False)
    assert len(issues) == 5 + 7 + 9 + 8 + 9
    assert issues.groupby("stage").size().to_dict() == {
        "integrity": 5, "label": 7, "parser": 9, "feature": 8, "leakage": 9
    }
    for col in ["sample_id", "category", "problem", "why_it_matters", "recommended_correction", "severity", "evidence"]:
        assert (issues[col].astype(str).str.strip() != "").all(), f"Empty issue field: {col}"
    assert set(issues["automated_correction_safe"].astype(str)) <= {"True", "False"}
    assert set(issues["manual_verification_required"].astype(str)) <= {"True", "False"}
    assert int((issues["manual_verification_required"].astype(str) == "True").sum()) > 0
    # Required critical/manual edge issues are present.
    ids = set(issues["issue_id"])
    for required_id in ["LBL-AST-DISC-simple_363", "LBL-AST-GUARD-001", "LBL-REL-UNTAG-live_irrelevance_67-2-55", "LEAK-DUP-001", "LEAK-REL-001", "PAR-UNTAG-live_irrelevance_67-2-55"]:
        assert required_id in ids

    manifest = json.loads((RESULTS / "dataset_audit_manifest.json").read_text(encoding="utf-8"))
    assert manifest["readiness_decision"] == STATUS
    assert manifest["key_checks"]["originals_match_inventory_sha256"] is True
    assert manifest["key_checks"]["candidate_separation_zero_violations"] is True
    assert manifest["key_checks"]["candidate_no_forbidden_columns"] is True
    assert manifest["key_checks"]["manual_human_columns_all_empty"] is True
    assert "counts" in manifest and "outputs" in manifest and "scripts" in manifest
    assert manifest["outputs"]["data/processed/primary_ast_dataset_candidate.csv"]["sha256"] == sha256_file(PROCESSED / "primary_ast_dataset_candidate.csv")
