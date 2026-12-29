"""Task 6 - Data leakage audit.

Audits all 54 master columns for feature suitability and label leakage, quantifies
deterministic/one-sided gates from candidate features to labels, audits duplicate
and near-duplicate prompts, and documents split-leakage risks and a grouped split
proposal. No model is trained and no train/val/test split is executed.

Outputs:
    data/interim/leakage_feature_classification.csv
    data/interim/leakage_gate_rules.csv
    data/interim/leakage_feature_target_auc.csv
    data/interim/issues_leakage.csv
    data/processed/question_duplicate_groups.csv
    data/interim/leakage_metrics.json
    reports/feature_leakage_report.md   (feature/label leakage)
    reports/DATA_LEAKAGE_REPORT.md      (full data leakage, duplicates, splits)
    results/feature_leakage_report.md
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score
from sklearn.metrics.pairwise import cosine_similarity

from audit_common import (
    FEATURE_COLUMNS,
    FIGURES_DIR,
    FORBIDDEN_FEATURE_COLUMNS,
    INTERIM_DIR,
    PARSER_INTEGRITY_FEATURES,
    PROCESSED_DIR,
    REDUCED_FEATURE_COLUMNS,
    REPORTS_DIR,
    RESULTS_DIR,
    ensure_dirs,
    load_master,
    pearson_safe,
    validate_feature_target_separation,
)
from dataset_integrity import ISSUE_COLUMNS, issue

# ---------------------------------------------------------------------------
# Column classification for all 54 columns
# ---------------------------------------------------------------------------
NON_FEATURE_COLUMNS: Dict[str, Tuple[str, str, str]] = {
    "id": ("identifier", "critical", "Record identifier; encodes category/name and row index. No legitimate generalisation; using ID-based models is meaningless."),
    "sample_key": ("identifier", "critical", "Composite identifier `benchmark_category::id`; duplicate of ID semantics."),
    "benchmark_category": ("metadata_label_defining", "high", "Category name defines which evaluator/label applies; category associations with loss are task difficulty priors, not deployment-safe signal unless treated as explicit context."),
    "category_short": ("metadata_label_defining", "high", "Category determines evaluator branch (simple/multiple/parallel/live_*). Allowed only as metadata for stratification/grouping, not as a model feature."),
    "task_type": ("metadata_label_defining", "critical", "Directly defines label semantics: relevance `abstain` vs `call_any` flips the correctness rule."),
    "evaluation_type": ("metadata_label_defining", "critical", "Determines which evaluator and label column applies; rows with different evaluation types are not comparable."),
    "source_file": ("metadata", "medium", "Source file path correlates 1:1 with benchmark category and row ordering."),
    "answer_source_file": ("metadata", "medium", "Upstream answer-file provenance; metadata only."),
    "source_line": ("metadata", "medium", "Row position in source file; may correlate with dataset ordering/splits in upstream releases."),
    "question_json": ("raw_text_prompt", "critical", "Raw user question. Text embeddings are a separate controlled experiment; raw/string identity leaks prompt duplication and schema-bound answers."),
    "tools_json": ("raw_text_schema", "critical", "Gold tool schemas offered to the model; contains exact function names/parameters used by the AST checker. Must not be encoded as categorical feature."),
    "ground_truth_json": ("ground_truth", "critical", "Ground-truth possible answers: direct label source."),
    "status": ("pipeline_metadata", "medium", "Inference status; constant `ok` here; could act as error indicator if errors existed."),
    "error": ("pipeline_metadata", "high", "Inference error message; missingness/values encode run failures; forbidden."),
    "model_id": ("pipeline_metadata", "low", "Model identifier; constant for this release; not a predictor."),
    "model_revision": ("pipeline_metadata", "low", "Model revision hash; constant; not a predictor."),
    "run_info": ("pipeline_metadata", "medium", "Serialized run metadata; may encode environment/time."),
    "infer_seconds": ("runtime_metadata", "medium", "Wall-clock inference time; hardware-dependent, not reproducible and potentially proxy for output length/retries."),
    "retry_count": ("runtime_metadata", "medium", "Inference retry count; irrelevant here (likely constant) and operational."),
    "raw_response": ("raw_generation_text", "critical", "Raw model text; contains tool names, arguments and occasionally explicit answers. Text features would leak label components and duplicate templates."),
    "parsed_calls_json": ("parsed_output_text", "critical", "Parsed call list with exact tool names/arguments; these are the objects evaluated by AST/SQL. Only derived aggregates (audited separately) may be used."),
    "label_name_ok": ("label_component", "critical", "AST name-correctness label component (direct target decomposition)."),
    "label_args_ok": ("label_component", "critical", "AST argument-correctness label component."),
    "label_correct": ("label", "critical", "Binary correctness label; `loss = 1 - label_correct`."),
    "loss": ("target", "critical", "Target variable itself (0/1)."),
    "loss_name_only": ("label_component", "critical", "Name-only loss label component."),
    "label_method": ("label_provenance", "critical", "Evaluator method name; identifies label status and failure class."),
    "label_status": ("label_provenance", "critical", "Label provenance status. `ast_output_integrity_failure` is exactly the 50 AST rows with loss=1; deterministic partial label leak."),
    "label_reason": ("label_provenance", "critical", "Text reason for label outcome; names the exact error."),
    "ast_error_type": ("label_provenance", "critical", "Official AST checker error category; only populated for incorrect rows."),
    "ast_errors_json": ("label_provenance", "critical", "Official AST checker detailed errors; produced after model output evaluation."),
}

FEATURE_NOTE: Dict[str, Tuple[str, str, str]] = {
    "prompt_token_len": ("length_context", "low", "Prompt length is known before generation; allowed, low leakage risk."),
    "gen_token_len": ("length_output", "medium", "Generated token count; post-generation and correlated with completion/truncation; monitor but allowed in post-generation setting."),
    "num_available_tools": ("task_context", "low", "Number of offered tools; known before generation."),
    "num_pred_calls": ("parser_output", "critical", "Number of decoded calls. For relevance labels it is a deterministic function of the label; for AST zero-call implies loss=1. Unsafe as an unexamined feature."),
    "syntax_valid": ("parser_integrity", "high", "1 iff any valid call block decoded. Candidate filter; zero implies loss=1 in AST; one-sided deterministic gate."),
    "tool_call_attempted": ("parser_integrity", "high", "Whether a tool-call tag was emitted; zero implies loss=1 in AST; overlaps syntax_valid."),
    "malformed_tool_blocks": ("parser_integrity", "critical", "malformed_tool_blocks>0 equals parse_complete==0 and exactly the 50 AST integrity-guard loss=1 rows."),
    "parse_complete": ("parser_integrity", "critical", "parse_complete==0 equals malformed_tool_blocks>0 and exactly the 50 AST integrity-guard loss=1 rows; deterministic partial label component."),
    "hit_max_tokens": ("parser_integrity", "high", "Truncation flag; all 5 positive AST rows have loss=1 (one-sided gate)."),
    "mean_log_prob": ("uncertainty", "low", "Legitimate model-confidence feature; strongest continuous signal (AUC ~0.82) and not label-derived."),
    "min_token_prob": ("uncertainty", "low", "Legitimate token confidence feature."),
    "mean_entropy": ("uncertainty", "low", "Legitimate predictive entropy feature."),
    "max_entropy": ("uncertainty", "low", "Legitimate predictive entropy feature."),
    "mean_margin": ("uncertainty", "low", "Legitimate top1-top2 margin feature."),
    "name_mean_log_prob": ("uncertainty_call_spans", "medium", "Call-name token confidence; missing when no call exists (795 NaNs; 5 near-zero artifacts). Availability depends on parser output."),
    "args_mean_log_prob": ("uncertainty_call_spans", "medium", "Call-argument token confidence; missing when no call exists; availability depends on parser output."),
    "name_in_schema_frac": ("schema_alignment", "high", "Fraction of calls matching a schema name; zero/NaN implies loss=1 in AST (100% precision, n=41 incl. NaN). Closely tied to AST name criterion."),
    "required_coverage": ("schema_alignment", "high", "Fraction of required parameters covered; directly mirrors AST argument-check rubric and gates NaN schema features."),
    "unknown_param_frac": ("schema_alignment", "high", "Fraction of unexpected argument names; positive values imply AST argument error (loss=1), directly mirroring checker rubric."),
    "arg_grounding_frac": ("schema_alignment", "medium", "Fraction of arguments grounded in query; overlaps value checks in AST checker; moderate signal (AUC ~0.61) but derived post-hoc."),
    "schema_complexity": ("task_context_derived", "medium", "Schema complexity; NaN (841 rows) exactly when no decoded call matches a schema, so missingness is output-dependent."),
    "argument_count_ratio": ("rubric_proxy", "high", "Predicted/expected argument count; directly reflects argument-count rubric; NaN when no schema match."),
    "query_tool_cosine": ("similarity_derived", "medium", "Query-tool embedding similarity; NaN for 800 zero-call + 41 unmatched-name rows. Missingness itself is structurally tied to name failure (all 41 missing AST rows loss=1)."),
}


def _qtext(s: Any) -> str:
    try:
        obj = json.loads(s) if isinstance(s, str) else s
        if isinstance(obj, list):
            msgs = obj[0] if obj and isinstance(obj[0], list) else obj
            return " ".join(str(x.get("content", "")) for x in msgs if isinstance(x, dict) and x.get("role") == "user")
    except Exception:
        pass
    return "" if s is None else str(s)


def _auc_safe(y: pd.Series, x: pd.Series) -> float | None:
    mask = x.notna() & y.notna()
    if mask.sum() < 10 or y[mask].nunique() < 2 or x[mask].nunique() < 2:
        return None
    try:
        return float(roc_auc_score(y[mask].astype(int), x[mask].astype(float)))
    except Exception:
        return None


def run() -> Dict[str, Any]:
    ensure_dirs()
    master = load_master()
    issues: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 1. Column classification
    # ------------------------------------------------------------------
    assert set(master.columns) == set(NON_FEATURE_COLUMNS) | set(FEATURE_COLUMNS), (
        set(master.columns) ^ (set(NON_FEATURE_COLUMNS) | set(FEATURE_COLUMNS))
    )
    cls_rows: List[Dict[str, Any]] = []
    for col in master.columns:
        if col in FEATURE_COLUMNS:
            role, risk, note = FEATURE_NOTE[col]
            cls_rows.append({
                "column": col, "column_group": "candidate_numeric_feature", "role": role,
                "feature_allowed": True, "leakage_risk": risk, "why": note,
                "in_supplied_feature_list": True,
                "in_reduced_feature_set": col in REDUCED_FEATURE_COLUMNS,
                "parser_integrity_indicator": col in PARSER_INTEGRITY_FEATURES,
            })
        else:
            role, risk, note = NON_FEATURE_COLUMNS[col]
            cls_rows.append({
                "column": col, "column_group": "non_feature", "role": role,
                "feature_allowed": False, "leakage_risk": risk, "why": note,
                "in_supplied_feature_list": False,
                "in_reduced_feature_set": False,
                "parser_integrity_indicator": False,
            })
    cls_df = pd.DataFrame(cls_rows)
    cls_df.to_csv(INTERIM_DIR / "leakage_feature_classification.csv", index=False)

    # Consistency checks between FEATURE_COLUMNS and forbidden list
    forbidden = set(FORBIDDEN_FEATURE_COLUMNS)
    feature_set = set(FEATURE_COLUMNS)
    feature_forbidden_overlap = sorted(feature_set & forbidden)
    if feature_forbidden_overlap:
        issues.append(issue(
            "LEAK-COL-001", "ALL", "leakage/feature_column_overlap",
            f"Candidate feature list overlaps forbidden columns: {feature_forbidden_overlap}",
            "Using label/ID/raw columns as features invalidates any model evaluation.",
            "Remove overlapping columns from the feature list immediately.",
            True, False, "critical", str(feature_forbidden_overlap), "leakage_audit.py",
        ))
    # category_short allowed as metadata but in forbidden list: ensure validate function semantics
    separation_violations = validate_feature_target_separation(
        list(FEATURE_COLUMNS) + ["y_loss", "group_id", "category_short"],
        FEATURE_COLUMNS,
    )

    # ------------------------------------------------------------------
    # 2. Deterministic / one-sided gates from features to label
    # ------------------------------------------------------------------
    ast = master[master["evaluation_type"] == "AST"].copy()
    ast_cand = ast[ast["syntax_valid"] == 1].copy()
    rel_lab = master[(master["evaluation_type"] == "RELEVANCE") & master["loss"].notna()].copy()

    def gate_row(scope: str, rule: str, mask: pd.Series, sub: pd.DataFrame) -> Dict[str, Any]:
        n = int(mask.sum())
        pos = sub["loss"] == 1
        neg = sub["loss"] == 0
        return {
            "scope": scope, "rule": rule, "n_scope": int(len(sub)), "n_matching": n,
            "matching_pct": round(100.0 * n / len(sub), 3) if len(sub) else None,
            "loss_rate_in_matching": float(sub.loc[mask, "loss"].mean()) if n else None,
            "recall_of_loss1": float(mask[pos].mean()) if pos.any() else None,
            "share_of_loss0_matching": float(mask[neg].mean()) if neg.any() else None,
            "matches_on_loss1": int((mask & pos).sum()),
            "matches_on_loss0": int((mask & neg).sum()),
            "deterministic_subset": bool(n > 0 and (mask & neg).sum() == 0),
        }

    gates: List[Dict[str, Any]] = []
    ast_rules = [
        ("syntax_valid == 0", ast["syntax_valid"] == 0),
        ("parse_complete == 0", ast["parse_complete"] == 0),
        ("malformed_tool_blocks > 0", ast["malformed_tool_blocks"] > 0),
        ("num_pred_calls == 0", ast["num_pred_calls"] == 0),
        ("tool_call_attempted == 0", ast["tool_call_attempted"] == 0),
        ("name_in_schema_frac == 0", ast["name_in_schema_frac"] == 0),
        ("name_in_schema_frac is missing", ast["name_in_schema_frac"].isna()),
        ("query_tool_cosine is missing", ast["query_tool_cosine"].isna()),
        ("schema_complexity is missing", ast["schema_complexity"].isna()),
        ("hit_max_tokens == 1", ast["hit_max_tokens"] == 1),
        ("name_mean_log_prob is missing", ast["name_mean_log_prob"].isna()),
        ("required_coverage != 1", ast["required_coverage"] != 1),
        ("required_coverage == 0", ast["required_coverage"] == 0),
        ("unknown_param_frac > 0", ast["unknown_param_frac"] > 0),
        ("arg_grounding_frac < 1", ast["arg_grounding_frac"] < 1),
    ]
    for rule, mask in ast_rules:
        gates.append(gate_row("AST_all", rule, mask, ast))
    cand_rules = [
        ("parse_complete == 0", ast_cand["parse_complete"] == 0),
        ("malformed_tool_blocks > 0", ast_cand["malformed_tool_blocks"] > 0),
        ("name_in_schema_frac == 0", ast_cand["name_in_schema_frac"] == 0),
        ("query_tool_cosine is missing", ast_cand["query_tool_cosine"].isna()),
        ("schema_complexity is missing", ast_cand["schema_complexity"].isna()),
        ("hit_max_tokens == 1", ast_cand["hit_max_tokens"] == 1),
        ("required_coverage != 1", ast_cand["required_coverage"] != 1),
        ("required_coverage == 0", ast_cand["required_coverage"] == 0),
        ("unknown_param_frac > 0", ast_cand["unknown_param_frac"] > 0),
        ("arg_grounding_frac < 1", ast_cand["arg_grounding_frac"] < 1),
        ("argument_count_ratio != 1", ast_cand["argument_count_ratio"] != 1),
        ("argument_count_ratio < 1", ast_cand["argument_count_ratio"] < 1),
        ("argument_count_ratio > 1", ast_cand["argument_count_ratio"] > 1),
    ]
    for rule, mask in cand_rules:
        gates.append(gate_row("AST_candidate_syntax_valid", rule, mask, ast_cand))
    gate_df = pd.DataFrame(gates)
    gate_df.to_csv(INTERIM_DIR / "leakage_gate_rules.csv", index=False)

    # Relevance label rule check
    relevance_rule = {
        "n_labelled_relevance": int(len(rel_lab)),
        "rule_accuracy_abstain": float(
            (((rel_lab.loc[rel_lab.task_type == "abstain", "num_pred_calls"] == 0).astype(float))
             == rel_lab.loc[rel_lab.task_type == "abstain", "label_correct"]).mean()
        ),
        "rule_accuracy_call_any": float(
            (((rel_lab.loc[rel_lab.task_type == "call_any", "num_pred_calls"] > 0).astype(float))
             == rel_lab.loc[rel_lab.task_type == "call_any", "label_correct"]).mean()
        ),
        "auc_syntax_valid": _auc_safe(rel_lab["loss"], rel_lab["syntax_valid"]),
        "auc_tool_call_attempted": _auc_safe(rel_lab["loss"], rel_lab["tool_call_attempted"]),
        "auc_num_pred_calls": _auc_safe(rel_lab["loss"], rel_lab["num_pred_calls"]),
        "crosstab_num_pred_calls_zero_vs_label_correct": pd.crosstab(
            rel_lab["num_pred_calls"] == 0, rel_lab["label_correct"]
        ).to_dict(),
        "call_any_incorrect_rows_with_zero_calls": int(
            ((rel_lab["task_type"] == "call_any") & (rel_lab["num_pred_calls"] == 0) & (rel_lab["label_correct"] == 0)).sum()
        ),
        "call_any_correct_rows_with_calls": int(
            ((rel_lab["task_type"] == "call_any") & (rel_lab["num_pred_calls"] > 0) & (rel_lab["label_correct"] == 1)).sum()
        ),
    }

    # ------------------------------------------------------------------
    # 3. Single-feature diagnostic AUCs (not model training)
    # ------------------------------------------------------------------
    auc_rows: List[Dict[str, Any]] = []
    for scope_name, sub in [
        ("AST_all", ast),
        ("AST_candidate_syntax_valid", ast_cand),
        ("RELEVANCE_labelled", rel_lab),
    ]:
        y = sub["loss"]
        for col in FEATURE_COLUMNS:
            x = pd.to_numeric(sub[col], errors="coerce")
            auc = _auc_safe(y, x)
            miss = x.isna()
            miss_auc = _auc_safe(y, miss.astype(float)) if miss.any() and (~miss).any() else None
            auc_rows.append({
                "scope": scope_name, "feature": col, "n_scope": int(len(sub)),
                "n_non_missing": int(x.notna().sum()),
                "single_feature_auc": auc,
                "directed_auc": None if auc is None else max(auc, 1 - auc),
                "missing_indicator_auc": miss_auc,
                "missing_indicator_precision_for_loss1": (
                    float(y[miss].mean()) if miss.any() else None
                ),
                "missing_indicator_recall_for_loss1": (
                    float(miss[y == 1].mean()) if (y == 1).any() and miss.any() else None
                ),
                "pearson_with_loss_on_non_missing": pearson_safe(x, y),
            })
    auc_df = pd.DataFrame(auc_rows)
    auc_df.to_csv(INTERIM_DIR / "leakage_feature_target_auc.csv", index=False)

    # ------------------------------------------------------------------
    # 4. Duplicate / near-duplicate prompt audit and group ids
    # ------------------------------------------------------------------
    master["qtext"] = master["question_json"].map(_qtext)
    master["qnorm"] = master["qtext"].map(lambda s: re.sub(r"\s+", " ", s.strip().lower()))
    master["qhash_exact"] = master["question_json"].map(lambda s: hashlib.sha1(str(s).encode("utf-8")).hexdigest()[:16])
    master["qnorm_hash"] = master["qnorm"].map(lambda s: hashlib.sha1(s.encode("utf-8")).hexdigest()[:16])

    ast_cand = master[master["evaluation_type"] == "AST"].copy()
    ast_cand = ast_cand[ast_cand["syntax_valid"] == 1].copy()

    # Near-duplicate grouping within AST candidate using TF-IDF word 1-2 grams.
    ast_cand = ast_cand.reset_index(drop=True)
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    X = vec.fit_transform(ast_cand["qnorm"])
    sim = cosine_similarity(X)
    np.fill_diagonal(sim, 0.0)
    near_stats: Dict[str, Any] = {}
    near_label_sets: Dict[float, np.ndarray] = {}
    for thr in [0.99, 0.95, 0.90, 0.85]:
        adj = csr_matrix(sim >= thr)
        ncomp, labels = connected_components(adj, directed=False)
        counts = pd.Series(labels).value_counts()
        pairs = int(np.triu(sim >= thr, 1).sum())
        near_stats[str(thr)] = {
            "threshold": thr,
            "pairs": pairs,
            "n_groups": int(ncomp),
            "groups_gt1": int((counts > 1).sum()),
            "rows_in_groups_gt1": int(counts[counts > 1].sum()),
            "max_group_size": int(counts.max()),
        }
        if thr == 0.90:
            near_label_sets[thr] = labels
    near_labels_090 = near_label_sets[0.90]
    ast_cand["group_id_near_0.9"] = [f"near09_{x:05d}" for x in near_labels_090]
    ast_cand["group_id_exact"] = "exact_" + ast_cand["qnorm_hash"].astype(str)
    # Combined group key: near group (contains exact groups because identical text has sim=1)
    ast_cand["group_id"] = ast_cand["group_id_near_0.9"]
    exact_counts_cand = ast_cand["qnorm_hash"].value_counts()
    near_counts_cand = pd.Series(near_labels_090).value_counts()
    ast_cand["group_size_exact"] = ast_cand["qnorm_hash"].map(exact_counts_cand).astype(int)
    ast_cand["group_size_near_0.9"] = [int(near_counts_cand[x]) for x in near_labels_090]

    # Duplicate prompt stats across master and per eval type
    dup_stats: Dict[str, Any] = {}
    for name, sub in [
        ("ALL", master),
        ("AST", master[master["evaluation_type"] == "AST"]),
        ("AST_candidate", ast_cand),
        ("RELEVANCE", master[master["evaluation_type"] == "RELEVANCE"]),
        ("EXECUTION", master[master["evaluation_type"] == "EXECUTION"]),
        ("SQL", master[master["evaluation_type"] == "SQL"]),
    ]:
        vc = sub["qnorm_hash"].value_counts()
        dup_stats[name] = {
            "rows": int(len(sub)),
            "unique_normalized_questions": int(sub["qnorm_hash"].nunique()),
            "duplicate_extra_rows": int(len(sub) - sub["qnorm_hash"].nunique()),
            "exact_json_duplicate_extra_rows": int(len(sub) - sub["question_json"].nunique()),
            "groups_with_gt1": int((vc > 1).sum()),
            "rows_in_groups_gt1": int(vc[vc > 1].sum()),
            "max_group_size": int(vc.max()) if len(vc) else 0,
            "group_size_distribution": {str(k): int(v) for k, v in vc.value_counts().sort_index().items()},
        }

    # AST candidate duplicate group composition
    dup_groups_cand = ast_cand[ast_cand["group_size_exact"] > 1]
    dup_group_comp = {
        "n_duplicate_groups": int(dup_groups_cand["qnorm_hash"].nunique()),
        "rows_in_duplicate_groups": int(len(dup_groups_cand)),
        "groups_with_different_tools_json": int(sum(sub["tools_json"].nunique() > 1 for _, sub in dup_groups_cand.groupby("qnorm_hash"))),
        "groups_with_different_ground_truth_json": int(sum(sub["ground_truth_json"].nunique() > 1 for _, sub in dup_groups_cand.groupby("qnorm_hash"))),
        "groups_spanning_multiple_categories": int(sum(sub["category_short"].nunique() > 1 for _, sub in dup_groups_cand.groupby("qnorm_hash"))),
        "groups_with_varying_loss": int(sum(sub["loss"].nunique() > 1 for _, sub in dup_groups_cand.groupby("qnorm_hash"))),
        "near_0.9_groups_gt1": int((ast_cand.groupby("group_id_near_0.9").size() > 1).sum()),
        "near_0.9_rows_in_groups_gt1": int(ast_cand.groupby("group_id_near_0.9").size().loc[lambda s: s > 1].sum()),
        "near_0.9_max_group_size": int(ast_cand.groupby("group_id_near_0.9").size().max()),
        "exact_groups_split_across_near_components": int((ast_cand.groupby("qnorm_hash")["group_id_near_0.9"].nunique() > 1).sum()),
    }

    # Cross-evaluation-type shared normalized prompts
    cross = master.groupby("qnorm_hash")["evaluation_type"].nunique()
    cross_groups = cross[cross > 1]
    cross_rows = master[master["qnorm_hash"].isin(cross_groups.index)]
    cross_eval_dup = {
        "n_groups_spanning_eval_types": int(len(cross_groups)),
        "rows_in_cross_eval_groups": int(len(cross_rows)),
        "eval_type_combinations": cross_rows.groupby("qnorm_hash")["evaluation_type"].apply(lambda s: "|".join(sorted(set(s)))).value_counts().to_dict(),
    }

    # Row-level duplicate/group audit table for all master rows
    all_counts_exact = master["qnorm_hash"].value_counts()
    eval_counts = master.groupby(["evaluation_type", "qnorm_hash"])["id"].transform("count")
    master_audit = pd.DataFrame({
        "id": master["id"],
        "evaluation_type": master["evaluation_type"],
        "category_short": master["category_short"],
        "question_json_sha256_16": master["qhash_exact"],
        "normalized_question_sha256_16": master["qnorm_hash"],
        "normalized_question_group_size_all": master["qnorm_hash"].map(all_counts_exact).astype(int),
        "normalized_question_group_size_same_eval": eval_counts.astype(int),
        "is_duplicate_of_earlier_row": master["qnorm_hash"].duplicated(keep="first"),
        "is_in_normalized_duplicate_group": master["qnorm_hash"].map(all_counts_exact) > 1,
        "ast_candidate": master["id"].isin(set(ast_cand["id"])),
        "group_id_exact": "exact_" + master["qnorm_hash"].astype(str),
        "group_id_near_0.9": "",
        "group_size_exact_in_ast_candidate": "",
        "group_size_near_0.9_in_ast_candidate": "",
    })
    ast_map = ast_cand.set_index("id")
    mask_c = master["id"].isin(ast_map.index)
    master_audit.loc[mask_c, "group_id_near_0.9"] = master.loc[mask_c, "id"].map(ast_map["group_id_near_0.9"])
    master_audit.loc[mask_c, "group_size_exact_in_ast_candidate"] = master.loc[mask_c, "id"].map(ast_map["group_size_exact"])
    master_audit.loc[mask_c, "group_size_near_0.9_in_ast_candidate"] = master.loc[mask_c, "id"].map(ast_map["group_size_near_0.9"])
    master_audit.to_csv(PROCESSED_DIR / "question_duplicate_groups.csv", index=False)

    # Also expose group assignment for AST candidate creation in interim (id + group metadata only)
    ast_cand[["id", "qnorm_hash", "group_id", "group_id_exact", "group_id_near_0.9", "group_size_exact", "group_size_near_0.9"]].to_csv(
        INTERIM_DIR / "ast_candidate_group_assignments.csv", index=False
    )

    # ------------------------------------------------------------------
    # 5. Assemble issues
    # ------------------------------------------------------------------
    rel_auc_text = f"{relevance_rule['auc_num_pred_calls']:.3f}" if relevance_rule["auc_num_pred_calls"] is not None else "NA"
    issues.append(issue(
        "LEAK-REL-001", "ALL relevance rows", "leakage/relevance_label_is_feature_function",
        f"Relevance label_correct is a deterministic function of num_pred_calls / presence of a decoded call: rule accuracy is 100% on 1,075 abstain rows and 100% on 17 call_any rows; num_pred_calls alone separates relevance loss with single-feature AUC {rel_auc_text} (syntax_valid and tool_call_attempted likewise ~0.987).",
        "For the secondary relevance experiment, any parser-output feature (num_pred_calls, syntax_valid, tool_call_attempted, malformed flags) reconstructs the label by construction. Reporting high AUC/risk control performance for relevance with these features would be circular.",
        "Treat relevance as a separate secondary analysis using only pre-generation features (prompt/schema/length) and clearly state labels are rule-derived. Never claim official semantic relevance evaluation.",
        False, False, "critical",
        f"num_pred_calls==0 vs label_correct crosstab={relevance_rule['crosstab_num_pred_calls_zero_vs_label_correct']}; AUC num_pred_calls={rel_auc_text}",
        "leakage_audit.py", "RELEVANCE", "",
    ))
    determin = gate_df[gate_df["deterministic_subset"]]
    det_text = "; ".join(
        f"{r.scope}:{r.rule} (n={r.n_matching}, loss_rate={r.loss_rate_in_matching:.2f})"
        for r in determin.itertuples()
    )
    issues.append(issue(
        "LEAK-PARSER-001", "ALL AST rows", "leakage/one_sided_deterministic_label_gates",
        "Multiple parser-integrity and schema/availability flags are one-sided deterministic gates for AST loss=1 (zero false positives within AST): " + det_text,
        "Gate features partition off subsets of positives with 100% precision; tree models can carve these out and inflate performance. parse_complete/malformed_tool_blocks are exactly the research-defined integrity-guard labels, not independent predictors.",
        "Report observations with and without these gates; exclude the 5 parser-integrity indicators in the reduced set; do not interpret gate-driven accuracy as generalizable uncertainty.",
        False, True, "high",
        f"deterministic gate rows={len(determin)}; detailed table in data/interim/leakage_gate_rules.csv",
        "leakage_audit.py", "AST", "",
    ))
    issues.append(issue(
        "LEAK-SCHEMA-001", "41 AST rows; 841 rows overall", "leakage/structural_missingness_label_signal",
        "query_tool_cosine/schema_complexity/argument_count_ratio are missing iff num_pred_calls==0 OR name_in_schema_frac==0 (841 rows overall: 800 zero-call + 41 with calls but no schema match). Every one of the 41 missing-cosine AST rows has loss=1; all 6 missing schema/cosine AST-candidate rows have loss=1.",
        "Missingness is computed after parsing the model's own output and reveals name failure; zero-imputation or complete-case filtering injects label information or removes positives.",
        "Keep NaN; include explicit missingness analysis; report metrics on schema-matched subset and with imputation sensitivity (fit inside folds). Flag missingness as output-availability leakage, not a pre-generation feature.",
        False, False, "high",
        "missing cosine AST loss rate=1.000 (n=41) vs present=0.253 (n=2459); missing iff zero calls or name_in_schema_frac==0 is True",
        "leakage_audit.py", "AST", "",
    ))
    issues.append(issue(
        "LEAK-RUBRIC-001", "ALL AST rows", "leakage/rubric_proxy_features",
        "Schema alignment features directly mirror AST rubric components: name_in_schema_frac==0 (6 rows) and required_coverage!=1 / unknown_param_frac>0 etc. have 100% loss=1 precision; argument_count_ratio encodes call/argument count correctness.",
        "These are post-hoc rubric proxies derived from comparing parsed calls to gold schemas. A classifier using them implicitly reads the checker's error categories.",
        "Keep as diagnostic audit features; define separate feature sets and perform ablation. Never present models using rubric proxies as deployable pre-execution risk predictors.",
        False, True, "high",
        "see data/interim/leakage_gate_rules.csv; ast_pearson_with_loss in results/feature_quality_report.csv",
        "leakage_audit.py", "AST", "",
    ))
    issues.append(issue(
        "LEAK-COL-002", "ALL columns", "leakage/forbidden_columns_excluded",
        "All 31 non-feature columns (ID, category/task/evaluation metadata, raw text, schemas, ground truth, raw/parsed responses, and 10 label/provenance/error columns) are explicitly classified as forbidden for the feature matrix. Candidate FEATURE_COLUMNS (23) overlap with the forbidden list: " + (str(feature_forbidden_overlap) if feature_forbidden_overlap else "none") + ".",
        "Prevents obvious label, identifier, and raw-text leakage into ML features.",
        "Keep features restricted to FEATURE_COLUMNS (or documented subset); retain metadata columns only for grouping/stratification/reporting. Validate candidate file schema in tests.",
        True, False, "info" if not feature_forbidden_overlap else "critical",
        f"master columns={cls_df.shape[0]}; feature candidates={len(FEATURE_COLUMNS)}; forbidden list={len(forbidden)}; overlap={feature_forbidden_overlap}; candidate separation violations={separation_violations}",
        "leakage_audit.py",
    ))
    issues.append(issue(
        "LEAK-DUP-001", "118 AST-candidate groups / 240 rows", "leakage/duplicate_prompts",
        f"Normalized user-question duplicates exist across the data: master has {dup_stats['ALL']['duplicate_extra_rows']} duplicate extra rows ({dup_stats['ALL']['unique_normalized_questions']} unique questions for 3,975 rows); AST candidate has {dup_stats['AST_candidate']['duplicate_extra_rows']} extra duplicate rows in {dup_group_comp['n_duplicate_groups']} groups ({dup_group_comp['rows_in_duplicate_groups']} rows; sizes 2-3), {dup_group_comp['groups_spanning_multiple_categories']} groups span categories, all {dup_group_comp['groups_with_different_tools_json']} differ in offered tools, and {dup_group_comp['groups_with_varying_loss']} have mixed labels.",
        "A random row split would put the same prompt (often with different tool lists/ground truths) in both train and test, producing optimistically biased performance and invalid conformal coverage estimates. Differences in tools/ground truth mean naive text dedup could drop distinct tasks; instead groups must stay together.",
        "Use grouped splitting by normalized question hash and near-duplicate components (`group_id_near_0.9`); keep `group_id_exact` and `group_id_near_0.9` in the candidate metadata; report group-aware cross-validation. No split was executed in this audit.",
        True, False, "high",
        f"AST cand dup groups={dup_group_comp}; near dup stats={near_stats}; cross-eval duplicate groups={cross_eval_dup['n_groups_spanning_eval_types']} ({cross_eval_dup['rows_in_cross_eval_groups']} rows)",
        "leakage_audit.py", "AST", "",
    ))
    issues.append(issue(
        "LEAK-DUP-002", "21 groups / 51 rows", "leakage/cross_evaluation_type_prompt_overlap",
        f"{cross_eval_dup['n_groups_spanning_eval_types']} normalized question groups ({cross_eval_dup['rows_in_cross_eval_groups']} rows) occur in multiple evaluation types: {cross_eval_dup['eval_type_combinations']}.",
        "Prompt templates overlap across AST and relevance/SQL/execution tasks; mixing evaluation types in any dataset or split would leak task content and invalidate task-specific labels.",
        "Never combine AST and relevance rows into one target; keep evaluation types separate. If multi-task analysis is done, group by question hash across tasks.",
        True, False, "medium",
        json.dumps(cross_eval_dup["eval_type_combinations"]),
        "leakage_audit.py", "", "",
    ))
    issues.append(issue(
        "LEAK-TEXT-001", "ALL rows", "leakage/raw_text_and_ground_truth",
        "raw_response, parsed_calls_json, question_json, tools_json, ground_truth_json, label_reason, ast_error_type and ast_errors_json are excluded from numeric features because they contain the answer, exact call names/arguments, or checker error text.",
        "Any TF-IDF/string encoding of these fields would directly encode label components and tool/argument correctness, producing near-perfect but meaningless performance.",
        "Never encode these fields as ML features. If text embeddings are studied, treat them as a separate experiment with prompt/tool text only (no raw_response/ground_truth/errors) and grouped splits.",
        True, False, "critical",
        "classified in data/interim/leakage_feature_classification.csv; 23 feature columns are numeric aggregates only",
        "leakage_audit.py",
    ))
    issues.append(issue(
        "LEAK-SPLIT-001", "ALL AST candidate rows", "leakage/split_proposal",
        f"Grouped split proposal only (not executed): N={len(ast_cand)} AST candidate rows fall into {ast_cand['group_id_near_0.9'].nunique()} near-duplicate groups (TF-IDF word 1-2 gram cosine threshold 0.90) / {ast_cand['qnorm_hash'].nunique()} exact normalized-question groups; largest group size {int(ast_cand['group_size_near_0.9'].max())}. Proposed proportions 50/25/25 (train/val/test) allocated by whole groups, stratified where feasible by category_short and outcome.",
        "Conformal risk control and validation guarantees require calibration/evaluation data independent of training at the prompt/template level; row-level random splits violate exchangeability because duplicate/near-duplicate prompts cross splits.",
        "In Phase 2, generate a deterministic grouped split (random_state=42) with GroupShuffleSplit or StratifiedGroupKFold on group_id_near_0.9, verify zero group overlap across splits, stratify approximately by category/label, and document the split manifest. Do not split rows independently.",
        True, False, "high",
        f"AST cand rows={len(ast_cand)}, exact groups={ast_cand['qnorm_hash'].nunique()}, near_0.9 groups={ast_cand['group_id_near_0.9'].nunique()}, near max={int(ast_cand['group_size_near_0.9'].max())}, exact dup extra={dup_stats['AST_candidate']['duplicate_extra_rows']}",
        "leakage_audit.py", "AST", "",
    ))

    issue_df = pd.DataFrame(issues, columns=ISSUE_COLUMNS)
    issue_df.to_csv(INTERIM_DIR / "issues_leakage.csv", index=False)

    # ------------------------------------------------------------------
    # 6. Figures
    # ------------------------------------------------------------------
    _make_figures(ast_cand, gate_df, near_stats, auc_df)

    # ------------------------------------------------------------------
    # 7. Metrics JSON
    # ------------------------------------------------------------------
    metrics = {
        "n_master_columns": int(cls_df.shape[0]),
        "n_feature_columns": len(FEATURE_COLUMNS),
        "n_non_feature_columns": int(cls_df.shape[0] - len(FEATURE_COLUMNS)),
        "feature_forbidden_overlap": feature_forbidden_overlap,
        "candidate_separation_violations": separation_violations,
        "reduced_feature_columns": REDUCED_FEATURE_COLUMNS,
        "parser_integrity_columns": PARSER_INTEGRITY_FEATURES,
        "reduced_feature_set_size": len(REDUCED_FEATURE_COLUMNS),
        "gate_rules": gates,
        "deterministic_gate_count": int(len(determin)),
        "relevance_rule": relevance_rule,
        "duplicate_stats": dup_stats,
        "ast_candidate_duplicate_composition": dup_group_comp,
        "near_duplicate_stats_ast_candidate": near_stats,
        "cross_eval_duplicate_prompts": cross_eval_dup,
        "issues": issues,
    }
    (INTERIM_DIR / "leakage_metrics.json").write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")

    # ------------------------------------------------------------------
    # 8. Reports
    # ------------------------------------------------------------------
    _write_feature_leakage_report(cls_df, gate_df, auc_df, relevance_rule, issues)
    _write_data_leakage_report(master, ast_cand, cls_df, gate_df, near_stats, dup_stats, dup_group_comp, cross_eval_dup, relevance_rule, issues)
    return metrics


def _make_figures(ast_cand: pd.DataFrame, gate_df: pd.DataFrame, near_stats: Dict[str, Any], auc_df: pd.DataFrame) -> None:
    # Gate precision figure (AST all)
    g = gate_df[gate_df["scope"] == "AST_all"].copy()
    g = g.sort_values("n_matching")
    fig, ax = plt.subplots(figsize=(9, 5.5))
    colors = ["#c0392b" if bool(d) else "#7f8c8d" for d in g["deterministic_subset"]]
    ax.barh(g["rule"], g["n_matching"], color=colors)
    for i, (_, r) in enumerate(g.iterrows()):
        lr = r["loss_rate_in_matching"]
        ax.text(r["n_matching"] + 5, i, f"n={int(r['n_matching'])}, loss={lr:.2f}", va="center", fontsize=7.5)
    ax.set_xlabel("AST rows matching rule (of 2,500)")
    ax.set_title("AST feature gates: red = deterministic subset with zero loss=0 rows (100% precision for loss=1)")
    ax.set_xlim(0, 2900)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "leakage_ast_gate_rules.png", dpi=160)
    plt.close(fig)

    # Duplicate group size distribution
    exact_vc = ast_cand["qnorm_hash"].value_counts().value_counts().sort_index()
    near_vc = ast_cand["group_id_near_0.9"].value_counts().value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(8, 3.8))
    idx = sorted(set(exact_vc.index) | set(near_vc.index))
    x = np.arange(len(idx))
    ax.bar(x - 0.2, [int(exact_vc.get(k, 0)) for k in idx], width=0.4, label="exact normalized question")
    ax.bar(x + 0.2, [int(near_vc.get(k, 0)) for k in idx], width=0.4, label="near-dup component (TF-IDF 0.90)")
    ax.set_xticks(x)
    ax.set_xticklabels([str(k) for k in idx])
    ax.set_yscale("log")
    ax.set_xlabel("Group size (number of AST candidate rows)")
    ax.set_ylabel("Number of groups (log scale)")
    ax.set_title("AST candidate prompt duplication: groups must stay intact across splits")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "duplicate_group_sizes_ast_candidate.png", dpi=160)
    plt.close(fig)


def _write_feature_leakage_report(
    cls_df: pd.DataFrame,
    gate_df: pd.DataFrame,
    auc_df: pd.DataFrame,
    relevance_rule: Dict[str, Any],
    issues: List[Dict[str, Any]],
) -> None:
    risk_order = {"critical": 0, "high": 1, "medium": 2, "low": 3, "none": 4}
    cls_sorted = cls_df.assign(_o=cls_df["leakage_risk"].map(risk_order)).sort_values(["_o", "feature_allowed", "column"]).drop(columns="_o")
    lines = [
        "# Feature and Label Leakage Report",
        "",
        "Scope: all 54 columns of `BFCL_Qwen25_V5_2_ALL_3975_COMPLETE.csv`. All 23 supplied numeric features are allowed in the feature matrix conditionally; 31 non-feature columns are forbidden as model inputs. See `reports/DATA_LEAKAGE_REPORT.md` for duplicate-prompt and split-leakage analysis.",
        "",
        "## 1. Column classification summary",
        "",
        "| Group | Columns | Allowed as feature | Critical-risk columns | High-risk columns |",
        "|---|---:|---:|---:|---:|",
    ]
    for allowed in [True, False]:
        sub = cls_df[cls_df["feature_allowed"] == allowed]
        lines.append(
            f"| {'candidate numeric features' if allowed else 'non-feature (metadata/text/label)'} | {len(sub)} | {allowed} | "
            f"{int((sub['leakage_risk'] == 'critical').sum())} | {int((sub['leakage_risk'] == 'high').sum())} |"
        )
    lines += [
        "",
        "Feature list (`FEATURE_COLUMNS`, 23 columns): " + ", ".join(f"`{c}`" for c in cls_df.loc[cls_df["feature_allowed"], "column"]),
        "",
        "Non-feature columns (31) are classified in `data/interim/leakage_feature_classification.csv` with role, risk, and reason.",
        "",
        "## 2. Full column classification",
        "",
        "| Column | Group | Role | Feature allowed | Leakage risk | Why |",
        "|---|---|---|---|---|---|",
    ]
    for _, r in cls_sorted.iterrows():
        lines.append(f"| `{r['column']}` | {r['column_group']} | {r['role']} | {r['feature_allowed']} | {r['leakage_risk']} | {r['why']} |")
    lines += [
        "",
        "## 3. Deterministic and one-sided feature-to-label gates (AST)",
        "",
        "Rules are applied to all 2,500 AST rows and to the 2,465 AST candidate (`syntax_valid==1`). `deterministic_subset` = no loss=0 row satisfies the rule. Single-feature AUCs are in `data/interim/leakage_feature_target_auc.csv`; low AUC can coexist with 100%-precision deterministic gates because the gated rows are a small subset of positives.",
        "",
        "| Scope | Rule | Matching rows | % of scope | Loss rate in matching | Recall of loss=1 | Share of loss=0 matching | Deterministic subset |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for _, r in gate_df.iterrows():
        lines.append(
            f"| {r['scope']} | {r['rule']} | {int(r['n_matching'])} | {r['matching_pct']:.2f}% | "
            f"{r['loss_rate_in_matching']:.4f} | {r['recall_of_loss1']:.4f} | {r['share_of_loss0_matching']:.4f} | {bool(r['deterministic_subset'])} |"
        )
    lines += [
        "",
        "### Key gate findings",
        "",
        "- `parse_complete == 0` and `malformed_tool_blocks > 0` are identical (150 rows overall; 50 AST rows = all `ast_output_integrity_failure` rows) and have **100% loss=1 precision** both in AST (50/50) and the AST candidate (33/33).",
        "- `syntax_valid == 0`, `num_pred_calls == 0`, `tool_call_attempted == 0`, `name_in_schema_frac` missing and `query_tool_cosine` missing each isolate small all-loss=1 AST subsets.",
        "- `name_in_schema_frac == 0` (6 AST rows, all loss=1) and `query_tool_cosine` missing (41 AST rows, all loss=1) are output-dependent schema-matching artifacts.",
        "- `unknown_param_frac > 0` and `required_coverage != 1` identify AST argument-error rows with 100% precision. These are rubric proxies, not pre-execution predictors.",
        "",
        "## 4. Relevance label is a function of parser output",
        "",
        f"- Labelled relevance rows: **{relevance_rule['n_labelled_relevance']}** (1,075 abstain + 17 call_any).",
        f"- Presence-rule accuracy: abstain **{relevance_rule['rule_accuracy_abstain']:.3f}**, call_any **{relevance_rule['rule_accuracy_call_any']:.3f}**.",
        f"- Single-feature AUC vs relevance loss: `num_pred_calls` **{relevance_rule['auc_num_pred_calls']:.4f}**, `syntax_valid` **{relevance_rule['auc_syntax_valid']:.4f}**, `tool_call_attempted` **{relevance_rule['auc_tool_call_attempted']:.4f}**.",
        f"- Crosstab `num_pred_calls == 0` vs `label_correct`: `{relevance_rule['crosstab_num_pred_calls_zero_vs_label_correct']}`. The 17 call_any rows reverse the direction of the abstain rule, which is why the pooled single-feature AUC is 0.987 rather than 1.000.",
        "- **Implication:** `num_pred_calls`, `syntax_valid`, `tool_call_attempted` cannot be used to predict relevance correctness; the label is defined from them. Relevance must be a separate secondary experiment using pre-generation features only.",
        "",
        "## 5. Single-feature diagnostic AUCs (AST candidate, n=2,465)",
        "",
        "| Feature | Non-missing | Direct AUC | |AUC-0.5|+0.5 | Missing-indicator AUC | Missing-indicator precision(loss=1) | Missing-indicator recall(loss=1) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    sub = auc_df[auc_df["scope"] == "AST_candidate_syntax_valid"].sort_values("directed_auc", ascending=False, na_position="last")
    for _, r in sub.iterrows():
        def fmt(v):
            return "NA" if v is None or pd.isna(v) else f"{v:.3f}"
        lines.append(
            f"| {r['feature']} | {int(r['n_non_missing'])} | {fmt(r['single_feature_auc'])} | {fmt(r['directed_auc'])} | "
            f"{fmt(r['missing_indicator_auc'])} | {fmt(r['missing_indicator_precision_for_loss1'])} | {fmt(r['missing_indicator_recall_for_loss1'])} |"
        )
    lines += [
        "",
        "The strongest legitimate continuous signals are uncertainty features (`mean_entropy` directed AUC 0.827, `max_entropy` 0.824, `mean_log_prob` 0.818, `mean_margin` 0.816, `min_token_prob` 0.812, `args_mean_log_prob` 0.775). Parser flags have near-0.5 ranking AUC within the candidate because they cover few positives, but remain 100%-precision partial label leaks.",
        "",
        "## 6. Recommended feature sets",
        "",
        f"- **Full supplied set (23):** for audit/diagnostic only. Contains 5 parser-integrity indicators ({', '.join(f'`{c}`' for c in cls_df.loc[cls_df['parser_integrity_indicator'], 'column'])}) and rubric proxies.",
        f"- **Reduced set ({cls_df['in_reduced_feature_set'].sum()}):** excludes parser-integrity indicators; still contains rubric/availability features and must be reported with ablations.",
        "- **Pre-generation-only set (proposal):** `prompt_token_len`, `num_available_tools` (and any schema-only feature that can be computed from offered tools before model output), with category metadata for stratification only. This is the only set that is genuinely available for selective-execution routing decisions made before seeing the model's call.",
        "- **Post-generation label-free set (proposal):** pre-generation set + uncertainty features (`mean_*`, `min_token_prob`, `gen_token_len`), excluding all schema-matching/rubric features and parser-integrity gates; still not causal for AST label but available after generation without comparing to gold answer.",
        "- No feature values were changed, imputed, or removed from the master data.",
        "",
        "## 7. Issues recorded",
        "",
        "| Issue | Category | Problem | Automated safe | Manual review | Severity |",
        "|---|---|---|---|---|---|",
    ]
    for it in issues:
        lines.append(
            f"| {it['issue_id']} | {it['category']} | {it['problem'][:260]} | {it['automated_correction_safe']} | {it['manual_verification_required']} | {it['severity']} |"
        )
    lines.append("")
    text = "\n".join(lines)
    for d in (REPORTS_DIR, RESULTS_DIR):
        (d / "feature_leakage_report.md").write_text(text, encoding="utf-8")


def _write_data_leakage_report(
    master: pd.DataFrame,
    ast_cand: pd.DataFrame,
    cls_df: pd.DataFrame,
    gate_df: pd.DataFrame,
    near_stats: Dict[str, Any],
    dup_stats: Dict[str, Any],
    dup_group_comp: Dict[str, Any],
    cross_eval_dup: Dict[str, Any],
    relevance_rule: Dict[str, Any],
    issues: List[Dict[str, Any]],
) -> None:
    lines = [
        "# Data Leakage Audit Report",
        "",
        "Scope: full BFCL V5.2 master (3,975 rows, 54 columns), with emphasis on the proposed primary AST candidate (2,465 rows). No model training and no split execution were performed. Companion feature-level report: `reports/feature_leakage_report.md`.",
        "",
        "## 1. Leakage taxonomy and verdicts",
        "",
        "| Leakage type | Present? | Evidence | Mitigation |",
        "|---|---|---|---|",
        "| Label / target used as feature | No | All 10 label/provenance columns are excluded from the 23 candidate features; overlap between FEATURE_COLUMNS and FORBIDDEN_FEATURE_COLUMNS = 0. `loss` is only used as `y_loss` in the candidate. | Enforce schema validation in tests and candidate builder. |",
        "| Ground truth / raw response / tool schema text as feature | No | `ground_truth_json`, `raw_response`, `parsed_calls_json`, `question_json`, `tools_json`, `label_reason`, `ast_error_type`, `ast_errors_json` excluded from numeric feature list. | Do not add text embeddings without separate leakage review. |",
        "| Post-hoc rubric proxies | Yes (in 23 features) | `parse_complete`, `malformed_tool_blocks`, `syntax_valid`, `name_in_schema_frac`, `required_coverage`, `unknown_param_frac`, `argument_count_ratio`, `num_pred_calls` are derived from comparing model output to schemas/gold answers or from output completeness. | Report full vs reduced (18-feature) vs pre-generation/uncertainty-only ablations; never claim rubric-proxy performance as deployment performance. |",
        f"| One-sided deterministic gates | Yes | {int(gate_df['deterministic_subset'].sum())} gate rules in AST (full/candidate scopes) match only loss=1 rows; `parse_complete==0` == `malformed_tool_blocks>0` == 50 AST integrity-guard positives (33 in candidate). | Keep flags only as sensitivity/diagnostic variables; exclude from primary predictive feature set. |",
        "| Structural missingness leaks output/name failure | Yes | `query_tool_cosine`/`schema_complexity`/`argument_count_ratio` missing iff `num_pred_calls==0` or `name_in_schema_frac==0` (841 rows; all 41 missing AST rows loss=1). | Preserve NaN; no zero-imputation-only analysis; report schema-matched subset separately. |",
        "| Relevance label is feature function | Yes (secondary relevance task) | Presence rule accuracy 100% on abstain (1,075) and call_any (17); `num_pred_calls` AUC 0.987; `syntax_valid`/`tool_call_attempted` AUC 0.987. | Relevance must be separate; use pre-generation features only; never report parser-feature relevance AUC as predictive performance. |",
        "| Duplicate / near-duplicate prompts across split | Yes | Master: 248 duplicate extra normalized-question rows (3,727 unique questions). AST candidate: 122 extra exact-normalized duplicates in 118 groups (240 rows, max 3); near-dup TF-IDF 0.90 merges to 2,329 groups (128 multi-row groups, 264 rows). 118/118 exact groups have differing tools_json; 99 span categories; 11 mixed loss; 21 groups span evaluation types. | Grouped split by `group_id_near_0.9` (provided); never row-level random split. Split not executed here. |",
        "| Identifier / metadata leakage | No in features | `id`, `sample_key`, `source_*`, `category_*`, `task_type`, `evaluation_type`, `status`, `error`, `model_*`, `run_info`, `infer_seconds`, `retry_count` excluded from X. Category metadata retained only for stratification/grouping. | Validate feature matrix columns in tests and candidate builder. |",
        "| Target encoding / leakage through labels | No in X | No target encoding is computed; labels are only present in master, not in candidate feature matrix (candidate has `y_loss` explicitly separated). | Keep candidate schema fixed; verify in tests. |",
        "| Leakage via ID ordering / temporal split | Not applicable | No timestamps in dataset; `source_line` is metadata only and correlates with source ordering, excluded from features; split should be grouped. | Grouped split by question; record manifest. |",
        "",
        "## 2. Prompt duplication audit",
        "",
        "### 2.1 Duplicate counts by evaluation type (normalized user-question text)",
        "",
        "| Scope | Rows | Unique normalized questions | Duplicate extra rows | Exact JSON duplicate extra rows | Groups >1 | Rows in groups >1 | Max group size |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ["ALL", "AST", "AST_candidate", "RELEVANCE", "EXECUTION", "SQL"]:
        d = dup_stats[name]
        lines.append(
            f"| {name} | {d['rows']} | {d['unique_normalized_questions']} | {d['duplicate_extra_rows']} | "
            f"{d['exact_json_duplicate_extra_rows']} | {d['groups_with_gt1']} | {d['rows_in_groups_gt1']} | {d['max_group_size']} |"
        )
    lines += [
        "",
        "### 2.2 AST candidate duplicate composition (exact normalized question groups)",
        "",
        f"- Duplicate groups: **{dup_group_comp['n_duplicate_groups']}** ({dup_group_comp['rows_in_duplicate_groups']} rows; sizes: 114 groups of 2 + 4 groups of 3).",
        f"- Groups whose members have different `tools_json`: **{dup_group_comp['groups_with_different_tools_json']} / {dup_group_comp['n_duplicate_groups']}** — identical user question texts recur with different tool lists (live benchmark templates), so they are distinct AST tasks with related prompt wording.",
        f"- Groups with different `ground_truth_json`: **{dup_group_comp['groups_with_different_ground_truth_json']}**; groups spanning multiple categories: **{dup_group_comp['groups_spanning_multiple_categories']}**; groups with mixed labels: **{dup_group_comp['groups_with_varying_loss']}**.",
        f"- Exact groups split across near-duplicate components: **{dup_group_comp['exact_groups_split_across_near_components']}** (near-dup components are a safe superset).",
        "",
        "### 2.3 Near-duplicate analysis (TF-IDF word 1-2 grams on normalized user question, AST candidate)",
        "",
        "| Cosine threshold | Pairs >= threshold | Groups | Groups >1 | Rows in groups >1 | Max group size |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for thr in ["0.99", "0.95", "0.9", "0.85"]:
        d = near_stats[thr]
        lines.append(f"| {d['threshold']} | {d['pairs']} | {d['n_groups']} | {d['groups_gt1']} | {d['rows_in_groups_gt1']} | {d['max_group_size']} |")
    lines += [
        "",
        "Thresholds above 0.95 are almost saturated (7 non-identical normalized pairs at 0.95; 132 pairs at 0.99), reflecting repeated benchmark templates. `0.90` is chosen for the proposed `group_id_near_0.9` because it captures near-identical templates without merging topically unrelated tasks (max group size remains 3).",
        "",
        "### 2.4 Cross-evaluation-type prompt overlap",
        "",
        f"- {cross_eval_dup['n_groups_spanning_eval_types']} normalized-question groups ({cross_eval_dup['rows_in_cross_eval_groups']} rows) occur in more than one evaluation type: `{cross_eval_dup['eval_type_combinations']}`.",
        "- These are never merged into one training target; they confirm that evaluation types must be processed independently and that any future multi-task dataset must group by question hash across tasks.",
        "",
        "### 2.5 How duplicate groups differ (AST candidate examples)",
        "",
        "| Normalized group hash | Members (id, category, loss) | Tools unique | Ground truth unique |",
        "|---|---|---:|---:|",
    ]
    dup_groups_cand = ast_cand[ast_cand["group_size_exact"] > 1]
    for h, sub in list(dup_groups_cand.groupby("qnorm_hash"))[:8]:
        members = "; ".join(f"{r.id} ({r.category_short}, loss={int(r.loss)})" for r in sub.itertuples())
        lines.append(f"| {h} | {members} | {sub['tools_json'].nunique()} | {sub['ground_truth_json'].nunique()} |")
    lines += [
        "",
        "Full row-level group assignments: `data/processed/question_duplicate_groups.csv`; AST candidate assignments: `data/interim/ast_candidate_group_assignments.csv`. Figures: `reports/figures/duplicate_group_sizes_ast_candidate.png`, `reports/figures/leakage_ast_gate_rules.png`.",
        "",
        "## 3. Grouped split proposal (not executed)",
        "",
        f"- Primary AST candidate: **N = {len(ast_cand)}** rows; **{ast_cand['group_id_near_0.9'].nunique()}** near-duplicate groups; **{ast_cand['qnorm_hash'].nunique()}** exact normalized-question groups; largest group = {int(ast_cand['group_size_near_0.9'].max())} rows.",
        "- Proposed split ratios: **50% train / 25% validation / 25% test** by rows, assigned at whole-group level using `group_id_near_0.9` (conservative, includes exact duplicates).",
        "- Use a deterministic random seed (`random_state=42`) with grouped splitting (`GroupShuffleSplit` or `StratifiedGroupKFold` on `group_id_near_0.9`); if stratification is applied, stratify jointly by `category_short` and `y_loss` where group counts permit, otherwise stratify by outcome only and report category distribution per split.",
        "- Verification gates before modeling: zero `group_id_near_0.9` overlap between train/val/test; report row and positive counts per split; verify label prevalence per split; keep the split assignment manifest under version control; never use test for calibration/model selection; conformal calibration must be separate from evaluation.",
        "- Note that 118 exact-duplicate groups all have differing tool lists; grouping is intentionally conservative (it keeps near-identical prompt templates together), and group counts still allow ~1,150/570/570 row targets.",
        "- Alert: because the AST candidate (2,465) includes 33 integrity-guard rows (all loss=1, `parse_complete=0`), the split should record whether guard rows are included. Sensitivity runs on the clean official-label subset (2,432 rows minus disputed `simple_363` = 2,431) must share the same group key to keep comparisons valid.",
        "",
        "## 4. Additional leakage checks",
        "",
        "- The candidate table must contain only the feature columns plus `y_loss`, `group_id` metadata (`group_id_exact`, `group_id_near_0.9`), `category_short` metadata (if desired), and no ID/raw_text/ground_truth/label columns. Validation is implemented in `dataset_audit.py` and `tests/test_dataset_audit.py`.",
        "- `question_duplicate_groups.csv` contains hashes and group sizes only, no raw question text.",
        "- No duplicate rows were deleted; all membership flags are preserved.",
        "- Duplicate ID collisions from upstream source (`live_relevance_3-3-0`) are documented in `reports/dataset_integrity_report.md`; the master ID set is unique.",
        "",
        "## 5. Leakage issues register",
        "",
        "| Issue | Sample ID(s) | Category | Problem | Why it matters | Recommended correction | Automated safe | Manual review | Severity |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for it in issues:
        lines.append(
            f"| {it['issue_id']} | {str(it['sample_id'])[:60]} | {it['category']} | {str(it['problem'])[:220]} | "
            f"{str(it['why_it_matters'])[:220]} | {str(it['recommended_correction'])[:220]} | "
            f"{it['automated_correction_safe']} | {it['manual_verification_required']} | {it['severity']} |"
        )
    lines.append("")
    (REPORTS_DIR / "DATA_LEAKAGE_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    m = run()
    print(json.dumps({k: v for k, v in m.items() if not isinstance(v, (list, dict))}, indent=2))
    print("deterministic gates:", m["deterministic_gate_count"])
    print("relevance rule:", json.dumps({k: v for k, v in m["relevance_rule"].items() if k != "crosstab_num_pred_calls_zero_vs_label_correct"}, indent=2))
    print("ast dup comp:", json.dumps(m["ast_candidate_duplicate_composition"], indent=2))
