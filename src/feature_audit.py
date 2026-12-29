"""Task 5 - Feature quality audit.

Audits all 23 supplied numeric candidate features for missingness, distributions,
outliers, semantic bounds, redundancy, and structural missingness. Produces a
machine-readable quality table, an Excel workbook, and a Markdown report.

No feature values are modified and no feature is silently dropped.

Outputs:
    results/feature_quality_report.csv
    results/feature_summary.xlsx
    reports/feature_quality_report.csv
    reports/FEATURE_QUALITY_REPORT.md
    reports/figures/feature_missingness_ast.png
    reports/figures/feature_target_correlation_ast.png
    data/interim/feature_metrics.json
    data/interim/issues_feature.csv
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from audit_common import (
    FEATURE_COLUMNS,
    FIGURES_DIR,
    INTERIM_DIR,
    PARSER_INTEGRITY_FEATURES,
    REDUCED_FEATURE_COLUMNS,
    REPORTS_DIR,
    RESULTS_DIR,
    ensure_dirs,
    load_master,
    pearson_safe,
)
from dataset_integrity import ISSUE_COLUMNS, issue

# Semantic descriptions / expected bounds (validated against actual values).
FEATURE_SCHEMA: Dict[str, Dict[str, Any]] = {
    "prompt_token_len": {
        "family": "length", "type": "int_count", "min_expected": 1, "max_expected": None,
        "unit": "tokens", "description": "Number of tokens in the rendered prompt (question + tool schemas).",
        "leakage_risk": "low", "notes": "Observed during inference; no label dependency identified.",
    },
    "gen_token_len": {
        "family": "length", "type": "int_count", "min_expected": 1, "max_expected": 1024,
        "unit": "tokens", "description": "Number of generated tokens in raw_response.",
        "leakage_risk": "medium", "notes": "Generation length can correlate with output completeness/truncation; monitored against parse_complete.",
    },
    "num_available_tools": {
        "family": "task_context", "type": "int_count", "min_expected": 1, "max_expected": None,
        "unit": "tools", "description": "Count of tool schemas offered in the prompt.",
        "leakage_risk": "low", "notes": "Task-context property known before generation; category composition may differ.",
    },
    "num_pred_calls": {
        "family": "parser_output", "type": "int_count", "min_expected": 0, "max_expected": None,
        "unit": "calls", "description": "Number of decoded function calls extracted from the model response.",
        "leakage_risk": "medium", "notes": "Purely a property of the model response (post-generation); for relevance rows it is almost the label itself (label_correct is a deterministic function of num_pred_calls), a severe leakage risk for relevance experiments.",
    },
    "syntax_valid": {
        "family": "parser_integrity", "type": "binary", "min_expected": 0, "max_expected": 1,
        "unit": "boolean", "description": "1 iff at least one valid <tool_call> block was decoded.",
        "leakage_risk": "high", "notes": "Deterministic gate used to define the AST candidate set (syntax_valid==1). Within AST candidate it is constant (0 variance). Across all rows it nearly separates integrity failures; report with and without parser-integrity features.",
    },
    "tool_call_attempted": {
        "family": "parser_integrity", "type": "binary", "min_expected": 0, "max_expected": 1,
        "unit": "boolean", "description": "1 iff raw_response contains a tool_call attempt/tag.",
        "leakage_risk": "high", "notes": "Near-duplicate of syntax_valid/malformed flags; for relevance it is close to the presence-rule label.",
    },
    "malformed_tool_blocks": {
        "family": "parser_integrity", "type": "int_count", "min_expected": 0, "max_expected": None,
        "unit": "blocks", "description": "Number of tool_call blocks that failed JSON/schema decoding.",
        "leakage_risk": "high", "notes": "malformed_tool_blocks>0 is exactly equivalent to parse_complete==0; for AST it is exactly the 50 integrity-guard loss=1 rows.",
    },
    "parse_complete": {
        "family": "parser_integrity", "type": "binary", "min_expected": 0, "max_expected": 1,
        "unit": "boolean", "description": "1 iff every tool block parsed and no malformed block was seen.",
        "leakage_risk": "critical", "notes": "parse_complete==0 is exactly malformed_tool_blocks>0 (150 rows) and for AST equals the 50 ast_output_integrity_failure rows; using it as a feature leaks the integrity-guard label component. Must be excluded in reduced-feature sensitivity analysis.",
    },
    "hit_max_tokens": {
        "family": "parser_integrity", "type": "binary", "min_expected": 0, "max_expected": 1,
        "unit": "boolean", "description": "1 iff generation reached the max-token limit.",
        "leakage_risk": "medium", "notes": "Only 14 rows overall (5 AST). Deterministic generation-exhaustion signal; rare but explicit truncation indicator.",
    },
    "mean_log_prob": {
        "family": "uncertainty", "type": "continuous", "min_expected": None, "max_expected": 0.0,
        "unit": "log probability", "description": "Mean token log-probability over the generated response.",
        "leakage_risk": "low", "notes": "Legitimate model-confidence feature; computed from generated tokens only.",
    },
    "min_token_prob": {
        "family": "uncertainty", "type": "continuous", "min_expected": 0.0, "max_expected": 1.0,
        "unit": "probability", "description": "Minimum token probability over the generated response.",
        "leakage_risk": "low", "notes": "Legitimate token-level confidence feature.",
    },
    "mean_entropy": {
        "family": "uncertainty", "type": "continuous", "min_expected": 0.0, "max_expected": None,
        "unit": "nats (softmax entropy)", "description": "Mean predictive entropy over generated tokens.",
        "leakage_risk": "low", "notes": "Legitimate uncertainty feature.",
    },
    "max_entropy": {
        "family": "uncertainty", "type": "continuous", "min_expected": 0.0, "max_expected": None,
        "unit": "nats (softmax entropy)", "description": "Maximum predictive entropy over generated tokens.",
        "leakage_risk": "low", "notes": "Legitimate uncertainty feature; heavy right tail.",
    },
    "mean_margin": {
        "family": "uncertainty", "type": "continuous", "min_expected": 0.0, "max_expected": 1.0,
        "unit": "probability margin", "description": "Mean difference between top-1 and top-2 token probabilities.",
        "leakage_risk": "low", "notes": "Legitimate uncertainty feature.",
    },
    "name_mean_log_prob": {
        "family": "uncertainty", "type": "continuous", "min_expected": None, "max_expected": 0.0,
        "unit": "log probability", "description": "Mean token log-probability over generated tokens attributed to call names.",
        "leakage_risk": "medium", "notes": "Defined only when at least one call was decoded (795 NaN overall); availability depends on parser output.",
    },
    "args_mean_log_prob": {
        "family": "uncertainty", "type": "continuous", "min_expected": None, "max_expected": 0.0,
        "unit": "log probability", "description": "Mean token log-probability over generated tokens attributed to call arguments.",
        "leakage_risk": "medium", "notes": "Defined only when at least one call was decoded (795 NaN overall); availability depends on parser output.",
    },
    "name_in_schema_frac": {
        "family": "schema_alignment", "type": "continuous_fraction", "min_expected": 0.0, "max_expected": 1.0,
        "unit": "fraction", "description": "Fraction of predicted calls whose name exactly matches an offered tool schema.",
        "leakage_risk": "high", "notes": "Its zero/missing status gates other schema/similarity features; zero or missing almost surely implies wrong-name failure, so it is close to the AST label component.",
    },
    "required_coverage": {
        "family": "schema_alignment", "type": "continuous_fraction", "min_expected": 0.0, "max_expected": 1.0,
        "unit": "fraction", "description": "Fraction of required schema parameters covered by predicted arguments.",
        "leakage_risk": "high", "notes": "Closely tied to AST argument-correctness label (required parameter presence); must not be treated as an innocent pre-generation feature.",
    },
    "unknown_param_frac": {
        "family": "schema_alignment", "type": "continuous_fraction", "min_expected": 0.0, "max_expected": 1.0,
        "unit": "fraction", "description": "Fraction of predicted argument keys not defined in the matched tool schema.",
        "leakage_risk": "high", "notes": "Directly mirrors unexpected-parameter AST error conditions.",
    },
    "arg_grounding_frac": {
        "family": "schema_alignment", "type": "continuous_fraction", "min_expected": 0.0, "max_expected": 1.0,
        "unit": "fraction", "description": "Fraction of predicted argument values grounded in the user query.",
        "leakage_risk": "medium", "notes": "Contains answer-grounding signal that partially overlaps AST value matching; requires ablation.",
    },
    "schema_complexity": {
        "family": "task_context", "type": "continuous", "min_expected": 0.0, "max_expected": None,
        "unit": "schema-derived score", "description": "Complexity score derived from offered tool schema(s).",
        "leakage_risk": "medium", "notes": "Missing (841 rows) whenever no predicted call name exactly matches a tool schema; missingness is structurally tied to name mismatch.",
    },
    "argument_count_ratio": {
        "family": "parser_output", "type": "continuous", "min_expected": 0.0, "max_expected": None,
        "unit": "ratio", "description": "Ratio of predicted argument count to expected/required schema argument count.",
        "leakage_risk": "high", "notes": "Directly reflects argument-count correctness; missing (841 rows) when no schema name match exists; close to AST label.",
    },
    "query_tool_cosine": {
        "family": "similarity", "type": "continuous", "min_expected": -1.0, "max_expected": 1.0,
        "unit": "cosine similarity", "description": "Cosine similarity between query embedding and matched tool description embedding.",
        "leakage_risk": "medium", "notes": "Missing for 841 rows: exactly all rows with num_pred_calls==0 (800) plus all rows where no predicted call name matches a schema (41). This structural missingness (producing artifact of the computed-on-parsed-call pipeline) encodes wrong-name failures and is strongly predictive of AST loss; do not fill with zero without sensitivity analysis.",
    },
}


def _tukey_outliers(x: pd.Series) -> Tuple[int, float, float, float, float]:
    v = x.dropna().astype(float)
    if v.empty:
        return 0, float("nan"), float("nan"), float("nan"), float("nan")
    q1, q3 = v.quantile(0.25), v.quantile(0.75)
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_out = int(((v < lo) | (v > hi)).sum())
    return n_out, q1, q3, lo, hi


def _bounds_ok(col: str, s: pd.Series, meta: Dict[str, Any]) -> Tuple[int, int]:
    lo_exp, hi_exp = meta.get("min_expected"), meta.get("max_expected")
    finite = s.dropna().astype(float)
    bad_lo = int((finite < lo_exp).sum()) if lo_exp is not None else 0
    bad_hi = int((finite > hi_exp).sum()) if hi_exp is not None else 0
    return bad_lo, bad_hi


def run() -> Dict[str, Any]:
    ensure_dirs()
    master = load_master()
    ast = master[master["evaluation_type"] == "AST"].copy()
    ast_cand = ast[ast["syntax_valid"] == 1].copy()
    ast_official = ast[ast["label_status"] == "official_ast_label"].copy()
    eval_types = ["AST", "RELEVANCE", "EXECUTION", "SQL"]
    subsets = {
        "ALL": master,
        "AST": ast,
        "AST_candidate_syntax_valid": ast_cand,
        "AST_official_label": ast_official,
        "RELEVANCE": master[master["evaluation_type"] == "RELEVANCE"],
        "EXECUTION": master[master["evaluation_type"] == "EXECUTION"],
        "SQL": master[master["evaluation_type"] == "SQL"],
    }

    # ------------------------------------------------------------------
    # Per-feature quality table
    # ------------------------------------------------------------------
    rows: List[Dict[str, Any]] = []
    for col in FEATURE_COLUMNS:
        meta = FEATURE_SCHEMA[col]
        s = pd.to_numeric(master[col], errors="coerce")
        v = s.dropna().astype(float)
        n = len(master)
        n_missing = int(s.isna().sum())
        n_inf = int(np.isinf(v).sum()) if len(v) else 0
        finite = v[np.isfinite(v)]
        q1, q3 = (float(finite.quantile(0.25)), float(finite.quantile(0.75))) if len(finite) else (float("nan"), float("nan"))
        n_out, _, _, lo, hi = _tukey_outliers(s)
        bad_lo, bad_hi = _bounds_ok(col, s, meta)
        # AST candidate missingness
        sc = pd.to_numeric(ast_cand[col], errors="coerce")
        # target correlations (AST candidate where loss defined)
        y = ast_cand["loss"].astype(float)
        mask = sc.notna() & y.notna()
        pearson = pearson_safe(sc, y)
        spearman = float(sc[mask].corr(y[mask], method="spearman")) if mask.sum() >= 3 else float("nan")
        # missingness indicator correlation with AST loss (on full AST)
        miss_ind = ast[col].isna().astype(float)
        y_ast = ast["loss"].astype(float)
        miss_corr = pearson_safe(miss_ind, y_ast)
        rows.append({
            "feature": col,
            "family": meta["family"],
            "semantic_type": meta["type"],
            "unit": meta["unit"],
            "description": meta["description"],
            "n_total": n,
            "n_non_null": int(s.notna().sum()),
            "n_missing": n_missing,
            "missing_pct": round(100.0 * n_missing / n, 3),
            "n_inf": n_inf,
            "n_unique": int(s.nunique(dropna=True)),
            "is_binary": bool(s.dropna().isin([0, 1]).all() and s.nunique(dropna=True) <= 2),
            "is_constant": bool(s.nunique(dropna=True) <= 1),
            "min": float(finite.min()) if len(finite) else None,
            "p01": float(finite.quantile(0.01)) if len(finite) else None,
            "q1": q1 if np.isfinite(q1) else None,
            "median": float(finite.median()) if len(finite) else None,
            "mean": float(finite.mean()) if len(finite) else None,
            "std": float(finite.std()) if len(finite) else None,
            "q3": q3 if np.isfinite(q3) else None,
            "p99": float(finite.quantile(0.99)) if len(finite) else None,
            "max": float(finite.max()) if len(finite) else None,
            "skew": float(finite.skew()) if len(finite) > 2 else None,
            "kurtosis": float(finite.kurtosis()) if len(finite) > 3 else None,
            "zero_count": int((finite == 0).sum()),
            "negative_count": int((finite < 0).sum()),
            "iqr_outlier_count": n_out,
            "iqr_outlier_pct": round(100.0 * n_out / len(finite), 3) if len(finite) else None,
            "iqr_lower_fence": lo if np.isfinite(lo) else None,
            "iqr_upper_fence": hi if np.isfinite(hi) else None,
            "semantic_min_expected": meta.get("min_expected"),
            "semantic_max_expected": meta.get("max_expected"),
            "semantic_below_min_count": bad_lo,
            "semantic_above_max_count": bad_hi,
            "semantic_bounds_ok": bool(bad_lo == 0 and bad_hi == 0 and n_inf == 0),
            "ast_candidate_n": int(len(ast_cand)),
            "ast_candidate_missing": int(sc.isna().sum()),
            "ast_candidate_missing_pct": round(100.0 * int(sc.isna().sum()) / len(ast_cand), 3),
            "ast_pearson_with_loss": None if not np.isfinite(pearson) else round(pearson, 4),
            "ast_spearman_with_loss": None if not np.isfinite(spearman) else round(spearman, 4),
            "ast_missingness_corr_with_loss": None if not np.isfinite(miss_corr) else round(miss_corr, 4),
            "missing_mechanism": (
                "structural: computed only when at least one decoded call matches a tool schema"
                if col in ("schema_complexity", "argument_count_ratio", "query_tool_cosine")
                else ("structural: computed only when at least one call is decoded"
                      if col in ("name_mean_log_prob", "args_mean_log_prob")
                      else ("structural: computed only for calls matching schema name"
                            if col in ("name_in_schema_frac", "required_coverage", "unknown_param_frac", "arg_grounding_frac")
                            else "complete (no missing values)"))
            ),
            "leakage_risk": meta["leakage_risk"],
            "in_reduced_feature_set": col in REDUCED_FEATURE_COLUMNS,
            "parser_integrity_indicator": col in PARSER_INTEGRITY_FEATURES,
            "notes": meta["notes"],
        })
    qdf = pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Missingness by evaluation type
    # ------------------------------------------------------------------
    miss_rows = []
    for col in FEATURE_COLUMNS:
        rec = {"feature": col}
        for name in ["ALL", "AST", "AST_candidate_syntax_valid", "AST_official_label", "RELEVANCE", "EXECUTION", "SQL"]:
            sub = subsets[name]
            rec[f"{name}_n"] = int(len(sub))
            rec[f"{name}_missing"] = int(sub[col].isna().sum())
            rec[f"{name}_missing_pct"] = round(100.0 * sub[col].isna().mean(), 3) if len(sub) else None
        miss_rows.append(rec)
    miss_df = pd.DataFrame(miss_rows)

    # ------------------------------------------------------------------
    # Correlations (AST candidate)
    # ------------------------------------------------------------------
    corr = ast_cand[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce").corr(method="pearson")
    spearman_corr = ast_cand[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce").corr(method="spearman")
    high_pairs = []
    for i, c1 in enumerate(FEATURE_COLUMNS):
        for c2 in FEATURE_COLUMNS[i + 1 :]:
            r = corr.loc[c1, c2]
            if pd.notna(r) and abs(r) >= 0.7:
                high_pairs.append({
                    "feature_1": c1, "feature_2": c2,
                    "pearson_ast_candidate": round(float(r), 4),
                    "spearman_ast_candidate": round(float(spearman_corr.loc[c1, c2]), 4) if pd.notna(spearman_corr.loc[c1, c2]) else None,
                    "abs_pearson": round(abs(float(r)), 4),
                    "severity": "high (>=0.9)" if abs(float(r)) >= 0.9 else "moderate (0.7-0.9)",
                })
    high_pairs_df = pd.DataFrame(high_pairs).sort_values("abs_pearson", ascending=False) if high_pairs else pd.DataFrame(
        columns=["feature_1", "feature_2", "pearson_ast_candidate", "spearman_ast_candidate", "abs_pearson", "severity"]
    )

    # ------------------------------------------------------------------
    # Structural missingness verification
    # ------------------------------------------------------------------
    structural = {
        "query_tool_cosine_missing_total": int(master["query_tool_cosine"].isna().sum()),
        "query_tool_cosine_missing_with_zero_calls": int((master["query_tool_cosine"].isna() & (master["num_pred_calls"] == 0)).sum()),
        "query_tool_cosine_missing_with_calls": int((master["query_tool_cosine"].isna() & (master["num_pred_calls"] > 0)).sum()),
        "query_tool_cosine_missing_with_calls_and_name_match": int(
            (master["query_tool_cosine"].isna() & (master["num_pred_calls"] > 0) & (master["name_in_schema_frac"] > 0)).sum()
        ),
        "query_tool_cosine_missing_iff_zero_calls_or_no_name_match": bool(
            (
                master["query_tool_cosine"].isna()
                == ((master["num_pred_calls"] == 0) | (master["name_in_schema_frac"] == 0))
            ).all()
        ),
        "schema_complexity_missing_total": int(master["schema_complexity"].isna().sum()),
        "argument_count_ratio_missing_total": int(master["argument_count_ratio"].isna().sum()),
        "name_frac_missing_total": int(master["name_in_schema_frac"].isna().sum()),
        "name_mean_log_prob_missing_total": int(master["name_mean_log_prob"].isna().sum()),
        "zero_call_rows_with_name_logprob_value": int(((master["num_pred_calls"] == 0) & master["name_mean_log_prob"].notna()).sum()),
        "zero_call_rows_with_name_logprob_near_zero": int(
            ((master["num_pred_calls"] == 0) & (master["name_mean_log_prob"].abs() < 1e-4)).sum()
        ),
        "zero_call_rows_missing_name_logprob": int(((master["num_pred_calls"] == 0) & master["name_mean_log_prob"].isna()).sum()),
        "query_tool_cosine_missing_ast_loss_rate": float(
            ast.loc[ast["query_tool_cosine"].isna(), "loss"].mean()
        ) if ast["query_tool_cosine"].isna().any() else None,
        "query_tool_cosine_present_ast_loss_rate": float(
            ast.loc[ast["query_tool_cosine"].notna(), "loss"].mean()
        ) if ast["query_tool_cosine"].notna().any() else None,
        "ast_candidate_missing_schema_rows": int(ast_cand["schema_complexity"].isna().sum()),
        "ast_candidate_missing_schema_all_name_mismatch": bool(
            (ast_cand.loc[ast_cand["schema_complexity"].isna(), "name_in_schema_frac"] == 0).all()
        ),
        "ast_candidate_missing_schema_loss_all_one": bool(
            (ast_cand.loc[ast_cand["schema_complexity"].isna(), "loss"] == 1).all()
        ),
    }

    # ------------------------------------------------------------------
    # Issues
    # ------------------------------------------------------------------
    issues: List[Dict[str, Any]] = []
    issues.append(issue(
        "FEAT-MISS-001", "ALL", "feature/structural_missingness",
        f"query_tool_cosine / schema_complexity / argument_count_ratio are missing for {structural['query_tool_cosine_missing_total']} rows: exactly all {structural['query_tool_cosine_missing_with_zero_calls']} zero-call rows plus {structural['query_tool_cosine_missing_with_calls']} rows whose predicted calls match no offered tool schema.",
        "Missingness is generated by the feature pipeline after seeing the model output and schema alignment, not by pre-generation availability. In AST, rows with missing cosine have loss rate "
        f"{structural['query_tool_cosine_missing_ast_loss_rate']:.3f} vs {structural['query_tool_cosine_present_ast_loss_rate']:.3f} when present; all 6 AST-candidate missing-schema rows have loss=1. Treating NaN as zero or dropping rows silently would inject label information or bias evaluation.",
        "Preserve NaN; explicitly model/document missingness. Run reduced-feature and ablation experiments; never impute with zero as the only analysis. Report metrics on rows with schema match separately.",
        False, True, "high",
        f"missing={structural['query_tool_cosine_missing_total']}; zero-call={structural['query_tool_cosine_missing_with_zero_calls']}; calls but no schema match={structural['query_tool_cosine_missing_with_calls']}; "
        f"AST missing loss rate={structural['query_tool_cosine_missing_ast_loss_rate']:.3f} vs present={structural['query_tool_cosine_present_ast_loss_rate']:.3f}",
        "feature_audit.py",
    ))
    issues.append(issue(
        "FEAT-TARGET-PROXY-001", "ALL", "feature/label_proxy",
        "Several supplied features are deterministic or near-deterministic functions of the AST label components: parse_complete/malformed_tool_blocks (exactly the 50 AST integrity-guard failures), name_in_schema_frac==0 (name mismatch), required_coverage (required arguments), unknown_param_frac (unexpected arguments), argument_count_ratio (call count/arguments).",
        "A classifier trained on these features can achieve artificially high performance without learning transferable pre-execution uncertainty; conformal risk control guarantees would be built on leaked information and fail under deployment where these fields are unavailable or different.",
        "Keep all columns in the master audit file, but define a pre-generation-safe feature set and a post-generation-but-label-independent feature set. Run full vs reduced models; do not present leaked-feature performance as deployment performance.",
        False, True, "critical",
        "parse_complete==0 iff malformed_tool_blocks>0 iff 50 AST guard rows (loss=1); AST-candidate name_in_schema_frac==0 rows (6) all loss=1; target correlations provided in feature_quality_report.csv",
        "feature_audit.py", "AST", "",
    ))
    issues.append(issue(
        "FEAT-STRUCT-001", "ALL", "feature/parser_derived_missingness",
        f"name_mean_log_prob and args_mean_log_prob are missing for {structural['name_mean_log_prob_missing_total']} of the 800 rows with num_pred_calls==0 (5 zero-call rows carry near-zero artifact values); the four call-alignment fractions are missing for exactly all 800 rows with num_pred_calls==0.",
        "Rows with no decoded call are systematically the abstention/wrong-format cases; complete-case analysis would drop 800/3975 records and bias both AST (mostly incorrect rows) and relevance (mostly correct abstentions) evaluation.",
        "Never drop these rows silently. For AST analysis report on the syntax_valid==1 candidate and explicitly report excluded-row counts; for relevance keep missingness as informative and document imputation policy.",
        False, False, "medium",
        f"missing name/args logprob=795; missing alignment fractions=800; zero-call rows=800",
        "feature_audit.py",
    ))
    issues.append(issue(
        "FEAT-EMPTY-001",
        ", ".join(master.loc[(master["num_pred_calls"] == 0) & master["name_mean_log_prob"].notna(), "id"].astype(str).tolist()),
        "feature/empty_call_logprob_artifact",
        f"{structural['zero_call_rows_with_name_logprob_value']} rows have num_pred_calls==0 yet non-missing name/args mean log-probabilities (all near zero, |value|<1e-4 for {structural['zero_call_rows_with_name_logprob_near_zero']}).",
        "Near-zero log-probabilities imply probability ~1 for tokens that do not exist (there are no call name/argument tokens). This is likely a numerical empty-mask artifact and could mislead models that treat near-zero as high confidence.",
        "Flag these 5 rows and verify feature extraction for zero-call responses; consider setting call-level aggregate features to NaN when num_pred_calls==0 in a versioned feature build.",
        False, True, "low",
        f"rows={structural['zero_call_rows_with_name_logprob_value']}; near_zero={structural['zero_call_rows_with_name_logprob_near_zero']}; zero-call missing name logprob={structural['zero_call_rows_missing_name_logprob']}",
        "feature_audit.py",
    ))
    issues.append(issue(
        "FEAT-CORR-001", "ALL", "feature/redundancy",
        f"{len(high_pairs_df)} feature pairs have |Pearson r| >= 0.7 on the AST candidate (max |r|={high_pairs_df['abs_pearson'].max() if len(high_pairs_df) else 0:.3f}).",
        "Highly collinear features cause unstable coefficients, inflate variance and can dominate distance-based or linear models; some pairs are near-duplicates (e.g. mean_log_prob/name_mean_log_prob, syntax_valid/tool_call_attempted).",
        "Use the documented reduced feature set (exclude parser-integrity flags), run collinearity-aware models or regularization, and report VIF/correlation matrix in the modeling appendix.",
        True, False, "medium",
        "; ".join(f"{r.feature_1}~{r.feature_2}={r.pearson_ast_candidate}" for r in high_pairs_df.head(8).itertuples()),
        "feature_audit.py",
    ))
    issues.append(issue(
        "FEAT-OUTLIER-001", "ALL", "feature/outliers",
        "IQR-based outlier counts are high for several continuous features (see feature_quality_report.csv iqr_outlier_count); max_entropy and query_tool_cosine have long tails.",
        "Outliers may be genuine hard/ambiguous prompts or rare parsing outcomes; blindly clipping or removing them would fabricate data and could bias risk estimates.",
        "Do not delete or clip by default. Inspect top outliers manually during modeling; use rank/robust transforms only in sensitivity analyses and document them.",
        True, False, "low",
        "; ".join(f"{r.feature}={r.iqr_outlier_count} ({r.iqr_outlier_pct}%)" for r in qdf.nlargest(5, "iqr_outlier_count").itertuples()),
        "feature_audit.py",
    ))
    issues.append(issue(
        "FEAT-DOMAIN-001", "ALL", "feature/semantic_bounds",
        "All 23 features satisfy their expected semantic bounds (no infinities; probabilities/fractions within [0,1]; log-probabilities <= 0; counts >= 0).",
        "Domain violations would indicate corrupted feature extraction or wrong units.",
        "No correction needed; keep automated range validation in CI.",
        True, False, "info",
        f"semantic_bounds_ok features={int(qdf['semantic_bounds_ok'].sum())}/{len(qdf)}",
        "feature_audit.py",
    ))
    issues.append(issue(
        "FEAT-CANDIDATE-001", "ALL", "feature/candidate_vs_supplied",
        "23 supplied numeric columns were audited as candidate features. No label, ID, ground-truth, raw-text or category column is included in FEATURE_COLUMNS.",
        "Prevents accidental use of identifiers/labels as predictors.",
        "Use only the documented feature columns (or explicit subset); keep category metadata outside X.",
        True, False, "info",
        "inventory columns=54; categorical/metadata/label columns listed in audit_common.FORBIDDEN_FEATURE_COLUMNS",
        "feature_audit.py",
    ))
    issue_df = pd.DataFrame(issues, columns=ISSUE_COLUMNS)
    issue_df.to_csv(INTERIM_DIR / "issues_feature.csv", index=False)

    # ------------------------------------------------------------------
    # Write outputs
    # ------------------------------------------------------------------
    qdf.to_csv(RESULTS_DIR / "feature_quality_report.csv", index=False)
    qdf.to_csv(REPORTS_DIR / "feature_quality_report.csv", index=False)

    # Summary stats table for Excel
    stats_rows = []
    for col in FEATURE_COLUMNS:
        s = pd.to_numeric(master[col], errors="coerce").dropna()
        stats_rows.append({
            "feature": col, "count": int(len(s)), "mean": float(s.mean()), "std": float(s.std()),
            "min": float(s.min()), "p01": float(s.quantile(0.01)), "p25": float(s.quantile(0.25)),
            "median": float(s.median()), "p75": float(s.quantile(0.75)), "p99": float(s.quantile(0.99)),
            "max": float(s.max()), "skew": float(s.skew()), "kurtosis": float(s.kurtosis()),
        })
    stats_df = pd.DataFrame(stats_rows)

    target_rows = []
    for col in FEATURE_COLUMNS:
        for name, sub in [("AST_candidate_syntax_valid", ast_cand), ("AST_all", ast), ("AST_official_label", ast_official)]:
            x = pd.to_numeric(sub[col], errors="coerce")
            y = sub["loss"].astype(float)
            m = x.notna() & y.notna()
            target_rows.append({
                "subset": name, "feature": col, "n_used": int(m.sum()),
                "pearson_with_loss": pearson_safe(x, y),
                "spearman_with_loss": float(x[m].corr(y[m], method="spearman")) if m.sum() >= 3 else None,
                "missingness_indicator_pearson_with_loss": pearson_safe(sub[col].isna().astype(float), y),
            })
    target_df = pd.DataFrame(target_rows)

    schema_df = pd.DataFrame([
        {"feature": c, **FEATURE_SCHEMA[c], "in_reduced_feature_set": c in REDUCED_FEATURE_COLUMNS,
         "parser_integrity_indicator": c in PARSER_INTEGRITY_FEATURES}
        for c in FEATURE_COLUMNS
    ])

    missing_detail = master.loc[
        master[["query_tool_cosine", "schema_complexity", "argument_count_ratio"]].isna().any(axis=1),
        ["id", "evaluation_type", "category_short", "task_type", "num_pred_calls", "name_in_schema_frac",
         "syntax_valid", "parse_complete", "label_status", "label_correct", "loss", "query_tool_cosine"],
    ]

    xlsx = RESULTS_DIR / "feature_summary.xlsx"
    with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
        qdf.to_excel(xw, sheet_name="Feature_Quality", index=False)
        stats_df.to_excel(xw, sheet_name="Summary_Stats", index=False)
        miss_df.to_excel(xw, sheet_name="Missingness_By_Evaluation", index=False)
        target_df.to_excel(xw, sheet_name="AST_Target_Correlations", index=False)
        corr.to_excel(xw, sheet_name="Correlation_Matrix_AST", index=True)
        high_pairs_df.to_excel(xw, sheet_name="High_Correlations", index=False)
        schema_df.to_excel(xw, sheet_name="Feature_Schema", index=False)
        missing_detail.to_excel(xw, sheet_name="Structural_Missing_Rows", index=False)

    metrics = {
        "n_features": len(FEATURE_COLUMNS),
        "n_structural_missing_rows": int(len(missing_detail)),
        "features": FEATURE_COLUMNS,
        "reduced_features": REDUCED_FEATURE_COLUMNS,
        "parser_integrity_features": PARSER_INTEGRITY_FEATURES,
        "n_master": int(len(master)),
        "n_ast": int(len(ast)),
        "n_ast_candidate": int(len(ast_cand)),
        "structural_missingness": structural,
        "n_high_corr_pairs_070": int(len(high_pairs_df)),
        "n_high_corr_pairs_090": int((high_pairs_df["abs_pearson"] >= 0.9).sum()) if len(high_pairs_df) else 0,
        "n_semantic_bounds_failures": int((~qdf["semantic_bounds_ok"]).sum()),
        "feature_missing_overall": {c: int(master[c].isna().sum()) for c in FEATURE_COLUMNS},
        "ast_candidate_missing": {c: int(ast_cand[c].isna().sum()) for c in FEATURE_COLUMNS},
        "issues": issues,
    }
    (INTERIM_DIR / "feature_metrics.json").write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")

    _make_figures(qdf, ast_cand)
    _write_report(qdf, miss_df, high_pairs_df, target_df, structural, metrics, issues)
    return metrics


def _make_figures(qdf: pd.DataFrame, ast_cand: pd.DataFrame) -> None:
    # Missingness figure on AST candidate
    d = qdf[qdf["ast_candidate_missing"] > 0].sort_values("ast_candidate_missing", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 3.2))
    if len(d):
        ax.barh(d["feature"], d["ast_candidate_missing"], color="#c0392b")
        for i, (_, r) in enumerate(d.iterrows()):
            ax.text(r["ast_candidate_missing"] + 0.1, i, f"{int(r['ast_candidate_missing'])} ({r['ast_candidate_missing_pct']:.2f}%)", va="center", fontsize=8)
    ax.set_xlabel("Missing rows among AST candidate (n=2,465)")
    ax.set_title("AST candidate missingness by feature (all other 20 features are complete)")
    ax.set_xlim(0, 8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "feature_missingness_ast.png", dpi=160)
    plt.close(fig)

    # Target correlation figure
    d = qdf[qdf["ast_pearson_with_loss"].notna()].copy()
    d["abs"] = d["ast_pearson_with_loss"].abs()
    d = d.sort_values("ast_pearson_with_loss")
    fig, ax = plt.subplots(figsize=(9, 6.5))
    colors = ["#c0392b" if v > 0 else "#2471a3" for v in d["ast_pearson_with_loss"]]
    ax.barh(d["feature"], d["ast_pearson_with_loss"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Pearson r with AST loss (AST candidate, n=2,465)")
    ax.set_title("Feature association with AST loss (descriptive only; several features are label proxies)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "feature_target_correlation_ast.png", dpi=160)
    plt.close(fig)


def _write_report(
    qdf: pd.DataFrame,
    miss_df: pd.DataFrame,
    high_pairs: pd.DataFrame,
    target_df: pd.DataFrame,
    structural: Dict[str, Any],
    metrics: Dict[str, Any],
    issues: List[Dict[str, Any]],
) -> None:
    ast_t = target_df[target_df["subset"] == "AST_candidate_syntax_valid"].set_index("feature")
    lines = [
        "# Feature Quality Audit Report",
        "",
        "Scope: 23 supplied numeric candidate features in `BFCL_Qwen25_V5_2_ALL_3975_COMPLETE.csv` (3,975 rows; AST candidate = 2,465 rows with `syntax_valid == 1`). No feature values were modified or imputed.",
        "",
        "## 1. Headline findings",
        "",
        f"- Features audited: **{metrics['n_features']}**; all are numeric/binary and pass semantic domain bounds (**{metrics['n_features'] - metrics['n_semantic_bounds_failures']}/{metrics['n_features']}**).",
        f"- Complete features (0 missing overall): **{int((qdf['n_missing'] == 0).sum())} of {len(qdf)}**.",
        f"- On the AST candidate (n=2,465), **20 of 23 features are complete**; only `schema_complexity`, `argument_count_ratio` and `query_tool_cosine` are missing, and only for **6 rows** — all 6 have `name_in_schema_frac == 0` and all 6 have `loss == 1`.",
        f"- Structural missingness: `query_tool_cosine`, `schema_complexity`, `argument_count_ratio` are missing for **{structural['query_tool_cosine_missing_total']} rows** overall = **exactly** {structural['query_tool_cosine_missing_with_zero_calls']} rows with `num_pred_calls == 0` plus {structural['query_tool_cosine_missing_with_calls']} rows with calls that match no tool schema (`name_in_schema_frac == 0`).",
        f"- AST loss rates around missingness: **{structural['query_tool_cosine_missing_ast_loss_rate']:.3f}** when cosine is missing vs **{structural['query_tool_cosine_present_ast_loss_rate']:.3f}** when present (n=2,500 AST rows). Missingness is informative and tied to model output.",
        f"- Highly correlated pairs on AST candidate: **{metrics['n_high_corr_pairs_070']}** with |r| >= 0.7, **{metrics['n_high_corr_pairs_090']}** with |r| >= 0.9 — some are near-duplicate parser/target proxies.",
        "- Critical leakage warning: `parse_complete` / `malformed_tool_blocks` are exactly the 50 AST integrity-guard failures, and `name_in_schema_frac` / `required_coverage` / `unknown_param_frac` / `argument_count_ratio` mirror AST rubric components. Full-feature model performance is **not** deployment performance. Use the 18-feature reduced set (excluding 5 parser-integrity flags) and pre-generation-only ablations.",
        "",
        "## 2. Per-feature quality table",
        "",
        "| Feature | Family | Type | Missing (all) | Missing % | AST cand missing | Mean | Median | P01 | P99 | Min | Max | Outliers IQR | Bounds OK | AST r(loss) | Leakage risk |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|",
    ]
    for _, r in qdf.iterrows():
        def f(x, nd=3):
            if x is None or (isinstance(x, float) and not np.isfinite(x)):
                return ""
            return f"{x:.{nd}f}"
        lines.append(
            f"| {r['feature']} | {r['family']} | {r['semantic_type']} | {r['n_missing']} | {r['missing_pct']:.2f} | "
            f"{r['ast_candidate_missing']} | {f(r['mean'])} | {f(r['median'])} | {f(r['p01'])} | {f(r['p99'])} | "
            f"{f(r['min'])} | {f(r['max'])} | {r['iqr_outlier_count']} ({r['iqr_outlier_pct']:.1f}%) | "
            f"{r['semantic_bounds_ok']} | {f(r['ast_pearson_with_loss'], 3)} | {r['leakage_risk']} |"
        )
    lines += [
        "",
        "Figures: `reports/figures/feature_missingness_ast.png`, `reports/figures/feature_target_correlation_ast.png`.",
        "",
        "## 3. Missingness by evaluation type",
        "",
        "| Feature | ALL (n=3975) | AST (n=2500) | AST cand (n=2465) | RELEVANCE (n=1135) | EXECUTION (n=240) | SQL (n=100) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in miss_df.iterrows():
        if int(r["ALL_missing"]) == 0:
            continue
        lines.append(
            f"| {r['feature']} | {int(r['ALL_missing'])} ({r['ALL_missing_pct']:.2f}%) | {int(r['AST_missing'])} | "
            f"{int(r['AST_candidate_syntax_valid_missing'])} | {int(r['RELEVANCE_missing'])} ({r['RELEVANCE_missing_pct']:.2f}%) | "
            f"{int(r['EXECUTION_missing'])} | {int(r['SQL_missing'])} |"
        )
    lines += [
        "",
        "Complete features (no missingness in any evaluation type): "
        + ", ".join(f"`{c}`" for c in qdf.loc[qdf["n_missing"] == 0, "feature"]),
        "",
        "### Structural missingness evidence",
        "",
        f"- `query_tool_cosine` missing iff (`num_pred_calls == 0` OR `name_in_schema_frac == 0`): **{structural['query_tool_cosine_missing_iff_zero_calls_or_no_name_match']}**; ",
        f"  missing with calls={structural['query_tool_cosine_missing_with_calls']}, of which calls AND name match={structural['query_tool_cosine_missing_with_calls_and_name_match']}.",
        f"- AST candidate missing schema/cosine rows: **{structural['ast_candidate_missing_schema_rows']}**, all with `name_in_schema_frac == 0`: **{structural['ast_candidate_missing_schema_all_name_mismatch']}**, all with `loss == 1`: **{structural['ast_candidate_missing_schema_loss_all_one']}**.",
        f"- Rows missing at least one of schema_complexity/argument_count_ratio/query_tool_cosine: **{metrics['n_structural_missing_rows']}** (full list in `feature_summary.xlsx` sheet `Structural_Missing_Rows`).",
        f"- `name_mean_log_prob` and `args_mean_log_prob`: missing for **{structural['name_mean_log_prob_missing_total']} rows**; every row with `num_pred_calls > 0` has values, and {structural['zero_call_rows_with_name_logprob_value']} zero-call rows carry near-zero values (|value| < 1e-4) that look like an empty-mask numerical artifact (flagged as FEAT-EMPTY-001); the remaining {structural['zero_call_rows_missing_name_logprob']} zero-call rows are NaN. Missing values are retained.",
        "",
        "## 4. Target association (descriptive)",
        "",
        "Pearson and Spearman correlations with `loss` on the AST candidate (n=2,465; 2,459 complete for schema/cosine features):",
        "",
        "| Feature | Pearson r | Spearman rho | Missingness-indicator r (AST n=2,500) | Reduced set? |",
        "|---|---:|---:|---:|---|",
    ]
    for _, r in qdf.sort_values("ast_pearson_with_loss", key=lambda s: s.abs(), ascending=False).iterrows():
        lines.append(
            f"| {r['feature']} | {r['ast_pearson_with_loss'] if r['ast_pearson_with_loss'] is not None else 'NA'} | "
            f"{r['ast_spearman_with_loss'] if r['ast_spearman_with_loss'] is not None else 'NA'} | "
            f"{r['ast_missingness_corr_with_loss'] if r['ast_missingness_corr_with_loss'] is not None else 'NA'} | "
            f"{r['in_reduced_feature_set']} |"
        )
    lines += [
        "",
        "These correlations are diagnostic only. Several top associations are direct label components (see leakage report); they must not be read as legitimate predictive signal.",
        "",
        "## 5. Feature redundancy (|Pearson r| >= 0.7 on AST candidate)",
        "",
        "| Feature 1 | Feature 2 | Pearson | Spearman | Severity |",
        "|---|---|---:|---:|---|",
    ]
    for _, r in high_pairs.iterrows():
        lines.append(f"| {r['feature_1']} | {r['feature_2']} | {r['pearson_ast_candidate']} | {r['spearman_ast_candidate']} | {r['severity']} |")
    lines += [
        "",
        "## 6. Outliers and distribution shape",
        "",
        "Outliers were quantified with Tukey fences (Q1-1.5*IQR, Q3+1.5*IQR); they are retained unchanged.",
        "",
        "| Feature | Skew | Kurtosis | IQR outliers | % | Zero values | Negative values |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in qdf.sort_values("iqr_outlier_count", ascending=False).iterrows():
        lines.append(
            f"| {r['feature']} | {r['skew']:.2f} | {r['kurtosis']:.2f} | {r['iqr_outlier_count']} | {r['iqr_outlier_pct']:.2f}% | {r['zero_count']} | {r['negative_count']} |"
        )
    lines += [
        "",
        "## 7. Feature families and intended use",
        "",
        "| Family | Features | Intended role | Use caution |",
        "|---|---|---|---|",
        "| Length | prompt_token_len, gen_token_len | Pre-generation cost / post-generation verbosity | gen_token_len depends on output; monitor |",
        "| Task context | num_available_tools, schema_complexity | Prompt difficulty | schema_complexity missing when no schema name match |",
        "| Parser output / integrity | num_pred_calls, syntax_valid, tool_call_attempted, malformed_tool_blocks, parse_complete, argument_count_ratio, hit_max_tokens | Output structure | `parse_complete`/`malformed_tool_blocks` = AST guard label; `num_pred_calls` ≈ relevance label |",
        "| Uncertainty | mean_log_prob, min_token_prob, mean_entropy, max_entropy, mean_margin, name_mean_log_prob, args_mean_log_prob | Core modelling signal | name/args logprob undefined when no call |",
        "| Schema alignment | name_in_schema_frac, required_coverage, unknown_param_frac, arg_grounding_frac | AST rubric alignment | Directly overlap AST correctness criteria |",
        "| Similarity | query_tool_cosine | Semantic query–tool match | Structural missingness = zero calls or no schema name match |",
        "",
        "## 8. Issues recorded",
        "",
        "| Issue | Sample ID | Category | Problem | Automated safe | Manual review | Severity |",
        "|---|---|---|---|---|---|---|",
    ]
    for it in issues:
        lines.append(
            f"| {it['issue_id']} | {str(it['sample_id'])[:60]} | {it['category']} | {it['problem'][:220]} | "
            f"{it['automated_correction_safe']} | {it['manual_verification_required']} | {it['severity']} |"
        )
    lines += [
        "",
        "## 9. Recommended handling (no feature was dropped or altered here)",
        "",
        "1. Keep all 23 columns intact in the master audit file; never overwrite original data.",
        "2. Define experiment feature sets explicitly: (a) pre-generation-only context/length features; (b) full 23-feature set; (c) reduced 18-feature set excluding the 5 parser-integrity flags; (d) label-free post-generation set.",
        "3. Preserve missingness as missing; report row counts per feature. If imputation is used for any model, fit it inside CV folds and compare against complete-case/indicator-augmented sensitivity analyses.",
        "4. Do not use `parse_complete`, `malformed_tool_blocks`, `name_in_schema_frac`, `required_coverage`, `unknown_param_frac`, `argument_count_ratio` as evidence of deployable predictive power without ablations.",
        "5. Recompute feature definitions from raw model outputs in Phase 2 to confirm no test-set label leakage; the audit found no ground truth/label/raw text in `FEATURE_COLUMNS`, but several features are post-hoc rubric proxies.",
        "",
    ]
    (REPORTS_DIR / "FEATURE_QUALITY_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    m = run()
    print(json.dumps({k: v for k, v in m.items() if not isinstance(v, (list, dict))}, indent=2))
    print("structural:", json.dumps(m["structural_missingness"], indent=2))
