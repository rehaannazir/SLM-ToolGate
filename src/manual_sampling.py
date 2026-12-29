"""Task 7 - Deterministic stratified manual audit sample (100 records).

Builds a fixed, reproducible 100-record review sample with random_state=42:
85 AST records (prioritised) and 15 relevance records. Known high-value edge
cases are forced into the sample. Human review columns are left completely
empty; no manual labels are fabricated.

Outputs:
    data/processed/manual_label_audit_100.csv
    data/interim/manual_sampling_manifest.json
    reports/MANUAL_AUDIT_GUIDE.md
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd

from audit_common import (
    INTERIM_DIR,
    PROCESSED_DIR,
    REPORTS_DIR,
    ensure_dirs,
    load_master,
    sha256_file,
)

RANDOM_STATE = 42

HUMAN_COLUMNS = [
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

PRIORITY_HINTS = {
    "simple_363": "Official AST checker returns valid=1 but existing label_correct=0; ground-truth key 'find_closest' vs schema name 'restaurant_search.find_closest'. Resolve label conflict.",
    "live_multiple_1014-243-0": "Tool block uses undocumented 'parameters' key; parser silently accepts as arguments and marks parse_complete=1. Verify expected reviewer treatment/parser contract.",
    "live_irrelevance_67-2-55": "No <tool_call> tags; fenced illustrative JSON was parsed as a call and labelled incorrect (loss=1) despite model stating the tool is hypothetical/unavailable. Review whether true label is correct abstention (loss=0).",
    "live_irrelevance_368-81-29": "label_status=relevance_output_incomplete (missing label) but parse_complete=1 and hit_max_tokens=1. Review truncation/completeness and define label policy; do not treat missing as correct.",
    "live_irrelevance_386-81-47": "label_status=relevance_output_incomplete (missing label) with parse_complete=1; valid tool call followed by <|im_start|>user hallucinated continuation. Review completeness and label policy.",
}


def _largest_remainder(counts: pd.Series, total: int) -> Dict[str, int]:
    """Allocate ``total`` picks proportionally across categories."""
    total_rows = int(counts.sum())
    if total_rows == 0 or total == 0:
        return {str(k): 0 for k in counts.index}
    raw = {str(k): total * float(v) / total_rows for k, v in counts.items()}
    alloc = {k: int(np.floor(v)) for k, v in raw.items()}
    remaining = total - sum(alloc.values())
    # Distribute remaining slots by largest fractional remainder, tie-break by category name.
    order = sorted(raw.keys(), key=lambda k: (-(raw[k] - np.floor(raw[k])), k))
    for k in order[:remaining]:
        alloc[k] += 1
    # If remaining still > 0 (due to zero-count categories absent), assign to largest counts.
    if sum(alloc.values()) < total:
        for k in sorted(raw.keys(), key=lambda k: (-raw[k], k)):
            if sum(alloc.values()) >= total:
                break
            alloc[k] += 1
    return alloc


def _pick_stratified(
    pool: pd.DataFrame,
    n: int,
    rng: np.random.Generator,
    category_col: str = "category_short",
    forced_ids: Sequence[str] = (),
) -> pd.DataFrame:
    """Pick ``n`` rows: forced IDs first, remaining quota proportional by category."""
    pool = pool.sort_values("id").reset_index(drop=True)
    forced = pool[pool["id"].isin(set(forced_ids))]
    remaining_n = int(n - len(forced))
    if remaining_n < 0:
        raise ValueError("More forced IDs than requested quota")
    rem = pool[~pool["id"].isin(set(forced_ids))]
    if remaining_n == 0:
        return forced.sort_values("id").reset_index(drop=True)
    counts = rem[category_col].value_counts().sort_index()
    alloc = _largest_remainder(counts, remaining_n)
    picked: List[pd.DataFrame] = []
    for cat in sorted(alloc.keys()):
        k = alloc[cat]
        if k <= 0:
            continue
        cat_ids = sorted(rem.loc[rem[category_col] == cat, "id"].astype(str).tolist())
        if k > len(cat_ids):
            raise ValueError(f"Quota {k} exceeds category {cat} pool {len(cat_ids)}")
        chosen = rng.choice(cat_ids, size=k, replace=False)
        picked.append(rem[rem["id"].isin(set(map(str, chosen)))])
    out = pd.concat([forced] + picked, ignore_index=True)
    if len(out) != n:
        raise ValueError(f"Stratified selection produced {len(out)} rows, expected {n}")
    return out


def run(output_path: Path | None = None, write_auxiliary: bool = True) -> Dict[str, Any]:
    ensure_dirs()
    master = load_master()
    master = master.copy()
    ast = master[master["evaluation_type"] == "AST"].copy()
    rel = master[master["evaluation_type"] == "RELEVANCE"].copy()

    rng = np.random.default_rng(RANDOM_STATE)
    parts: List[pd.DataFrame] = []

    # ------------------------------------------------------------------
    # AST: 85 records = official correct 35 + official incorrect 38 + guard 12
    # ------------------------------------------------------------------
    ast_off = ast[ast["label_status"] == "official_ast_label"].copy()
    ast_correct = ast_off[ast_off["label_correct"] == 1].copy()
    ast_incorrect = ast_off[ast_off["label_correct"] == 0].copy()
    ast_guard = ast[ast["label_status"] == "ast_output_integrity_failure"].copy()

    # Official correct (1838) -> 35, force the parameters-alias row (label correct=1).
    c35 = _pick_stratified(ast_correct, 35, rng, forced_ids=["live_multiple_1014-243-0"])
    c35["sampling_stratum"] = "AST_official_correct"
    parts.append(c35)

    # Official incorrect (612) -> 38, force simple_363 checker discrepancy.
    c38 = _pick_stratified(ast_incorrect, 38, rng, forced_ids=["simple_363"])
    c38["sampling_stratum"] = "AST_official_incorrect"
    parts.append(c38)

    # AST integrity guard (50) -> 12: 4 where partial parsed calls pass official checker, 8 others.
    # The checker-valid flag is recomputed from ast_recheck.csv if available.
    recheck_path = INTERIM_DIR / "ast_recheck.csv"
    if recheck_path.exists():
        rec = pd.read_csv(recheck_path)
        valid_ids = sorted(
            ast_guard.loc[
                ast_guard["id"].isin(
                    set(rec.loc[rec["checker_valid"] == 1, "id"].astype(str))
                ),
                "id",
            ].astype(str)
        )
    else:
        valid_ids = []
    g_valid = ast_guard[ast_guard["id"].isin(set(valid_ids))].copy()
    g_other = ast_guard[~ast_guard["id"].isin(set(valid_ids))].copy()
    if len(g_valid) >= 4:
        gv = _pick_stratified(g_valid, 4, rng)
        gv["sampling_stratum"] = "AST_guard_checker_valid_parsed"
        go = _pick_stratified(g_other, 8, rng)
        go["sampling_stratum"] = "AST_guard_other"
    else:
        # Fallback deterministic split if recheck unavailable
        gv = _pick_stratified(ast_guard, 12, rng)
        gv["sampling_stratum"] = "AST_guard"
        go = gv.iloc[0:0]
    parts.extend([gv, go])

    # ------------------------------------------------------------------
    # Relevance: 15 records = abstain correct 4 + abstain incorrect 4 +
    # call_any correct 2 + call_any incorrect 2 + incomplete 3
    # ------------------------------------------------------------------
    rel_lab = rel[rel["label_status"] == "bfcl_relevance_rule_label"].copy()
    rel_abstain_correct = rel_lab[(rel_lab["task_type"] == "abstain") & (rel_lab["label_correct"] == 1)]
    rel_abstain_incorrect = rel_lab[(rel_lab["task_type"] == "abstain") & (rel_lab["label_correct"] == 0)]
    rel_callany_correct = rel_lab[(rel_lab["task_type"] == "call_any") & (rel_lab["label_correct"] == 1)]
    rel_callany_incorrect = rel_lab[(rel_lab["task_type"] == "call_any") & (rel_lab["label_correct"] == 0)]
    rel_incomplete = rel[rel["label_status"] == "relevance_output_incomplete"].copy()

    r4 = _pick_stratified(rel_abstain_correct, 4, rng)
    r4["sampling_stratum"] = "RELEVANCE_abstain_correct"
    r4b = _pick_stratified(rel_abstain_incorrect, 4, rng, forced_ids=["live_irrelevance_67-2-55"])
    r4b["sampling_stratum"] = "RELEVANCE_abstain_incorrect"
    r2 = _pick_stratified(rel_callany_correct, 2, rng)
    r2["sampling_stratum"] = "RELEVANCE_call_any_correct"
    r2b = _pick_stratified(rel_callany_incorrect, 2, rng)
    r2b["sampling_stratum"] = "RELEVANCE_call_any_incorrect"
    r3 = _pick_stratified(
        rel_incomplete, 3, rng,
        forced_ids=["live_irrelevance_368-81-29", "live_irrelevance_386-81-47"],
    )
    r3["sampling_stratum"] = "RELEVANCE_output_incomplete"
    parts.extend([r4, r4b, r2, r2b, r3])

    sample = pd.concat(parts, ignore_index=True)
    sample = sample.sort_values(["evaluation_type", "sampling_stratum", "id"]).reset_index(drop=True)
    sample.insert(0, "sample_order", np.arange(1, len(sample) + 1))
    assert len(sample) == 100, len(sample)
    assert sample["id"].is_unique
    assert (sample["evaluation_type"] == "AST").sum() == 85
    assert (sample["evaluation_type"] == "RELEVANCE").sum() == 15

    priority_ids = [
        "simple_363",
        "live_multiple_1014-243-0",
        "live_irrelevance_67-2-55",
        "live_irrelevance_368-81-29",
        "live_irrelevance_386-81-47",
    ]
    sample["priority_case"] = sample["id"].isin(priority_ids)
    sample["audit_issue_hint"] = sample["id"].map(PRIORITY_HINTS).fillna("")

    # Evidence columns for human review (full raw evidence, no truncation)
    evidence_cols = [
        "sample_order", "id", "sampling_stratum", "priority_case", "audit_issue_hint",
        "evaluation_type", "benchmark_category", "category_short", "task_type",
        "label_status", "label_method", "label_name_ok", "label_args_ok",
        "label_correct", "loss", "loss_name_only", "label_reason", "ast_error_type", "ast_errors_json",
        "question_json", "tools_json", "ground_truth_json",
        "raw_response", "parsed_calls_json",
        "num_available_tools", "num_pred_calls", "syntax_valid", "tool_call_attempted",
        "malformed_tool_blocks", "parse_complete", "hit_max_tokens",
        "mean_log_prob", "min_token_prob", "mean_entropy", "max_entropy", "mean_margin",
        "name_in_schema_frac", "required_coverage", "unknown_param_frac", "arg_grounding_frac",
        "schema_complexity", "argument_count_ratio", "query_tool_cosine",
    ]
    out = sample[evidence_cols].copy()
    for col in HUMAN_COLUMNS:
        out[col] = ""
    out = out[evidence_cols + HUMAN_COLUMNS]

    out_path = output_path or (PROCESSED_DIR / "manual_label_audit_100.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False, encoding="utf-8")

    # Verify empty human columns on round-trip with keep_default_na=False
    check = pd.read_csv(out_path, keep_default_na=False, low_memory=False)
    for col in HUMAN_COLUMNS:
        assert (check[col].astype(str).str.strip() == "").all(), f"Human column {col} not empty"

    stratum_counts = out["sampling_stratum"].value_counts().sort_index().to_dict()
    eval_counts = out["evaluation_type"].value_counts().to_dict()
    manifest = {
        "random_state": RANDOM_STATE,
        "n_rows": int(len(out)),
        "evaluation_type_counts": {str(k): int(v) for k, v in eval_counts.items()},
        "stratum_counts": {str(k): int(v) for k, v in stratum_counts.items()},
        "forced_priority_ids": priority_ids,
        "forced_priority_present": [pid for pid in priority_ids if pid in set(out["id"])],
        "human_review_columns": HUMAN_COLUMNS,
        "human_columns_all_empty": True,
        "sample_sha256": sha256_file(out_path),
        "sampling_method": (
            "Deterministic stratified sampling with numpy.random.default_rng(42); within each stratum, "
            "rows are sorted by id and selected without replacement; category allocation is proportional "
            "using the largest-remainder method; forced priority rows are selected first and count toward "
            "their stratum quota. 85 AST (35 official correct, 38 official incorrect, 12 integrity-guard) + "
            "15 relevance (4 abstain correct, 4 abstain incorrect, 2 call_any correct, 2 call_any incorrect, "
            "3 incomplete)."
        ),
        "caveat": "This is a deterministic sample; estimates of label error rates have wide confidence intervals (n=100) and must not be extrapolated as official BFCL error rates.",
    }
    if write_auxiliary:
        (INTERIM_DIR / "manual_sampling_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        _write_guide(out, manifest, rng_used=True)
    return manifest


def _write_guide(sample: pd.DataFrame, manifest: Dict[str, Any], rng_used: bool = True) -> None:
    lines = [
        "# Manual Audit Guide — 100-Record Label Quality Sample",
        "",
        "File to complete: `data/processed/manual_label_audit_100.csv`",
        "",
        "**Do not edit original raw data, do not overwrite the dataset, and do not invent labels.** Fill only the human-review columns in the sample CSV. If a row cannot be adjudicated, record `unverifiable`/`needs_senior_review` with notes rather than guessing.",
        "",
        "## 1. Sample design (fixed, reproducible)",
        "",
        f"- Total records: **100** (random seed `{manifest['random_state']}`, `numpy.random.default_rng(42)`).",
        "- Prioritisation: **85 AST** rows and **15 relevance** rows (smaller relevance representation for secondary coverage).",
        "- Stratification: within each stratum rows are sorted by `id`; categories are allocated proportionally (largest-remainder) and sampled without replacement; known critical cases are forced first and count toward their stratum quota.",
        "",
        "| Stratum | Pool size | Sampled |",
        "|---|---:|---:|",
        "| AST official label — correct | 1,838 | 35 |",
        "| AST official label — incorrect | 612 | 38 |",
        "| AST output-integrity guard — partial parsed calls pass official checker | 15 | 4 |",
        "| AST output-integrity guard — other | 35 | 8 |",
        "| Relevance abstain — correct | 705 | 4 |",
        "| Relevance abstain — incorrect | 370 | 4 |",
        "| Relevance live_relevance (call_any) — correct | 15 | 2 |",
        "| Relevance live_relevance (call_any) — incorrect | 2 | 2 |",
        "| Relevance output incomplete (missing label) | 43 | 3 |",
        "",
        f"Deterministic realisation: `{manifest['stratum_counts']}`.",
        "",
        "Forced priority cases (all present in sample):",
        "",
        "| ID | Why forced |",
        "|---|---|",
    ]
    for pid in manifest["forced_priority_ids"]:
        lines.append(f"| `{pid}` | {PRIORITY_HINTS.get(pid, '')} |")
    lines += [
        "",
        f"Sample SHA-256 at generation: `{manifest['sample_sha256']}`. Reproduce with `py -3.13 src/manual_sampling.py` (deterministic; rerunning yields the same selected IDs and hash provided upstream data is unchanged).",
        "",
        "## 2. Review workflow (per row)",
        "",
        "1. Read the `sampling_stratum`, `priority_case`, and `audit_issue_hint` columns first; for forced priority rows, read the known issue hint and resolve it explicitly in notes.",
        "2. Read `question_json` (user turn) and `tools_json` (offered tools with schemas). Judge whether the user request is understandable and the offered tools are sufficient/valid: fill `question_understandable_complete` and `tools_sufficient_valid_schema` (`yes` / `no` / `unsure`).",
        "3. Read `raw_response` completely. Check whether generation was truncated, malformed, or continued with a hallucinated role turn (e.g. `<|im_start|>user`): fill `response_truncated_or_malformed` (`yes`/`no`/`unsure`).",
        "4. Compare `parsed_calls_json` against the tool blocks actually present in `raw_response`. Confirm whether the parser extracted exactly the intended calls/arguments (watch for fenced illustrative JSON outside `<tool_call>` tags, `parameters` alias, empty arguments `{}`): fill `parsed_calls_correct` (`yes`/`no`/`unsure`).",
        "5. Determine the correct label using the evaluation-specific protocol below (Section 3). Record whether the current label is verified (`current_label_verified`: `yes`/`no`/`unverifiable`/`not_applicable`), the recommended label (`recommended_label_correct`: `1`/`0`/`leave_missing`) and `recommended_loss` (`1-recommended_label_correct`, or `leave_missing` when label is unverifiable/pending).",
        "6. If you disagree, choose an `error_category` (Section 4), quote the exact evidence in `evidence_for_correction`, set `requires_senior_adjudication` (`yes` if ambiguous or high-impact), and rate your confidence (1=very low, 5=very high).",
        "7. Fill `reviewer_id`, `review_date` (ISO `YYYY-MM-DD`), `review_status` (`complete` / `needs_discussion` / `blocked`), and `reviewer_notes`. Do not modify any other column in the CSV.",
        "",
        "## 3. Evaluation-specific label protocol",
        "",
        "### 3.1 AST records (85 rows)",
        "",
        "The supplied dataset labels AST rows with the **official BFCL V3 AST checker** (`ast_checker(func_description, model_output, possible_answer, language, test_category, model_name)`), where:",
        "- `func_description` = `tools_json` (offered tool schema);",
        "- `model_output` = parsed calls converted to `[{\"<call_name>\": {<arguments>}}]`;",
        "- `possible_answer` = `ground_truth_json`;",
        "- `language` = Java for `java`, JavaScript for `javascript`, Python otherwise;",
        "- `test_category` = `category_short`; `model_name` = `Qwen/Qwen2.5-3B-Instruct`.",
        "",
        "An AST call is **correct** (`label_correct=1`, `loss=0`) only if the official checker returns valid: function name matches the offered tool, all required parameters are present, no unexpected parameters, argument types and values match the ground-truth possibilities, and the number of calls matches (simple vs multiple vs parallel; parallel requires distinct calls).**Special cases to examine carefully:**",
        "- **Official incorrect vs correct:** verify the specific reason in `label_reason`/`ast_error_type` and the raw call. If the ground-truth key and schema function name differ (e.g. `find_closest` vs `restaurant_search.find_closest`), note it; do not guess without senior review.",
        "- **Integrity-guard rows (`label_status=ast_output_integrity_failure`, `parse_complete=0`):** the current label is loss=1 because of a research output-integrity guard (malformed/truncated/unclosed/non-call block), not necessarily an official AST checker failure. Record whether raw output is genuinely malformed/truncated; note if the partial parsed calls would pass the checker (`tools_json` + `raw_response` evidence). State in notes whether you believe the guard is appropriate; do not silently flip the label.",
        "- **Syntax-invalid rows** (`syntax_valid=0`, no decoded call) are within the official AST pool; verify absence of a usable call block and mark label correct=0 unless a valid call was missed by the parser (then error_category=`parser_missed_call`).",
        "- **Java/JavaScript rows:** verify language-specific type conversion (e.g. dict/float/list/string conversions documented in BFCL checker) before disagreeing.",
        "- **Empty arguments `{}`:** legitimate if the function takes no required parameters; verify the schema.",
        "",
        "### 3.2 Relevance records (15 rows)",
        "",
        "The supplied dataset **does not use an official semantic relevance checker**. It uses the documented research presence rule (`bfcl_v3_compatible_relevance_presence_rule`):",
        "- For `task_type == abstain` (`irrelevance` / `live_irrelevance`): `label_correct = 1` iff `num_pred_calls == 0` (no decoded function call); otherwise 0.",
        "- For `task_type == call_any` (`live_relevance`): `label_correct = 1` iff `num_pred_calls > 0` (at least one decoded function call); otherwise 0.",
        "",
        "For these rows verify (a) whether the parser found calls consistent with the raw response and the `<tool_call>` tag rule, and (b) whether the presence rule was applied correctly. **Do not judge semantic tool appropriateness** for this dataset's relevance label; if you believe the presence rule itself is the wrong evaluation for a case (e.g. fenced illustrative JSON without any `<tool_call>` tag; or truncated output), flag it as `label_definition_issue` / `parser_false_call` and escalate rather than silently redefining the label.",
        "",
        "- **`relevance_output_incomplete` rows (3 sampled):** `label_correct`/`loss` are intentionally missing because the output could not be decoded safely. Do not treat missing as correct or incorrect. Record `current_label_verified=not_applicable`, assess raw completeness/truncation, and recommend `leave_missing` unless a documented policy justifies a label (then explain).",
        "- **`live_irrelevance_67-2-55` special case:** raw response contains only a fenced JSON example with no `<tool_call>` tag; the parser extracted a call. Decide whether this is a false call (`parser_false_call` / potential label correction) and document the evidence.",
        "",
        "### 3.3 Not in this sample",
        "",
        "EXECUTION (240 rows) and SQL (100 rows) have **pending evaluators and no labels**; they are excluded from the AST/relevance manual sample. Do not fabricate labels for them.",
        "",
        "## 4. Error categories (use exactly one per disagreed row)",
        "",
        "`name_error`, `argument_key_error`, `argument_value_error`, `argument_type_error`, `call_count_error`, `wrong_call`, `malformed_json`, `truncated_generation`, `incomplete_generation`, `fenced_json_false_call`, `parser_missed_call`, `parser_alias_or_leniency`, `label_definition_issue`, `pending_evaluator`, `other`.",
        "",
        "## 5. Column dictionary — human-filled columns (all initially blank)",
        "",
        "| Column | Allowed values / format | Meaning |",
        "|---|---|---|",
        "| `reviewer_id` | free text initials/name | Who reviewed |",
        "| `review_date` | `YYYY-MM-DD` | Review date |",
        "| `review_status` | `complete` / `needs_discussion` / `blocked` | Row review state |",
        "| `question_understandable_complete` | `yes` / `no` / `unsure` | User request is clear and self-contained with provided context |",
        "| `tools_sufficient_valid_schema` | `yes` / `no` / `unsure` | Offered tools cover the request and schemas are valid |",
        "| `response_truncated_or_malformed` | `yes` / `no` / `unsure` | Raw generation is truncated, unclosed, malformed, or hallucinated continuation |",
        "| `parsed_calls_correct` | `yes` / `no` / `unsure` | `parsed_calls_json` faithfully reflects intended tool-call blocks in `raw_response` |",
        "| `current_label_verified` | `yes` / `no` / `unverifiable` / `not_applicable` | Does current `label_correct`/`loss` match your independent judgment? (`not_applicable` if missing/pending) |",
        "| `recommended_label_correct` | `1` / `0` / `leave_missing` | Your recommended label (or leave missing for incomplete/pending) |",
        "| `recommended_loss` | `1` / `0` / `leave_missing` | 1 − recommended_label_correct; blank/leave_missing if unverifiable |",
        "| `error_category` | controlled list from Section 4 | Primary disagreement category |",
        "| `confidence_1_to_5` | 1–5 integer | Reviewer confidence |",
        "| `requires_senior_adjudication` | `yes` / `no` | Escalate ambiguous/high-impact disagreements |",
        "| `reviewer_notes` | free text | Reasoning, edge cases, assumptions |",
        "| `evidence_for_correction` | free text quote | Exact quote/field supporting any recommended change |",
        "",
        "## 6. Quality control and escalation",
        "",
        "- **Never edit raw files** under `data/raw/`. Corrections are written only in the human columns of the sample or in a new versioned correction file agreed with the project owner.",
        "- **Missing labels** (`label_correct`/`loss` NaN for 43 relevance incomplete and pending EXECUTION/SQL) are not correct and not incorrect; they remain missing unless an evaluator produces a label. Do not fill them with 0/1 by assumption.",
        "- **Two-reviewer check:** have a second reviewer independently review at least the 5 forced priority rows plus all rows with `priority_case=True` and any row where `requires_senior_adjudication=yes`; compare and resolve disagreements via senior adjudication, documented in `reviewer_notes`.",
        "- **Escalate** whenever (a) official checker result is disputed, (b) parser behavior looks inconsistent, (c) label definition itself appears wrong, or (d) evidence is incomplete.",
        "- **Stop rule:** if >15 of the first 50 rows have disagreements or ambiguous evidence, stop and review the labeling protocol with the project owner before proceeding.",
        "",
        "## 7. Sampling and completion checklist",
        "",
        "- [ ] Confirm 100 rows and blank human columns before starting (`data/processed/manual_label_audit_100.csv`).",
        "- [ ] Review all 100 rows; fill every human column for completed rows; record `review_status` honestly.",
        "- [ ] Re-verify the 5 priority rows with a second reviewer.",
        "- [ ] Summarise counts: verified yes/no/unverifiable by stratum, disagreement categories, agreement rate with 95% Wilson CI (n=100 → max ±~10%).",
        "- [ ] Do not report sample agreement as 'all labels correct'; report exact counts and sample limitations.",
        "- [ ] Return completed CSV plus a short memo listing every recommended correction with sample ID, evidence, and whether the correction is automated-safe or needs adjudication.",
        "",
        "## 8. Time estimate and scope limits",
        "",
        "Estimated effort: **8–13 hours** at 5–8 minutes per record (AST official rows) and 3–5 minutes for relevance/guard rows. This sample audits 100 of 3,975 master rows (2.5%): 85/2,500 AST rows (3.4%) and 15/1,135 relevance rows (1.3%). It cannot by itself prove all labels correct; it provides a structured, reproducible check focused on AST and known edge cases.",
        "",
    ]
    (REPORTS_DIR / "MANUAL_AUDIT_GUIDE.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    m = run()
    print(json.dumps({k: v for k, v in m.items() if k not in ("sampling_method", "caveat")}, indent=2))
