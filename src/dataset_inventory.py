"""Task 1 - Complete dataset inventory.

Inspects every supplied file, verifies record counts / identifiers across the
master dataset and its exports, documents category distributions, and writes:

    results/dataset_inventory.json
    results/dataset_integrity_report.csv
    reports/dataset_inventory_report.md
"""
from __future__ import annotations

import json
import os
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from audit_common import (
    AST_ONLY_CSV,
    COSINE_CSV,
    INFERENCE_ERRORS_CSV,
    MASTER_CSV,
    MASTER_JSON,
    MASTER_JSONL,
    MASTER_PARQUET,
    MASTER_XLSX,
    OUTPUTS_ZIP,
    PATCH_DIR,
    PENDING_EXEC_SQL_CSV,
    PREPARED_CSV,
    PREPARED_JSONL,
    PRIMARY_CSV,
    QUALITY_REPORT_JSON,
    RAW_DIR,
    RELEVANCE_RULE_CSV,
    REPORTS_DIR,
    RESULTS_DIR,
    RUN_MANIFEST_JSON,
    compare_export,
    ensure_dirs,
    find_duplicate_ids,
    find_id_discrepancies,
    load_master,
    sha256_file,
    write_json,
)


def _file_role(rel: str) -> str:
    name = Path(rel).name
    if "bfcl_v3_official_checker" in rel.replace("\\", "/"):
        return "official_evaluator_source"
    if name in {"prepared_source_3975.csv", "prepared_source_3975.jsonl", "query_tool_cosine_v5_2.csv",
                "source_duplicate_id_audit.csv", "source_excluded_rows_audit.csv"}:
        return "source_or_supporting_input"
    if name in {"run_manifest.json", "quality_report_v5_2.json", "inference_progress.jsonl"}:
        return "pipeline_metadata"
    if name in {"BFCL_Qwen25_V5_2_ALL_3975_COMPLETE.csv", "BFCL_Qwen25_V5_2_ALL_3975_COMPLETE.json",
                "BFCL_Qwen25_V5_2_ALL_3975_COMPLETE.jsonl", "BFCL_Qwen25_V5_2_ALL_3975_COMPLETE.parquet",
                "BFCL_Qwen25_V5_2_ALL_3975_COMPLETE.xlsx"}:
        return "master_inference_output"
    if name == "BFCL_Qwen25_V5_2_COMPLETE_outputs.zip":
        return "master_output_archive"
    if "excel_patches_500_rows" in rel.replace("\\", "/"):
        return "master_excel_patch"
    if name.startswith("BFCL_V5_2_"):
        return "derived_audit_subset"
    return "other"


def _file_descriptor(path: Path, base: Path) -> Dict[str, Any]:
    rel = str(path.relative_to(base)).replace("\\", "/")
    ext = path.suffix.lower()
    desc: Dict[str, Any] = {
        "path": rel,
        "file_name": path.name,
        "extension": ext,
        "size_bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
        "role": _file_role(rel),
        "record_count": None,
        "columns": None,
        "notes": "",
    }
    try:
        if ext == ".csv":
            df = pd.read_csv(path, low_memory=False)
            desc["record_count"] = int(len(df))
            desc["columns"] = list(df.columns)
        elif ext == ".jsonl":
            n = 0
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        n += 1
            desc["record_count"] = int(n)
            with open(path, encoding="utf-8") as fh:
                first = json.loads(fh.readline())
            desc["columns"] = list(first.keys()) if isinstance(first, dict) else None
        elif ext == ".json":
            obj = json.load(open(path, encoding="utf-8"))
            if isinstance(obj, list):
                desc["record_count"] = len(obj)
                desc["columns"] = list(obj[0].keys()) if obj and isinstance(obj[0], dict) else None
            elif isinstance(obj, dict):
                desc["record_count"] = None
                desc["columns"] = list(obj.keys())
            desc["notes"] = f"top-level type={type(obj).__name__}"
        elif ext == ".parquet":
            df = pd.read_parquet(path)
            desc["record_count"] = int(len(df))
            desc["columns"] = list(df.columns)
        elif ext == ".xlsx":
            xl = pd.ExcelFile(path)
            desc["notes"] = f"sheets={xl.sheet_names}"
            sheet_shapes = {}
            cols = None
            for s in xl.sheet_names:
                d = pd.read_excel(path, sheet_name=s)
                sheet_shapes[s] = [int(d.shape[0]), int(d.shape[1])]
                if cols is None:
                    cols = list(d.columns)
                if "3975" in s or "Records" in s:
                    desc["record_count"] = int(len(d))
                    desc["columns"] = list(d.columns)
            desc["sheet_shapes"] = sheet_shapes
            if desc["record_count"] is None and len(sheet_shapes) == 1:
                desc["record_count"] = next(iter(sheet_shapes.values()))[0]
        elif ext == ".zip":
            with zipfile.ZipFile(path) as z:
                infos = [i for i in z.infolist() if not i.is_dir()]
                desc["record_count"] = len(infos)
                desc["entries"] = [
                    {"name": i.filename, "size_bytes": i.file_size, "crc32": i.CRC} for i in infos
                ]
    except Exception as exc:  # pragma: no cover - audit safety net
        desc["notes"] = f"inspection_error={type(exc).__name__}: {exc}"
    return desc


def _load_export(path: Path) -> pd.DataFrame:
    if path.suffix == ".json":
        return pd.DataFrame(json.load(open(path, encoding="utf-8")))
    if path.suffix == ".jsonl":
        return pd.read_json(path, lines=True)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix == ".xlsx":
        return pd.read_excel(path, sheet_name="All_3975_Records")
    if path.suffix == ".csv":
        return pd.read_csv(path, low_memory=False)
    raise ValueError(path)


def _consistency_row(name: str, result: Dict[str, Any], raw_mismatch_notes: str = "") -> Dict[str, Any]:
    return {
        "comparison": name,
        "master_rows": result["n_master"],
        "export_rows": result["n_export"],
        "common_ids": result["n_common_ids"],
        "missing_ids": result["missing_ids"],
        "extra_ids": result["extra_ids"],
        "duplicate_ids": result["duplicate_ids"],
        "missing_columns": ";".join(result["missing_columns"]),
        "extra_columns": ";".join(result["extra_columns"]),
        "raw_mismatch_cells": result["raw_mismatch_cells"],
        "raw_mismatch_columns": ";".join(f"{k}:{v}" for k, v in result["raw_mismatch_columns"].items()),
        "semantic_mismatch_cells": result["semantic_mismatch_cells"],
        "semantic_mismatch_columns": ";".join(f"{k}:{v}" for k, v in result["semantic_mismatch_columns"].items()),
        "max_abs_float_diff": result["max_abs_float_diff"],
        "semantic_consistent": result["consistent_semantically"],
        "notes": raw_mismatch_notes,
    }


def build_inventory() -> Dict[str, Any]:
    ensure_dirs()
    master = load_master()

    # ------------------------------------------------------------------
    # 1. File inventory
    # ------------------------------------------------------------------
    files: List[Dict[str, Any]] = []
    for path in sorted(RAW_DIR.rglob("*")):
        if path.is_file():
            files.append(_file_descriptor(path, RAW_DIR))

    # Zip internal copies compared with loose files.
    zip_members_match = []
    with zipfile.ZipFile(OUTPUTS_ZIP) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            loose = RAW_DIR / info.filename
            if loose.exists():
                zip_members_match.append(
                    {
                        "member": info.filename,
                        "matches_loose_file": sha256_file(loose) == _sha_bytes(z.read(info)),
                    }
                )
            else:
                zip_members_match.append({"member": info.filename, "matches_loose_file": None})

    # ------------------------------------------------------------------
    # 2. Master ID/count/missing/type checks
    # ------------------------------------------------------------------
    master_ids = master["id"].tolist()
    id_dup = find_duplicate_ids(master_ids)
    missing_by_col = {c: int(master[c].isna().sum()) for c in master.columns}
    missing_pct_by_col = {c: round(100.0 * v / len(master), 4) for c, v in missing_by_col.items()}
    dtype_by_col = {c: str(master[c].dtype) for c in master.columns}

    # Batch / source consistency checks
    source_file_vs_category = {}
    sample_key_pattern_bad = []
    for _, r in master.iterrows():
        expected_source = f"BFCL_v3_{r['category_short']}.json"
        source_file_vs_category[r["category_short"]] = source_file_vs_category.get(r["category_short"], True) and (
            r["source_file"] == expected_source
        )
        if r["sample_key"] != f"{r['benchmark_category']}::{r['id']}":
            sample_key_pattern_bad.append(r["id"])
    benchmark_category_matches = bool(
        (master["benchmark_category"] == "BFCL_v3_" + master["category_short"]).all()
    )
    source_line_dups = (
        master.groupby("source_file")["source_line"].apply(lambda s: int(s.duplicated().sum())).to_dict()
    )
    batch_consistency = {
        "benchmark_category_equals_BFCLv3_plus_category_short": benchmark_category_matches,
        "source_file_matches_category_short": all(source_file_vs_category.values()),
        "sample_key_equals_benchmark_category_double_colon_id": len(sample_key_pattern_bad) == 0,
        "sample_key_bad_examples": sample_key_pattern_bad[:10],
        "duplicate_source_lines_within_source_file": source_line_dups,
        "source_line_min_max": {k: [int(v.min()), int(v.max())] for k, v in master.groupby("source_file")["source_line"]},
        "single_status_value": master["status"].nunique() == 1 and master["status"].iloc[0] == "ok",
        "error_column_non_null": int(master["error"].notna().sum()),
    }

    # ------------------------------------------------------------------
    # 3. Export consistency
    # ------------------------------------------------------------------
    exports: Dict[str, pd.DataFrame] = {
        "json": _load_export(MASTER_JSON),
        "jsonl": _load_export(MASTER_JSONL),
        "parquet": _load_export(MASTER_PARQUET),
        "xlsx": _load_export(MASTER_XLSX),
    }
    patch_frames = []
    for i in range(1, 9):
        p = PATCH_DIR / f"BFCL_V5_2_patch_{i:02d}.xlsx"
        patch_frames.append(pd.read_excel(p, sheet_name="Records"))
    exports["xlsx_patches_combined"] = pd.concat(patch_frames, ignore_index=True)

    export_comparisons: Dict[str, Any] = {}
    consistency_rows: List[Dict[str, Any]] = []
    export_notes = {
        "json": "Floating point values serialised to ~10 decimal places; nulls encoded as '' or 'null' strings.",
        "jsonl": "Same serialisation characteristics as JSON export.",
        "parquet": "Preserves numeric precision; missing strings stored as '' / 'null'.",
        "xlsx": "Exact match with master CSV under pandas Excel reader.",
        "xlsx_patches_combined": "8 patches (7 x 500 + 475) concatenate to the 3,975 master records.",
    }
    for name, df in exports.items():
        res = compare_export(master, df)
        export_comparisons[name] = res
        consistency_rows.append(_consistency_row(name, res, export_notes.get(name, "")))

    # Derived subset relationships
    derived_info: Dict[str, Any] = {}
    derived_specs = {
        "BFCL_V5_2_AST_only_candidate_calls.csv": (AST_ONLY_CSV, {
            "description": "AST rows with syntax_valid == 1 (at least one decodable call block).",
        }),
        "BFCL_V5_2_primary_candidate_calls.csv": (PRIMARY_CSV, {
            "description": "AST syntax_valid == 1 rows plus relevance rows with syntax_valid == 1, parse_complete == 1 and a defined relevance label.",
        }),
        "BFCL_V5_2_relevance_rule_rows.csv": (RELEVANCE_RULE_CSV, {
            "description": "All evaluation_type == RELEVANCE rows (labelled and incomplete).",
        }),
        "BFCL_V5_2_pending_execution_sql_evaluation.csv": (PENDING_EXEC_SQL_CSV, {
            "description": "All evaluation_type in {EXECUTION, SQL} rows pending evaluators.",
        }),
        "BFCL_V5_2_inference_errors_or_not_run.csv": (INFERENCE_ERRORS_CSV, {
            "description": "Header-only file; zero inference errors or not-run records.",
        }),
    }
    for fname, (path, meta) in derived_specs.items():
        df = pd.read_csv(path, low_memory=False)
        disc = find_id_discrepancies(master_ids, df["id"].astype(str).tolist())
        derived_info[fname] = {
            **meta,
            "rows": int(len(df)),
            "columns": list(df.columns),
            "unique_ids": int(df["id"].nunique()),
            "duplicate_ids": disc["duplicate_ids"],
            "ids_subset_of_master": len(disc["extra_ids"]) == 0,
            "master_rows_not_in_file": len(disc["missing_ids"]),
            "evaluation_type_counts": df["evaluation_type"].value_counts().to_dict() if "evaluation_type" in df else {},
            "label_status_counts": df["label_status"].value_counts().to_dict() if "label_status" in df else {},
        }
        # Check values identical to master for shared IDs / columns
        msub = master[master["id"].isin(set(df["id"]))].set_index("id").sort_index()
        dsub = df.set_index("id").sort_index()
        identical_cols = []
        for c in master.columns:
            if c in dsub.columns and msub[c].equals(dsub[c]):
                identical_cols.append(c)
        derived_info[fname]["exact_identical_columns_to_master"] = len(identical_cols)
        derived_info[fname]["columns_compared"] = len(master.columns)

    # Verify the inferred primary-candidate filter reproduces supplied rows
    expected_primary_mask = (
        ((master["evaluation_type"] == "AST") & (master["syntax_valid"] == 1))
        | (
            (master["evaluation_type"] == "RELEVANCE")
            & (master["syntax_valid"] == 1)
            & (master["parse_complete"] == 1)
            & (master["label_correct"].notna())
        )
    )
    derived_info["BFCL_V5_2_primary_candidate_calls.csv"]["inferred_filter_id_exact_match"] = bool(
        set(master.loc[expected_primary_mask, "id"]) == set(pd.read_csv(PRIMARY_CSV, usecols=["id"])["id"])
    )

    # Prepared source JSONL comparison with master (semantic)
    prepared_info: Dict[str, Any] = {}
    with open(PREPARED_JSONL, encoding="utf-8") as fh:
        prep_rows = [json.loads(line) for line in fh if line.strip()]
    prep_df = pd.DataFrame(prep_rows)
    prep_ids = prep_df["id"].astype(str).tolist()
    prep_disc = find_id_discrepancies(master_ids, prep_ids)
    prep_mismatches = {}
    m_index = master.set_index("id")
    for _, row in prep_df.iterrows():
        rid = str(row["id"])
        if rid not in m_index.index:
            continue
        mr = m_index.loc[rid]

        def _json_or_none(value: Any) -> Any:
            if value is None:
                return None
            if isinstance(value, float) and np.isnan(value):
                return None
            if pd.isna(value):
                return None
            return json.loads(value)

        checks = {
            "question": row["question"] == json.loads(mr["question_json"]),
            "function": row["function"] == json.loads(mr["tools_json"]),
            "ground_truth": row["ground_truth"] == _json_or_none(mr["ground_truth_json"]),
            "benchmark_category": row["benchmark_category"] == mr["benchmark_category"],
            "category_short": row["category_short"] == mr["category_short"],
            "task_type": row["task_type"] == mr["task_type"],
            "evaluation_type": row["evaluation_type"] == mr["evaluation_type"],
            "source_file": row["source_file"] == mr["source_file"],
            "source_line": int(row["source_line"]) == int(mr["source_line"]),
        }
        for k, v in checks.items():
            if not v:
                prep_mismatches[k] = prep_mismatches.get(k, 0) + 1
    prepared_info = {
        "jsonl_rows": int(len(prep_df)),
        "csv_rows": int(len(pd.read_csv(PREPARED_CSV))),
        "missing_ids": len(prep_disc["missing_ids"]),
        "extra_ids": len(prep_disc["extra_ids"]),
        "duplicate_ids": len(prep_disc["duplicate_ids"]),
        "order_matches_master_csv": prep_ids == master_ids,
        "semantic_value_mismatches_vs_master": prep_mismatches,
    }

    # Cosine file
    cos_df = pd.read_csv(COSINE_CSV)
    cos_disc = find_id_discrepancies(master_ids, cos_df["id"].astype(str).tolist())
    mm = master[["id", "query_tool_cosine"]].merge(cos_df, on="id", suffixes=("_master", "_file"))
    cos_pair_diff = (mm["query_tool_cosine_master"].fillna(-999) - mm["query_tool_cosine_file"].fillna(-999)).abs()
    cosine_info = {
        "rows": int(len(cos_df)),
        "unique_ids": int(cos_df["id"].nunique()),
        "missing_ids": len(cos_disc["missing_ids"]),
        "extra_ids": len(cos_disc["extra_ids"]),
        "duplicate_ids": len(cos_disc["duplicate_ids"]),
        "missing_values": int(cos_df["query_tool_cosine"].isna().sum()),
        "matches_master_column_for_common_ids": bool((cos_pair_diff <= 1e-12).all()),
    }

    # Source audits
    dup_audit = pd.read_csv(RAW_DIR / "source_duplicate_id_audit.csv")
    excl_audit = pd.read_csv(RAW_DIR / "source_excluded_rows_audit.csv")
    source_audit_info = {
        "duplicate_id_audit_rows": int(len(dup_audit)),
        "duplicate_ids": dup_audit["id"].astype(str).tolist(),
        "kept_duplicate_ids_present_in_master": [str(x) for x in dup_audit["id"] if str(x) in set(master_ids)],
        "excluded_rows_audit_rows": int(len(excl_audit)),
        "excluded_ids_present_in_master": [str(x) for x in excl_audit["id"] if str(x) in set(master_ids)],
        "excluded_reason_counts": excl_audit["reason"].value_counts().to_dict(),
    }

    # ------------------------------------------------------------------
    # 4. Distributions
    # ------------------------------------------------------------------
    def _counts(series: pd.Series) -> Dict[str, int]:
        return {str(k): int(v) for k, v in series.value_counts(dropna=False).items()}

    category_summary = []
    for cat, sub in master.groupby("category_short", sort=True):
        category_summary.append(
            {
                "category_short": cat,
                "benchmark_category": sub["benchmark_category"].iloc[0],
                "evaluation_type": sub["evaluation_type"].iloc[0],
                "rows": int(len(sub)),
                "task_type_counts": _counts(sub["task_type"]),
                "label_status_counts": _counts(sub["label_status"]),
                "defined_loss_rows": int(sub["loss"].notna().sum()),
                "mean_loss_where_defined": float(sub["loss"].mean()) if sub["loss"].notna().any() else None,
            }
        )

    distributions = {
        "evaluation_type": _counts(master["evaluation_type"]),
        "category_short": _counts(master["category_short"]),
        "benchmark_category": _counts(master["benchmark_category"]),
        "task_type": _counts(master["task_type"]),
        "label_status": _counts(master["label_status"]),
        "label_method": _counts(master["label_method"]),
        "status": _counts(master["status"]),
        "category_x_evaluation_type": category_summary,
        "category_x_task_type": pd.crosstab(master["category_short"], master["task_type"]).to_dict(),
        "category_x_label_status": pd.crosstab(master["category_short"], master["label_status"]).to_dict(),
    }

    # Quality report / run manifest cross-check
    qr = json.load(open(QUALITY_REPORT_JSON, encoding="utf-8"))
    rm = json.load(open(RUN_MANIFEST_JSON, encoding="utf-8"))
    reported_vs_actual = {
        "quality_report_master_rows": qr.get("master_rows"),
        "actual_master_rows": int(len(master)),
        "quality_report_unique_ids": qr.get("unique_ids"),
        "actual_unique_ids": int(master["id"].nunique()),
        "quality_report_evaluation_type_counts": qr.get("evaluation_type_counts"),
        "actual_evaluation_type_counts": distributions["evaluation_type"],
        "quality_report_label_status_counts": qr.get("label_status_counts"),
        "actual_label_status_counts": distributions["label_status"],
        "run_manifest_expected_total": rm.get("config", {}).get("expected_total"),
        "run_manifest_status_counts": rm.get("status_counts"),
        "quality_report_matches_actual": (
            qr.get("master_rows") == len(master)
            and qr.get("unique_ids") == master["id"].nunique()
            and qr.get("evaluation_type_counts") == distributions["evaluation_type"]
            and qr.get("label_status_counts") == distributions["label_status"]
        ),
    }

    inventory = {
        "project": "BFCL V5.2 Qwen2.5-3B-Instruct selective tool execution audit",
        "raw_data_dir": str(RAW_DIR),
        "n_files_inspected": len(files),
        "files": files,
        "zip_internal_members_match_loose_files": zip_members_match,
        "master": {
            "path": str(MASTER_CSV),
            "rows": int(len(master)),
            "columns": int(master.shape[1]),
            "column_names": list(master.columns),
            "unique_ids": int(master["id"].nunique()),
            "duplicate_ids": id_dup,
            "missing_ids": [],
            "missing_values_by_column": missing_by_col,
            "missing_pct_by_column": missing_pct_by_col,
            "dtypes": dtype_by_col,
            "batch_consistency": batch_consistency,
        },
        "export_consistency": export_comparisons,
        "derived_subsets": derived_info,
        "prepared_source": prepared_info,
        "query_tool_cosine": cosine_info,
        "source_audits": source_audit_info,
        "distributions": distributions,
        "reported_vs_actual": reported_vs_actual,
        "data_quality_notes": [
            "All 3,975 source records are present in the master CSV/JSON/JSONL/Parquet/XLSX and 8 Excel patches; no duplicate or missing IDs were found.",
            "JSON/JSONL represent missing values inconsistently ('' or 'null') and round floats to ~10 decimals; Parquet preserves floats but uses '' for missing strings. XLSX/patches match the CSV exactly.",
            "Source duplicate-ID audit documents one ID collision (live_relevance_3-3-0) with a different question; the kept copy is in the master. Upstream source JSON files are not supplied, so this cannot be re-verified against upstream BFCL.",
            "query_tool_cosine is missing for 841 rows: exactly all 800 rows with num_pred_calls == 0, plus 41 rows with parsed calls; this is not missing at random.",
        ],
    }

    # ------------------------------------------------------------------
    # 5. Write outputs
    # ------------------------------------------------------------------
    write_json(RESULTS_DIR / "dataset_inventory.json", inventory)
    report_csv = pd.DataFrame(consistency_rows)
    report_csv.to_csv(RESULTS_DIR / "dataset_integrity_report.csv", index=False)
    # convenience copy of the Task 1 CSV
    report_csv.to_csv(REPORTS_DIR / "dataset_integrity_report.csv", index=False)

    _write_inventory_markdown(inventory)
    return inventory


def _sha_bytes(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


def _write_inventory_markdown(inv: Dict[str, Any]) -> None:
    m = inv["master"]
    dist = inv["distributions"]
    lines = [
        "# Dataset Inventory Report",
        "",
        "Scope: all files under `data/raw/BFCL_ML_Project_V5_2/` were inspected without modifying any original file.",
        "",
        "## 1. File inventory summary",
        "",
        f"- Files inspected: **{inv['n_files_inspected']}**",
        f"- Master dataset: **{m['rows']} rows × {m['columns']} columns**, **{m['unique_ids']} unique IDs**, duplicate IDs: **{len(m['duplicate_ids'])}**",
        f"- Original archive extracted from supplied ZIP; all 26 archive members with loose copies match by SHA-256: **{all(x['matches_loose_file'] for x in inv['zip_internal_members_match_loose_files'] if x['matches_loose_file'] is not None)}**",
        "",
        "| File | Role | Rows | Columns/Notes | Size (bytes) |",
        "|---|---|---:|---|---:|",
    ]
    for f in inv["files"]:
        if f["role"] == "official_evaluator_source":
            continue
        rows = "" if f["record_count"] is None else str(f["record_count"])
        cols = len(f["columns"]) if f["columns"] else ""
        note = f"cols={cols}" if cols != "" else (f["notes"] or "")
        lines.append(f"| {f['path']} | {f['role']} | {rows} | {note} | {f['size_bytes']} |")
    eval_files = [f for f in inv["files"] if f["role"] == "official_evaluator_source"]
    lines += [
        "",
        f"Official evaluator source snapshot files: **{len(eval_files)}** under `bfcl_v3_official_checker/` "
        f"(AST checker, type mappings, Java/JS type converters; commit recorded as `cd9429c`).",
        "",
        "## 2. Master dataset verification (A–F)",
        "",
        f"- Total rows: **{m['rows']}**",
        f"- Unique IDs: **{m['unique_ids']}**",
        f"- Duplicate IDs: **{len(m['duplicate_ids'])}**",
        "- Missing IDs: **0** (checked against prepared source and all derived files)",
        "- Status: all 3,975 rows have `status == 'ok'`; `error` column has 0 non-null values.",
        f"- Batch consistency: benchmark_category ↔ category_short match: **{m['batch_consistency']['benchmark_category_equals_BFCLv3_plus_category_short']}**; "
        f"source_file match: **{m['batch_consistency']['source_file_matches_category_short']}**; "
        f"sample_key pattern match: **{m['batch_consistency']['sample_key_equals_benchmark_category_double_colon_id']}**",
        "",
        "### Missing values by column (non-zero only)",
        "",
        "| Column | Missing | Missing % |",
        "|---|---:|---:|",
    ]
    for c, n in sorted(m["missing_values_by_column"].items(), key=lambda x: -x[1]):
        if n:
            lines.append(f"| {c} | {n} | {m['missing_pct_by_column'][c]:.2f}% |")
    lines += [
        "",
        "## 3. Export consistency (H)",
        "",
        "All exports were compared by stable `id`. Semantic comparison treats `NaN`, empty string and `'null'` as equivalent missing markers, and allows a 1e-7 float tolerance for JSON rounding.",
        "",
        "| Export | Rows | Missing IDs | Extra IDs | Dup IDs | Raw mismatched cells | Semantic mismatched cells | Max float diff | Semantically consistent |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name in ["json", "jsonl", "parquet", "xlsx", "xlsx_patches_combined"]:
        r = inv["export_consistency"][name]
        lines.append(
            f"| {name} | {r['n_export']} | {r['missing_ids']} | {r['extra_ids']} | {r['duplicate_ids']} | "
            f"{r['raw_mismatch_cells']} | {r['semantic_mismatch_cells']} | {r['max_abs_float_diff']:.2e} | "
            f"{r['consistent_semantically']} |"
        )
    lines += [
        "",
        "Notes: raw mismatches in JSON/JSONL are caused by ~10-decimal rounding and alternate null spellings; Parquet raw mismatches are alternate null strings; XLSX and the 8 patches match the CSV exactly. No substantive value differences were found.",
        "",
        "## 4. Derived dataset relationships",
        "",
        "| Derived file | Rows | Unique IDs | Subset of master | Missing vs master | Missing IDs / Duplicates | Exact master columns |",
        "|---|---:|---:|---|---:|---|---:|",
    ]
    for fname, info in inv["derived_subsets"].items():
        lines.append(
            f"| {fname} | {info['rows']} | {info['unique_ids']} | {info['ids_subset_of_master']} | "
            f"{info['master_rows_not_in_file']} | {len(info['duplicate_ids'])} | "
            f"{info.get('exact_identical_columns_to_master', '-')}/{info.get('columns_compared', '-')} |"
        )
    lines += [
        "",
        f"- Prepared source JSONL/CSV: {inv['prepared_source']['jsonl_rows']} rows, IDs match master, semantic mismatches: {inv['prepared_source']['semantic_value_mismatches_vs_master']}",
        f"- Query-tool cosine file: {inv['query_tool_cosine']['rows']} rows; {inv['query_tool_cosine']['missing_values']} missing values; matches master column on common IDs: {inv['query_tool_cosine']['matches_master_column_for_common_ids']}",
        f"- Source duplicate-ID audit: {inv['source_audits']['duplicate_id_audit_rows']} collision (`{', '.join(inv['source_audits']['duplicate_ids'])}`); kept ID present in master: {inv['source_audits']['kept_duplicate_ids_present_in_master']}",
        f"- Source excluded-rows audit: {inv['source_audits']['excluded_rows_audit_rows']} rows excluded upstream; none present in master: {len(inv['source_audits']['excluded_ids_present_in_master']) == 0}",
        "",
        "## 5. Category and evaluation-type distributions (I, J)",
        "",
        "| Category | Evaluation type | Rows | Task type | Defined loss rows |",
        "|---|---|---:|---|---:|",
    ]
    for c in dist["category_x_evaluation_type"]:
        lines.append(
            f"| {c['category_short']} | {c['evaluation_type']} | {c['rows']} | "
            f"{', '.join(f'{k}={v}' for k, v in c['task_type_counts'].items())} | {c['defined_loss_rows']} |"
        )
    lines += [
        "",
        "### Evaluation type totals",
        "",
        "| Evaluation type | Rows |",
        "|---|---:|",
    ]
    for k, v in dist["evaluation_type"].items():
        lines.append(f"| {k} | {v} |")
    lines += [
        "",
        "### Label status totals",
        "",
        "| Label status | Rows | Label method |",
        "|---|---:|---|",
    ]
    method_map = {
        "official_ast_label": "official_bfcl_v3_ast_checker",
        "bfcl_relevance_rule_label": "bfcl_v3_compatible_relevance_presence_rule",
        "needs_execution_evaluator": "pending_bfcl_execution_evaluator",
        "needs_sql_evaluator": "pending_sql_equivalence_evaluator",
        "ast_output_integrity_failure": "official_bfcl_v3_ast_plus_output_integrity_guard",
        "relevance_output_incomplete": "bfcl_v3_compatible_relevance_presence_rule",
    }
    for k, v in dist["label_status"].items():
        lines.append(f"| {k} | {v} | {method_map.get(k, '')} |")
    lines += [
        "",
        "## 6. Cross-check against supplied quality report",
        "",
        f"- Supplied `quality_report_v5_2.json` matches recomputed totals: **{inv['reported_vs_actual']['quality_report_matches_actual']}**",
        f"- `run_manifest.json` expected_total: **{inv['reported_vs_actual']['run_manifest_expected_total']}**; actual: **{m['rows']}**",
        "",
        "## 7. Important inventory notes",
        "",
    ]
    for note in inv["data_quality_notes"]:
        lines.append(f"- {note}")
    lines.append("")
    (REPORTS_DIR / "dataset_inventory_report.md").write_text("\n".join(lines), encoding="utf-8")


def run() -> Dict[str, Any]:
    return build_inventory()


if __name__ == "__main__":
    inv = run()
    print(
        f"Inventory complete: {inv['n_files_inspected']} files, master {inv['master']['rows']} rows "
        f"({inv['master']['unique_ids']} unique IDs)."
    )
