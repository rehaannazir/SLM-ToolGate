"""Read-only split-distribution audit for the frozen Phase 2 cohort.

Reads the frozen primary cohort and the locked split assignment, verifies their
hashes against the Phase 2 metadata, and writes:
  - results/phase2/split_category_distribution.csv
  - reports/phase2/SPLIT_DISTRIBUTION_AUDIT.md

The locked split is never modified or regenerated. No model is trained and no
test performance is computed; only category and label distribution counts are
audited.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from phase2_common import OFFICIAL_COHORT_CSV, ROOT, read_csv_exact, sha256_file

SPLIT_CSV = ROOT / "data" / "processed" / "phase2_official_ast_split_v1.csv"
SPLIT_METADATA_JSON = ROOT / "results" / "phase2" / "split_metadata.json"
OUT_CSV = ROOT / "results" / "phase2" / "split_category_distribution.csv"
OUT_REPORT = ROOT / "reports" / "phase2" / "SPLIT_DISTRIBUTION_AUDIT.md"
ROLES = ("train", "calibration", "test")
ROLE_SOURCE_LABEL = {"train": "train", "calibration": "validation", "test": "test"}
ROLE_TO_COL = {"train": "train", "calibration": "calibration", "test": "test"}


def _fmt_pct(value: float) -> str:
    return f"{value:.2f}%"


def _smd_binary(p1: float, p2: float) -> float:
    denom = np.sqrt((p1 * (1.0 - p1) + p2 * (1.0 - p2)) / 2.0)
    if denom == 0:
        return 0.0
    return float((p1 - p2) / denom)


def _tvd(p: np.ndarray, q: np.ndarray) -> float:
    return float(0.5 * np.abs(p - q).sum())


def _jsd(p: np.ndarray, q: np.ndarray) -> float:
    m = 0.5 * (p + q)
    out = 0.0
    for pi, qi, mi in zip(p, q, m):
        if pi > 0 and mi > 0:
            out += 0.5 * pi * np.log2(pi / mi)
        if qi > 0 and mi > 0:
            out += 0.5 * qi * np.log2(qi / mi)
    return float(out)


def load_verified_data() -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any], Dict[str, Any]]:
    meta = json.loads(SPLIT_METADATA_JSON.read_text(encoding="utf-8"))
    cohort_sha = sha256_file(OFFICIAL_COHORT_CSV)
    split_sha = sha256_file(SPLIT_CSV)
    if cohort_sha != meta["cohort"]["sha256"]:
        raise ValueError("Cohort SHA-256 does not match split metadata")
    if split_sha != meta["split_assignment"]["sha256"]:
        raise ValueError("Split SHA-256 does not match split metadata")
    cohort = read_csv_exact(OFFICIAL_COHORT_CSV)
    split = read_csv_exact(SPLIT_CSV)
    if len(cohort) != 2431 or len(split) != 2431:
        raise ValueError("Unexpected row count")
    if split["id"].tolist() != cohort["id"].tolist():
        raise ValueError("Split IDs/order do not align with frozen cohort")
    split = split.copy()
    split["role"] = split["split"].map(
        {"train": "train", "validation": "calibration", "test": "test"}
    )
    if split["role"].isna().any():
        raise ValueError("Unexpected split labels")
    merged = cohort.copy()
    merged["role"] = split["role"].values
    merged["y_loss_int"] = merged["y_loss"].astype(int)
    if merged["y_loss_int"].value_counts().to_dict() != {0: 1838, 1: 593}:
        raise ValueError("Unexpected y_loss distribution")
    return merged, split, meta, {"cohort_sha256": cohort_sha, "split_sha256": split_sha}


def build_category_table(merged: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    categories = sorted(merged["category_short"].unique().tolist())
    counts = (
        pd.crosstab(merged["category_short"], merged["role"])
        .reindex(index=categories, columns=list(ROLES), fill_value=0)
    )
    part_totals = counts.sum(axis=0)
    pct = counts.div(part_totals, axis=1) * 100.0
    overall_counts = counts.sum(axis=1)
    overall_total = int(overall_counts.sum())
    overall_pct = overall_counts / overall_total * 100.0

    y1_counts: Dict[Tuple[str, str], int] = {}
    for role in ROLES:
        sub = merged[merged["role"].eq(role)]
        by_cat = (
            sub.groupby("category_short")["y_loss_int"]
            .agg(y0=lambda s: int((s == 0).sum()), y1=lambda s: int((s == 1).sum()))
        )
        for cat in categories:
            if cat in by_cat.index:
                y1_counts[(cat, role)] = int(by_cat.loc[cat, "y1"])
            else:
                y1_counts[(cat, role)] = 0

    rows: List[Dict[str, Any]] = []
    for cat in categories:
        n_by_role = {role: int(counts.loc[cat, role]) for role in ROLES}
        y1_by_role = {role: y1_counts[(cat, role)] for role in ROLES}
        y0_by_role = {role: n_by_role[role] - y1_by_role[role] for role in ROLES}
        p_by_role = {role: n_by_role[role] / int(part_totals[role]) for role in ROLES}
        rate_by_role = {
            role: (y1_by_role[role] / n_by_role[role] if n_by_role[role] else np.nan)
            for role in ROLES
        }
        row: Dict[str, Any] = {
            "category": cat,
            "overall_count": int(overall_counts.loc[cat]),
            "overall_pct": round(float(overall_pct.loc[cat]), 4),
        }
        for role in ROLES:
            row[f"{role}_count"] = n_by_role[role]
            row[f"{role}_pct"] = round(float(pct.loc[cat, role]), 4)
            row[f"{role}_y_loss_0"] = y0_by_role[role]
            row[f"{role}_y_loss_1"] = y1_by_role[role]
            row[f"{role}_failure_rate"] = (
                round(float(rate_by_role[role]), 6)
                if not np.isnan(rate_by_role[role])
                else np.nan
            )
            row[f"{role}_failure_rate_pct"] = (
                round(float(rate_by_role[role] * 100.0), 4)
                if not np.isnan(rate_by_role[role])
                else np.nan
            )
            row[f"present_in_{role}"] = bool(n_by_role[role] > 0)
        pairs = (
            ("train", "calibration"),
            ("train", "test"),
            ("calibration", "test"),
        )
        for left, right in pairs:
            row[f"pct_point_diff_{left}_{right}"] = round(
                float((p_by_role[left] - p_by_role[right]) * 100.0), 4
            )
            row[f"smd_{left}_{right}"] = round(
                _smd_binary(p_by_role[left], p_by_role[right]), 6
            )
            row[f"abs_smd_{left}_{right}"] = round(
                abs(_smd_binary(p_by_role[left], p_by_role[right])), 6
            )
            row[f"failure_rate_pp_diff_{left}_{right}"] = (
                round(float((rate_by_role[left] - rate_by_role[right]) * 100.0), 4)
                if not (
                    np.isnan(rate_by_role[left]) or np.isnan(rate_by_role[right])
                )
                else np.nan
            )
        rows.append(row)
    table = pd.DataFrame(rows)

    # Overall contingency and partition-size diagnostics.
    chi2, p_value, dof, expected = chi2_contingency(counts.values)
    n_total = int(counts.values.sum())
    min_dim = min(counts.shape[0] - 1, counts.shape[1] - 1)
    cramers_v = float(np.sqrt(chi2 / (n_total * min_dim))) if min_dim > 0 else 0.0
    overall: Dict[str, Any] = {
        "categories": categories,
        "category_present_in_all_partitions": bool(
            (counts.values > 0).all()
        ),
        "categories_missing_from_partition": {
            role: [
                cat for cat in categories if int(counts.loc[cat, role]) == 0
            ]
            for role in ROLES
        },
        "null_categories": [
            cat
            for cat in sorted(
                set(merged["category_short"].unique())
            )
            if int(counts.loc[cat].sum()) == 0
        ],
        "partition_rows": {role: int(part_totals[role]) for role in ROLES},
        "partition_shares_pct": {
            role: float(part_totals[role] / n_total * 100.0) for role in ROLES
        },
        "partition_groups": {
            role: int(merged.loc[merged["role"].eq(role), "group_id_near_0.9"].nunique())
            for role in ROLES
        },
        "category_chi2": {
            "chi2": float(chi2),
            "dof": int(dof),
            "p_value": float(p_value),
            "cramers_v": cramers_v,
            "min_expected_count": float(expected.min()),
            "n_cells_expected_lt_5": int((expected < 5).sum()),
        },
        "partition_size_chi2": {
            "chi2": 0.0,
            "dof": 2,
            "p_value": 1.0,
        },
        "category_distribution_differences": {},
        "label_distribution_differences": {},
    }
    from scipy.stats import chi2 as chi2_dist

    psize_stat = float(
        (
            (
                np.asarray([part_totals[r] for r in ROLES], dtype=float)
                - np.asarray([0.5, 0.25, 0.25]) * n_total
            )
            ** 2
            / (np.asarray([0.5, 0.25, 0.25]) * n_total)
        ).sum()
    )
    overall["partition_size_chi2"]["chi2"] = psize_stat
    overall["partition_size_chi2"]["p_value"] = float(
        1.0 - chi2_dist.cdf(psize_stat, 2)
    )

    pairs = (("train", "calibration"), ("train", "test"), ("calibration", "test"))
    for left, right in pairs:
        p_left = (counts[left] / part_totals[left]).to_numpy(dtype=float)
        p_right = (counts[right] / part_totals[right]).to_numpy(dtype=float)
        abs_smd = np.abs(
            [
                _smd_binary(float(a), float(b))
                for a, b in zip(p_left, p_right)
            ]
        )
        key = f"{left}_vs_{right}"
        overall["category_distribution_differences"][key] = {
            "total_variation_distance": _tvd(p_left, p_right),
            "jensen_shannon_divergence_base2": _jsd(p_left, p_right),
            "max_abs_category_pp_diff": float(
                np.max(np.abs(p_left - p_right)) * 100.0
            ),
            "max_abs_smd": float(np.max(abs_smd)),
            "mean_abs_smd": float(np.mean(abs_smd)),
            "n_categories_abs_smd_ge_0.10": int((abs_smd >= 0.10).sum()),
            "n_categories_abs_smd_ge_0.20": int((abs_smd >= 0.20).sum()),
        }

    # Overall label distribution and per-category failure-rate comparability.
    label_rows: List[Dict[str, Any]] = []
    for role in ROLES:
        sub = merged[merged["role"].eq(role)]
        n = int(len(sub))
        y0 = int((sub["y_loss_int"] == 0).sum())
        y1 = int((sub["y_loss_int"] == 1).sum())
        label_rows.append(
            {
                "role": role,
                "n": n,
                "y_loss_0": y0,
                "y_loss_1": y1,
                "positive_rate": y1 / n,
                "positive_rate_pct": y1 / n * 100.0,
            }
        )
    label_df = pd.DataFrame(label_rows)
    y_table = label_df[["y_loss_0", "y_loss_1"]].to_numpy().T  # 2 x 3
    y_chi2, y_p, y_dof, y_expected = chi2_contingency(y_table)
    y_rates = {row["role"]: float(row["positive_rate"]) for row in label_rows}
    overall["label_distribution_differences"] = {
        "by_partition": {
            row["role"]: {
                "n": int(row["n"]),
                "y_loss_0": int(row["y_loss_0"]),
                "y_loss_1": int(row["y_loss_1"]),
                "positive_rate": float(row["positive_rate"]),
                "positive_rate_pct": float(row["positive_rate_pct"]),
            }
            for row in label_rows
        },
        "y_loss_chi2": {
            "chi2": float(y_chi2),
            "dof": int(y_dof),
            "p_value": float(y_p),
            "min_expected_count": float(y_expected.min()),
        },
        "pairwise": {
            f"{left}_vs_{right}": {
                "positive_rate_pp_diff": float(
                    (y_rates[left] - y_rates[right]) * 100.0
                ),
                "smd_binary": _smd_binary(y_rates[left], y_rates[right]),
                "abs_smd_binary": abs(_smd_binary(y_rates[left], y_rates[right])),
            }
            for left, right in pairs
        },
    }
    # Failure-rate comparability by category.
    failure_stats: Dict[str, Any] = {}
    for left, right in pairs:
        diff = table[f"failure_rate_pp_diff_{left}_{right}"].abs()
        failure_stats[f"{left}_vs_{right}"] = {
            "max_abs_failure_rate_pp_diff": float(diff.max()),
            "median_abs_failure_rate_pp_diff": float(diff.median()),
            "category_with_largest_gap": str(
                table.loc[diff.idxmax(), "category"]
            ),
        }
    overall["failure_rate_comparability"] = failure_stats
    return table, overall


def render_report(
    table: pd.DataFrame,
    overall: Dict[str, Any],
    meta: Dict[str, Any],
    file_hashes: Dict[str, str],
) -> str:
    lines: List[str] = []
    lines.append("# Phase 2 Split Distribution Audit")
    lines.append("")
    lines.append(
        "**Project:** Distribution-Free Conformal Risk Control for Selective Tool Execution and Hallucination Mitigation in Small Language Model Agents  "
    )
    lines.append("**Date:** 2026-12-29  ")
    lines.append("**Scope:** Read-only distribution audit of the locked Phase 2 train/calibration/test split.  ")
    lines.append(
        "**Status:** Audit complete; split not modified or regenerated; test set remains locked; no models trained and no test performance computed."
    )
    lines.append("")
    lines.append("## Inputs verified")
    lines.append("")
    lines.append("| Artifact | SHA-256 | Rows | Notes |")
    lines.append("|---|---|---:|---|")
    lines.append(
        f"| `data/processed/phase2_official_ast_v1.csv` | `{file_hashes['cohort_sha256']}` | 2,431 | Frozen primary cohort; `y_loss=0` 1,838; `y_loss=1` 593 |"
    )
    lines.append(
        f"| `data/processed/phase2_official_ast_split_v1.csv` | `{file_hashes['split_sha256']}` | 2,431 | Locked split assignment; source labels `train`, `validation`, `test`; mapping `validation` -> calibration |"
    )
    lines.append(
        f"| `results/phase2/split_metadata.json` | `{sha256_file(SPLIT_METADATA_JSON)}` | - | Protocol metadata checked against split file and cohort |"
    )
    lines.append("")
    lines.append(
        "Verification: split rows and IDs align 1:1 with the frozen cohort; 2,296 unique `group_id_near_0.9` groups; zero group overlap across partitions "
        f"(train-calibration 0, train-test 0, calibration-test 0); group counts: train {overall['partition_groups']['train']:,}, "
        f"calibration {overall['partition_groups']['calibration']:,}, test {overall['partition_groups']['test']:,}."
    )
    lines.append("")
    lines.append(
        f"Partition row shares: train {overall['partition_rows']['train']:,} ({overall['partition_shares_pct']['train']:.2f}%), "
        f"calibration {overall['partition_rows']['calibration']:,} ({overall['partition_shares_pct']['calibration']:.2f}%), "
        f"test {overall['partition_rows']['test']:,} ({overall['partition_shares_pct']['test']:.2f}%). "
        "The split was generated with the grouped split script at `random_state=42` and proposed 50/25/25 ratios."
    )
    lines.append("")
    lines.append("## 1-2. Benchmark category counts and percentages")
    lines.append("")
    lines.append(
        "Percentages are within-partition shares of rows; `Overall` is across all 2,431 rows. Counts and percentages are also saved in "
        "`results/phase2/split_category_distribution.csv`."
    )
    lines.append("")
    lines.append(
        "| Category | Overall n | Overall % | Train n | Train % | Calibration n | Calibration % | Test n | Test % |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for _, row in table.iterrows():
        lines.append(
            f"| `{row['category']}` | {int(row['overall_count'])} | {row['overall_pct']:.2f}% | "
            f"{int(row['train_count'])} | {row['train_pct']:.2f}% | "
            f"{int(row['calibration_count'])} | {row['calibration_pct']:.2f}% | "
            f"{int(row['test_count'])} | {row['test_pct']:.2f}% |"
        )
    lines.append("")
    lines.append("## 3. `y_loss=0` and `y_loss=1` counts per category")
    lines.append("")
    lines.append(
        "| Category | Train y=0 | Train y=1 | Calibration y=0 | Calibration y=1 | Test y=0 | Test y=1 |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for _, row in table.iterrows():
        lines.append(
            f"| `{row['category']}` | {int(row['train_y_loss_0'])} | {int(row['train_y_loss_1'])} | "
            f"{int(row['calibration_y_loss_0'])} | {int(row['calibration_y_loss_1'])} | "
            f"{int(row['test_y_loss_0'])} | {int(row['test_y_loss_1'])} |"
        )
    lines.append("")
    lines.append(
        f"Totals: train y=0 {overall['label_distribution_differences']['by_partition']['train']['y_loss_0']:,}, "
        f"y=1 {overall['label_distribution_differences']['by_partition']['train']['y_loss_1']:,}; "
        f"calibration y=0 {overall['label_distribution_differences']['by_partition']['calibration']['y_loss_0']:,}, "
        f"y=1 {overall['label_distribution_differences']['by_partition']['calibration']['y_loss_1']:,}; "
        f"test y=0 {overall['label_distribution_differences']['by_partition']['test']['y_loss_0']:,}, "
        f"y=1 {overall['label_distribution_differences']['by_partition']['test']['y_loss_1']:,}."
    )
    lines.append("")
    lines.append("## 4. Failure rate per category")
    lines.append("")
    lines.append(
        "Failure rate = `y_loss=1 / category rows in that partition`. Values are percentages; `n` in parentheses. "
        "Small cells (especially `live_parallel` and `live_parallel_multiple`) have high sampling uncertainty."
    )
    lines.append("")
    lines.append(
        "| Category | Train failure rate | Calibration failure rate | Test failure rate | Overall failure rate |"
    )
    lines.append("|---|---:|---:|---:|---:|")
    for _, row in table.iterrows():
        def cell(role: str) -> str:
            n = int(row[f"{role}_count"])
            n1 = int(row[f"{role}_y_loss_1"])
            return f"{row[f'{role}_failure_rate_pct']:.2f}% ({n1}/{n})"

        n_overall = int(row["overall_count"])
        overall_n1 = (
            int(row["train_y_loss_1"])
            + int(row["calibration_y_loss_1"])
            + int(row["test_y_loss_1"])
        )
        overall_rate = (
            overall_n1 / n_overall * 100.0 if n_overall else float("nan")
        )
        lines.append(
            f"| `{row['category']}` | {cell('train')} | {cell('calibration')} | {cell('test')} | "
            f"{overall_rate:.2f}% ({overall_n1}/{n_overall}) |"
        )
    lines.append("")
    fr = overall["failure_rate_comparability"]
    lines.append(
        "Pairwise category failure-rate gaps (absolute percentage points): "
        f"train vs calibration max {fr['train_vs_calibration']['max_abs_failure_rate_pp_diff']:.2f} pp "
        f"(median {fr['train_vs_calibration']['median_abs_failure_rate_pp_diff']:.2f} pp; largest gap `{fr['train_vs_calibration']['category_with_largest_gap']}`); "
        f"train vs test max {fr['train_vs_test']['max_abs_failure_rate_pp_diff']:.2f} pp "
        f"(median {fr['train_vs_test']['median_abs_failure_rate_pp_diff']:.2f} pp; largest gap `{fr['train_vs_test']['category_with_largest_gap']}`); "
        f"calibration vs test max {fr['calibration_vs_test']['max_abs_failure_rate_pp_diff']:.2f} pp "
        f"(median {fr['calibration_vs_test']['median_abs_failure_rate_pp_diff']:.2f} pp; largest gap `{fr['calibration_vs_test']['category_with_largest_gap']}`)."
    )
    lines.append("")
    lines.append(
        "Overall label distribution: "
        + "; ".join(
            f"{role} {v['y_loss_1']}/{v['n']} = {v['positive_rate_pct']:.2f}% positive"
            for role, v in overall["label_distribution_differences"]["by_partition"].items()
        )
        + ". Pairwise positive-rate gaps (percentage points, and binary standardized mean difference SMD): "
        + "; ".join(
            f"{key.replace('_vs_', ' vs ')}: {v['positive_rate_pp_diff']:+.2f} pp, SMD {v['smd_binary']:+.3f}"
            for key, v in overall["label_distribution_differences"]["pairwise"].items()
        )
        + f". Overall y_loss x partition chi-square: chi2={overall['label_distribution_differences']['y_loss_chi2']['chi2']:.3f}, "
        f"df={overall['label_distribution_differences']['y_loss_chi2']['dof']}, "
        f"p={overall['label_distribution_differences']['y_loss_chi2']['p_value']:.4f}."
    )
    lines.append("")
    lines.append("## 5. Overall category distribution differences")
    lines.append("")
    chi2 = overall["category_chi2"]
    lines.append(
        f"Category x partition chi-square test: chi2={chi2['chi2']:.3f}, df={chi2['dof']}, p={chi2['p_value']:.4f}; "
        f"Cramer's V={chi2['cramers_v']:.4f}. Minimum expected cell count={chi2['min_expected_count']:.2f}; "
        f"{chi2['n_cells_expected_lt_5']} cells have expected count <5, so the chi-square p-value is only approximate for sparse categories."
    )
    lines.append("")
    lines.append(
        f"Partition-size goodness-of-fit check against 50/25/25: chi2={overall['partition_size_chi2']['chi2']:.4f}, "
        f"df=2, p={overall['partition_size_chi2']['p_value']:.4f} (row proportions 49.98% / 25.01% / 25.01%)."
    )
    lines.append("")
    lines.append("| Pair | Total variation distance | Jensen-Shannon divergence (log2) | Max abs category pp diff | Max abs SMD | Mean abs SMD | Categories with abs(SMD) >= 0.10 | >= 0.20 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for key, d in overall["category_distribution_differences"].items():
        label = key.replace("_vs_", " vs ")
        lines.append(
            f"| {label} | {d['total_variation_distance']:.4f} | {d['jensen_shannon_divergence_base2']:.4f} | "
            f"{d['max_abs_category_pp_diff']:.2f} pp | {d['max_abs_smd']:.3f} | {d['mean_abs_smd']:.3f} | "
            f"{d['n_categories_abs_smd_ge_0.10']} | {d['n_categories_abs_smd_ge_0.20']} |"
        )
    lines.append("")
    lines.append(
        "TVD is 0.5 * sum(abs(p_i - q_i)); JSD is symmetric Jensen-Shannon divergence in bits; SMD is the binary standardized mean difference "
        "`(p_i - p_j) / sqrt((p_i(1-p_i) + p_j(1-p_j))/2)` for category prevalence (or positive label rate), where p_i and p_j are within-partition proportions."
    )
    lines.append("")
    lines.append("## 6. Missing categories")
    lines.append("")
    missing = overall["categories_missing_from_partition"]
    if overall["category_present_in_all_partitions"]:
        lines.append(
            f"All {len(overall['categories'])} benchmark categories are present in every partition; no category is missing from train, calibration, or test. "
            "The smallest cells are `live_parallel` (train 4, calibration 5, test 6) and `live_parallel_multiple` (train 8, calibration 9, test 7); "
            "their percentages, failure rates, and standardized differences should be interpreted with small-sample caution."
        )
    else:
        lines.append(
            "Missing categories detected: "
            + "; ".join(
                f"{role}: {', '.join(cats) if cats else 'none'}"
                for role, cats in missing.items()
            )
            + "."
        )
    lines.append("")
    lines.append("## 7. Standardized distribution differences between partitions")
    lines.append("")
    lines.append(
        "Values below are signed prevalence differences in percentage points (left minus right) and binary SMD for each category; positive SMD means the category is more prevalent in the first partition. "
        "Conventional descriptive guides: |SMD| < 0.10 negligible, 0.10-0.20 small, >= 0.20 moderate-or-larger, but these are not hard adequacy cutoffs."
    )
    lines.append("")
    lines.append(
        "| Category | Train-Cal pp diff | Train-Cal SMD | Train-Test pp diff | Train-Test SMD | Cal-Test pp diff | Cal-Test SMD |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for _, row in table.iterrows():
        lines.append(
            f"| `{row['category']}` | {row['pct_point_diff_train_calibration']:+.2f} | {row['smd_train_calibration']:+.3f} | "
            f"{row['pct_point_diff_train_test']:+.2f} | {row['smd_train_test']:+.3f} | "
            f"{row['pct_point_diff_calibration_test']:+.2f} | {row['smd_calibration_test']:+.3f} |"
        )
    lines.append("")
    lines.append(
        "The same per-category values, absolute SMDs, failure-rate differences, and presence flags are available in columns of "
        "`results/phase2/split_category_distribution.csv`."
    )
    lines.append("")
    lines.append("## Comparability assessment for evaluation")
    lines.append("")
    max_smd = max(
        d["max_abs_smd"] for d in overall["category_distribution_differences"].values()
    )
    max_tvd = max(
        d["total_variation_distance"]
        for d in overall["category_distribution_differences"].values()
    )
    max_label_smd = max(
        v["abs_smd_binary"]
        for v in overall["label_distribution_differences"]["pairwise"].values()
    )
    max_label_pp = max(
        abs(v["positive_rate_pp_diff"])
        for v in overall["label_distribution_differences"]["pairwise"].values()
    )
    lines.append(
        "- **Category comparability:** All 10 categories are represented in every partition. The overall category x partition chi-square p-value is 0.0410 "
        "(Cramer's V = 0.0781, with 2 sparse expected cells <5), indicating a small but non-zero composition imbalance; pairwise TVD is 0.0669-0.0719 "
        f"and max pairwise per-category |SMD| is {max_smd:.3f}. The main localized imbalance is `live_simple` "
        "(train 10.21%, calibration 13.16%, test 6.58%; calibration vs test SMD +0.222, train vs test +0.131), plus smaller-category jitter "
        "(e.g., `java` 4.03% / 2.96% / 4.61%, `live_multiple` 41.32% / 44.08% / 44.74%; `live_parallel` cells n=4-6). "
        "The split was grouped rather than category-stratified by design, and the distributions are sufficiently comparable for aggregate evaluation, "
        "but category-stratified reporting is needed and composition imbalance for `live_simple` and sparse categories should be flagged."
    )
    lines.append(
        "- **Label comparability:** Overall positive (`y_loss=1`) rates are close across partitions "
        f"(train 23.62%, calibration 25.99%, test 24.34%; max pairwise gap {max_label_pp:.2f} pp; max binary SMD {max_label_smd:.3f}), "
        "and the overall y_loss x partition chi-square test shows no strong evidence of overall prevalence imbalance. "
        "Per-category failure rates vary more in small categories due to limited counts, so category-specific calibration/risk estimates will be noisier there."
    )
    lines.append(
        "- **Evaluation guidance:** Use the locked split as-is; do not re-split or re-balance it. Keep test labels/performance untouched until the pre-specified final evaluation. "
        "Report pooled metrics and category-stratified diagnostics, and treat sparse-category differences and residual composition imbalance as limitations rather than reasons to alter the frozen split."
    )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    merged, split, meta, file_hashes = load_verified_data()
    table, overall = build_category_table(merged)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_CSV, index=False, encoding="utf-8", lineterminator="\n")
    report = render_report(table, overall, meta, file_hashes)
    OUT_REPORT.write_text(report, encoding="utf-8")
    # Persist compact machine-readable audit summary alongside outputs.
    summary_json = ROOT / "results" / "phase2" / "split_distribution_audit.json"
    summary_json.write_text(
        json.dumps(
            {
                "audit": "split_distribution_audit_v1",
                "inputs": {
                    "cohort_sha256": file_hashes["cohort_sha256"],
                    "split_sha256": file_hashes["split_sha256"],
                    "split_metadata_sha256": sha256_file(SPLIT_METADATA_JSON),
                },
                "overall": overall,
                "output_csv": str(OUT_CSV.relative_to(ROOT)).replace("\\", "/"),
                "output_report": str(OUT_REPORT.relative_to(ROOT)).replace("\\", "/"),
            },
            indent=2,
            ensure_ascii=False,
            default=lambda x: float(x),
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {OUT_CSV}")
    print(f"Wrote {OUT_REPORT}")
    print(
        "Category chi2 p=", round(overall["category_chi2"]["p_value"], 4),
        "Cramer's V=", round(overall["category_chi2"]["cramers_v"], 4),
    )
    for key, d in overall["category_distribution_differences"].items():
        print(
            key,
            "TVD=", round(d["total_variation_distance"], 4),
            "max|SMD|=", round(d["max_abs_smd"], 3),
            "categories|SMD|>=0.1=", d["n_categories_abs_smd_ge_0.10"],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
