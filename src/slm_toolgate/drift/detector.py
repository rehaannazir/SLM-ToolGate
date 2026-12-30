"""Distribution and schema-signature drift detection for SLM-ToolGate.

Drift metrics are computed on operational feature vectors and schema signatures
only. Ground-truth labels are not required and are never inferred. Thresholds
are heuristic monitoring aids, not statistical guarantees.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class DriftThresholds:
    psi_warn: float = 0.10
    psi_fail: float = 0.25
    ks_pvalue_warn: float = 0.05
    ks_stat_warn: float = 0.10
    missing_rate_delta_warn: float = 0.05
    schema_change_status: str = "WARN"


@dataclass
class FeatureBaseline:
    name: str
    reference: np.ndarray
    reference_missing_rate: float
    bins: np.ndarray
    reference_proportions: np.ndarray
    mean: Optional[float]
    std: Optional[float]


def schema_signature(tools: Any, calls: Any) -> str:
    """Stable structural signature for offered tools and named call shapes."""
    def _tool_shape(tool: Any) -> Any:
        if not isinstance(tool, Mapping):
            return str(tool)
        params = tool.get("parameters")
        props = params.get("properties") if isinstance(params, Mapping) else None
        return {
            "name": str(tool.get("name", "")),
            "required": sorted(params.get("required", []) or [])
            if isinstance(params, Mapping)
            else [],
            "properties": sorted(props.keys()) if isinstance(props, Mapping) else [],
        }

    def _call_shape(call: Any) -> Any:
        if not isinstance(call, Mapping):
            return str(call)
        return {
            "name": str(call.get("name", "")),
            "arguments_keys": sorted(call.get("arguments", {}).keys())
            if isinstance(call.get("arguments"), Mapping)
            else [],
        }

    tool_shapes = sorted(
        (_tool_shape(tool) for tool in tools),
        key=lambda item: json.dumps(item, sort_keys=True),
    ) if isinstance(tools, list) else [{"raw": str(tools)}]
    call_shapes = sorted(
        (_call_shape(call) for call in calls),
        key=lambda item: json.dumps(item, sort_keys=True),
    ) if isinstance(calls, list) else [{"raw": str(calls)}]
    payload = json.dumps(
        {"tools": tool_shapes, "calls": call_shapes}, sort_keys=True, ensure_ascii=False
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _clean(values: Iterable[Any]) -> tuple[np.ndarray, float]:
    raw = list(values)
    if not raw:
        return np.asarray([], dtype=float), 1.0
    numeric: List[float] = []
    missing = 0
    for item in raw:
        if item is None:
            missing += 1
            continue
        try:
            value = float(item)
        except (TypeError, ValueError):
            missing += 1
            continue
        if not np.isfinite(value):
            missing += 1
            continue
        numeric.append(value)
    return np.asarray(numeric, dtype=float), missing / len(raw)


def _bins_from_reference(reference: np.ndarray, n_bins: int = 10) -> np.ndarray:
    if reference.size == 0:
        return np.asarray([-np.inf, np.inf])
    quantiles = np.linspace(0.0, 1.0, max(2, n_bins) + 1)
    edges = np.unique(np.quantile(reference, quantiles))
    if edges.size == 1:
        edges = np.asarray([edges[0] - 1.0, edges[0] + 1.0])
    edges[0] = -np.inf
    edges[-1] = np.inf
    return edges


def _proportions(values: np.ndarray, bins: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return np.zeros(len(bins) - 1, dtype=float)
    counts, _ = np.histogram(values, bins=bins)
    return counts.astype(float) / values.size


def compute_psi(
    reference: Sequence[Any],
    current: Sequence[Any],
    *,
    n_bins: int = 10,
    epsilon: float = 1e-6,
) -> Dict[str, Any]:
    """Population Stability Index using reference quantile bins."""
    ref, _ = _clean(reference)
    cur, _ = _clean(current)
    if ref.size == 0 or cur.size == 0:
        return {
            "psi": None,
            "n_reference": int(ref.size),
            "n_current": int(cur.size),
            "note": "insufficient non-missing data",
        }
    bins = _bins_from_reference(ref, n_bins=n_bins)
    ref_props = np.clip(_proportions(ref, bins), epsilon, None)
    cur_props = np.clip(_proportions(cur, bins), epsilon, None)
    contributions = (cur_props - ref_props) * np.log(cur_props / ref_props)
    return {
        "psi": float(contributions.sum()),
        "n_reference": int(ref.size),
        "n_current": int(cur.size),
        "bin_contributions": [float(x) for x in contributions],
    }


def compute_ks_drift(reference: Sequence[Any], current: Sequence[Any]) -> Dict[str, Any]:
    ref, _ = _clean(reference)
    cur, _ = _clean(current)
    if ref.size == 0 or cur.size == 0:
        return {
            "ks_statistic": None,
            "ks_pvalue": None,
            "n_reference": int(ref.size),
            "n_current": int(cur.size),
            "note": "insufficient non-missing data",
        }
    try:
        from scipy.stats import ks_2samp

        result = ks_2samp(ref, cur)
        return {
            "ks_statistic": float(result.statistic),
            "ks_pvalue": float(result.pvalue),
            "n_reference": int(ref.size),
            "n_current": int(cur.size),
        }
    except Exception:
        ref_sorted = np.sort(ref)
        cur_sorted = np.sort(cur)
        grid = np.unique(np.concatenate([ref_sorted, cur_sorted]))
        cdf_ref = np.searchsorted(ref_sorted, grid, side="right") / ref.size
        cdf_cur = np.searchsorted(cur_sorted, grid, side="right") / cur.size
        statistic = float(np.max(np.abs(cdf_ref - cdf_cur)))
        return {
            "ks_statistic": statistic,
            "ks_pvalue": None,
            "n_reference": int(ref.size),
            "n_current": int(cur.size),
            "note": "scipy unavailable; p-value not computed",
        }


def evaluate_feature_drift(
    reference: Sequence[Any],
    current: Sequence[Any],
    *,
    thresholds: Optional[DriftThresholds] = None,
) -> Dict[str, Any]:
    thresholds = thresholds or DriftThresholds()
    ref_clean, ref_missing = _clean(reference)
    cur_clean, cur_missing = _clean(current)
    psi_result = compute_psi(reference, current)
    ks_result = compute_ks_drift(reference, current)
    psi = psi_result.get("psi")
    ks_stat = ks_result.get("ks_statistic")
    ks_p = ks_result.get("ks_pvalue")
    missing_delta = abs(cur_missing - ref_missing)
    reasons: List[str] = []
    status = "PASS"
    if psi is not None and psi >= thresholds.psi_fail:
        status = "FAIL"
        reasons.append(f"PSI {psi:.4f} >= {thresholds.psi_fail}")
    elif psi is not None and psi >= thresholds.psi_warn:
        status = "WARN"
        reasons.append(f"PSI {psi:.4f} >= {thresholds.psi_warn}")
    if ks_p is not None and ks_p < thresholds.ks_pvalue_warn and (
        ks_stat is not None and ks_stat >= thresholds.ks_stat_warn
    ):
        if status == "PASS":
            status = "WARN"
        reasons.append(f"KS statistic {ks_stat:.4f}, p={ks_p:.4g}")
    if missing_delta >= thresholds.missing_rate_delta_warn:
        if status == "PASS":
            status = "WARN"
        reasons.append(f"missing-rate delta {missing_delta:.4f}")
    return {
        "status": status,
        "reasons": reasons,
        "psi": psi,
        "ks_statistic": ks_stat,
        "ks_pvalue": ks_p,
        "reference_missing_rate": ref_missing,
        "current_missing_rate": cur_missing,
        "missing_rate_delta": missing_delta,
        "n_reference_non_missing": int(ref_clean.size),
        "n_current_non_missing": int(cur_clean.size),
    }


def schema_signature_drift(reference_signatures: Iterable[str], current_signatures: Iterable[str]) -> Dict[str, Any]:
    reference = {str(item) for item in reference_signatures if str(item)}
    current = {str(item) for item in current_signatures if str(item)}
    if not reference or not current:
        return {
            "status": "UNKNOWN",
            "jaccard": None,
            "new_signatures": len(current - reference),
            "note": "missing signature set",
        }
    intersection = len(reference & current)
    union = len(reference | current)
    jaccard = intersection / union if union else 1.0
    new_count = len(current - reference)
    status = "PASS" if new_count == 0 and jaccard >= 0.8 else "WARN"
    if jaccard < 0.5:
        status = "FAIL"
    return {
        "status": status,
        "jaccard": float(jaccard),
        "n_reference_signatures": len(reference),
        "n_current_signatures": len(current),
        "new_signatures": new_count,
        "new_signature_examples": sorted(current - reference)[:5],
    }


class DriftDetector:
    """Fit baseline feature/score/schema references and compare new batches."""

    def __init__(self, thresholds: Optional[DriftThresholds] = None) -> None:
        self.thresholds = thresholds or DriftThresholds()
        self._features: Dict[str, List[Any]] = {}
        self._scores: List[Any] = []
        self._signatures: List[str] = []
        self._n_baseline = 0

    def fit_baseline(
        self,
        feature_rows: Iterable[Mapping[str, Any]],
        *,
        calibrated_scores: Optional[Iterable[Any]] = None,
        schema_signatures: Optional[Iterable[str]] = None,
    ) -> "DriftDetector":
        rows = list(feature_rows)
        if not rows:
            raise ValueError("Baseline feature rows cannot be empty")
        names = sorted({str(key) for row in rows for key in row.keys()})
        self._features = {
            name: [row.get(name) for row in rows]
            for name in names
        }
        self._scores = list(calibrated_scores or [])
        self._signatures = list(schema_signatures or [])
        self._n_baseline = len(rows)
        return self

    def evaluate(
        self,
        current_feature_rows: Iterable[Mapping[str, Any]],
        *,
        current_scores: Optional[Iterable[Any]] = None,
        current_schema_signatures: Optional[Iterable[str]] = None,
    ) -> Dict[str, Any]:
        if self._n_baseline == 0:
            raise RuntimeError("DriftDetector baseline has not been fitted")
        rows = list(current_feature_rows)
        names = sorted(
            set(self._features) | {str(key) for row in rows for key in row.keys()}
        )
        feature_results: Dict[str, Any] = {}
        for name in names:
            feature_results[name] = evaluate_feature_drift(
                self._features.get(name, []),
                [row.get(name) for row in rows],
                thresholds=self.thresholds,
            )
        score_result = None
        if self._scores:
            score_result = evaluate_feature_drift(
                self._scores,
                list(current_scores or []),
                thresholds=self.thresholds,
            )
        schema_result = None
        if self._signatures:
            schema_result = schema_signature_drift(
                self._signatures, list(current_schema_signatures or [])
            )
        summary = summarize_drift(feature_results, score_result, schema_result)
        return {
            "status": summary["status"],
            "n_baseline_rows": self._n_baseline,
            "n_current_rows": len(rows),
            "features": feature_results,
            "scores": score_result,
            "schema_signature": schema_result,
            "status_counts": summary["status_counts"],
            "failed_features": summary["failed_features"],
            "warning_features": summary["warning_features"],
            "note": (
                "Drift thresholds are heuristic monitoring aids, not statistical "
                "guarantees; no ground-truth labels are used."
            ),
        }


def summarize_drift(
    feature_results: Mapping[str, Mapping[str, Any]],
    score_result: Optional[Mapping[str, Any]] = None,
    schema_result: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    statuses: Dict[str, str] = {
        name: str(result.get("status", "UNKNOWN"))
        for name, result in feature_results.items()
    }
    if score_result is not None:
        statuses["calibrated_score"] = str(score_result.get("status", "UNKNOWN"))
    if schema_result is not None:
        statuses["schema_signature"] = str(schema_result.get("status", "UNKNOWN"))
    counts: Dict[str, int] = {}
    for status in statuses.values():
        counts[status] = counts.get(status, 0) + 1
    if counts.get("FAIL", 0) > 0:
        overall = "FAIL"
    elif counts.get("WARN", 0) > 0 or counts.get("UNKNOWN", 0) > 0:
        overall = "WARN"
    else:
        overall = "PASS"
    return {
        "status": overall,
        "status_counts": counts,
        "failed_features": sorted(name for name, status in statuses.items() if status == "FAIL"),
        "warning_features": sorted(name for name, status in statuses.items() if status == "WARN"),
        "statuses": statuses,
    }
