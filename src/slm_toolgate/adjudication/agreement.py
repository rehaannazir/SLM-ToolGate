"""Inter-rater agreement statistics without external dependencies."""
from __future__ import annotations

from collections import Counter
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


def _label_matrix(
    label_rows: Sequence[Mapping[str, Any]],
    *,
    item_field: str = "item_id",
    reviewer_field: str = "reviewer_id",
    label_field: str = "overall_label",
) -> Tuple[List[str], List[str], Dict[str, Dict[str, str]]]:
    reviewers: List[str] = []
    items: List[str] = []
    matrix: Dict[str, Dict[str, str]] = {}
    for row in label_rows:
        item = str(row.get(item_field, "")).strip()
        reviewer = str(row.get(reviewer_field, "")).strip()
        label = str(row.get(label_field, "")).strip()
        if not item or not reviewer or not label:
            continue
        if reviewer not in reviewers:
            reviewers.append(reviewer)
        if item not in items:
            items.append(item)
        matrix.setdefault(item, {})[reviewer] = label
    return reviewers, items, matrix


def cohen_kappa(
    rater_a: Mapping[str, Optional[str]],
    rater_b: Mapping[str, Optional[str]],
    *,
    labels: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Cohen's kappa for two raters on commonly labelled items."""
    shared_items = [
        item
        for item in sorted(set(rater_a) & set(rater_b))
        if rater_a.get(item) not in (None, "") and rater_b.get(item) not in (None, "")
    ]
    n = len(shared_items)
    if n == 0:
        return {
            "n_items": 0,
            "observed_agreement": None,
            "expected_agreement": None,
            "cohen_kappa": None,
            "note": "no commonly labelled items",
        }
    pairs = [(str(rater_a[item]), str(rater_b[item])) for item in shared_items]
    categories = list(labels) if labels is not None else sorted(
        {label for pair in pairs for label in pair}
    )
    observed = sum(1 for a, b in pairs if a == b) / n
    count_a = Counter(a for a, _ in pairs)
    count_b = Counter(b for _, b in pairs)
    expected = sum(
        (count_a.get(label, 0) / n) * (count_b.get(label, 0) / n)
        for label in categories
    )
    if expected >= 1.0 - 1e-15:
        kappa: Optional[float] = 1.0 if observed >= 1.0 - 1e-15 else None
        note = (
            "perfect observed and expected agreement (kappa defined as 1.0)"
            if kappa == 1.0
            else "chance agreement is 1.0; kappa is undefined"
        )
    else:
        kappa = (observed - expected) / (1.0 - expected)
        note = ""
    return {
        "n_items": n,
        "observed_agreement": observed,
        "expected_agreement": expected,
        "cohen_kappa": kappa,
        "note": note,
    }


def percentage_agreement(pairs: Sequence[Tuple[Any, Any]]) -> Optional[float]:
    if not pairs:
        return None
    return sum(1 for left, right in pairs if left == right) / len(pairs)


def krippendorff_alpha_nominal(
    label_rows: Sequence[Mapping[str, Any]],
    *,
    item_field: str = "item_id",
    reviewer_field: str = "reviewer_id",
    label_field: str = "overall_label",
) -> Dict[str, Any]:
    """Krippendorff's alpha for nominal multi-rater labels.

    Items with fewer than two labels are excluded. Returns ``None`` for alpha
    when disagreement is undefined (all units perfectly constant with no
    variation in the coincidence matrix).
    """
    reviewers, items, matrix = _label_matrix(
        label_rows,
        item_field=item_field,
        reviewer_field=reviewer_field,
        label_field=label_field,
    )
    coincidence: Dict[str, Counter] = {}
    n_pairable = 0
    for item in items:
        values = [matrix[item][reviewer] for reviewer in reviewers if reviewer in matrix[item]]
        m = len(values)
        if m < 2:
            continue
        n_pairable += m
        for i in range(m):
            for j in range(m):
                if i == j:
                    continue
                left, right = values[i], values[j]
                coincidence.setdefault(left, Counter())[right] += 1.0 / (m - 1)
    if n_pairable < 2:
        return {
            "n_units": 0,
            "n_pairable_values": n_pairable,
            "n_categories": 0,
            "krippendorff_alpha": None,
            "note": "fewer than two pairable units",
        }
    total = sum(sum(counter.values()) for counter in coincidence.values())
    if total <= 0:
        return {
            "n_units": 0,
            "n_pairable_values": 0,
            "n_categories": 0,
            "krippendorff_alpha": None,
            "note": "empty coincidence matrix",
        }
    # Row marginals equal column marginals in a coincidence matrix; compute
    # from row sums directly.
    marginals = {
        label: sum(counter.values()) for label, counter in coincidence.items()
    }
    all_labels = set(marginals) | {
        column for counter in coincidence.values() for column in counter
    }
    for label in all_labels:
        marginals.setdefault(label, 0.0)
    observed_disagreement = (
        total - sum(counter.get(label, 0.0) for label, counter in coincidence.items())
    ) / total
    expected_disagreement = (
        total * total - sum(value * value for value in marginals.values())
    ) / (total * (total - 1.0))
    if expected_disagreement <= 1e-15:
        alpha: Optional[float] = 1.0 if observed_disagreement <= 1e-15 else None
        note = "expected disagreement is zero"
    else:
        alpha = 1.0 - observed_disagreement / expected_disagreement
        note = ""
    return {
        "n_units": len(
            [item for item in items if sum(1 for r in reviewers if r in matrix[item]) >= 2]
        ),
        "n_pairable_values": n_pairable,
        "n_categories": len(all_labels),
        "observed_disagreement": observed_disagreement,
        "expected_disagreement": expected_disagreement,
        "krippendorff_alpha": alpha,
        "note": note,
    }
