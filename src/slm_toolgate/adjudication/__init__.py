"""Human adjudication infrastructure for V3 Stages 6-7.

The package provides schemas, validation, template generation, label storage,
and inter-rater agreement calculation. It never fabricates reviewer labels or
changes frozen benchmark labels.
"""
from .schemas import (
    AdjudicationLabel,
    AdjudicationValidationError,
    VALID_LABELS,
    empty_template_row,
)
from .agreement import (
    cohen_kappa,
    krippendorff_alpha_nominal,
    percentage_agreement,
)
from .service import (
    AdjudicationService,
    agreement_summary,
    load_labels,
    save_labels,
    validate_label_rows,
)

__all__ = [
    "AdjudicationLabel",
    "AdjudicationService",
    "AdjudicationValidationError",
    "VALID_LABELS",
    "agreement_summary",
    "cohen_kappa",
    "empty_template_row",
    "krippendorff_alpha_nominal",
    "load_labels",
    "percentage_agreement",
    "save_labels",
    "validate_label_rows",
]
