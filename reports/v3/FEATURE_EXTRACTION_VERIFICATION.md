# V3 Feature Extraction Verification (All 18 Features)

**Date:** 2026-12-30  
**Status:** all `18/18` features `COMPLETE`.  
**Canonical report:** [`COMPLETE_FEATURE_VERIFICATION.md`](COMPLETE_FEATURE_VERIFICATION.md).

The previously `PARTIAL` features `arg_grounding_frac` and `query_tool_cosine`
now use the exact definitions recovered from the original V5.2 feature
generation notebook and are verified across the frozen raw master:

- `arg_grounding_frac`: `3,175/3,175` present values exact within `1e-12`;
  `0` missing-pattern mismatches across `3,975` rows; max abs error
  `1.11e-16`.
- `query_tool_cosine`: `3,134/3,134` present values within `1e-6`; `0`
  missing-pattern mismatches; MAE `8.05e-8`; max abs error `5.30e-7`; local
  evaluation `217.569 s` with pinned offline MiniLM.
- Structural counts exact `3,975/3,975`; schema alignment exact
  `3,175/3,175`; schema complexity and argument count ratio exact
  `3,134/3,134` within `1e-12`; recorded-value identity replay `71,550` cell
  checks, `0` mismatches.

All details, formulas, and the trace-aggregate verification boundary are in
[`COMPLETE_FEATURE_VERIFICATION.md`](COMPLETE_FEATURE_VERIFICATION.md).
`FEATURE_EXTRACTION_STATUS` now reports `COMPLETE` for all 18 features, while
the all-18-`COMPLETE` fail-closed gate remains enforced and regression-tested.
