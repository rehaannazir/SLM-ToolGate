# Phase 3 Methodology Readiness and Pre-Flight Audit

**Project:** Distribution-Free Conformal Risk Control for Selective Tool Execution and Hallucination Mitigation in Small Language Model Agents  
**Date:** 2026-12-29  
**Selected model:** LightGBM Configuration C (`models/lightgbm/C_lightgbm.joblib`), frozen from Phase 2  
**Scope:** Read-only pre-flight verification, unresolved-label audit, and calibration-unit / group-exchangeability assessment before calibration and CRC implementation. No model retraining, no label changes, no split changes, and no test performance were performed.

## 1. Frozen inputs and model verification

| Check | Result |
|---|---|
| Frozen cohort SHA-256 | `8c9a838c3c285e4ce9ff858ceb1e52536a172e09a4b4cd3eb0c9c17a0fb86abd` (matches expected) |
| Locked split SHA-256 | `787086867b9ff8f9ae34cb68d6a6416472c63e5741cc48bffd3fc5a83ddd25a1` (matches expected) |
| Split metadata SHA-256 | `eda205cb7b9384a9a8f97caa5fef5dd71032a8812df2aa2d7c68f7d51a66b2e2` (matches expected) |
| Shared fold assignment SHA-256 | `9f3e5ec1a6a48f9aa359022d8aa1be8f28e9d2fc0d625f3764f82d5f035daf27` (matches expected) |
| Model exists and loads | yes; class `LGBMClassifier`; steps `preprocess, classifier` |
| Model SHA-256 | `53f178c177df94aae1e47a4bbe087394f058639d492f25e5787d8506930d88b5` (matches Phase 2 metadata; unchanged) |
| Feature configuration C exact match | yes across 18 canonical features in Phase 2 manifest, LightGBM metadata, feature list, and fitted pipeline |
| OOF training predictions | 1215 rows for config C; actual `y_loss` present and matches training labels; IDs align exactly with `train` partition; fold IDs match shared folds |
| Calibration raw predictions | 608 rows for config C; no label columns; IDs align exactly with `calibration` partition; probabilities finite in [0,1] |
| Locked-test raw predictions | 608 rows for config C; no label columns; IDs align exactly with `test` partition; probabilities finite in [0,1]; no test labels loaded |
| Phase 2 artifact snapshot | 71 pre-existing Phase 2 files hashed before calibration; CRC script re-verifies unchanged |

All pre-flight checks passed. LightGBM C was loaded read-only; it was not retrained and its hyperparameters were not modified.

## 2. Unresolved manual adjudication audit

- `data/audit/manual_label_audit_100/outputs/HUMAN_ADJUDICATION_QUEUE.csv` contains **13** records, all with blank human decision fields (human adjudication still unresolved).
- Compared all queue IDs against the frozen primary cohort IDs (2,431 rows) and locked-split IDs: **0 intersections with the primary cohort** and **0 intersections with the split**.
- `simple_363` is absent from the frozen primary cohort (present in queue only): True.
- Queue IDs checked: `simple_363`, `parallel_135`, `parallel_multiple_174`, `parallel_multiple_176`, `parallel_multiple_66`, `live_irrelevance_67-2-55`, `live_relevance_13-13-0`, `live_relevance_4-4-0`, `live_relevance_15-15-0`, `live_irrelevance_368-81-29`, `live_irrelevance_383-81-44`, `live_irrelevance_386-81-47`, `live_irrelevance_338-80-1`.
- Because none of the unresolved disputed records intersect the frozen primary cohort used by LightGBM C, Phase 3 calibration/CRC results are **not marked provisional due to unresolved labels**. No labels were modified and no pending record was silently resolved. If a future versioned adjudication changes cohort labels, the frozen cohort would need versioned validation and Phase 3 results would need regeneration.

## 3. Calibration-partition group-level exchangeability audit

- Calibration rows: **608**.
- Unique calibration groups (`group_id_near_0.9`): **573**.
- Groups with multiple observations: **32** (67 rows); maximum group size **3**.
- Group-size distribution: size 1: 541, size 2: 29, size 3: 3 (541 singleton groups).
- Groups with mixed `y_loss` labels: **5** (IDs: `near09_00160`, `near09_00285`, `near09_01279`, `near09_01500`, `near09_01534`).
- Within-group raw predicted-score range among multi-member groups: median **0.0867**, mean **0.1412**, max **0.4899**; 32/32 groups have non-zero raw score range (and 32/573 across all groups).
- Therefore **both predicted scores and loss labels vary within near-duplicate groups**. The calibration partition's rows are not independent exchangeable replicates even though groups are disjoint across partitions.

### Calibration-unit decision and finite-sample validity

- **Group-disjoint split is verified:** row-level exchangeability is *not* inferred from split disjointness (`row_level_exchangeability_established = False`).
- **Prespecified row-level CRC formula:** report `L_i(lambda) = 1[p_i <= lambda] * y_loss_i` with finite-sample correction `(1 + sum L_i(lambda)) / (n + 1) <= alpha`. Its finite-sample interpretation as a row-level guarantee explicitly requires exchangeability of the calibration rows (or a valid bound accounting for clustering). Because multi-row groups remain inside the calibration partition, row-level results are presented with that assumption stated and are not claimed as an unqualified row-level guarantee.
- **Defensible group-level alternative:** define bounded group loss `L_g(lambda) = mean_{i in g}(1[p_i <= lambda] * y_loss_i)` with each near-duplicate group as one calibration unit (`n = 573` calibration groups). This loss is in [0,1] and non-decreasing in `lambda`. Under exchangeability of whole groups, the group-unit corrected bound targets the group-uniform expected within-group executed-failure fraction. It is reported separately alongside the row-level results and changes neither the frozen split nor the prespecified row loss.
- Neither loss controls the conditional failure rate among executed calls automatically; that quantity is reported descriptively and separately from the joint execution-failure risk bound.

### Assumptions required for the CRC guarantee

1. The frozen model, fitted calibrator, threshold rule, loss definition, and alpha are fixed before using calibration data for threshold selection.
2. Calibration units are i.i.d./exchangeable with the future deployment units; for the group-level alternative this applies to whole near-duplicate groups. Distribution shift (e.g., category composition differences such as `live_simple`) may violate this.
3. Predictions are valid on future calls and ties are handled by a deterministic score threshold without rounding.
4. For the group-level loss, the estimand is the group-uniform expected within-group executed-failure fraction; it is not automatically identical to a row-weighted statement.
5. Conditional failure rate among executed calls is a separate ratio and is **not** guaranteed below alpha by the joint-loss CRC bound.

## 4. Readiness decision

**Proceed to Phase 3 calibration and CRC with explicit dual reporting (prespecified row-level CRC + group-level robustness alternative).** Calibrator fitting and selection will use only training OOF predictions/labels with grouped CV; no calibration or test labels will be used for probability calibration; no test performance will be computed; and no final locked-test evaluation will be performed in this phase.
