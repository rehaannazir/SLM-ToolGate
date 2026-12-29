# AI-Assisted Label Audit Validation Report

**Validation date:** 2026-12-29  
**Validator:** `src/validate_ai_label_audit.py` (read-only source access)  
**Outcome:** `PASS — 11/11 checks passed`  
**Machine-readable result:** `results/ai_label_audit_validation.json`

## Checks

| Check | Requirement | Result |
|---|---|---|
| V01 | Original sample contains exactly 100 records | PASS |
| V02 | Original sample has 85 AST and 15 RELEVANCE records | PASS |
| V03 | Original CSV has 58 columns | PASS |
| V04 | AI-reviewed CSV contains the same 100 records in the same order | PASS |
| V05 | Every original column and cell is preserved exactly in the AI-reviewed CSV | PASS |
| V06 | Eight additional AI-review columns are present and populated | PASS |
| V07 | Original human-review fields remain blank | PASS |
| V08 | Correction register contains 9 records | PASS |
| V09 | All correction-register IDs exist in the original sample and agree with reviewed fields | PASS |
| V10 | Exactly 13 records marked `ai_requires_human_adjudication = Yes` | PASS |
| V11 | Excel workbook contains the five required sheets and consistent row/ID content | PASS |

## Preservation and SHA-256 evidence

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `data/processed/manual_label_audit_100.csv` (Phase 1 original) | 338,745 | `be0d628eff31f2fd7e8fc2aac94f9be36de4e4f3238cbaf60eb05b389b21afbe` |
| `data/audit/manual_label_audit_100/input/manual_label_audit_100.csv` (preserved input copy) | 338,745 | `be0d628eff31f2fd7e8fc2aac94f9be36de4e4f3238cbaf60eb05b389b21afbe` |
| `data/audit/manual_label_audit_100/outputs/manual_label_audit_100_AI_reviewed.csv` | 391,005 | `ecbe922873be5694ff17587258538d15da970905b04853e6000b786c0f6d7103` |
| `data/audit/manual_label_audit_100/outputs/manual_label_audit_100_AI_reviewed.xlsx` | 116,718 | `55a4490c70fbe15287776eeadeb600c6ea016cf66c7caf37c31ff5ba9748545e` |
| `data/audit/manual_label_audit_100/outputs/label_correction_register_AI.csv` | 6,588 | `714b7f52c93103deb75bfde29f39e78d9f7e54e9f440cbf44710d8e21f02c1ca` |
| `data/audit/manual_label_audit_100/outputs/HUMAN_ADJUDICATION_QUEUE.csv` | 8,929 | `aec62bc7a824588ba1695b829e77b8eb536b1158c984eb7f7e181b861cce0147` |
| `data/raw/BFCL_ML_Project_V5_2/BFCL_Qwen25_V5_2_ALL_3975_COMPLETE.csv` (canonical master, untouched) | 13,455,279 | `46d460291bf7ed0a655a535ff453d88126003ecfe25add6e6764134b96969483` |
| `data/processed/primary_ast_dataset_candidate.csv` (Phase 1 candidate, untouched) | 712,632 | `adee0eb906bad90b4f621141be523ef2ab13a4852de5671d6b519fb9e9049545` |

## Tests

Command: `py -3.13 -m pytest -q`  
Result: **16 passed in 3.18s** (10 Phase 1 tests + 6 AI-audit integration tests).  
Saved output: `results/ai_label_audit_pytest_results.txt`
