# Parser Audit Summary

Independent parser: splits raw_response on `<tool_call>` / `</tool_call>`, parses each block as JSON, accepts dicts with a string `name` and dict `arguments` (or undocumented `parameters` alias), and counts any non-call/malformed/unclosed/stray-close block as malformed. No dataset parser output was reused.

## Counts

- Total rows: **3975**
- Total decoded calls: dataset **4431**, independent **4430**
- Rows where parsed_calls_json equals independent parsing: **3974**; mismatches: **1**
- Flag mismatches vs independent parser: `num_pred_calls`=1, `syntax_valid`=1, `tool_call_attempted`=1, `malformed_tool_blocks`=1, `parse_complete`=1
- Unclosed `<tool_call>` blocks: **55 rows / 55 blocks**
- Stray `</tool_call>` rows: **1**
- Malformed JSON blocks: **102 rows / 136 blocks**
- Non-call payloads inside `<tool_call>` tags: **6 rows / 15 blocks**
- Dataset `malformed_tool_blocks > 0`: **150**; `parse_complete == 0`: **150**; exactly equivalent: **True**
- Rows containing code fences without any `<tool_call>` tag: **10**; of these parsed with calls despite no tag: **1**
- Rows containing a hallucinated role turn (e.g. `<|im_start|>user`): **46** (any `<|im_start|>`: 67)
- `hit_max_tokens == 1` rows: **14** ({'RELEVANCE': 8, 'AST': 5, 'EXECUTION': 1})
- Rows with empty `arguments` dict: **31** (all literal `"arguments": {}` in raw)
- Rows using undocumented `parameters` alias: **1**

## Parser failures by evaluation type

| Evaluation type | parse_complete=0 (dataset) | malformed>0 (independent) |
|---|---:|---:|
| AST | 50 | 50 |
| EXECUTION | 32 | 32 |
| RELEVANCE | 41 | 41 |
| SQL | 27 | 27 |

## Row-level discrepancies vs independent parser

| ID | Evaluation | dataset num_pred | ind valid | ind malformed | dataset malformed | dataset parse_complete | tag counts (open/close) | immediate cause |
|---|---|---:|---:|---:|---:|---:|---|---|
| live_irrelevance_31-2-19 | RELEVANCE | 0 | 0 | 0 | 1 | 0 | 0/0 | parser semantic difference |
| live_irrelevance_67-2-55 | RELEVANCE | 1 | 0 | 0 | 0 | 1 | 0/0 | parsed fenced JSON without <tool_call> tag |

## Key findings

1. The dataset parser is highly consistent with independent `<tool_call>` extraction: only 2 meaningful discrepancies were found (one relevance row where fenced illustrative JSON without any `<tool_call>` tag was treated as a real call; one row using `parameters` instead of `arguments` which the dataset parser silently accepts).
2. `parse_complete == 0` is exactly equivalent to `malformed_tool_blocks > 0` (150 rows). For AST, these are exactly the 50 `ast_output_integrity_failure` rows with forced loss=1. This makes either flag a deterministic target proxy and a leakage risk if used as an ML feature without sensitivity analysis.
3. 67 rows contain hallucinated conversation continuations (`<|im_start|>...`) and 14 rows hit the max-token limit. Two relevance rows with parse_complete=1 are still labelled incomplete because the parser misses continuation/truncation context.
4. Empty arguments (`{}`) in 31 rows / 33 calls are literal in raw output, not parser-invented NaNs. One call uses `parameters` as an undocumented alias.
5. Unclosed blocks (55 rows), stray closing tags, malformed JSON (136 blocks) and non-call envelopes are retained in the master with `parse_complete=0`; none are silently dropped.

## Issues recorded (sample ID, category, problem, why it matters, recommended correction, automated-safe, manual review)

| Issue | Sample ID(s) | Category | Problem | Automated safe | Manual review |
|---|---|---|---|---|---|
| PAR-UNTAG-live_irrelevance_67-2-55 | live_irrelevance_67-2-55 | parser/fenced_json_false_call | Dataset parser extracted a tool call from fenced illustrative JSON even though raw_response contains no <tool_call> tag. | False | True |
| PAR-ALIAS-001 | live_multiple_1014-243-0 | parser/undocumented_alias | 1 row(s) contain a tool-call block using the key 'parameters' instead of the documented 'arguments'; the dataset parser silently maps it to arguments and marks parse_complete=1. | False | True |
| PAR-TRUNC-001 | exec_parallel_10, exec_parallel_11, exec_parallel_19, exec_parallel_24 | parser/truncated_generation | 55 rows contain an unclosed <tool_call> block (generation truncated or malformed). | False | False |
| PAR-STRAY-CLOSE-001 | live_irrelevance_257-56-0 | parser/stray_closing_tag | 1 rows have one more </tool_call> than <tool_call> (a JSON object followed by a stray closing tag, or a closing tag with missing opening tag). | False | True |
| PAR-BADJSON-001 | exec_multiple_0, exec_multiple_1, exec_multiple_31, exec_parallel_1, e | parser/malformed_json | 102 rows contain at least one closed <tool_call> block whose payload is not valid JSON (136 blocks). | False | False |
| PAR-NONCALL-001 | exec_multiple_7, exec_parallel_40, exec_parallel_multiple_14, parallel | parser/non_call_payload | 6 rows contain <tool_call> blocks with JSON that is not a name/arguments call (e.g. response/answer/error/toolbench_rapidapi_key envelopes; 15 blocks). | False | True |
| PAR-REDUNDANT-001 | ALL | parser/redundant_completeness_flag | dataset parse_complete == 0 is exactly equivalent to malformed_tool_blocks > 0 on all 3,975 rows (and for AST exactly matches the 50 ast_output_integrity_failure loss=1 rows). | True | False |
| PAR-CONT-001 | exec_multiple_7, exec_parallel_22, exec_parallel_37, exec_parallel_mul | parser/hallucinated_conversation_continuation | 46 rows contain a hallucinated role turn such as <|im_start|>user after the assistant's tool call. | False | True |
| PAR-EMPTYARGS-001 | live_irrelevance_259-56-2, live_irrelevance_488-141-1, live_irrelevanc | parser/empty_arguments | 31 rows (33 calls) have an empty arguments dict; in all cases the raw block literally contains "arguments": {}. | True | False |
