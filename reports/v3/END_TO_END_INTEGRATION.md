# V3 End-to-End Integration Verification

**Date:** 2026-12-30  
**Status:** see canonical report [`END_TO_END_PIPELINE_VERIFICATION.md`](END_TO_END_PIPELINE_VERIFICATION.md).

This file is retained for link compatibility. The canonical, updated verification
report is [`END_TO_END_PIPELINE_VERIFICATION.md`](END_TO_END_PIPELINE_VERIFICATION.md).

Updated summary:

- All 18 feature definitions now carry `COMPLETE` extraction status, so a live
  request with a complete annotated trace reaches the frozen `RiskGate` and
  records normally.
- Any non-`COMPLETE` feature status still fails closed before scoring:
  `BLOCKED` with `partial_or_unverified_features_blocked`, no decision or
  probabilities, no monitoring event, no tool execution.
- Requests without a trace remain `BLOCKED` (`missing_generation_trace`);
  traces missing required token kinds remain `BLOCKED`
  (`missing_required_features`).
- Frozen 608-row precomputed-vector replay remains exact (`0` decision
  mismatches, `0` probability mismatches).
- Controlled execution remains disabled in all shipped profiles; when explicitly
  enabled and gated by `EXECUTE`, allowlisted handlers run in a fresh killable
  worker subprocess.
- Actual live Qwen generation -> extraction -> gate remains `BLOCKED` (no local
  Qwen weights, CPU-only host, `0` live predictions).
