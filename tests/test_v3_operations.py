"""V3 registry, monitoring, drift detection, and security tests."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def test_model_registry_verifies_frozen_release() -> None:
    from slm_toolgate.registry import (
        DEFAULT_REGISTRY_PATH,
        FROZEN_RELEASE_ID,
        build_default_record,
        load_registry,
        verify_registry,
    )

    if not DEFAULT_REGISTRY_PATH.exists():
        pytest.skip("V3 model registry not built locally")
    result = verify_registry()
    assert result["ok"] is True
    assert result["entries_total"] >= 1
    assert result["entries_verified"] == result["entries_total"]
    data = load_registry()
    entry = data["entries"][0]
    assert entry["release_id"] == FROZEN_RELEASE_ID
    assert entry["immutable"] is True
    assert entry["alpha"] == 0.05
    assert entry["lambda"] == pytest.approx(0.17501723653727247)
    assert entry["feature_schema"]["feature_count"] == 18
    assert len(entry["feature_schema"]["feature_names"]) == 18
    assert entry["model_adapter_status"].startswith("BLOCKED")
    record = build_default_record()
    assert record.release_id == FROZEN_RELEASE_ID
    assert len(record.artifacts) == 6


def test_registry_is_append_only_and_rejects_duplicates(tmp_path: Path) -> None:
    from slm_toolgate.registry import RegistryError, register_record
    from slm_toolgate.registry.model_registry import RegistryRecord

    path = tmp_path / "registry.json"
    record = RegistryRecord(
        release_id="test-release",
        version="3.0.0",
        policy_id="test",
        alpha=0.05,
        lambda_value=0.2,
        artifacts=[],
        feature_schema={"feature_count": 0},
        extraction_status={},
        notes="synthetic test record",
    )
    registry = register_record(record, path)
    assert len(registry["entries"]) == 1
    assert json.loads(path.read_text(encoding="utf-8"))["entries"][0]["release_id"] == "test-release"
    with pytest.raises(RegistryError):
        register_record(record, path)
    # Identical re-registration can be explicitly allowed for idempotent builds,
    # even when a regenerated record has a different timestamp.
    same_with_new_timestamp = RegistryRecord(**{**record.__dict__, "notes": record.notes})
    assert same_with_new_timestamp.created_at_utc
    assert len(register_record(same_with_new_timestamp, path, allow_existing_identical=True)["entries"]) == 1
    # A different record with the same ID is never accepted.
    changed = RegistryRecord(**{**record.__dict__, "notes": "changed"})
    with pytest.raises(RegistryError):
        register_record(changed, path, allow_existing_identical=True)


def _event(**overrides):
    from slm_toolgate.monitoring import PredictionEvent

    payload = dict(
        request_id="r1",
        timestamp_unix=time.time(),
        release_id="slm-toolgate-v2-frozen-primary",
        model_name="group_crc_alpha_0.05",
        decision="EXECUTE",
        raw_probability=0.1,
        calibrated_probability=0.05,
        lambda_value=0.175,
        alpha=0.05,
        policy_id="group_crc_alpha_0.05",
        latency_ms=2.0,
        missing_imputed_features=[],
        extraction_status={"query_tool_cosine": "PARTIAL"},
        extraction_warnings=[],
        features=None,
        request_features_hash="abc",
        metadata={},
    )
    payload.update(overrides)
    return PredictionEvent(**payload)


def test_monitoring_store_records_and_loads_events(tmp_path: Path) -> None:
    from slm_toolgate.monitoring import MonitoringStore, summarize_events

    path = tmp_path / "nested" / "events.jsonl"
    store = MonitoringStore(path)
    assert store.load() == []
    assert not path.parent.exists(), "read-only access must not create directories"
    store.record(_event(request_id="a"))
    store.record(_event(request_id="b", decision="ABSTAIN", calibrated_probability=0.8))
    with path.open("a", encoding="utf-8") as handle:
        handle.write("not json\n\n")
    rows = store.load()
    assert [row["request_id"] for row in rows] == ["a", "b"]
    assert [row["request_id"] for row in store.load(limit=1)] == ["b"]
    summary = summarize_events(rows)
    assert summary["status"] == "COMPLETE"
    assert summary["n_events"] == 2
    assert summary["decision_counts"] == {"EXECUTE": 1, "ABSTAIN": 1}
    assert summary["execute_rate"] == 0.5
    assert summary["calibrated_probability"]["max"] == pytest.approx(0.8)
    assert summary["alerts"] == []
    assert "No raw prompts" in summary["privacy"]
    assert summarize_events([]) == {"status": "COMPLETE", "n_events": 0, "alerts": []}


def test_monitoring_alerts_for_abstain_imputation_and_latency() -> None:
    from slm_toolgate.monitoring import summarize_events

    rows = [
        {
            "decision": "ABSTAIN",
            "calibrated_probability": 0.9,
            "raw_probability": 0.8,
            "latency_ms": 900.0,
            "missing_imputed_features": ["schema_complexity"],
        },
        {
            "decision": "ABSTAIN",
            "calibrated_probability": 0.8,
            "raw_probability": 0.7,
            "latency_ms": 1200.0,
            "missing_imputed_features": ["query_tool_cosine"],
        },
    ]
    summary = summarize_events(rows)
    codes = {alert["code"] for alert in summary["alerts"]}
    assert codes == {"high_abstain_rate", "missing_feature_imputation_rate", "high_mean_latency_ms"}
    assert summary["missing_feature_counts"] == {
        "schema_complexity": 1,
        "query_tool_cosine": 1,
    }
    assert summary["imputation_rate"] == 1.0
    assert summary["latency_ms"]["mean"] == pytest.approx(1050.0)


def test_monitoring_file_is_privacy_preserving_by_default(tmp_path: Path) -> None:
    from slm_toolgate.monitoring import MonitoringStore

    path = tmp_path / "events.jsonl"
    store = MonitoringStore(path)
    store.record(_event(features=None, metadata={"client_id": "c1"}))
    text = path.read_text(encoding="utf-8")
    assert "features" in text
    assert '"features": null' in text
    assert "question" not in text
    assert "raw_response" not in text


def test_psi_and_ks_drift_behaviour() -> None:
    from slm_toolgate.drift import (
        compute_ks_drift,
        compute_psi,
        evaluate_feature_drift,
    )

    base = list(range(100))
    assert compute_psi(base, base)["psi"] == pytest.approx(0.0, abs=1e-9)
    shifted = [value + 200 for value in base]
    assert compute_psi(base, shifted)["psi"] > 0.25
    assert compute_ks_drift(base, base)["ks_statistic"] == 0.0
    shifted_ks = compute_ks_drift(base, shifted)
    assert shifted_ks["ks_statistic"] == pytest.approx(1.0)
    assert shifted_ks["ks_pvalue"] < 0.05
    assert compute_psi([], base)["psi"] is None
    assert compute_ks_drift(base, [])["ks_statistic"] is None
    same = evaluate_feature_drift(base, base)
    assert same["status"] == "PASS"
    assert same["reasons"] == []
    drifted = evaluate_feature_drift(base, shifted)
    assert drifted["status"] == "FAIL"
    missing = evaluate_feature_drift([1, 2, 3, None] * 10, [None] * 40)
    assert missing["status"] in {"WARN", "FAIL"}
    assert missing["current_missing_rate"] == 1.0


def test_schema_signature_and_detector() -> None:
    from slm_toolgate.drift import (
        DriftDetector,
        schema_signature,
        schema_signature_drift,
    )

    tools_a = [
        {"name": "weather", "parameters": {"properties": {"city": {}}, "required": ["city"]}},
        {"name": "time", "parameters": {"properties": {}}},
    ]
    tools_b = list(reversed(tools_a))
    assert schema_signature(tools_a, [{"name": "weather", "arguments": {"city": "x"}}]) == schema_signature(
        tools_b, [{"name": "weather", "arguments": {"city": "y"}}]
    )
    sig_a = schema_signature(tools_a, [])
    tools_changed = [
        {"name": "weather", "parameters": {"properties": {"town": {}}, "required": []}}
    ]
    sig_b = schema_signature(tools_changed, [])
    assert sig_a != sig_b
    stable = schema_signature_drift([sig_a], [sig_a])
    assert stable["status"] == "PASS"
    assert stable["new_signatures"] == 0
    changed = schema_signature_drift([sig_a], [sig_b])
    assert changed["status"] == "FAIL"
    assert changed["new_signatures"] == 1
    unknown = schema_signature_drift([], [sig_b])
    assert unknown["status"] == "UNKNOWN"

    detector = DriftDetector()
    with pytest.raises(RuntimeError):
        detector.evaluate([{"x": 1}])
    with pytest.raises(ValueError):
        detector.fit_baseline([])
    rows = [{"x": float(i), "y": None if i % 2 else 1.0} for i in range(100)]
    detector.fit_baseline(
        rows,
        calibrated_scores=[i / 100 for i in range(100)],
        schema_signatures=[sig_a],
    )
    clean = detector.evaluate(
        rows,
        current_scores=[i / 100 for i in range(100)],
        current_schema_signatures=[sig_a],
    )
    assert clean["status"] in {"PASS", "WARN"}  # missing-rate 0.5 identical; KS ties may warn
    assert clean["schema_signature"]["status"] == "PASS"
    drifted_rows = [{"x": float(i) * 10 + 500, "y": 1.0} for i in range(100)]
    drifted = detector.evaluate(
        drifted_rows,
        current_scores=[min(1.0, (i / 100) * 0.2) for i in range(100)],
        current_schema_signatures=[sig_b],
    )
    assert drifted["status"] == "FAIL"
    assert "x" in drifted["failed_features"]
    assert drifted["schema_signature"]["status"] == "FAIL"
    assert "no ground-truth labels" in drifted["note"]


def test_runtime_profiles_load_and_enforce_local_posture() -> None:
    from slm_toolgate.security import load_runtime_profiles

    profiles = load_runtime_profiles()
    assert {"local_demo", "staging_controlled", "production_restricted"}.issubset(profiles)
    for profile in profiles.values():
        assert profile.allow_model_download is False
        assert profile.allow_network is False
    assert profiles["local_demo"].require_api_key is False
    assert profiles["local_demo"].allow_tool_execution is False
    assert profiles["staging_controlled"].require_api_key is True
    assert profiles["production_restricted"].require_api_key is True
    assert profiles["local_demo"].limits.max_calls >= 10


def test_security_guard_authentication_and_rate_limit() -> None:
    from slm_toolgate.security import (
        ApiKeyError,
        RateLimitError,
        RequestLimits,
        RuntimeProfile,
        SecurityGuard,
    )

    profile = RuntimeProfile(
        name="test",
        description="test profile",
        require_api_key=True,
        allow_tool_execution=False,
        allow_model_download=False,
        allow_network=False,
        record_monitoring_events=True,
        log_features=False,
        limits=RequestLimits(rate_limit_per_minute=2, max_tools=2, max_calls=2),
    )
    with pytest.raises(ApiKeyError):
        SecurityGuard(profile, api_key=None)
    guard = SecurityGuard(profile, api_key="secret-key")
    with pytest.raises(ApiKeyError):
        guard.authenticate(None)
    with pytest.raises(ApiKeyError):
        guard.authenticate("wrong")
    guard.authenticate("secret-key")
    guard.check_rate_limit(now=100.0)
    guard.check_rate_limit(now=101.0)
    with pytest.raises(RateLimitError):
        guard.check_rate_limit(now=102.0)
    # After the 60-second window passes, calls are allowed again.
    guard.check_rate_limit(now=165.0)
    open_guard = SecurityGuard(profile, api_key="secret-key")
    assert open_guard.profile.require_api_key is True


def test_request_validation_limits_and_sanitization() -> None:
    from slm_toolgate.security import (
        InputLimitError,
        RequestLimits,
        sanitize_for_logging,
        validate_request_payload,
    )

    limits = RequestLimits(
        max_question_chars=20,
        max_tools=1,
        max_calls=1,
        max_json_bytes=5000,
        max_json_depth=3,
        max_string_length=10,
        rate_limit_per_minute=10,
    )
    validate_request_payload(question="hi", tools=[], calls=[], limits=limits)
    for kwargs in (
        dict(question="hi", tools="not-list", calls=[], limits=limits),
        dict(question="hi", tools=[], calls={}, limits=limits),
        dict(question="x" * 30, tools=[], calls=[], limits=limits),
        dict(question="hi", tools=[{}, {}], calls=[], limits=limits),
        dict(question="hi", tools=[], calls=[{}, {}], limits=limits),
        dict(question={"a": {"b": {"c": {"d": 1}}}}, tools=[], calls=[], limits=limits),
        dict(question="hi", tools=[{"long": "x" * 20}], calls=[], limits=limits),
    ):
        with pytest.raises(InputLimitError):
            validate_request_payload(**kwargs)

    cleaned = sanitize_for_logging({"text": "a\x00b\x07" + "x" * 300}, max_string=20)
    assert "\x00" not in cleaned["text"]
    assert len(cleaned["text"]) <= 23
    assert sanitize_for_logging(["ok"]) == ["ok"]
    assert sanitize_for_logging(5) == 5
