"""Tests for execution trace and secret masking."""

from cranium.telemetry import (
    ExecutionEventType,
    ExecutionTrace,
    redact_prompt,
    sanitize_value,
)


def test_secret_sanitization():
    raw_text = "Here is my key: Bearer abcdef123456789 and api_key=sk-1234567890abcdef12345678"
    sanitized = sanitize_value(raw_text)
    assert "abcdef123456789" not in sanitized
    assert "[REDACTED]" in sanitized


def test_redact_prompt_default():
    long_prompt = "A" * 100
    redacted = redact_prompt(long_prompt, preserve_full=False)
    assert redacted["length"] == 100
    assert len(redacted["summary"]) < 40
    assert "sha256_prefix" in redacted


def test_execution_trace_records_events():
    trace = ExecutionTrace(request_id="req-123")
    trace.record(ExecutionEventType.REQUEST_RECEIVED, {"prompt": "test"})
    trace.record(ExecutionEventType.CALL_INITIATED, {"model": "mock-model"})

    assert trace.has_event(ExecutionEventType.REQUEST_RECEIVED)
    assert trace.has_event(ExecutionEventType.CALL_INITIATED)
    assert not trace.has_event(ExecutionEventType.RESPONSE_RETURNED)
    assert len(trace.events) == 2
