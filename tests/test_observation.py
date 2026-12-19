"""Tests for observation construction and resource observability (Milestone 1.6 Task 2)."""

import time

from cranium.observation import StateBuilder
from cranium.types import IncomingRequest, ModelResponse, TokenUsageRecord


def test_resource_observability_cumulative_tracking():
    req = IncomingRequest(
        prompt="Initial prompt",
        max_permitted_calls=3,
        max_cumulative_tokens=200,
    )
    builder = StateBuilder(req)

    # Initial state before any calls
    state0 = builder.build_state(step=1, total_calls_made=0)
    assert state0.remaining_call_budget == 3
    assert state0.remaining_token_budget == 200
    assert state0.cumulative_token_usage.total_tokens == 0
    assert state0.cumulative_token_usage.is_unknown is False
    assert state0.elapsed_time_seconds >= 0.0

    # Record first step with provider-reported usage
    resp1 = ModelResponse(
        call_id="c-1",
        model_id="mock-model",
        content="First answer",
        token_usage={"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
    )
    builder.record_step(step=1, action="CALL_MODEL", response=resp1)

    state1 = builder.build_state(step=2, total_calls_made=1, latest_response=resp1)
    assert state1.remaining_call_budget == 2
    assert state1.cumulative_token_usage.prompt_tokens == 10
    assert state1.cumulative_token_usage.completion_tokens == 20
    assert state1.cumulative_token_usage.total_tokens == 30
    assert state1.remaining_token_budget == 170

    # Record second step
    resp2 = ModelResponse(
        call_id="c-2",
        model_id="mock-model",
        content="Second answer",
        token_usage={"prompt_tokens": 15, "completion_tokens": 25, "total_tokens": 40},
    )
    builder.record_step(step=2, action="CALL_MODEL", response=resp2)

    state2 = builder.build_state(step=3, total_calls_made=2, latest_response=resp2)
    assert state2.remaining_call_budget == 1
    assert state2.cumulative_token_usage.total_tokens == 70
    assert state2.remaining_token_budget == 130


def test_resource_observability_explicit_unknown_tokens():
    req = IncomingRequest(prompt="Unknown test", max_cumulative_tokens=100)
    builder = StateBuilder(req)

    # Model response with explicit unknown tokens
    resp = ModelResponse(
        call_id="c-unk",
        model_id="mock-model",
        content="Response without token counts",
        token_usage={},
        usage_record=TokenUsageRecord(is_unknown=True),
    )
    builder.record_step(step=1, action="CALL_MODEL", response=resp)

    state = builder.build_state(step=2, total_calls_made=1, latest_response=resp)
    assert state.cumulative_token_usage.is_unknown is True
    assert state.cumulative_token_usage.has_exact_counts is False
    assert state.remaining_token_budget is None


def test_monotonic_clock_elapsed_time(monkeypatch):
    req = IncomingRequest(prompt="Timing test")
    monotonic_values = iter((100.0, 100.02))
    monkeypatch.setattr(time, "monotonic", lambda: next(monotonic_values))

    builder = StateBuilder(req)
    state = builder.build_state(step=1, total_calls_made=0)
    assert abs(state.elapsed_time_seconds - 0.02) < 1e-9
