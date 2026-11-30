"""Tests for Controlled Call Manager, call constraints, timeouts, and token budgets."""

import pytest

from cranium.adapters.mock import MockModelAdapter
from cranium.execution import (
    CallLimitExceededError,
    CallTimeoutError,
    ControlledCallManager,
    TokenBudgetExceededError,
    UnauthorizedCallError,
)
from cranium.telemetry import ExecutionEventType, ExecutionTrace
from cranium.types import IncomingRequest, OutgoingModelRequest


def test_call_manager_successful_call():
    adapter = MockModelAdapter(simulated_latency_ms=0.0)
    manager = ControlledCallManager(adapter=adapter)
    orig_req = IncomingRequest(prompt="Test", allowed_models=["mock-model"], max_permitted_calls=2)
    model_req = OutgoingModelRequest(
        call_id="c-1", request_id="r-1", model_id="mock-model", prompt="Test"
    )
    trace = ExecutionTrace(request_id="r-1")

    resp = manager.execute(
        model_request=model_req,
        original_request=orig_req,
        current_calls_made=0,
        trace=trace,
    )
    manager.shutdown()

    assert resp.call_id == "c-1"
    assert trace.has_event(ExecutionEventType.CALL_INITIATED)
    assert trace.has_event(ExecutionEventType.RESPONSE_RECEIVED)


def test_call_manager_rejects_unauthorized_model():
    adapter = MockModelAdapter(simulated_latency_ms=0.0)
    manager = ControlledCallManager(adapter=adapter)
    orig_req = IncomingRequest(prompt="Test", allowed_models=["mock-model"])
    model_req = OutgoingModelRequest(
        call_id="c-1", request_id="r-1", model_id="unauthorized-gpt-99", prompt="Test"
    )
    trace = ExecutionTrace(request_id="r-1")

    with pytest.raises(UnauthorizedCallError) as exc_info:
        manager.execute(
            model_request=model_req,
            original_request=orig_req,
            current_calls_made=0,
            trace=trace,
        )
    manager.shutdown()

    assert "Unauthorized model" in str(exc_info.value)
    assert trace.has_event(ExecutionEventType.CALL_REJECTED)


def test_call_manager_rejects_quota_exceeded():
    adapter = MockModelAdapter(simulated_latency_ms=0.0)
    manager = ControlledCallManager(adapter=adapter)
    orig_req = IncomingRequest(prompt="Test", max_permitted_calls=1)
    model_req = OutgoingModelRequest(
        call_id="c-1", request_id="r-1", model_id="mock-model", prompt="Test"
    )
    trace = ExecutionTrace(request_id="r-1")

    with pytest.raises(CallLimitExceededError) as exc_info:
        manager.execute(
            model_request=model_req,
            original_request=orig_req,
            current_calls_made=1,
            trace=trace,
        )
    manager.shutdown()

    assert "Call quota exceeded" in str(exc_info.value)
    assert trace.has_event(ExecutionEventType.CALL_REJECTED)


def test_call_manager_rejects_empty_prompt():
    adapter = MockModelAdapter(simulated_latency_ms=0.0)
    manager = ControlledCallManager(adapter=adapter)
    orig_req = IncomingRequest(prompt="Test", allowed_models=["mock-model"])
    model_req = OutgoingModelRequest(
        call_id="c-1", request_id="r-1", model_id="mock-model", prompt="   "
    )

    with pytest.raises(UnauthorizedCallError) as exc_info:
        manager.execute(
            model_request=model_req,
            original_request=orig_req,
            current_calls_made=0,
        )
    manager.shutdown()

    assert "cannot be empty" in str(exc_info.value)


def test_call_manager_timeout_enforcement():
    """Milestone 1.6 Task 3: Bounded call deadline and timeout recording."""
    # Adapter simulates 100ms latency, but timeout is set to 10ms
    adapter = MockModelAdapter(simulated_latency_ms=100.0)
    manager = ControlledCallManager(adapter=adapter)
    orig_req = IncomingRequest(prompt="Timeout prompt", timeout_seconds=0.01)
    model_req = OutgoingModelRequest(
        call_id="timeout-call-1",
        request_id="req-to",
        model_id="mock-model",
        prompt="Timeout prompt",
        timeout_seconds=0.01,
    )
    trace = ExecutionTrace(request_id="req-to")

    with pytest.raises(CallTimeoutError) as exc_info:
        manager.execute(
            model_request=model_req,
            original_request=orig_req,
            current_calls_made=0,
            trace=trace,
            effective_timeout=0.01,
        )
    manager.shutdown()

    assert "exceeded deadline" in str(exc_info.value)
    assert trace.has_event(ExecutionEventType.CALL_TIMED_OUT)


def test_token_budget_reservation_and_exhaustion():
    """Milestone 1.6 Task 4: Budget reservation rejects calls before model dispatch."""
    adapter = MockModelAdapter(simulated_latency_ms=0.0)
    manager = ControlledCallManager(adapter=adapter)
    # Set request budget to 100 tokens
    orig_req = IncomingRequest(
        prompt="Short prompt",
        max_cumulative_tokens=100,
    )
    # Model request reserves 200 output tokens (> 100 budget)
    model_req = OutgoingModelRequest(
        call_id="c-tb-1",
        request_id="r-tb",
        model_id="mock-model",
        prompt="Short prompt",
        max_tokens=200,
    )
    trace = ExecutionTrace(request_id="r-tb")

    with pytest.raises(TokenBudgetExceededError) as exc_info:
        manager.execute(
            model_request=model_req,
            original_request=orig_req,
            current_calls_made=0,
            current_cumulative_tokens=0,
            trace=trace,
        )
    manager.shutdown()

    assert "Token budget exceeded" in str(exc_info.value)
    assert trace.has_event(ExecutionEventType.CALL_REJECTED)
    # Verify adapter was never invoked
    assert len(adapter.call_history) == 0


def test_token_budget_reconciliation_multi_call():
    """Milestone 1.6 Task 4: Multi-call cumulative token reconciliation."""
    adapter = MockModelAdapter(simulated_latency_ms=0.0)
    manager = ControlledCallManager(adapter=adapter)
    orig_req = IncomingRequest(
        prompt="Prompt test",
        max_cumulative_tokens=50,
    )
    # First call: prompt ~3 tokens, max_tokens 15 -> reservation = 18 <= 50 -> OK
    req1 = OutgoingModelRequest(
        call_id="call-1",
        request_id="req-1",
        model_id="mock-model",
        prompt="Hello world test",
        max_tokens=15,
    )
    resp1 = manager.execute(req1, orig_req, current_calls_made=0, current_cumulative_tokens=0)
    tokens_step1 = resp1.token_usage["total_tokens"]
    assert tokens_step1 > 0

    # Second call: suppose 40 tokens were consumed, remaining budget is 10.
    # A request requiring 20 tokens must be rejected
    req2 = OutgoingModelRequest(
        call_id="call-2",
        request_id="req-1",
        model_id="mock-model",
        prompt="Another prompt",
        max_tokens=25,
    )
    with pytest.raises(TokenBudgetExceededError):
        manager.execute(req2, orig_req, current_calls_made=1, current_cumulative_tokens=40)

    manager.shutdown()
