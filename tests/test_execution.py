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


def test_effective_timeout_is_forwarded_to_adapter():
    class TimeoutRecordingAdapter(MockModelAdapter):
        def __init__(self):
            super().__init__(simulated_latency_ms=0.0)
            self.received_timeout = None

        def execute_call(self, request):
            self.received_timeout = request.timeout_seconds
            return super().execute_call(request)

    adapter = TimeoutRecordingAdapter()
    manager = ControlledCallManager(adapter=adapter)
    original = IncomingRequest(prompt="Test", timeout_seconds=10.0)
    outgoing = OutgoingModelRequest(
        call_id="c-effective",
        request_id="r-effective",
        model_id="mock-model",
        prompt="Test",
        timeout_seconds=8.0,
    )

    manager.execute(
        model_request=outgoing,
        original_request=original,
        current_calls_made=0,
        effective_timeout=2.5,
    )
    manager.shutdown(wait=True)

    assert adapter.received_timeout == 2.5


def test_unknown_previous_usage_blocks_budgeted_followup_call():
    adapter = MockModelAdapter(simulated_latency_ms=0.0)
    manager = ControlledCallManager(adapter=adapter)
    original = IncomingRequest(prompt="Test", max_cumulative_tokens=100)
    outgoing = OutgoingModelRequest(
        call_id="c-unknown-budget",
        request_id="r-unknown-budget",
        model_id="mock-model",
        prompt="Follow-up call",
        max_tokens=10,
    )

    with pytest.raises(TokenBudgetExceededError, match="usage is unknown"):
        manager.execute(
            model_request=outgoing,
            original_request=original,
            current_calls_made=1,
            current_cumulative_tokens=None,
        )

    manager.shutdown(wait=True)
    assert adapter.call_history == []


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"call_id": "   "}, "call_id"),
        ({"model_id": ""}, "model_id"),
        ({"timeout_seconds": 0.0}, "timeout_seconds"),
        ({"timeout_seconds": float("nan")}, "timeout_seconds"),
        ({"temperature": float("inf")}, "temperature"),
        ({"temperature": -0.1}, "temperature"),
        ({"max_tokens": True}, "max_tokens"),
        ({"max_tokens": 0}, "max_tokens"),
        ({"estimated_prompt_tokens": 0}, "estimated_prompt_tokens"),
        ({"stop_sequences": ["valid", ""]}, "stop_sequences"),
        ({"metadata": []}, "metadata"),
    ],
)
def test_call_manager_rejects_malformed_model_request(overrides, message):
    from dataclasses import replace

    adapter = MockModelAdapter(simulated_latency_ms=0.0)
    manager = ControlledCallManager(adapter=adapter)
    original = IncomingRequest(
        prompt="Validated prompt",
        request_id="active-request",
        allowed_models=["mock-model"],
    )
    outgoing = OutgoingModelRequest(
        call_id="validated-call",
        request_id="active-request",
        model_id="mock-model",
        prompt="Validated prompt",
    )
    outgoing = replace(outgoing, **overrides)

    with pytest.raises(UnauthorizedCallError, match=message):
        manager.execute(outgoing, original, current_calls_made=0)

    manager.shutdown(wait=True)
    assert adapter.call_history == []


def test_call_manager_rejects_mismatched_request_id_even_outside_gateway():
    adapter = MockModelAdapter(simulated_latency_ms=0.0)
    manager = ControlledCallManager(adapter=adapter)
    original = IncomingRequest(prompt="Request boundary", request_id="active-request")
    outgoing = OutgoingModelRequest(
        call_id="wrong-request-call",
        request_id="other-request",
        model_id="mock-model",
        prompt="Request boundary",
    )

    with pytest.raises(UnauthorizedCallError, match="does not match the active request"):
        manager.execute(outgoing, original, current_calls_made=0)

    manager.shutdown(wait=True)
    assert adapter.call_history == []


def test_cumulative_token_budget_requires_bounded_output_tokens():
    adapter = MockModelAdapter(simulated_latency_ms=0.0)
    manager = ControlledCallManager(adapter=adapter)
    original = IncomingRequest(
        prompt="Bounded output required",
        max_cumulative_tokens=200,
    )
    outgoing = OutgoingModelRequest(
        call_id="unbounded-output-call",
        request_id="unbounded-output-request",
        model_id="mock-model",
        prompt="Bounded output required",
        max_tokens=None,
    )

    with pytest.raises(TokenBudgetExceededError, match="max_tokens must be explicitly bounded"):
        manager.execute(outgoing, original, current_calls_made=0)

    manager.shutdown(wait=True)
    assert adapter.call_history == []
