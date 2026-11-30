"""Tests for Controlled Call Manager and call constraint enforcement."""

import pytest

from cranium.adapters.mock import MockModelAdapter
from cranium.execution import (
    CallLimitExceededError,
    ControlledCallManager,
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
            current_calls_made=1,  # already at quota
            trace=trace,
        )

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

    assert "cannot be empty" in str(exc_info.value)
