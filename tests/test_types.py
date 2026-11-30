"""Tests for core typed data structures."""

from cranium.types import (
    ControlAction,
    ControlDecision,
    EvaluationResult,
    IncomingRequest,
    ModelResponse,
    ObservableState,
    OutgoingModelRequest,
)


def test_incoming_request_instantiation():
    req = IncomingRequest(prompt="Hello, world!", caller_id="user-1")
    assert req.prompt == "Hello, world!"
    assert req.caller_id == "user-1"
    assert req.max_permitted_calls == 3
    assert "mock-model" in req.allowed_models


def test_outgoing_model_request_and_response():
    out_req = OutgoingModelRequest(
        call_id="c-1",
        request_id="r-1",
        model_id="mock-model",
        prompt="Test prompt",
    )
    assert out_req.call_id == "c-1"
    assert out_req.temperature == 0.7

    resp = ModelResponse(
        call_id="c-1",
        model_id="mock-model",
        content="Generated response",
        token_usage={"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4},
    )
    assert resp.content == "Generated response"
    assert resp.token_usage["total_tokens"] == 4


def test_observable_state_and_decision():
    eval_res = EvaluationResult(
        evaluation_id="e-1",
        score=1.0,
        accepted=True,
    )
    state = ObservableState(
        request_id="r-1",
        step=1,
        total_calls_made=1,
        caller_id="user-1",
        current_prompt="Test",
        latest_evaluation=eval_res,
    )
    assert state.step == 1
    assert state.latest_evaluation.accepted is True

    decision = ControlDecision(
        action=ControlAction.ACCEPT_RESPONSE,
        final_output="Output text",
    )
    assert decision.action == ControlAction.ACCEPT_RESPONSE
    assert decision.final_output == "Output text"
