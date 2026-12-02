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


def test_model_response_without_usage_is_marked_unknown():
    response = ModelResponse(call_id="c-unknown", model_id="mock-model", content="text")
    record = response.get_token_record()
    assert record.is_unknown is True
    assert record.has_exact_counts is False


def test_model_response_with_partial_usage_is_marked_unknown():
    response = ModelResponse(
        call_id="c-partial",
        model_id="gemini-test-model",
        content="text",
        token_usage={"prompt_tokens": 10, "total_tokens": 10},
    )
    record = response.get_token_record()
    assert record.is_unknown is True
    assert record.has_exact_counts is False
    assert record.prompt_tokens == 10
    assert record.completion_tokens is None


def test_token_usage_record_requires_all_counts_for_exactness():
    from cranium.types import TokenUsageRecord

    record = TokenUsageRecord(prompt_tokens=5, total_tokens=5)
    assert record.has_exact_counts is False


def test_dataset_helpers_remain_available_as_lazy_top_level_exports():
    import cranium

    assert callable(cranium.build_labeled_episode_dataset)
    assert callable(cranium.write_labeled_episode_dataset)
    assert cranium.DatasetIntegrityError.__name__ == "DatasetIntegrityError"
