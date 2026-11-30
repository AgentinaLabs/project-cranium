"""Tests for executive policy engine and baseline controller."""

from cranium.controller.baseline import ProvisionalBaselinePolicy
from cranium.controller.persistence import InMemoryPolicyPersistence, PolicyCheckpoint
from cranium.types import (
    ControlAction,
    EvaluationResult,
    ModelResponse,
    ObservableState,
)


def test_baseline_policy_initial_action():
    policy = ProvisionalBaselinePolicy()
    state = ObservableState(
        request_id="req-1",
        step=1,
        total_calls_made=0,
        caller_id="tester",
        current_prompt="Initial prompt",
        active_constraints={"max_permitted_calls": 2, "allowed_models": ["mock-model"]},
    )
    decision = policy.select_action(state)
    assert decision.action == ControlAction.CALL_MODEL
    assert decision.model_request is not None
    assert decision.model_request.model_id == "mock-model"
    assert decision.model_request.prompt == "Initial prompt"


def test_baseline_policy_accepts_when_evaluated_ok():
    policy = ProvisionalBaselinePolicy()
    resp = ModelResponse(call_id="c-1", model_id="mock-model", content="Good response")
    eval_res = EvaluationResult(evaluation_id="e-1", score=1.0, accepted=True)

    state = ObservableState(
        request_id="req-1",
        step=2,
        total_calls_made=1,
        caller_id="tester",
        current_prompt="Initial prompt",
        latest_model_response=resp,
        latest_evaluation=eval_res,
        active_constraints={"max_permitted_calls": 2, "allowed_models": ["mock-model"]},
    )
    decision = policy.select_action(state)
    assert decision.action == ControlAction.ACCEPT_RESPONSE
    assert decision.final_output == "Good response"


def test_baseline_policy_rejects_when_limit_exhausted():
    policy = ProvisionalBaselinePolicy()
    resp = ModelResponse(call_id="c-1", model_id="mock-model", content="Bad response")
    eval_res = EvaluationResult(evaluation_id="e-1", score=0.0, accepted=False)

    state = ObservableState(
        request_id="req-1",
        step=3,
        total_calls_made=2,
        caller_id="tester",
        current_prompt="Initial prompt",
        latest_model_response=resp,
        latest_evaluation=eval_res,
        active_constraints={"max_permitted_calls": 2, "allowed_models": ["mock-model"]},
    )
    decision = policy.select_action(state)
    assert decision.action == ControlAction.REJECT_REQUEST
    assert "Maximum calls reached" in (decision.rejection_reason or "")


def test_policy_persistence_separation():
    store = InMemoryPolicyPersistence()
    cp = PolicyCheckpoint(
        policy_id="test-policy",
        version="0.1.0",
        parameters={"weights": [0.1, 0.2]},
        training_step=10,
    )
    store.save_checkpoint(cp)
    loaded = store.load_checkpoint("test-policy", "0.1.0")
    assert loaded is not None
    assert loaded.training_step == 10
    assert loaded.parameters["weights"] == [0.1, 0.2]
