"""Tests for the experimental PPO executive controller."""

import pytest

from cranium.controller.ppo import PPOConfig, PPOPolicy, PPOTrainer, encode_observation
from cranium.reward import (
    EpisodeCostMetrics,
    MeasurementQuality,
    OutcomeAssessment,
    OutcomeStatus,
    RewardWeights,
    build_reward_vector,
)
from cranium.types import (
    ControlAction,
    EvaluationResult,
    ModelResponse,
    ObservableState,
    TokenUsageRecord,
)


def _state(**overrides):
    values = {
        "request_id": "ppo-test",
        "step": 1,
        "total_calls_made": 0,
        "caller_id": "test",
        "current_prompt": "Test task",
        "active_constraints": {
            "max_permitted_calls": 3,
            "allowed_models": ["mock-model"],
            "timeout_seconds": 10.0,
            "max_cumulative_tokens": 1000,
            "max_loop_iterations": 5,
        },
        "remaining_call_budget": 3,
        "remaining_token_budget": 1000,
        "cumulative_token_usage": TokenUsageRecord(),
    }
    values.update(overrides)
    return ObservableState(**values)


def test_ppo_policy_masks_accept_before_response_and_builds_call():
    policy = PPOPolicy(seed=1)
    decision = policy.select_action(_state())
    probabilities = decision.decision_metadata["action_probabilities"]

    assert decision.action in {ControlAction.CALL_MODEL, ControlAction.REJECT_REQUEST}
    assert probabilities[1] == 0.0
    if decision.action == ControlAction.CALL_MODEL:
        assert decision.model_request is not None
        assert decision.model_request.request_id == "ppo-test"
        assert decision.model_request.model_id == "mock-model"
    policy.finish_episode(-0.5)


def test_ppo_policy_masks_call_after_unknown_usage_with_budget():
    state = _state(
        total_calls_made=1,
        latest_model_response=ModelResponse(
            call_id="call-1", model_id="mock-model", content="output"
        ),
        latest_evaluation=EvaluationResult(evaluation_id="eval-1", score=0.0, accepted=False),
        cumulative_token_usage=TokenUsageRecord(is_unknown=True),
        remaining_call_budget=2,
        remaining_token_budget=None,
        step=2,
    )
    policy = PPOPolicy(seed=2)
    decision = policy.select_action(state)
    probabilities = decision.decision_metadata["action_probabilities"]

    assert decision.action == ControlAction.REJECT_REQUEST
    assert probabilities[0] == 0.0
    policy.finish_episode(-0.5)


def test_ppo_masks_accept_without_evaluator_approval():
    state = _state(
        total_calls_made=1,
        latest_model_response=ModelResponse(
            call_id="call-1", model_id="mock-model", content="output"
        ),
        latest_evaluation=EvaluationResult(evaluation_id="eval-1", score=0.0, accepted=False),
        remaining_call_budget=2,
        step=2,
    )
    policy = PPOPolicy(seed=3)
    decision = policy.select_action(state)
    probabilities = decision.decision_metadata["action_probabilities"]

    assert decision.action in {ControlAction.CALL_MODEL, ControlAction.REJECT_REQUEST}
    assert probabilities[1] == 0.0
    policy.finish_episode(-0.5)


def test_ppo_trainer_updates_policy_from_completed_episode():
    policy = PPOPolicy(config=PPOConfig(update_epochs=2, minibatch_size=4), seed=4)
    state = _state()
    policy.select_action(state)
    policy.finish_episode(0.75)

    metrics = PPOTrainer(policy.config).update(policy)

    assert policy.training_steps == 1
    assert not policy.completed_episodes
    assert all(key in metrics for key in ("loss", "policy_loss", "value_loss", "entropy"))


def test_ppo_checkpoint_round_trip(tmp_path):
    policy = PPOPolicy(seed=5)
    path = tmp_path / "ppo.pt"
    policy.save(path)
    restored = PPOPolicy.load(path)

    assert restored.policy_id == policy.policy_id
    assert restored.policy_version == policy.policy_version
    assert restored.training is False
    assert len(encode_observation(_state())) == 12


def test_ppo_masks_call_when_token_budget_is_exhausted():
    state = _state(remaining_token_budget=0)
    policy = PPOPolicy(seed=6)
    decision = policy.select_action(state)

    assert decision.action == ControlAction.REJECT_REQUEST
    assert decision.decision_metadata["action_probabilities"][0] == 0.0
    policy.finish_episode(-0.5)


def test_ppo_masks_call_after_evaluator_accepted_response():
    state = _state(
        total_calls_made=1,
        latest_model_response=ModelResponse(
            call_id="call-1", model_id="mock-model", content="approved"
        ),
        latest_evaluation=EvaluationResult(evaluation_id="eval-1", score=1.0, accepted=True),
        remaining_call_budget=2,
        step=2,
    )
    policy = PPOPolicy(seed=7)
    decision = policy.select_action(state)
    probabilities = decision.decision_metadata["action_probabilities"]

    assert decision.action in {ControlAction.ACCEPT_RESPONSE, ControlAction.REJECT_REQUEST}
    assert probabilities[0] == 0.0
    assert decision.action != ControlAction.CALL_MODEL
    policy.finish_episode(0.5)


def test_ppo_policy_runs_through_gateway_simulator():
    from experiments.m4.simulated_environment import run_episode

    policy = PPOPolicy(default_model="sim-model", max_tokens=128, seed=8)
    response, reward = run_episode(
        policy,
        seed=123,
        success_probability=1.0,
        max_calls=3,
    )

    assert response.status == "ACCEPTED"
    assert response.latest_evaluation is not None
    assert response.latest_evaluation.metrics["simulator_only"] is True
    assert reward > 0
    assert len(policy.completed_episodes) == 1


def _request_bound_reward_vector(request_id: str):
    outcome = OutcomeAssessment(
        trajectory_id="trajectory-ppo-1",
        task_id="task-ppo-1",
        status=OutcomeStatus.DETERMINATE,
        task_utility=1.0,
        evaluator_id="independent-test-evaluator",
        evaluator_version="1.0",
        independent_of_policy=True,
        outcome_code="exact_match",
        request_id=request_id,
    )
    costs = EpisodeCostMetrics(
        model_call_actions=1,
        provider_attempts=1,
        successful_responses=1,
        call_budget=3,
        total_tokens=25,
        token_measurement=MeasurementQuality.EXACT,
        token_budget=512,
        elapsed_ms=250.0,
        deadline_ms=10_000.0,
    )
    return build_reward_vector(outcome, costs)


def test_reward_vector_finishes_only_its_matching_on_policy_rollout():
    policy = PPOPolicy(seed=41)
    policy.select_action(_state(request_id="ppo-test"))

    reward = policy.finish_episode_from_reward_vector(
        _request_bound_reward_vector("ppo-test"),
        RewardWeights(task_utility=1.0),
        request_id="ppo-test",
    )

    assert reward == 1.0
    assert len(policy.completed_episodes) == 1
    assert policy.completed_episodes[0][-1]["reward"] == 1.0


def test_reward_vector_from_another_request_cannot_finish_pending_rollout():
    policy = PPOPolicy(seed=42)
    policy.select_action(_state(request_id="ppo-test"))

    with pytest.raises(ValueError, match="RewardVector request_id"):
        policy.finish_episode_from_reward_vector(
            _request_bound_reward_vector("different-request"),
            RewardWeights(task_utility=1.0),
            request_id="ppo-test",
        )

    policy.discard_pending_episode(request_id="ppo-test")
