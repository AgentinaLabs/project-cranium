from __future__ import annotations

import pytest

from cranium.reward import (
    EpisodeCostMetrics,
    MeasurementQuality,
    OutcomeAssessment,
    OutcomeStatus,
    RewardUnavailableError,
    RewardWeights,
    build_reward_vector,
)


def _outcome(
    *,
    status: OutcomeStatus = OutcomeStatus.DETERMINATE,
    utility: float | None = 1.0,
    independent: bool = True,
) -> OutcomeAssessment:
    return OutcomeAssessment(
        trajectory_id="trajectory-001",
        task_id="task-001",
        status=status,
        task_utility=utility,
        evaluator_id="gold-answer-evaluator",
        evaluator_version="1.0.0",
        independent_of_policy=independent,
        outcome_code="exact_match",
        request_id="request-001",
    )


def _costs(**overrides) -> EpisodeCostMetrics:
    values = {
        "model_call_actions": 2,
        "provider_attempts": 2,
        "successful_responses": 2,
        "call_budget": 3,
        "total_tokens": 120,
        "token_measurement": MeasurementQuality.EXACT,
        "token_budget": 300,
        "elapsed_ms": 2_000.0,
        "deadline_ms": 10_000.0,
        "provider_cost": 0.003,
        "provider_cost_measurement": MeasurementQuality.EXACT,
        "provider_cost_currency": "USD",
        "provider_cost_budget": 0.01,
    }
    values.update(overrides)
    return EpisodeCostMetrics(**values)


def test_builds_vector_without_choosing_reward_weights() -> None:
    vector = build_reward_vector(_outcome(), _costs())
    assert vector.training_eligible is True
    assert vector.task_utility == 1.0
    assert vector.call_cost_ratio == pytest.approx(2 / 3)
    assert vector.token_cost_ratio == pytest.approx(0.4)
    assert vector.latency_cost_ratio == pytest.approx(0.2)
    assert vector.provider_cost_ratio == pytest.approx(0.3)
    assert vector.request_id == "request-001"


def test_scalarization_requires_explicit_weights_and_is_transparent() -> None:
    vector = build_reward_vector(_outcome(), _costs())
    weights = RewardWeights(
        task_utility=1.0,
        provider_attempts=0.1,
        tokens=0.2,
        latency=0.05,
        provider_cost=0.1,
    )
    expected = 1.0 - (0.1 * (2 / 3)) - (0.2 * 0.4) - (0.05 * 0.2) - (0.1 * 0.3)
    assert vector.scalarize(weights) == pytest.approx(expected)


def test_unknown_tokens_are_not_silently_zero_filled() -> None:
    costs = _costs(total_tokens=None, token_measurement=MeasurementQuality.UNKNOWN)
    vector = build_reward_vector(_outcome(), costs)
    assert vector.total_tokens is None
    assert vector.token_cost_ratio is None
    with pytest.raises(RewardUnavailableError, match="token cost is unknown"):
        vector.scalarize(RewardWeights(task_utility=1.0, tokens=0.1))


def test_estimated_token_cost_requires_explicit_opt_in() -> None:
    costs = _costs(total_tokens=100, token_measurement=MeasurementQuality.ESTIMATED)
    vector = build_reward_vector(_outcome(), costs)
    with pytest.raises(RewardUnavailableError, match="estimated token usage"):
        vector.scalarize(RewardWeights(task_utility=1.0, tokens=0.1))
    assert vector.scalarize(
        RewardWeights(task_utility=1.0, tokens=0.1, allow_estimated_tokens=True)
    ) == pytest.approx(1.0 - 0.1 * (100 / 300))


def test_indeterminate_and_infrastructure_episodes_are_excluded_from_training() -> None:
    for status, code in (
        (OutcomeStatus.INDETERMINATE, "outcome_indeterminate"),
        (OutcomeStatus.INFRASTRUCTURE_FAILURE, "outcome_infrastructure_failure"),
        (OutcomeStatus.CONSTRAINT_VIOLATION, "outcome_constraint_violation"),
    ):
        outcome = _outcome(status=status, utility=None)
        vector = build_reward_vector(outcome, _costs())
        assert vector.training_eligible is False
        assert vector.exclusion_code == code
        with pytest.raises(RewardUnavailableError):
            vector.scalarize(RewardWeights(task_utility=1.0))


def test_provisional_policy_dependent_evaluation_is_not_training_eligible() -> None:
    vector = build_reward_vector(_outcome(independent=False), _costs())
    assert vector.training_eligible is False
    assert vector.exclusion_code == "outcome_not_independent_of_policy"


def test_latency_penalty_requires_deadline_normalization() -> None:
    vector = build_reward_vector(_outcome(), _costs(deadline_ms=None))
    with pytest.raises(RewardUnavailableError, match="configured deadline"):
        vector.scalarize(RewardWeights(task_utility=1.0, latency=0.1))


def test_provider_cost_unknown_is_not_zero_filled() -> None:
    costs = _costs(
        provider_cost=None,
        provider_cost_measurement=MeasurementQuality.UNKNOWN,
        provider_cost_currency="USD",
        provider_cost_budget=0.01,
    )
    vector = build_reward_vector(_outcome(), costs)
    assert vector.provider_cost is None
    assert vector.provider_cost_ratio is None
    with pytest.raises(RewardUnavailableError, match="provider cost is unknown"):
        vector.scalarize(RewardWeights(task_utility=1.0, provider_cost=0.1))


def test_invalid_measurement_combinations_are_rejected() -> None:
    with pytest.raises(ValueError, match="unknown token measurement"):
        _costs(total_tokens=0, token_measurement=MeasurementQuality.UNKNOWN)
    with pytest.raises(ValueError, match="known provider cost requires"):
        _costs(provider_cost=None, provider_cost_measurement=MeasurementQuality.EXACT)


def test_task_utility_must_be_bounded_and_finite() -> None:
    with pytest.raises(ValueError, match=r"in \[0, 1\]"):
        _outcome(utility=1.5)
    with pytest.raises(ValueError, match=r"in \[0, 1\]"):
        _outcome(utility=float("nan"))


def test_provider_attempts_and_successful_responses_are_distinct() -> None:
    costs = _costs(provider_attempts=3, successful_responses=2, model_call_actions=3)
    vector = build_reward_vector(_outcome(), costs)
    assert vector.provider_attempts == 3
    assert vector.successful_responses == 2
    assert vector.call_cost_ratio == pytest.approx(1.0)


def test_reward_weights_must_be_explicit_nonnegative_values() -> None:
    with pytest.raises(ValueError, match="task_utility weight must be positive"):
        RewardWeights(task_utility=0.0)
    with pytest.raises(ValueError, match="finite non-negative"):
        RewardWeights(task_utility=1.0, tokens=-0.1)


def test_serialized_reward_vector_is_json_friendly() -> None:
    vector = build_reward_vector(_outcome(), _costs())
    payload = vector.to_dict()
    assert payload["outcome_status"] == "determinate"
    assert payload["token_measurement"] == "exact"
    assert payload["provider_cost_currency"] == "USD"
