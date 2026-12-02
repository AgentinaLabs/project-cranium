"""Outcome assessment and multi-objective reward accounting.

This module deliberately does not infer task correctness from gateway status or
from the provisional structural evaluator. A benchmark or independently
validated evaluator must provide the task-utility assessment. Resource costs
remain separate components until an experiment explicitly chooses a scalar
trade-off.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any


class OutcomeStatus(StrEnum):
    """Evidence status for the task-level outcome."""

    DETERMINATE = "determinate"
    INDETERMINATE = "indeterminate"
    INFRASTRUCTURE_FAILURE = "infrastructure_failure"
    CONSTRAINT_VIOLATION = "constraint_violation"


class MeasurementQuality(StrEnum):
    """Provenance quality for measured resource quantities."""

    EXACT = "exact"
    ESTIMATED = "estimated"
    UNKNOWN = "unknown"


class RewardUnavailableError(ValueError):
    """Raised when a valid scalar reward cannot be derived from the evidence."""


def _require_nonempty(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _require_nonnegative_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def _require_finite_nonnegative(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite non-negative number")
    if not math.isfinite(float(value)) or value < 0:
        raise ValueError(f"{name} must be a finite non-negative number")


@dataclass(frozen=True)
class OutcomeAssessment:
    """Task-level outcome supplied by a benchmark or validated evaluator.

    ``task_utility`` is in [0, 1]. For the current M5 exact-answer tasks it is
    1.0 for a correct final answer and 0.0 for a determinate unsuccessful task.
    It must be None for infrastructure failures, indeterminate outcomes, and
    constraint violations. ``independent_of_policy`` must be true for policy
    training; provisional self-evaluation is not independent ground truth.
    """

    trajectory_id: str
    task_id: str
    status: OutcomeStatus
    task_utility: float | None
    evaluator_id: str
    evaluator_version: str
    independent_of_policy: bool
    outcome_code: str
    request_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready independent outcome label."""
        data = asdict(self)
        data["status"] = self.status.value
        return data

    def __post_init__(self) -> None:
        _require_nonempty(self.trajectory_id, "trajectory_id")
        _require_nonempty(self.task_id, "task_id")
        _require_nonempty(self.evaluator_id, "evaluator_id")
        _require_nonempty(self.evaluator_version, "evaluator_version")
        _require_nonempty(self.outcome_code, "outcome_code")
        if self.request_id is not None:
            _require_nonempty(self.request_id, "request_id")
        if not isinstance(self.status, OutcomeStatus):
            raise ValueError("status must be an OutcomeStatus")
        if not isinstance(self.independent_of_policy, bool):
            raise ValueError("independent_of_policy must be a boolean")

        if self.status == OutcomeStatus.DETERMINATE:
            if self.task_utility is None:
                raise ValueError("determinate outcomes require task_utility")
            if isinstance(self.task_utility, bool) or not isinstance(
                self.task_utility, (int, float)
            ):
                raise ValueError("task_utility must be a finite number in [0, 1]")
            if not math.isfinite(float(self.task_utility)) or not 0.0 <= self.task_utility <= 1.0:
                raise ValueError("task_utility must be a finite number in [0, 1]")
        elif self.task_utility is not None:
            raise ValueError("non-determinate outcomes must not receive task_utility")


@dataclass(frozen=True)
class EpisodeCostMetrics:
    """Measured episode resource use, retaining unknowns instead of zero-filling.

    ``model_call_actions`` counts policy CALL_MODEL decisions.
    ``provider_attempts`` counts outbound adapter attempts (including attempts
    that time out or fail). ``successful_responses`` counts returned responses.
    These are intentionally distinct from GatewayResponse.calls_made, which
    currently counts only successful adapter responses.
    """

    model_call_actions: int
    provider_attempts: int
    successful_responses: int
    call_budget: int
    total_tokens: int | None
    token_measurement: MeasurementQuality
    token_budget: int | None
    elapsed_ms: float
    deadline_ms: float | None
    provider_cost: float | None = None
    provider_cost_measurement: MeasurementQuality = MeasurementQuality.UNKNOWN
    provider_cost_currency: str | None = None
    provider_cost_budget: float | None = None

    def __post_init__(self) -> None:
        for name in (
            "model_call_actions",
            "provider_attempts",
            "successful_responses",
        ):
            _require_nonnegative_int(getattr(self, name), name)
        if self.provider_attempts > self.model_call_actions:
            raise ValueError("provider_attempts cannot exceed model_call_actions")
        if self.successful_responses > self.provider_attempts:
            raise ValueError("successful_responses cannot exceed provider_attempts")
        if (
            isinstance(self.call_budget, bool)
            or not isinstance(self.call_budget, int)
            or self.call_budget < 1
        ):
            raise ValueError("call_budget must be a positive integer")
        if self.token_budget is not None:
            if (
                isinstance(self.token_budget, bool)
                or not isinstance(self.token_budget, int)
                or self.token_budget < 1
            ):
                raise ValueError("token_budget must be a positive integer when supplied")
        if not isinstance(self.token_measurement, MeasurementQuality):
            raise ValueError("token_measurement must be a MeasurementQuality")
        if self.token_measurement == MeasurementQuality.UNKNOWN:
            if self.total_tokens is not None:
                raise ValueError("unknown token measurement must not carry total_tokens")
        else:
            _require_nonnegative_int(self.total_tokens, "total_tokens")
        _require_finite_nonnegative(self.elapsed_ms, "elapsed_ms")
        if self.deadline_ms is not None:
            _require_finite_nonnegative(self.deadline_ms, "deadline_ms")
            if self.deadline_ms == 0:
                raise ValueError("deadline_ms must be positive when supplied")

        if not isinstance(self.provider_cost_measurement, MeasurementQuality):
            raise ValueError("provider_cost_measurement must be a MeasurementQuality")
        if self.provider_cost_measurement == MeasurementQuality.UNKNOWN:
            if self.provider_cost is not None:
                raise ValueError("unknown provider cost must not carry provider_cost")
            if self.provider_cost_currency is not None:
                _require_nonempty(self.provider_cost_currency, "provider_cost_currency")
        else:
            if self.provider_cost is None:
                raise ValueError("known provider cost requires provider_cost")
            _require_finite_nonnegative(self.provider_cost, "provider_cost")
            _require_nonempty(self.provider_cost_currency or "", "provider_cost_currency")
        if self.provider_cost_budget is not None:
            _require_finite_nonnegative(self.provider_cost_budget, "provider_cost_budget")
            if self.provider_cost_budget == 0:
                raise ValueError("provider_cost_budget must be positive when supplied")
            if self.provider_cost_currency is None:
                raise ValueError("provider_cost_budget requires a known currency")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready resource measurement record."""
        data = asdict(self)
        data["token_measurement"] = self.token_measurement.value
        data["provider_cost_measurement"] = self.provider_cost_measurement.value
        return data


@dataclass(frozen=True)
class ProviderCostAssessment:
    """Externally reconciled or explicitly estimated provider cost for one episode.

    Exact amounts should come from provider billing/usage reconciliation. Estimated
    amounts must cite a versioned price schedule. No default currency or price is
    assumed; unknown cost is represented by absence of a record.
    """

    trajectory_id: str
    provider_cost: float
    measurement: MeasurementQuality
    currency: str
    source_id: str
    source_version: str
    provider_cost_budget: float | None = None

    def __post_init__(self) -> None:
        _require_nonempty(self.trajectory_id, "trajectory_id")
        _require_finite_nonnegative(self.provider_cost, "provider_cost")
        if self.measurement not in (MeasurementQuality.EXACT, MeasurementQuality.ESTIMATED):
            raise ValueError("provider cost assessment must be exact or estimated")
        _require_nonempty(self.currency, "currency")
        _require_nonempty(self.source_id, "source_id")
        _require_nonempty(self.source_version, "source_version")
        if self.provider_cost_budget is not None:
            _require_finite_nonnegative(self.provider_cost_budget, "provider_cost_budget")
            if self.provider_cost_budget == 0:
                raise ValueError("provider_cost_budget must be positive when supplied")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["measurement"] = self.measurement.value
        return data


@dataclass(frozen=True)
class RewardWeights:
    """Explicit scalarisation weights; there are intentionally no defaults.

    Resource weights apply to costs normalized by the corresponding request
    budgets. Estimated measurements require explicit opt-in. The weights are
    experiment choices, not universal constants.
    """

    task_utility: float
    provider_attempts: float = 0.0
    tokens: float = 0.0
    latency: float = 0.0
    provider_cost: float = 0.0
    allow_estimated_tokens: bool = False
    allow_estimated_provider_cost: bool = False

    def __post_init__(self) -> None:
        for name in ("task_utility", "provider_attempts", "tokens", "latency", "provider_cost"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} weight must be a finite non-negative number")
            if not math.isfinite(float(value)) or value < 0:
                raise ValueError(f"{name} weight must be a finite non-negative number")
        if self.task_utility <= 0:
            raise ValueError("task_utility weight must be positive")
        if not isinstance(self.allow_estimated_tokens, bool):
            raise ValueError("allow_estimated_tokens must be a boolean")
        if not isinstance(self.allow_estimated_provider_cost, bool):
            raise ValueError("allow_estimated_provider_cost must be a boolean")


@dataclass(frozen=True)
class RewardVector:
    """Outcome utility and independently retained operational cost components."""

    trajectory_id: str
    task_id: str
    outcome_status: OutcomeStatus
    task_utility: float | None
    evaluator_id: str
    evaluator_version: str
    outcome_code: str
    independent_of_policy: bool
    training_eligible: bool
    exclusion_code: str | None
    model_call_actions: int
    provider_attempts: int
    successful_responses: int
    call_cost_ratio: float
    total_tokens: int | None
    token_measurement: MeasurementQuality
    token_cost_ratio: float | None
    elapsed_ms: float
    latency_cost_ratio: float | None
    provider_cost: float | None
    provider_cost_measurement: MeasurementQuality
    provider_cost_currency: str | None
    provider_cost_ratio: float | None
    request_id: str | None = None

    def scalarize(self, weights: RewardWeights) -> float:
        """Return a scalar only when the outcome and requested cost evidence exist."""
        if not self.training_eligible or self.task_utility is None:
            raise RewardUnavailableError(
                self.exclusion_code or "episode is not eligible for policy training"
            )

        reward = float(weights.task_utility) * float(self.task_utility)
        if weights.provider_attempts:
            reward -= float(weights.provider_attempts) * self.call_cost_ratio
        if weights.tokens:
            if self.token_cost_ratio is None:
                raise RewardUnavailableError(
                    "token cost is unknown or no token budget was supplied"
                )
            if (
                self.token_measurement == MeasurementQuality.ESTIMATED
                and not weights.allow_estimated_tokens
            ):
                raise RewardUnavailableError(
                    "estimated token usage is not enabled for scalarization"
                )
            reward -= float(weights.tokens) * self.token_cost_ratio
        if weights.latency:
            if self.latency_cost_ratio is None:
                raise RewardUnavailableError("latency cost requires a configured deadline")
            reward -= float(weights.latency) * self.latency_cost_ratio
        if weights.provider_cost:
            if self.provider_cost_ratio is None:
                raise RewardUnavailableError(
                    "provider cost is unknown or no cost budget was supplied"
                )
            if (
                self.provider_cost_measurement == MeasurementQuality.ESTIMATED
                and not weights.allow_estimated_provider_cost
            ):
                raise RewardUnavailableError(
                    "estimated provider cost is not enabled for scalarization"
                )
            reward -= float(weights.provider_cost) * self.provider_cost_ratio
        if not math.isfinite(reward):
            raise RewardUnavailableError("scalarized reward is not finite")
        return reward

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["outcome_status"] = self.outcome_status.value
        data["token_measurement"] = self.token_measurement.value
        data["provider_cost_measurement"] = self.provider_cost_measurement.value
        return data


def build_reward_vector(
    outcome: OutcomeAssessment,
    costs: EpisodeCostMetrics,
) -> RewardVector:
    """Combine independent task outcome and measured costs without scalarizing."""
    if outcome.trajectory_id.strip() == "":
        raise ValueError("trajectory_id must be non-empty")

    training_eligible = (
        outcome.status == OutcomeStatus.DETERMINATE and outcome.independent_of_policy
    )
    exclusion_code = None
    if outcome.status != OutcomeStatus.DETERMINATE:
        exclusion_code = f"outcome_{outcome.status.value}"
    elif not outcome.independent_of_policy:
        exclusion_code = "outcome_not_independent_of_policy"

    token_ratio = None
    if costs.total_tokens is not None and costs.token_budget is not None:
        token_ratio = costs.total_tokens / costs.token_budget

    latency_ratio = None
    if costs.deadline_ms is not None:
        latency_ratio = costs.elapsed_ms / costs.deadline_ms

    provider_cost_ratio = None
    if costs.provider_cost is not None and costs.provider_cost_budget is not None:
        provider_cost_ratio = costs.provider_cost / costs.provider_cost_budget

    return RewardVector(
        trajectory_id=outcome.trajectory_id,
        task_id=outcome.task_id,
        outcome_status=outcome.status,
        task_utility=(float(outcome.task_utility) if outcome.task_utility is not None else None),
        evaluator_id=outcome.evaluator_id,
        evaluator_version=outcome.evaluator_version,
        outcome_code=outcome.outcome_code,
        independent_of_policy=outcome.independent_of_policy,
        training_eligible=training_eligible,
        exclusion_code=exclusion_code,
        model_call_actions=costs.model_call_actions,
        provider_attempts=costs.provider_attempts,
        successful_responses=costs.successful_responses,
        call_cost_ratio=costs.provider_attempts / costs.call_budget,
        total_tokens=costs.total_tokens,
        token_measurement=costs.token_measurement,
        token_cost_ratio=token_ratio,
        elapsed_ms=float(costs.elapsed_ms),
        latency_cost_ratio=latency_ratio,
        provider_cost=(float(costs.provider_cost) if costs.provider_cost is not None else None),
        provider_cost_measurement=costs.provider_cost_measurement,
        provider_cost_currency=costs.provider_cost_currency,
        provider_cost_ratio=provider_cost_ratio,
        request_id=outcome.request_id,
    )
