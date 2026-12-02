"""Core typed data structures for Project Cranium.

All data structures represent observable states, inputs, outputs, and control
decisions across Cranium's executive control boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any


class ControlAction(StrEnum):
    """Permitted control actions that can be taken by an executive policy."""

    CALL_MODEL = "CALL_MODEL"
    ACCEPT_RESPONSE = "ACCEPT_RESPONSE"
    REJECT_REQUEST = "REJECT_REQUEST"


@dataclass(frozen=True)
class TokenUsageRecord:
    """Typed record of observable token consumption.

    Explicitly distinguishes between verified provider-reported token counts,
    estimated values, and unknown token usage, avoiding sentinel dictionaries.
    """

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    is_estimated: bool = False
    is_unknown: bool = False

    @property
    def has_exact_counts(self) -> bool:
        """Check whether all three exact provider-reported counts are available."""
        counts = (self.prompt_tokens, self.completion_tokens, self.total_tokens)
        return (
            not self.is_unknown
            and not self.is_estimated
            and all(
                isinstance(value, int) and not isinstance(value, bool) and value >= 0
                for value in counts
            )
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert token record to dictionary for telemetry and metadata."""
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "is_estimated": self.is_estimated,
            "is_unknown": self.is_unknown,
        }


@dataclass(frozen=True)
class IncomingRequest:
    """External request received by the Cranium gateway."""

    prompt: str
    caller_id: str = "anonymous"
    request_id: str = ""
    max_permitted_calls: int = 3
    timeout_seconds: float = 30.0
    max_cumulative_tokens: int | None = None
    allowed_models: list[str] = field(default_factory=lambda: ["mock-model", "default"])
    metadata: dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass(frozen=True)
class OutgoingModelRequest:
    """Controlled request dispatched to the model adapter."""

    call_id: str
    request_id: str
    model_id: str
    prompt: str
    system_instruction: str | None = None
    temperature: float | None = 0.7
    max_tokens: int | None = 1024
    stop_sequences: list[str] = field(default_factory=list)
    timeout_seconds: float = 15.0
    estimated_prompt_tokens: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelResponse:
    """Observable response received from the model adapter."""

    call_id: str
    model_id: str
    content: str
    finish_reason: str = "stop"
    token_usage: dict[str, int] = field(default_factory=dict)
    usage_record: TokenUsageRecord | None = None
    latency_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def get_token_record(self) -> TokenUsageRecord:
        """Return the structured TokenUsageRecord, constructing from token_usage if needed."""
        if self.usage_record is not None:
            return self.usage_record
        raw_counts = {
            "prompt_tokens": self.token_usage.get("prompt_tokens"),
            "completion_tokens": self.token_usage.get("completion_tokens"),
            "total_tokens": self.token_usage.get("total_tokens"),
        }
        counts = {
            name: value
            for name, value in raw_counts.items()
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0
        }
        complete = len(counts) == 3
        return TokenUsageRecord(
            prompt_tokens=counts.get("prompt_tokens"),
            completion_tokens=counts.get("completion_tokens"),
            total_tokens=counts.get("total_tokens"),
            is_estimated=False,
            is_unknown=not complete,
        )


@dataclass(frozen=True)
class EvaluationResult:
    """Outcome of evaluating an observable model response."""

    evaluation_id: str
    score: float | None
    accepted: bool
    feedback: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    evaluator_name: str = "provisional-evaluator"


@dataclass(frozen=True)
class InteractionMetadata:
    """Contextual metadata regarding the interaction session."""

    session_id: str
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ObservableState:
    """Observable interaction state presented to the executive policy engine.

    Strictly constructed from external request data, interaction history,
    observable model outputs, resource measurements, and evaluation metrics.
    Does not contain internal LLM activations, hidden states, or private model reasoning.
    """

    request_id: str
    step: int
    total_calls_made: int
    caller_id: str
    current_prompt: str
    latest_model_response: ModelResponse | None = None
    latest_evaluation: EvaluationResult | None = None
    history_summary: list[dict[str, Any]] = field(default_factory=list)
    active_constraints: dict[str, Any] = field(default_factory=dict)
    cumulative_token_usage: TokenUsageRecord = field(default_factory=TokenUsageRecord)
    elapsed_time_seconds: float = 0.0
    remaining_call_budget: int = 0
    remaining_token_budget: int | None = None


@dataclass(frozen=True)
class ControlDecision:
    """Executive decision emitted by the policy engine."""

    action: ControlAction
    model_request: OutgoingModelRequest | None = None
    final_output: str | None = None
    rejection_reason: str | None = None
    decision_metadata: dict[str, Any] = field(default_factory=dict)
