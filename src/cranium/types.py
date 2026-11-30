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
class IncomingRequest:
    """External request received by the Cranium gateway."""

    prompt: str
    caller_id: str = "anonymous"
    request_id: str = ""
    max_permitted_calls: int = 3
    timeout_seconds: float = 30.0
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
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelResponse:
    """Observable response received from the model adapter."""

    call_id: str
    model_id: str
    content: str
    finish_reason: str = "stop"
    token_usage: dict[str, int] = field(
        default_factory=lambda: {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
    )
    latency_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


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
    observable model outputs, and evaluation metrics. Does not contain
    internal LLM activations, hidden states, or private model reasoning.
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


@dataclass(frozen=True)
class ControlDecision:
    """Executive decision emitted by the policy engine."""

    action: ControlAction
    model_request: OutgoingModelRequest | None = None
    final_output: str | None = None
    rejection_reason: str | None = None
    decision_metadata: dict[str, Any] = field(default_factory=dict)
