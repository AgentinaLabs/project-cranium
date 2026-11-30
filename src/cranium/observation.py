"""Observation and state construction for Project Cranium.

Synthesizes observable states from external requests, interaction history,
model responses, and evaluation feedback. Strictly excludes any reference to
internal model activations, attention matrices, or private model reasoning.
"""

from __future__ import annotations

from typing import Any

from cranium.types import EvaluationResult, IncomingRequest, ModelResponse, ObservableState


class StateBuilder:
    """Constructs observable control states for executive policy evaluation."""

    def __init__(self, request: IncomingRequest) -> None:
        self.request = request
        self.history: list[dict[str, Any]] = []

    def record_step(
        self,
        step: int,
        action: str,
        response: ModelResponse | None = None,
        evaluation: EvaluationResult | None = None,
    ) -> None:
        """Record an observable step in the interaction history."""
        step_summary: dict[str, Any] = {
            "step": step,
            "action": action,
            "timestamp_utc": response.metadata.get("timestamp") if response else None,
            "call_id": response.call_id if response else None,
            "model_id": response.model_id if response else None,
            "token_usage": response.token_usage if response else None,
            "evaluation_accepted": evaluation.accepted if evaluation else None,
            "evaluation_score": evaluation.score if evaluation else None,
        }
        self.history.append(step_summary)

    def build_state(
        self,
        step: int,
        total_calls_made: int,
        latest_response: ModelResponse | None = None,
        latest_evaluation: EvaluationResult | None = None,
        additional_constraints: dict[str, Any] | None = None,
    ) -> ObservableState:
        """Construct an immutable ObservableState snapshot."""
        constraints = {
            "max_permitted_calls": self.request.max_permitted_calls,
            "allowed_models": list(self.request.allowed_models),
            "timeout_seconds": self.request.timeout_seconds,
        }
        if additional_constraints:
            constraints.update(additional_constraints)

        return ObservableState(
            request_id=self.request.request_id,
            step=step,
            total_calls_made=total_calls_made,
            caller_id=self.request.caller_id,
            current_prompt=self.request.prompt,
            latest_model_response=latest_response,
            latest_evaluation=latest_evaluation,
            history_summary=list(self.history),
            active_constraints=constraints,
        )
