"""Observation and state construction for Project Cranium.

Synthesizes observable states from external requests, interaction history,
model responses, cumulative resource measurements, and evaluation feedback.
Strictly excludes any reference to internal model activations, attention matrices,
or private model reasoning.
"""

from __future__ import annotations

import time
from typing import Any

from cranium.types import (
    EvaluationResult,
    IncomingRequest,
    ModelResponse,
    ObservableState,
    TokenUsageRecord,
)


class StateBuilder:
    """Constructs observable control states for executive policy evaluation."""

    def __init__(self, request: IncomingRequest) -> None:
        self.request = request
        self.history: list[dict[str, Any]] = []
        self._start_monotonic: float = time.monotonic()
        self._cumulative_prompt_tokens: int = 0
        self._cumulative_completion_tokens: int = 0
        self._cumulative_total_tokens: int = 0
        self._has_unknown_tokens: bool = False
        self._has_estimated_tokens: bool = False

    def record_step(
        self,
        step: int,
        action: str,
        response: ModelResponse | None = None,
        evaluation: EvaluationResult | None = None,
    ) -> None:
        """Record an observable step in the interaction history and accumulate resources."""
        token_record: TokenUsageRecord | None = None
        if response is not None:
            token_record = response.get_token_record()
            if token_record.is_unknown:
                self._has_unknown_tokens = True
            elif token_record.is_estimated:
                self._has_estimated_tokens = True
                if token_record.total_tokens is not None:
                    self._cumulative_prompt_tokens += token_record.prompt_tokens or 0
                    self._cumulative_completion_tokens += token_record.completion_tokens or 0
                    self._cumulative_total_tokens += token_record.total_tokens
            else:
                self._cumulative_prompt_tokens += token_record.prompt_tokens or 0
                self._cumulative_completion_tokens += token_record.completion_tokens or 0
                self._cumulative_total_tokens += token_record.total_tokens or 0

        step_summary: dict[str, Any] = {
            "step": step,
            "action": action,
            "timestamp_utc": response.metadata.get("timestamp") if response else None,
            "call_id": response.call_id if response else None,
            "model_id": response.model_id if response else None,
            "token_usage": token_record.to_dict() if token_record else None,
            "evaluation_accepted": evaluation.accepted if evaluation else None,
            "evaluation_score": evaluation.score if evaluation else None,
        }
        self.history.append(step_summary)

    def get_cumulative_token_record(self) -> TokenUsageRecord:
        """Return the aggregated TokenUsageRecord across all completed steps."""
        if self._has_unknown_tokens:
            return TokenUsageRecord(
                prompt_tokens=self._cumulative_prompt_tokens,
                completion_tokens=self._cumulative_completion_tokens,
                total_tokens=self._cumulative_total_tokens,
                is_unknown=True,
            )
        return TokenUsageRecord(
            prompt_tokens=self._cumulative_prompt_tokens,
            completion_tokens=self._cumulative_completion_tokens,
            total_tokens=self._cumulative_total_tokens,
            is_estimated=self._has_estimated_tokens,
            is_unknown=False,
        )

    def build_state(
        self,
        step: int,
        total_calls_made: int,
        latest_response: ModelResponse | None = None,
        latest_evaluation: EvaluationResult | None = None,
        additional_constraints: dict[str, Any] | None = None,
    ) -> ObservableState:
        """Construct an immutable ObservableState snapshot with resource observability."""
        constraints = {
            "max_permitted_calls": self.request.max_permitted_calls,
            "allowed_models": list(self.request.allowed_models),
            "timeout_seconds": self.request.timeout_seconds,
            "max_cumulative_tokens": self.request.max_cumulative_tokens,
        }
        if additional_constraints:
            constraints.update(additional_constraints)

        cumulative_tokens = self.get_cumulative_token_record()
        elapsed_seconds = max(0.0, time.monotonic() - self._start_monotonic)
        remaining_calls = max(0, self.request.max_permitted_calls - total_calls_made)

        remaining_tokens: int | None = None
        if self.request.max_cumulative_tokens is not None and not cumulative_tokens.is_unknown:
            remaining_tokens = max(
                0, self.request.max_cumulative_tokens - (cumulative_tokens.total_tokens or 0)
            )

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
            cumulative_token_usage=cumulative_tokens,
            elapsed_time_seconds=elapsed_seconds,
            remaining_call_budget=remaining_calls,
            remaining_token_budget=remaining_tokens,
        )
