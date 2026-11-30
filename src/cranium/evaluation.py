"""Response processing and evaluation interfaces for Project Cranium.

NOTE: The provisional evaluator provided here is a simple structural and
heuristic check for initial prototype verification. It DOES NOT represent a
validated natural language quality metric or benchmark evaluation.
"""

from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from typing import Any

from cranium.types import EvaluationResult, ModelResponse


class ResponseEvaluator(ABC):
    """Abstract interface for evaluating observable model responses."""

    @abstractmethod
    def evaluate(
        self, response: ModelResponse, criteria: dict[str, Any] | None = None
    ) -> EvaluationResult:
        """Evaluate a model response and output an EvaluationResult."""
        pass


class ProvisionalRuleEvaluator(ResponseEvaluator):
    """Provisional heuristic evaluator for prototype validation.

    IMPORTANT: This implementation relies purely on observable surface heuristics
    (e.g., non-empty content, length thresholds, finish reasons) to demonstrate the
    evaluation loop. It is explicitly not a formal or validated quality metric.
    """

    def __init__(self, min_length: int = 1, max_length: int = 50000) -> None:
        self.min_length = min_length
        self.max_length = max_length

    def evaluate(
        self, response: ModelResponse, criteria: dict[str, Any] | None = None
    ) -> EvaluationResult:
        content = response.content.strip()
        criteria = criteria or {}

        # Basic structural checks
        is_non_empty = len(content) >= self.min_length
        within_bounds = len(content) <= self.max_length
        finish_ok = response.finish_reason in ("stop", "completed", "length")

        # Optional required substring check
        required_substr = criteria.get("required_substring")
        has_required = True
        if required_substr:
            has_required = required_substr in content

        accepted = is_non_empty and within_bounds and finish_ok and has_required

        # Simple normalized provisional score (purely demonstrative)
        score = 1.0 if accepted else 0.0

        feedback = (
            "Response satisfies provisional structural criteria."
            if accepted
            else (
                "Response failed provisional checks "
                "(empty, out of bounds, or missing required token)."
            )
        )

        return EvaluationResult(
            evaluation_id=str(uuid.uuid4()),
            score=score,
            accepted=accepted,
            feedback=feedback,
            metrics={
                "content_length": len(content),
                "is_non_empty": is_non_empty,
                "finish_reason": response.finish_reason,
                "token_usage": response.token_usage,
            },
            evaluator_name="ProvisionalRuleEvaluator",
        )
