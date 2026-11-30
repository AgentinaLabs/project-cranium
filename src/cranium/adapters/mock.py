"""Mock model adapter for Project Cranium testing and offline execution."""

from __future__ import annotations

import time
from collections.abc import Callable

from cranium.adapters.base import ModelAdapter
from cranium.types import ModelResponse, OutgoingModelRequest


class MockModelAdapter(ModelAdapter):
    """Deterministic, credential-free model adapter for testing and verification.

    Operates entirely offline without external network calls or secrets.
    Allows configuring canned responses or custom response generation functions.
    """

    def __init__(
        self,
        default_response: str = "Mock LLM output: Request successfully processed.",
        supported_models: list[str] | None = None,
        simulated_latency_ms: float = 1.0,
        response_generator: Callable[[OutgoingModelRequest], str] | None = None,
    ) -> None:
        self.default_response = default_response
        self.supported_models = supported_models or ["mock-model", "default", "test-model"]
        self.simulated_latency_ms = simulated_latency_ms
        self.response_generator = response_generator
        self.call_history: list[OutgoingModelRequest] = []

    def supports_model(self, model_id: str) -> bool:
        """Verify model support against configured list."""
        return model_id in self.supported_models

    def execute_call(self, request: OutgoingModelRequest) -> ModelResponse:
        """Simulate an LLM invocation deterministically."""
        self.call_history.append(request)

        # Approximate token usage (roughly 1 token per 4 characters)
        prompt_tokens = max(1, len(request.prompt) // 4)

        if self.response_generator:
            content = self.response_generator(request)
        else:
            content = f"{self.default_response} [Prompt: '{request.prompt[:20]}...']"

        completion_tokens = max(1, len(content) // 4)

        # Optional simulated delay for timing tests
        if self.simulated_latency_ms > 0:
            time.sleep(self.simulated_latency_ms / 1000.0)

        return ModelResponse(
            call_id=request.call_id,
            model_id=request.model_id,
            content=content,
            finish_reason="stop",
            token_usage={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            latency_ms=self.simulated_latency_ms,
            metadata={"adapter": "MockModelAdapter", "offline": True},
        )
