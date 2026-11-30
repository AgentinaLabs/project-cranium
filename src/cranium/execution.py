"""Controlled Call Manager for Project Cranium.

Enforces execution permissions, rate/call limits, timeout constraints, and model
whitelisting before delegating calls to the underlying model adapter.
"""

from __future__ import annotations

from cranium.adapters.base import ModelAdapter
from cranium.telemetry import ExecutionEventType, ExecutionTrace, redact_prompt
from cranium.types import IncomingRequest, ModelResponse, OutgoingModelRequest


class CallExecutionError(Exception):
    """Base exception for call execution failures."""

    pass


class UnauthorizedCallError(CallExecutionError):
    """Raised when an unauthorized model or disallowed parameter is requested."""

    pass


class CallLimitExceededError(CallExecutionError):
    """Raised when the number of model calls exceeds permitted limits."""

    pass


class ControlledCallManager:
    """Validates, authorizes, and executes model requests through the adapter layer."""

    def __init__(self, adapter: ModelAdapter) -> None:
        self.adapter = adapter

    def validate_call(
        self,
        model_request: OutgoingModelRequest,
        original_request: IncomingRequest,
        current_calls_made: int,
    ) -> tuple[bool, str | None]:
        """Validate an outgoing call against execution limits and permissions.

        Returns (is_valid, rejection_reason).
        """
        # Check call quota
        if current_calls_made >= original_request.max_permitted_calls:
            return (
                False,
                f"Call quota exceeded: {current_calls_made}/"
                f"{original_request.max_permitted_calls} permitted.",
            )

        # Check model whitelist
        if model_request.model_id not in original_request.allowed_models:
            return (
                False,
                f"Unauthorized model '{model_request.model_id}'. "
                f"Allowed: {original_request.allowed_models}",
            )

        # Check adapter support
        if not self.adapter.supports_model(model_request.model_id):
            return (
                False,
                f"Adapter does not support requested model '{model_request.model_id}'.",
            )

        # Check prompt validity
        if not model_request.prompt.strip():
            return (
                False,
                "Model call rejected: Outgoing prompt cannot be empty.",
            )

        return True, None

    def execute(
        self,
        model_request: OutgoingModelRequest,
        original_request: IncomingRequest,
        current_calls_made: int,
        trace: ExecutionTrace | None = None,
    ) -> ModelResponse:
        """Validate and dispatch a controlled model call via the adapter."""
        is_valid, rejection_reason = self.validate_call(
            model_request=model_request,
            original_request=original_request,
            current_calls_made=current_calls_made,
        )

        if not is_valid:
            if trace:
                trace.record(
                    ExecutionEventType.CALL_REJECTED,
                    details={
                        "call_id": model_request.call_id,
                        "model_id": model_request.model_id,
                        "reason": rejection_reason,
                    },
                )
            if "quota exceeded" in (rejection_reason or "").lower():
                raise CallLimitExceededError(rejection_reason)
            raise UnauthorizedCallError(rejection_reason)

        if trace:
            trace.record(
                ExecutionEventType.CALL_INITIATED,
                details={
                    "call_id": model_request.call_id,
                    "model_id": model_request.model_id,
                    "prompt_summary": redact_prompt(
                        model_request.prompt,
                        preserve_full=trace.preserve_full_prompts,
                    ),
                    "temperature": model_request.temperature,
                    "max_tokens": model_request.max_tokens,
                },
            )

        # Execute call via provider adapter
        response: ModelResponse = self.adapter.execute_call(model_request)

        if trace:
            trace.record(
                ExecutionEventType.RESPONSE_RECEIVED,
                details={
                    "call_id": response.call_id,
                    "model_id": response.model_id,
                    "latency_ms": response.latency_ms,
                    "token_usage": response.token_usage,
                    "finish_reason": response.finish_reason,
                },
            )

        return response
