"""Controlled Call Manager for Project Cranium.

Enforces execution permissions, rate/call limits, cumulative token budgets,
and real-time request deadlines before delegating calls to the underlying model adapter.
"""

from __future__ import annotations

import concurrent.futures
import math
from dataclasses import replace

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


class CallTimeoutError(CallExecutionError):
    """Raised when a model call exceeds its allocated real-time deadline.

    NOTE ON SYNCHRONOUS CANCELLATION:
    In Python, synchronous worker threads executing blocking operations cannot be
    forcibly cancelled at the OS thread level without cooperative interruption or
    native transport cancellation. This timeout enforces a strict caller-facing
    deadline at the control layer and isolates the execution state: any late
    response produced by an abandoned thread is discarded and cannot mutate the
    gateway state. Genuine cancellation requires an asynchronous transport or
    provider-native cancellation handles.
    """

    def __init__(
        self,
        message: str,
        timeout_seconds: float,
        is_provider_cancelled: bool = False,
    ) -> None:
        super().__init__(message)
        self.timeout_seconds = timeout_seconds
        self.is_provider_cancelled = is_provider_cancelled


class TokenBudgetExceededError(CallExecutionError):
    """Raised when a request-wide cumulative token budget would be exceeded."""

    def __init__(self, message: str, required_tokens: int, remaining_budget: int) -> None:
        super().__init__(message)
        self.required_tokens = required_tokens
        self.remaining_budget = remaining_budget


def estimate_prompt_tokens(prompt: str) -> int:
    """Heuristic approximation of prompt tokens (roughly 1 token per 4 characters)."""
    return max(1, len(prompt.strip()) // 4)


class ControlledCallManager:
    """Validates, authorizes, and executes model requests through the adapter layer."""

    def __init__(self, adapter: ModelAdapter) -> None:
        self.adapter = adapter
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=8,
            thread_name_prefix="cranium-call-worker",
        )
        self._abandoned_call_ids: set[str] = set()

    def shutdown(self, wait: bool = False) -> None:
        """Shut down the underlying worker executor."""
        self._executor.shutdown(wait=wait, cancel_futures=True)

    def validate_call(
        self,
        model_request: OutgoingModelRequest,
        original_request: IncomingRequest,
        current_calls_made: int,
        current_cumulative_tokens: int | None = 0,
    ) -> tuple[bool, str | None]:
        """Validate an outgoing call against quotas, whitelists, and token budget."""
        # Validate the request envelope before inspecting fields or dispatching.
        if not isinstance(model_request, OutgoingModelRequest):
            return False, "Model call rejected: expected an OutgoingModelRequest."
        if not isinstance(model_request.call_id, str) or not model_request.call_id.strip():
            return False, "Model call rejected: call_id must be a non-empty string."
        if not isinstance(model_request.request_id, str) or not model_request.request_id.strip():
            return False, "Model call rejected: request_id must be a non-empty string."
        if original_request.request_id and model_request.request_id != original_request.request_id:
            return False, "Model call rejected: request_id does not match the active request."
        if not isinstance(model_request.model_id, str) or not model_request.model_id.strip():
            return False, "Model call rejected: model_id must be a non-empty string."
        if not isinstance(model_request.prompt, str) or not model_request.prompt.strip():
            return False, "Model call rejected: Outgoing prompt cannot be empty."
        if (
            isinstance(model_request.timeout_seconds, bool)
            or not isinstance(model_request.timeout_seconds, (int, float))
            or not math.isfinite(model_request.timeout_seconds)
            or model_request.timeout_seconds <= 0
        ):
            return False, "Model call rejected: timeout_seconds must be finite and positive."
        if model_request.temperature is not None and (
            isinstance(model_request.temperature, bool)
            or not isinstance(model_request.temperature, (int, float))
            or not math.isfinite(model_request.temperature)
            or not 0.0 <= model_request.temperature <= 2.0
        ):
            return False, "Model call rejected: temperature must be finite and between 0 and 2."
        if model_request.max_tokens is not None and (
            isinstance(model_request.max_tokens, bool)
            or not isinstance(model_request.max_tokens, int)
            or model_request.max_tokens < 1
        ):
            return False, "Model call rejected: max_tokens must be a positive integer or None."
        if model_request.estimated_prompt_tokens is not None and (
            isinstance(model_request.estimated_prompt_tokens, bool)
            or not isinstance(model_request.estimated_prompt_tokens, int)
            or model_request.estimated_prompt_tokens < 1
        ):
            return (
                False,
                "Model call rejected: estimated_prompt_tokens must be a positive integer.",
            )
        if not isinstance(model_request.stop_sequences, list) or any(
            not isinstance(sequence, str) or not sequence
            for sequence in model_request.stop_sequences
        ):
            return (
                False,
                "Model call rejected: stop_sequences must be a list of non-empty strings.",
            )
        if not isinstance(model_request.metadata, dict):
            return False, "Model call rejected: metadata must be a dictionary."

        # 1. Check call quota
        if current_calls_made >= original_request.max_permitted_calls:
            return (
                False,
                f"Call quota exceeded: {current_calls_made}/"
                f"{original_request.max_permitted_calls} permitted.",
            )

        # 2. Check model whitelist
        if model_request.model_id not in original_request.allowed_models:
            return (
                False,
                f"Unauthorized model '{model_request.model_id}'. "
                f"Allowed: {original_request.allowed_models}",
            )

        # 3. Check adapter capability
        if not self.adapter.supports_model(model_request.model_id):
            return (
                False,
                f"Adapter does not support requested model '{model_request.model_id}'.",
            )

        # 5. Check cumulative token budget reservation. A ceiling cannot be
        # enforced if the provider output allowance is unbounded/unspecified.
        if original_request.max_cumulative_tokens is not None:
            if model_request.max_tokens is None:
                return (
                    False,
                    "Token budget exceeded: max_tokens must be explicitly bounded "
                    "when max_cumulative_tokens is active.",
                )
            prompt_est = (
                model_request.estimated_prompt_tokens
                if model_request.estimated_prompt_tokens is not None
                else estimate_prompt_tokens(model_request.prompt)
            )
            output_allowance = model_request.max_tokens or 0
            required_reservation = prompt_est + output_allowance
            if current_cumulative_tokens is None:
                return (
                    False,
                    "Token budget exceeded: previous token usage is unknown, so remaining "
                    "budget cannot be verified safely.",
                )
            remaining_budget = max(
                0, original_request.max_cumulative_tokens - current_cumulative_tokens
            )

            if required_reservation > remaining_budget:
                return (
                    False,
                    f"Token budget exceeded: reservation ({required_reservation} tokens: "
                    f"{prompt_est} prompt + {output_allowance} max_output) exceeds "
                    f"remaining budget ({remaining_budget} tokens of "
                    f"{original_request.max_cumulative_tokens} limit).",
                )

        return True, None

    def execute(
        self,
        model_request: OutgoingModelRequest,
        original_request: IncomingRequest,
        current_calls_made: int,
        current_cumulative_tokens: int | None = 0,
        trace: ExecutionTrace | None = None,
        effective_timeout: float | None = None,
    ) -> ModelResponse:
        """Validate, authorize, and dispatch a controlled model call with timeout bounds."""
        is_valid, rejection_reason = self.validate_call(
            model_request=model_request,
            original_request=original_request,
            current_calls_made=current_calls_made,
            current_cumulative_tokens=current_cumulative_tokens,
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
            reason_lower = (rejection_reason or "").lower()
            if "token budget exceeded" in reason_lower:
                prompt_est = (
                    model_request.estimated_prompt_tokens
                    if model_request.estimated_prompt_tokens is not None
                    else estimate_prompt_tokens(model_request.prompt)
                )
                required = prompt_est + (model_request.max_tokens or 0)
                remaining = (
                    max(0, original_request.max_cumulative_tokens - current_cumulative_tokens)
                    if current_cumulative_tokens is not None
                    else 0
                )
                raise TokenBudgetExceededError(rejection_reason or "", required, remaining)
            if "call quota exceeded" in reason_lower:
                raise CallLimitExceededError(rejection_reason)
            raise UnauthorizedCallError(rejection_reason)

        timeout = (
            effective_timeout
            if effective_timeout is not None
            else min(model_request.timeout_seconds, original_request.timeout_seconds)
        )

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
                    "timeout_seconds": timeout,
                },
            )

        # Dispatch call with bounded real-time deadline
        # Pass the effective gateway deadline through to adapters that support
        # provider-side transport timeouts, while retaining the outer wait bound.
        dispatch_request = replace(model_request, timeout_seconds=timeout)
        future = self._executor.submit(self.adapter.execute_call, dispatch_request)
        try:
            response: ModelResponse = future.result(timeout=timeout)
        except concurrent.futures.TimeoutError as exc:
            # Mark call as abandoned so late responses cannot mutate state
            self._abandoned_call_ids.add(model_request.call_id)
            if trace:
                trace.record(
                    ExecutionEventType.CALL_TIMED_OUT,
                    details={
                        "call_id": model_request.call_id,
                        "model_id": model_request.model_id,
                        "timeout_seconds": timeout,
                        "is_provider_cancelled": False,
                    },
                )
            raise CallTimeoutError(
                f"Model call '{model_request.call_id}' exceeded deadline of {timeout:.2f}s.",
                timeout_seconds=timeout,
                is_provider_cancelled=False,
            ) from exc

        # If call was abandoned during a previous cycle, reject response
        if model_request.call_id in self._abandoned_call_ids:
            raise CallExecutionError(
                f"Response for abandoned call '{model_request.call_id}' arrived late "
                "and was discarded."
            )

        if trace:
            token_rec = response.get_token_record()
            trace.record(
                ExecutionEventType.RESPONSE_RECEIVED,
                details={
                    "call_id": response.call_id,
                    "model_id": response.model_id,
                    "latency_ms": response.latency_ms,
                    "token_usage": token_rec.to_dict(),
                    "finish_reason": response.finish_reason,
                },
            )

        return response
