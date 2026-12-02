"""OpenAI adapter using the official Python SDK Responses API.

Install the optional SDK with ``pip install -e '.[openai]'``. The adapter keeps
provider retries disabled so Cranium's controlled-call manager owns attempt
accounting. The Responses API does not expose stop-sequence support in the
current create contract; non-empty Cranium stop sequences are rejected instead
of being silently ignored.
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import Mapping
from typing import Any

from cranium.adapters.base import ModelAdapter
from cranium.execution import CallExecutionError, CallTimeoutError
from cranium.types import ModelResponse, OutgoingModelRequest, TokenUsageRecord


class OpenAIAdapterConfigurationError(RuntimeError):
    """Raised when the OpenAI adapter cannot be configured safely."""


class OpenAIAdapter(ModelAdapter):
    """Provider adapter for OpenAI text generation through the Responses API.

    Args:
        api_key: Optional OpenAI API key. If omitted, ``OPENAI_API_KEY`` is read.
        client: Optional SDK-compatible client, useful for dependency injection.
        supported_models: Optional exact model allow-list. Without one, common
            OpenAI model namespaces (``gpt-``, ``o1``, ``o3``, ``o4``) are accepted;
            actual availability is confirmed only by the provider request.
    """

    def __init__(
        self,
        api_key: str | None = None,
        *,
        client: Any | None = None,
        supported_models: set[str] | list[str] | tuple[str, ...] | None = None,
    ) -> None:
        self._owns_client = client is None
        self._client = client
        self._supported_models = (
            frozenset(supported_models) if supported_models is not None else None
        )
        if self._supported_models is not None and any(
            not isinstance(model, str) or not model.strip() for model in self._supported_models
        ):
            raise OpenAIAdapterConfigurationError(
                "supported_models must contain only non-empty model identifiers."
            )

        if self._client is None:
            resolved_key = api_key or os.getenv("OPENAI_API_KEY")
            if isinstance(resolved_key, str):
                resolved_key = resolved_key.strip()
            if not resolved_key:
                raise OpenAIAdapterConfigurationError(
                    "OpenAI API key is required. Pass api_key or set OPENAI_API_KEY."
                )
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise OpenAIAdapterConfigurationError(
                    "OpenAI support requires the optional dependency. "
                    "Install Project Cranium with: pip install -e '.[openai]'"
                ) from exc
            self._client = OpenAI(api_key=resolved_key, max_retries=0)

    def supports_model(self, model_id: str) -> bool:
        """Return whether the adapter accepts the configured OpenAI model ID."""
        if not isinstance(model_id, str) or not model_id.strip():
            return False
        normalized = model_id.strip()
        if self._supported_models is not None:
            return normalized in self._supported_models
        lowered = normalized.lower()
        return lowered.startswith(("gpt-", "o1", "o3", "o4"))

    def execute_call(self, request: OutgoingModelRequest) -> ModelResponse:
        """Execute one Responses API call and normalize its observable result."""
        self._validate_request(request)
        if not self.supports_model(request.model_id):
            raise CallExecutionError(
                f"OpenAI adapter does not support model identifier '{request.model_id}'."
            )
        if request.stop_sequences:
            raise CallExecutionError(
                "OpenAI Responses API adapter does not support stop_sequences; "
                "remove them rather than silently changing request semantics."
            )

        kwargs: dict[str, Any] = {
            "model": request.model_id,
            "input": request.prompt,
            # Avoid provider-side response storage by default; Cranium controls
            # its own privacy-minimized trajectory persistence separately.
            "store": False,
        }
        if request.system_instruction:
            kwargs["instructions"] = request.system_instruction
        if request.temperature is not None:
            kwargs["temperature"] = float(request.temperature)
        if request.max_tokens is not None:
            kwargs["max_output_tokens"] = request.max_tokens

        started = time.perf_counter()
        try:
            call_client = (
                self._client.with_options(timeout=float(request.timeout_seconds), max_retries=0)
                if callable(getattr(self._client, "with_options", None))
                else self._client
            )
            response = call_client.responses.create(**kwargs)
        except Exception as exc:
            if self._is_timeout_error(exc):
                raise CallTimeoutError(
                    "OpenAI request exceeded its "
                    f"{request.timeout_seconds:.2f}s transport timeout.",
                    timeout_seconds=float(request.timeout_seconds),
                    is_provider_cancelled=False,
                ) from exc
            code = self._safe_error_code(exc)
            suffix = f", code={code}" if code is not None else ""
            raise CallExecutionError(
                f"OpenAI provider request failed ({type(exc).__name__}{suffix})."
            ) from exc

        latency_ms = max(0.0, (time.perf_counter() - started) * 1000.0)
        content = self._extract_text(response)
        usage_record, token_usage = self._extract_usage(response)
        usage = self._get(response, "usage")
        input_details = self._get(usage, "input_tokens_details")
        cached_input_tokens = self._get(input_details, "cached_tokens")
        if not (
            isinstance(cached_input_tokens, int)
            and not isinstance(cached_input_tokens, bool)
            and cached_input_tokens >= 0
        ):
            cached_input_tokens = None
        status = self._get(response, "status") or "unknown"
        incomplete = self._get(response, "incomplete_details")
        finish_reason = self._get(incomplete, "reason") or status
        response_id = self._get(response, "id")
        returned_model = self._get(response, "model") or request.model_id
        metadata = {
            "provider": "openai",
            "response_id": response_id,
            "returned_model": returned_model,
            "provider_request_id": self._get(response, "_request_id"),
            "usage_known": not usage_record.is_unknown,
            "cached_input_tokens": cached_input_tokens,
            "cost_estimation_note": (
                "Prompt totals can include cached input tokens. A single input-token price "
                "may not model cached-input rates."
            ),
        }
        return ModelResponse(
            call_id=request.call_id,
            model_id=request.model_id,
            content=content,
            finish_reason=str(finish_reason),
            token_usage=token_usage,
            usage_record=usage_record,
            latency_ms=latency_ms,
            metadata=metadata,
        )

    def close(self) -> None:
        """Close the SDK client only when this adapter owns it."""
        if self._owns_client and self._client is not None:
            close = getattr(self._client, "close", None)
            if callable(close):
                close()

    @staticmethod
    def _validate_request(request: OutgoingModelRequest) -> None:
        if not isinstance(request.prompt, str) or not request.prompt.strip():
            raise CallExecutionError("OpenAI request prompt must be a non-empty string.")
        if not isinstance(request.model_id, str) or not request.model_id.strip():
            raise CallExecutionError("OpenAI model_id must be a non-empty string.")
        if (
            isinstance(request.timeout_seconds, bool)
            or not isinstance(request.timeout_seconds, (int, float))
            or not math.isfinite(float(request.timeout_seconds))
            or request.timeout_seconds <= 0
        ):
            raise CallExecutionError("OpenAI timeout_seconds must be finite and positive.")
        if request.temperature is not None:
            if (
                isinstance(request.temperature, bool)
                or not isinstance(request.temperature, (int, float))
                or not math.isfinite(float(request.temperature))
                or not 0.0 <= request.temperature <= 2.0
            ):
                raise CallExecutionError("OpenAI temperature must be finite and between 0 and 2.")
        if request.max_tokens is not None and (
            isinstance(request.max_tokens, bool)
            or not isinstance(request.max_tokens, int)
            or request.max_tokens < 16
        ):
            raise CallExecutionError(
                "OpenAI Responses API max_output_tokens must be an integer of at least 16."
            )
        if request.system_instruction is not None and not isinstance(
            request.system_instruction, str
        ):
            raise CallExecutionError("OpenAI system_instruction must be a string when supplied.")
        if not isinstance(request.stop_sequences, list) or any(
            not isinstance(item, str) or not item for item in request.stop_sequences
        ):
            raise CallExecutionError("OpenAI stop_sequences must be a list of non-empty strings.")

    @classmethod
    def _extract_text(cls, response: Any) -> str:
        output_text = cls._get(response, "output_text")
        if isinstance(output_text, str):
            return output_text
        pieces: list[str] = []
        output = cls._get(response, "output")
        if isinstance(output, list):
            for item in output:
                if cls._get(item, "type") != "message":
                    continue
                content = cls._get(item, "content")
                if not isinstance(content, list):
                    continue
                for block in content:
                    if cls._get(block, "type") == "output_text":
                        text = cls._get(block, "text")
                        if isinstance(text, str):
                            pieces.append(text)
        return "".join(pieces)

    @classmethod
    def _extract_usage(cls, response: Any) -> tuple[TokenUsageRecord, dict[str, int]]:
        usage = cls._get(response, "usage")
        raw = {
            "prompt_tokens": cls._get(usage, "input_tokens"),
            "completion_tokens": cls._get(usage, "output_tokens"),
            "total_tokens": cls._get(usage, "total_tokens"),
        }
        counts = {
            key: value
            for key, value in raw.items()
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0
        }
        exact = len(counts) == 3
        record = TokenUsageRecord(
            prompt_tokens=counts.get("prompt_tokens"),
            completion_tokens=counts.get("completion_tokens"),
            total_tokens=counts.get("total_tokens"),
            is_estimated=False,
            is_unknown=not exact,
        )
        return record, counts

    @staticmethod
    def _get(value: Any, name: str) -> Any:
        if value is None:
            return None
        if isinstance(value, Mapping):
            return value.get(name)
        return getattr(value, name, None)

    @staticmethod
    def _is_timeout_error(exc: Exception) -> bool:
        name = type(exc).__name__.lower()
        return isinstance(exc, TimeoutError) or "timeout" in name or "timedout" in name

    @staticmethod
    def _safe_error_code(exc: Exception) -> str | int | None:
        value = getattr(exc, "status_code", None)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        value = getattr(exc, "code", None)
        if isinstance(value, (int, str)) and not isinstance(value, bool):
            safe = str(value)
            if safe.isascii() and safe.replace("_", "").isalnum():
                return safe[:32]
        return None
