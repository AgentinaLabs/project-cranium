"""Anthropic adapter using the official Python SDK Messages API.

Install the optional SDK with ``pip install -e '.[anthropic]'``. SDK retries are
disabled so Cranium's controlled-call manager owns provider-attempt accounting.
"""

from __future__ import annotations

import math
import os
import re
import time
from collections.abc import Mapping
from datetime import date
from typing import Any

from cranium.adapters.base import ModelAdapter
from cranium.execution import CallExecutionError, CallTimeoutError
from cranium.types import ModelResponse, OutgoingModelRequest, TokenUsageRecord


class AnthropicAdapterConfigurationError(RuntimeError):
    """Raised when the Anthropic adapter cannot be configured safely."""


class AnthropicAdapter(ModelAdapter):
    """Provider adapter for Anthropic text generation through the Messages API.

    Args:
        api_key: Optional Anthropic API key. If omitted, ``ANTHROPIC_API_KEY`` is read.
        client: Optional SDK-compatible client, primarily for dependency injection.
        supported_models: Optional exact model allow-list. Without one, model IDs
            beginning with ``claude-`` are accepted; actual availability is checked
            only by the provider request.
        api_version: Anthropic API version. Defaults to ``2026-10-21``; from this
            version, sampling parameters such as temperature are removed.
    """

    API_VERSION_WITHOUT_SAMPLING_PARAMETERS = "2026-10-21"

    def __init__(
        self,
        api_key: str | None = None,
        *,
        client: Any | None = None,
        supported_models: set[str] | list[str] | tuple[str, ...] | None = None,
        api_version: str = "2026-10-21",
    ) -> None:
        if not isinstance(api_version, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", api_version):
            raise AnthropicAdapterConfigurationError("api_version must use YYYY-MM-DD format.")
        try:
            date.fromisoformat(api_version)
        except ValueError as exc:
            raise AnthropicAdapterConfigurationError(
                "api_version must be a valid calendar date."
            ) from exc
        self._api_version = api_version
        self._owns_client = client is None
        self._client = client
        self._supported_models = (
            frozenset(supported_models) if supported_models is not None else None
        )
        if self._supported_models is not None and any(
            not isinstance(model, str) or not model.strip() for model in self._supported_models
        ):
            raise AnthropicAdapterConfigurationError(
                "supported_models must contain only non-empty model identifiers."
            )

        if self._client is None:
            resolved_key = api_key or os.getenv("ANTHROPIC_API_KEY")
            if isinstance(resolved_key, str):
                resolved_key = resolved_key.strip()
            if not resolved_key:
                raise AnthropicAdapterConfigurationError(
                    "Anthropic API key is required. Pass api_key or set ANTHROPIC_API_KEY."
                )
            try:
                from anthropic import Anthropic
            except ImportError as exc:
                raise AnthropicAdapterConfigurationError(
                    "Anthropic support requires the optional dependency. "
                    "Install Project Cranium with: pip install -e '.[anthropic]'"
                ) from exc
            self._client = Anthropic(
                api_key=resolved_key,
                max_retries=0,
                default_headers={"anthropic-version": self._api_version},
            )

    def supports_model(self, model_id: str) -> bool:
        """Return whether the adapter accepts the configured Anthropic model ID."""
        if not isinstance(model_id, str) or not model_id.strip():
            return False
        normalized = model_id.strip()
        if self._supported_models is not None:
            return normalized in self._supported_models
        return normalized.lower().startswith("claude-")

    def execute_call(self, request: OutgoingModelRequest) -> ModelResponse:
        """Execute one Messages API call and normalize its observable result."""
        self._validate_request(request)
        if not self.supports_model(request.model_id):
            raise CallExecutionError(
                f"Anthropic adapter does not support model identifier '{request.model_id}'."
            )
        if request.max_tokens is None:
            raise CallExecutionError(
                "Anthropic Messages API requires max_tokens; provide an explicit output limit."
            )
        if (
            request.temperature is not None
            and self._api_version >= self.API_VERSION_WITHOUT_SAMPLING_PARAMETERS
        ):
            raise CallExecutionError(
                f"Anthropic Messages API version {self._api_version} does not accept "
                "temperature, top_p, or top_k. Omit sampling parameters and use the "
                "provider defaults."
            )

        kwargs: dict[str, Any] = {
            "model": request.model_id,
            "max_tokens": request.max_tokens,
            "messages": [{"role": "user", "content": request.prompt}],
        }
        if request.system_instruction:
            kwargs["system"] = request.system_instruction
        if request.temperature is not None:
            kwargs["temperature"] = float(request.temperature)
        if request.stop_sequences:
            kwargs["stop_sequences"] = list(request.stop_sequences)

        started = time.perf_counter()
        try:
            call_client = (
                self._client.with_options(timeout=float(request.timeout_seconds), max_retries=0)
                if callable(getattr(self._client, "with_options", None))
                else self._client
            )
            response = call_client.messages.create(**kwargs)
        except Exception as exc:
            if self._is_timeout_error(exc):
                raise CallTimeoutError(
                    "Anthropic request exceeded its "
                    f"{request.timeout_seconds:.2f}s transport timeout.",
                    timeout_seconds=float(request.timeout_seconds),
                    is_provider_cancelled=False,
                ) from exc
            code = self._safe_error_code(exc)
            suffix = f", code={code}" if code is not None else ""
            raise CallExecutionError(
                f"Anthropic provider request failed ({type(exc).__name__}{suffix})."
            ) from exc

        latency_ms = max(0.0, (time.perf_counter() - started) * 1000.0)
        content = self._extract_text(response)
        usage_record, token_usage = self._extract_usage(response)
        finish_reason = self._get(response, "stop_reason") or "unknown"
        metadata = {
            "provider": "anthropic",
            "api_version": self._api_version,
            "response_id": self._get(response, "id"),
            "returned_model": self._get(response, "model") or request.model_id,
            "provider_request_id": self._get(response, "_request_id"),
            "usage_known": not usage_record.is_unknown,
            "cache_creation_input_tokens": token_usage.get("cache_creation_input_tokens"),
            "cache_read_input_tokens": token_usage.get("cache_read_input_tokens"),
            "cost_estimation_note": (
                "Prompt token totals include cache creation/read tokens. A single input-token "
                "price may not model Anthropic cache-specific rates."
            ),
        }
        return ModelResponse(
            call_id=request.call_id,
            model_id=request.model_id,
            content=content,
            finish_reason=str(finish_reason),
            token_usage={
                key: value
                for key, value in token_usage.items()
                if key in {"prompt_tokens", "completion_tokens", "total_tokens"}
            },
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
            raise CallExecutionError("Anthropic request prompt must be a non-empty string.")
        if not isinstance(request.model_id, str) or not request.model_id.strip():
            raise CallExecutionError("Anthropic model_id must be a non-empty string.")
        if (
            isinstance(request.timeout_seconds, bool)
            or not isinstance(request.timeout_seconds, (int, float))
            or not math.isfinite(float(request.timeout_seconds))
            or request.timeout_seconds <= 0
        ):
            raise CallExecutionError("Anthropic timeout_seconds must be finite and positive.")
        if request.temperature is not None:
            if (
                isinstance(request.temperature, bool)
                or not isinstance(request.temperature, (int, float))
                or not math.isfinite(float(request.temperature))
                or not 0.0 <= request.temperature <= 1.0
            ):
                raise CallExecutionError(
                    "Anthropic temperature must be finite and between 0 and 1."
                )
        if request.max_tokens is not None and (
            isinstance(request.max_tokens, bool)
            or not isinstance(request.max_tokens, int)
            or request.max_tokens < 1
        ):
            raise CallExecutionError("Anthropic max_tokens must be a positive integer.")
        if request.system_instruction is not None and not isinstance(
            request.system_instruction, str
        ):
            raise CallExecutionError("Anthropic system_instruction must be a string when supplied.")
        if not isinstance(request.stop_sequences, list) or any(
            not isinstance(item, str) or not item for item in request.stop_sequences
        ):
            raise CallExecutionError(
                "Anthropic stop_sequences must be a list of non-empty strings."
            )

    @classmethod
    def _extract_text(cls, response: Any) -> str:
        blocks = cls._get(response, "content")
        if not isinstance(blocks, list):
            return ""
        pieces: list[str] = []
        for block in blocks:
            if cls._get(block, "type") == "text":
                text = cls._get(block, "text")
                if isinstance(text, str):
                    pieces.append(text)
        return "".join(pieces)

    @classmethod
    def _extract_usage(cls, response: Any) -> tuple[TokenUsageRecord, dict[str, int]]:
        usage = cls._get(response, "usage")
        input_tokens = cls._nonnegative_int(cls._get(usage, "input_tokens"))
        output_tokens = cls._nonnegative_int(cls._get(usage, "output_tokens"))

        # Anthropic reports cache creation/read tokens separately from ordinary
        # input tokens. Count all three in the normalized prompt-token total.
        # If an older/fake usage schema omits either cache field entirely, do
        # not silently assume it was zero: mark the total as unknown.
        creation_present = cls._has_field(usage, "cache_creation_input_tokens")
        read_present = cls._has_field(usage, "cache_read_input_tokens")
        creation_raw = cls._get(usage, "cache_creation_input_tokens")
        read_raw = cls._get(usage, "cache_read_input_tokens")
        cache_creation = (
            0 if creation_present and creation_raw is None else cls._nonnegative_int(creation_raw)
        )
        cache_read = 0 if read_present and read_raw is None else cls._nonnegative_int(read_raw)

        if (
            input_tokens is None
            or output_tokens is None
            or not creation_present
            or not read_present
            or cache_creation is None
            or cache_read is None
        ):
            return TokenUsageRecord(is_unknown=True), {}

        prompt_tokens = input_tokens + cache_creation + cache_read
        total_tokens = prompt_tokens + output_tokens
        record = TokenUsageRecord(
            prompt_tokens=prompt_tokens,
            completion_tokens=output_tokens,
            total_tokens=total_tokens,
            is_estimated=False,
            is_unknown=False,
        )
        values = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": output_tokens,
            "total_tokens": total_tokens,
            "cache_creation_input_tokens": cache_creation,
            "cache_read_input_tokens": cache_read,
        }
        return record, values

    @staticmethod
    def _nonnegative_int(value: Any) -> int | None:
        return (
            value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None
        )

    @staticmethod
    def _has_field(value: Any, name: str) -> bool:
        if value is None:
            return False
        if isinstance(value, Mapping):
            return name in value
        return hasattr(value, name)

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
