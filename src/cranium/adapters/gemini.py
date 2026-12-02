"""Gemini Developer API adapter using Google's official ``google-genai`` SDK.

The SDK is an optional dependency. Importing Project Cranium does not require it;
constructing ``GeminiAdapter`` without an injected client does.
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


class GeminiAdapterConfigurationError(RuntimeError):
    """Raised when the Gemini adapter cannot be configured safely."""


class GeminiAdapter(ModelAdapter):
    """Provider adapter for text generation through the Gemini Developer API.

    Args:
        api_key: Gemini API key. If omitted, ``GEMINI_API_KEY`` is read first,
            followed by ``GOOGLE_API_KEY``. The key is never stored in response
            metadata or included in adapter-generated error messages.
        client: Optional SDK-compatible client, primarily for tests or custom
            transports. When injected, no SDK import or API key is required.
        supported_models: Optional exact model allow-list. Without it, only model
            identifiers beginning with ``gemini-`` or ``models/gemini-`` are
            accepted by ``supports_model``; provider-side availability is still
            confirmed only when the API request is made.
        api_version: Gemini Developer API version. The stable ``v1`` API is the
            default. Set ``v1beta`` when deliberately using beta-only model aliases.
    """

    def __init__(
        self,
        api_key: str | None = None,
        *,
        client: Any | None = None,
        supported_models: set[str] | list[str] | tuple[str, ...] | None = None,
        api_version: str = "v1",
    ) -> None:
        if not isinstance(api_version, str) or not api_version.strip():
            raise GeminiAdapterConfigurationError("api_version must be a non-empty string.")

        self._owns_client = client is None
        self._client = client
        self.api_version = api_version.strip()
        self._supported_models = (
            frozenset(supported_models) if supported_models is not None else None
        )

        if self._supported_models is not None and any(
            not isinstance(model, str) or not model.strip() for model in self._supported_models
        ):
            raise GeminiAdapterConfigurationError(
                "supported_models must contain only non-empty model identifiers."
            )

        if self._client is None:
            resolved_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
            if isinstance(resolved_key, str):
                resolved_key = resolved_key.strip()
            if not resolved_key:
                raise GeminiAdapterConfigurationError(
                    "Gemini API key is required. Pass api_key or set GEMINI_API_KEY."
                )
            try:
                from google import genai
                from google.genai import types
            except ImportError as exc:
                raise GeminiAdapterConfigurationError(
                    "Gemini support requires the optional dependency. "
                    "Install Project Cranium with: pip install -e '.[gemini]'"
                ) from exc

            self._client = genai.Client(
                api_key=resolved_key,
                http_options=types.HttpOptions(
                    api_version=self.api_version,
                    retry_options=types.HttpRetryOptions(attempts=1),
                ),
            )

    def supports_model(self, model_id: str) -> bool:
        """Return whether the adapter accepts the model identifier namespace."""
        if not isinstance(model_id, str) or not model_id.strip():
            return False
        normalized = model_id.strip()
        if self._supported_models is not None:
            return normalized in self._supported_models
        return normalized.startswith(("gemini-", "models/gemini-"))

    def execute_call(self, request: OutgoingModelRequest) -> ModelResponse:
        """Execute one non-streaming text generation call and normalize the result."""
        self._validate_request(request)
        if not isinstance(request.model_id, str) or request.model_id.strip() != request.model_id:
            raise CallExecutionError("Gemini model_id must be a non-empty, trimmed string.")
        if not self.supports_model(request.model_id):
            raise CallExecutionError(
                f"Gemini adapter does not support model identifier '{request.model_id}'."
            )

        config: dict[str, Any] = {
            # One SDK call must correspond to one Cranium provider attempt.
            # The google-genai SDK otherwise auto-continues some incomplete
            # responses with hidden follow-up HTTP requests.
            "automatic_continuation": False,
            "http_options": {
                # Google Gen AI SDK HttpOptions timeout is expressed in milliseconds.
                "timeout": max(1, round(request.timeout_seconds * 1000)),
                # Keep retry behavior visible to Cranium's call-control layer.
                "retry_options": {"attempts": 1},
            },
        }
        if request.system_instruction:
            config["system_instruction"] = request.system_instruction
        if request.temperature is not None:
            config["temperature"] = request.temperature
        if request.max_tokens is not None:
            config["max_output_tokens"] = request.max_tokens
        if request.stop_sequences:
            config["stop_sequences"] = list(request.stop_sequences)

        started = time.perf_counter()
        try:
            response = self._client.models.generate_content(
                model=request.model_id,
                contents=request.prompt,
                config=config,
            )
        except Exception as exc:
            if self._is_timeout_error(exc):
                raise CallTimeoutError(
                    "Gemini request exceeded its "
                    f"{request.timeout_seconds:.2f}s transport timeout.",
                    timeout_seconds=request.timeout_seconds,
                    is_provider_cancelled=False,
                ) from exc
            error_code = self._safe_error_code(exc)
            code_suffix = f", code={error_code}" if error_code is not None else ""
            raise CallExecutionError(
                f"Gemini provider request failed ({type(exc).__name__}{code_suffix})."
            ) from exc

        latency_ms = max(0.0, (time.perf_counter() - started) * 1000.0)
        content = self._extract_text(response)
        finish_reason = self._extract_finish_reason(response)
        usage_record, token_usage = self._extract_usage(response)

        response_id = self._get(response, "response_id")
        model_version = self._get(response, "model_version")
        metadata = {
            "provider": "google_gemini",
            "api_version": self.api_version,
            "response_id": response_id,
            "model_version": model_version,
            "usage_known": not usage_record.is_unknown,
            "automatic_continuation": False,
        }

        return ModelResponse(
            call_id=request.call_id,
            model_id=request.model_id,
            content=content,
            finish_reason=finish_reason,
            token_usage=token_usage,
            usage_record=usage_record,
            latency_ms=latency_ms,
            metadata=metadata,
        )

    def close(self) -> None:
        """Close the SDK client if this adapter created and owns it."""
        if self._owns_client and self._client is not None:
            close = getattr(self._client, "close", None)
            if callable(close):
                close()

    @staticmethod
    def _validate_request(request: OutgoingModelRequest) -> None:
        if not isinstance(request.prompt, str) or not request.prompt.strip():
            raise CallExecutionError("Gemini request prompt must be a non-empty string.")
        if request.temperature is not None:
            if isinstance(request.temperature, bool) or not isinstance(
                request.temperature, (int, float)
            ):
                raise CallExecutionError("Gemini temperature must be numeric.")
            temperature = float(request.temperature)
            if not math.isfinite(temperature) or not 0.0 <= temperature <= 2.0:
                raise CallExecutionError("Gemini temperature must be finite and between 0 and 2.")
        if request.max_tokens is not None:
            if isinstance(request.max_tokens, bool) or not isinstance(request.max_tokens, int):
                raise CallExecutionError("Gemini max_tokens must be an integer.")
            if request.max_tokens < 1:
                raise CallExecutionError("Gemini max_tokens must be at least 1.")
        if (
            isinstance(request.timeout_seconds, bool)
            or not isinstance(request.timeout_seconds, (int, float))
            or not math.isfinite(float(request.timeout_seconds))
            or request.timeout_seconds <= 0
        ):
            raise CallExecutionError("Gemini timeout_seconds must be finite and positive.")
        if not isinstance(request.stop_sequences, (list, tuple)) or any(
            not isinstance(item, str) or not item for item in request.stop_sequences
        ):
            raise CallExecutionError("Gemini stop_sequences must contain non-empty strings.")

    @staticmethod
    def _get(value: Any, name: str, default: Any = None) -> Any:
        if isinstance(value, Mapping):
            return value.get(name, default)
        return getattr(value, name, default)

    @classmethod
    def _extract_text(cls, response: Any) -> str:
        try:
            text = cls._get(response, "text")
        except Exception:
            text = None
        if isinstance(text, str):
            return text

        candidates = cls._get(response, "candidates", []) or []
        if not candidates:
            return ""
        content = cls._get(candidates[0], "content")
        parts = cls._get(content, "parts", []) or []
        chunks: list[str] = []
        for part in parts:
            part_text = cls._get(part, "text")
            if isinstance(part_text, str):
                chunks.append(part_text)
        return "".join(chunks)

    @classmethod
    def _extract_finish_reason(cls, response: Any) -> str:
        candidates = cls._get(response, "candidates", []) or []
        if not candidates:
            return "unknown"
        raw_reason = cls._get(candidates[0], "finish_reason")
        if raw_reason is None:
            return "unknown"
        reason = str(raw_reason).split(".")[-1].strip().lower()
        # Map Gemini's MAX_TOKENS terminology to the existing evaluator's "length" label.
        if reason in {"max_tokens", "max_token"}:
            return "length"
        return reason or "unknown"

    @classmethod
    def _extract_usage(cls, response: Any) -> tuple[TokenUsageRecord, dict[str, int]]:
        usage = cls._get(response, "usage_metadata")
        if usage is None:
            return TokenUsageRecord(is_unknown=True), {}

        raw_counts = {
            "prompt_tokens": cls._get(usage, "prompt_token_count"),
            "completion_tokens": cls._get(usage, "candidates_token_count"),
            "total_tokens": cls._get(usage, "total_token_count"),
        }
        counts: dict[str, int] = {}
        for name, raw in raw_counts.items():
            if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 0:
                counts[name] = raw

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
    def _is_timeout_error(exc: Exception) -> bool:
        name = type(exc).__name__.lower()
        return isinstance(exc, TimeoutError) or "timeout" in name or "timedout" in name

    @staticmethod
    def _safe_error_code(exc: Exception) -> str | int | None:
        for attr in ("code", "status_code"):
            value = getattr(exc, attr, None)
            if isinstance(value, int) and not isinstance(value, bool):
                return value
            if isinstance(value, str) and value.isascii() and value.replace("_", "").isalnum():
                return value[:32]
        return None
