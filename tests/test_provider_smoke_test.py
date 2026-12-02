from __future__ import annotations

from examples.provider_smoke_test import SENTINEL, run_smoke_test

from cranium.adapters.base import ModelAdapter
from cranium.types import ModelResponse


class SentinelAdapter(ModelAdapter):
    def __init__(self, content: str) -> None:
        self.content = content
        self.calls = 0
        self.closed = False

    def supports_model(self, model_id: str) -> bool:
        return model_id == "test-model"

    def execute_call(self, request):
        self.calls += 1
        return ModelResponse(
            call_id=request.call_id,
            model_id=request.model_id,
            content=self.content,
            token_usage={"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28},
            latency_ms=1.0,
        )

    def close(self) -> None:
        self.closed = True


def test_provider_smoke_requires_exact_sentinel_and_uses_one_call():
    adapter = SentinelAdapter(SENTINEL)
    result = run_smoke_test(
        provider="gemini",
        model_id="test-model",
        adapter_factory=lambda: adapter,
    )

    assert result["status"] == "ACCEPTED"
    assert result["calls_made"] == 1
    assert result["response_check"] == "passed"
    assert result["token_usage"]["total_tokens"] == 28
    assert adapter.closed is True


def test_provider_smoke_rejects_nonmatching_sentinel():
    adapter = SentinelAdapter("Something else")
    result = run_smoke_test(
        provider="openai",
        model_id="test-model",
        adapter_factory=lambda: adapter,
    )

    assert result["status"] == "REJECTED"
    assert result["response_check"] == "failed"
    assert adapter.calls == 1
    assert adapter.closed is True


def test_smoke_test_rejects_non_finite_timeout():
    import math

    import pytest

    with pytest.raises(ValueError, match="timeout_seconds"):
        run_smoke_test(
            provider="gemini",
            model_id="gemini-test-model",
            timeout_seconds=math.nan,
            adapter_factory=lambda: SentinelAdapter(SENTINEL),
        )
