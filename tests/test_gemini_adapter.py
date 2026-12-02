"""Tests for the Gemini adapter using an SDK-compatible fake client."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from cranium.adapters.gemini import GeminiAdapter, GeminiAdapterConfigurationError
from cranium.execution import CallExecutionError, CallTimeoutError
from cranium.types import OutgoingModelRequest


class FakeModels:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.response


class FakeClient:
    def __init__(self, response=None, error=None):
        self.models = FakeModels(response=response, error=error)
        self.closed = False

    def close(self):
        self.closed = True


def make_request(**overrides):
    fields = {
        "call_id": "call-1",
        "request_id": "req-1",
        "model_id": "gemini-test-model",
        "prompt": "Explain controlled LLM execution.",
        "system_instruction": "Be concise.",
        "temperature": 0.25,
        "max_tokens": 128,
        "stop_sequences": ["END"],
        "timeout_seconds": 4.5,
    }
    fields.update(overrides)
    return OutgoingModelRequest(**fields)


def test_gemini_adapter_maps_response_config_and_exact_usage():
    response = SimpleNamespace(
        text="A controlled call.",
        candidates=[SimpleNamespace(finish_reason="STOP")],
        usage_metadata=SimpleNamespace(
            prompt_token_count=12,
            candidates_token_count=8,
            total_token_count=20,
        ),
        response_id="response-1",
        model_version="gemini-test-model-001",
    )
    client = FakeClient(response=response)
    adapter = GeminiAdapter(client=client, supported_models={"gemini-test-model"})

    result = adapter.execute_call(make_request())

    call = client.models.calls[0]
    assert call["model"] == "gemini-test-model"
    assert call["contents"] == "Explain controlled LLM execution."
    assert call["config"]["system_instruction"] == "Be concise."
    assert call["config"]["temperature"] == 0.25
    assert call["config"]["max_output_tokens"] == 128
    assert call["config"]["stop_sequences"] == ["END"]
    assert call["config"]["automatic_continuation"] is False
    assert call["config"]["http_options"]["timeout"] == 4500
    assert call["config"]["http_options"]["retry_options"]["attempts"] == 1

    assert result.call_id == "call-1"
    assert result.model_id == "gemini-test-model"
    assert result.content == "A controlled call."
    assert result.finish_reason == "stop"
    assert result.token_usage == {
        "prompt_tokens": 12,
        "completion_tokens": 8,
        "total_tokens": 20,
    }
    assert result.get_token_record().has_exact_counts
    assert result.metadata["provider"] == "google_gemini"
    assert result.metadata["response_id"] == "response-1"
    assert result.metadata["automatic_continuation"] is False


def test_gemini_adapter_marks_missing_usage_as_unknown():
    response = SimpleNamespace(
        text="Response without usage metadata.",
        candidates=[SimpleNamespace(finish_reason="MAX_TOKENS")],
        usage_metadata=None,
    )
    adapter = GeminiAdapter(client=FakeClient(response=response))

    result = adapter.execute_call(make_request())

    assert result.finish_reason == "length"
    assert result.token_usage == {}
    assert result.get_token_record().is_unknown is True
    assert result.get_token_record().has_exact_counts is False


def test_gemini_adapter_extracts_text_from_candidate_parts_when_text_missing():
    response = {
        "candidates": [
            {
                "finish_reason": "STOP",
                "content": {"parts": [{"text": "hello "}, {"text": "world"}]},
            }
        ],
        "usage_metadata": {
            "prompt_token_count": 1,
            "candidates_token_count": 2,
            "total_token_count": 3,
        },
    }
    adapter = GeminiAdapter(client=FakeClient(response=response))
    assert adapter.execute_call(make_request()).content == "hello world"


def test_gemini_adapter_wraps_provider_errors_without_leaking_exception_text():
    client = FakeClient(error=RuntimeError("request failed with secret=DO_NOT_LEAK"))
    adapter = GeminiAdapter(client=client)

    with pytest.raises(CallExecutionError) as captured:
        adapter.execute_call(make_request())

    assert "secret=DO_NOT_LEAK" not in str(captured.value)
    assert "RuntimeError" in str(captured.value)


def test_gemini_adapter_maps_timeout_errors():
    adapter = GeminiAdapter(client=FakeClient(error=TimeoutError("slow")))

    with pytest.raises(CallTimeoutError):
        adapter.execute_call(make_request(timeout_seconds=2.0))


def test_gemini_adapter_model_allowlist_and_namespace():
    allowlisted = GeminiAdapter(client=FakeClient(), supported_models={"gemini-a"})
    assert allowlisted.supports_model("gemini-a")
    assert not allowlisted.supports_model("gemini-b")

    namespace = GeminiAdapter(client=FakeClient())
    assert namespace.supports_model("gemini-3.8-flash")
    assert namespace.supports_model("models/gemini-3.8-flash")
    assert not namespace.supports_model("mock-model")


def test_gemini_adapter_rejects_invalid_parameters():
    adapter = GeminiAdapter(client=FakeClient())
    with pytest.raises(CallExecutionError, match="temperature"):
        adapter.execute_call(make_request(temperature=float("nan")))
    with pytest.raises(CallExecutionError, match="max_tokens"):
        adapter.execute_call(make_request(max_tokens=0))
    with pytest.raises(CallExecutionError, match="timeout_seconds"):
        adapter.execute_call(make_request(timeout_seconds=0))
    with pytest.raises(CallExecutionError, match="stop_sequences"):
        adapter.execute_call(make_request(stop_sequences=[""]))


def test_gemini_adapter_requires_key_for_owned_client(monkeypatch):
    # This test verifies the missing-key path. A developer may have a real key
    # configured in their shell while running the suite; isolate both supported
    # environment variables so the result is deterministic and credentials are
    # never needed by this test.
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    with pytest.raises(GeminiAdapterConfigurationError, match="API key"):
        GeminiAdapter(api_key="")


def test_gemini_adapter_does_not_close_injected_client():
    client = FakeClient()
    adapter = GeminiAdapter(client=client)
    adapter.close()
    assert client.closed is False


def test_gemini_adapter_runs_through_cranium_gateway():
    from cranium.gateway import CraniumGateway
    from cranium.types import IncomingRequest

    response = SimpleNamespace(
        text="Gateway-mediated Gemini response.",
        candidates=[SimpleNamespace(finish_reason="STOP")],
        usage_metadata=SimpleNamespace(
            prompt_token_count=10,
            candidates_token_count=6,
            total_token_count=16,
        ),
        response_id="gateway-response-1",
        model_version="gemini-test-model-001",
    )
    adapter = GeminiAdapter(client=FakeClient(response=response))
    gateway = CraniumGateway(adapter=adapter)
    try:
        result = gateway.process(
            IncomingRequest(
                prompt="Explain why Cranium mediates model access.",
                allowed_models=["gemini-test-model"],
                max_permitted_calls=1,
            )
        )
    finally:
        gateway.shutdown(wait=True)

    assert result.status == "ACCEPTED"
    assert result.output == "Gateway-mediated Gemini response."
    assert result.calls_made == 1


def test_gateway_stops_retry_when_provider_usage_is_unknown_and_budgeted():
    from cranium.gateway import CraniumGateway
    from cranium.types import IncomingRequest

    response = SimpleNamespace(
        text="",
        candidates=[SimpleNamespace(finish_reason="STOP")],
        usage_metadata=None,
    )
    client = FakeClient(response=response)
    adapter = GeminiAdapter(client=client)
    gateway = CraniumGateway(adapter=adapter)
    try:
        result = gateway.process(
            IncomingRequest(
                prompt="A response that fails the structural evaluator.",
                allowed_models=["gemini-test-model"],
                max_permitted_calls=3,
                max_cumulative_tokens=5000,
            )
        )
    finally:
        gateway.shutdown(wait=True)

    assert result.status == "REJECTED"
    assert result.calls_made == 1
    assert len(client.models.calls) == 1
    assert "usage is unknown" in (result.rejection_reason or "")
