"""Offline contract tests for the optional OpenAI Responses API adapter."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from cranium.adapters.openai import OpenAIAdapter, OpenAIAdapterConfigurationError
from cranium.execution import CallExecutionError, CallTimeoutError
from cranium.types import OutgoingModelRequest


class FakeResponses:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.response


class FakeOpenAIClient:
    def __init__(self, response=None, error=None):
        self.responses = FakeResponses(response=response, error=error)
        self.options = []
        self.closed = False

    def with_options(self, **kwargs):
        self.options.append(kwargs)
        return self

    def close(self):
        self.closed = True


def make_request(**overrides):
    fields = {
        "call_id": "openai-call-1",
        "request_id": "openai-req-1",
        "model_id": "gpt-test-model",
        "prompt": "Return a short answer.",
        "system_instruction": "Be precise.",
        "temperature": 0.0,
        "max_tokens": 128,
        "stop_sequences": [],
        "timeout_seconds": 12.0,
    }
    fields.update(overrides)
    return OutgoingModelRequest(**fields)


def test_openai_adapter_maps_responses_api_and_usage():
    response = SimpleNamespace(
        id="resp-123",
        _request_id="req-provider-1",
        model="gpt-test-model-2026-12-01",
        status="completed",
        incomplete_details=None,
        output_text='{"answer":"ok"}',
        usage=SimpleNamespace(
            input_tokens=15,
            output_tokens=7,
            total_tokens=22,
            input_tokens_details=SimpleNamespace(cached_tokens=3),
        ),
    )
    client = FakeOpenAIClient(response=response)
    adapter = OpenAIAdapter(client=client, supported_models={"gpt-test-model"})

    result = adapter.execute_call(make_request())

    request = client.responses.calls[0]
    assert request == {
        "model": "gpt-test-model",
        "input": "Return a short answer.",
        "store": False,
        "instructions": "Be precise.",
        "temperature": 0.0,
        "max_output_tokens": 128,
    }
    assert client.options == [{"timeout": 12.0, "max_retries": 0}]
    assert result.content == '{"answer":"ok"}'
    assert result.finish_reason == "completed"
    assert result.get_token_record().has_exact_counts
    assert result.token_usage == {
        "prompt_tokens": 15,
        "completion_tokens": 7,
        "total_tokens": 22,
    }
    assert result.metadata["provider"] == "openai"
    assert result.metadata["cached_input_tokens"] == 3
    adapter.close()
    assert client.closed is False  # injected clients remain caller-owned


def test_openai_adapter_rejects_stop_sequences_instead_of_ignoring_them():
    client = FakeOpenAIClient(response=SimpleNamespace(output_text="unused"))
    adapter = OpenAIAdapter(client=client)

    with pytest.raises(CallExecutionError, match="stop_sequences"):
        adapter.execute_call(make_request(stop_sequences=["STOP"]))
    assert client.responses.calls == []


def test_openai_adapter_requires_output_limit_of_at_least_sixteen():
    adapter = OpenAIAdapter(client=FakeOpenAIClient())
    with pytest.raises(CallExecutionError, match="at least 16"):
        adapter.execute_call(make_request(max_tokens=8))


def test_openai_adapter_requires_key_for_owned_client(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(OpenAIAdapterConfigurationError, match="API key"):
        OpenAIAdapter()


def test_openai_adapter_maps_transport_timeout():
    adapter = OpenAIAdapter(client=FakeOpenAIClient(error=TimeoutError("private detail")))
    with pytest.raises(CallTimeoutError):
        adapter.execute_call(make_request())


def test_openai_adapter_marks_partial_usage_unknown():
    response = SimpleNamespace(
        output_text="answer",
        status="completed",
        usage=SimpleNamespace(input_tokens=10, output_tokens=4, total_tokens=None),
    )
    result = OpenAIAdapter(client=FakeOpenAIClient(response=response)).execute_call(make_request())
    assert result.get_token_record().is_unknown is True
