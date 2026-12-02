"""Offline contract tests for the optional Anthropic Messages API adapter."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from cranium.adapters.anthropic import AnthropicAdapter, AnthropicAdapterConfigurationError
from cranium.execution import CallExecutionError, CallTimeoutError
from cranium.types import OutgoingModelRequest


class FakeMessages:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.response


class FakeAnthropicClient:
    def __init__(self, response=None, error=None):
        self.messages = FakeMessages(response=response, error=error)
        self.options = []
        self.closed = False

    def with_options(self, **kwargs):
        self.options.append(kwargs)
        return self

    def close(self):
        self.closed = True


def make_request(**overrides):
    fields = {
        "call_id": "anthropic-call-1",
        "request_id": "anthropic-req-1",
        "model_id": "claude-test-model",
        "prompt": "Return a short answer.",
        "system_instruction": "Be precise.",
        "temperature": None,
        "max_tokens": 128,
        "stop_sequences": ["END"],
        "timeout_seconds": 12.0,
    }
    fields.update(overrides)
    return OutgoingModelRequest(**fields)


def test_anthropic_adapter_maps_messages_api_and_cache_usage():
    response = SimpleNamespace(
        id="msg-123",
        _request_id="req-provider-2",
        model="claude-test-model-2026-12-01",
        stop_reason="end_turn",
        content=[
            SimpleNamespace(type="text", text="Hello "),
            SimpleNamespace(type="tool_use", text=None),
            SimpleNamespace(type="text", text="world"),
        ],
        usage=SimpleNamespace(
            input_tokens=15,
            output_tokens=7,
            cache_creation_input_tokens=2,
            cache_read_input_tokens=3,
        ),
    )
    client = FakeAnthropicClient(response=response)
    adapter = AnthropicAdapter(
        client=client,
        supported_models={"claude-test-model"},
        api_version="2023-06-01",
    )

    result = adapter.execute_call(make_request(temperature=0.0))

    request = client.messages.calls[0]
    assert request["model"] == "claude-test-model"
    assert request["max_tokens"] == 128
    assert request["messages"] == [{"role": "user", "content": "Return a short answer."}]
    assert request["system"] == "Be precise."
    assert request["temperature"] == 0.0
    assert request["stop_sequences"] == ["END"]
    assert client.options == [{"timeout": 12.0, "max_retries": 0}]
    assert result.content == "Hello world"
    assert result.finish_reason == "end_turn"
    assert result.token_usage == {
        "prompt_tokens": 20,
        "completion_tokens": 7,
        "total_tokens": 27,
    }
    assert result.metadata["api_version"] == "2023-06-01"
    assert result.metadata["cache_creation_input_tokens"] == 2
    assert result.metadata["cache_read_input_tokens"] == 3
    assert result.get_token_record().has_exact_counts
    adapter.close()
    assert client.closed is False


def test_anthropic_adapter_requires_max_tokens():
    adapter = AnthropicAdapter(client=FakeAnthropicClient())
    with pytest.raises(CallExecutionError, match="requires max_tokens"):
        adapter.execute_call(make_request(max_tokens=None))


def test_anthropic_adapter_requires_key_for_owned_client(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(AnthropicAdapterConfigurationError, match="API key"):
        AnthropicAdapter()


def test_anthropic_adapter_maps_transport_timeout():
    adapter = AnthropicAdapter(client=FakeAnthropicClient(error=TimeoutError("private detail")))
    with pytest.raises(CallTimeoutError):
        adapter.execute_call(make_request())


def test_anthropic_adapter_marks_missing_cache_fields_as_unknown():
    response = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="answer")],
        stop_reason="end_turn",
        usage=SimpleNamespace(input_tokens=10, output_tokens=4),
    )
    result = AnthropicAdapter(client=FakeAnthropicClient(response=response)).execute_call(
        make_request()
    )
    assert result.get_token_record().is_unknown is True


def test_anthropic_adapter_marks_missing_usage_as_unknown():
    response = SimpleNamespace(content=[], stop_reason="end_turn", usage=None)
    result = AnthropicAdapter(client=FakeAnthropicClient(response=response)).execute_call(
        make_request()
    )
    assert result.get_token_record().is_unknown is True


def test_anthropic_current_api_rejects_removed_temperature_parameter():
    client = FakeAnthropicClient()
    adapter = AnthropicAdapter(client=client)
    with pytest.raises(CallExecutionError, match="does not accept temperature"):
        adapter.execute_call(make_request(temperature=0.0))
    assert client.messages.calls == []


def test_anthropic_current_api_omits_temperature_by_default():
    response = SimpleNamespace(
        id="msg-default",
        model="claude-test-model",
        stop_reason="end_turn",
        content=[SimpleNamespace(type="text", text="answer")],
        usage=SimpleNamespace(
            input_tokens=4,
            output_tokens=2,
            cache_creation_input_tokens=0,
            cache_read_input_tokens=0,
        ),
    )
    client = FakeAnthropicClient(response=response)
    adapter = AnthropicAdapter(client=client)
    adapter.execute_call(make_request(temperature=None, stop_sequences=[]))
    assert "temperature" not in client.messages.calls[0]
    assert client.messages.calls[0]["max_tokens"] == 128
