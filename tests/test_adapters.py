"""Tests for model adapters."""

from cranium.adapters.mock import MockModelAdapter
from cranium.types import OutgoingModelRequest


def test_mock_adapter_offline_execution():
    adapter = MockModelAdapter(default_response="Mock output", simulated_latency_ms=0.0)
    assert adapter.supports_model("mock-model")
    assert not adapter.supports_model("nonexistent-model")

    request = OutgoingModelRequest(
        call_id="call-1",
        request_id="req-1",
        model_id="mock-model",
        prompt="Explain executive control.",
    )

    response = adapter.execute_call(request)
    assert response.call_id == "call-1"
    assert response.model_id == "mock-model"
    assert "Mock output" in response.content
    assert response.finish_reason == "stop"
    assert response.token_usage["total_tokens"] > 0
    assert len(adapter.call_history) == 1
    assert adapter.call_history[0].prompt == "Explain executive control."


def test_mock_adapter_custom_generator():
    adapter = MockModelAdapter(
        response_generator=lambda req: f"Echo: {req.prompt}",
        simulated_latency_ms=0.0,
    )
    request = OutgoingModelRequest(
        call_id="call-2",
        request_id="req-2",
        model_id="mock-model",
        prompt="Deterministic test.",
    )
    response = adapter.execute_call(request)
    assert response.content == "Echo: Deterministic test."
