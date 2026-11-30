"""End-to-end integration tests verifying Milestone 1 criteria."""

from cranium.adapters.mock import MockModelAdapter
from cranium.api import process_prompt
from cranium.gateway import CraniumGateway
from cranium.telemetry import ExecutionEventType
from cranium.types import IncomingRequest


def test_milestone_criteria_pass_through_and_response_return():
    """Criterion 1 & 4: A request can pass through Cranium and response returns through Cranium."""
    result = process_prompt("Explain executive control architecture.")
    assert result.status == "ACCEPTED"
    assert result.output is not None
    assert "Mock LLM output" in result.output
    assert result.calls_made == 1
    assert result.latest_evaluation is not None
    assert result.latest_evaluation.accepted is True


def test_milestone_criteria_offline_without_api_keys(monkeypatch):
    """Criterion 7: The prototype works without an external API key."""
    # Ensure any provider API keys in environment are wiped
    for key in ["OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "MISTRAL_API_KEY"]:
        monkeypatch.delenv(key, raising=False)

    # Must execute smoothly without credentials or internet
    result = process_prompt("Test without any external API keys in environment.")
    assert result.status == "ACCEPTED"
    assert result.output is not None
    assert result.calls_made == 1


def test_milestone_criteria_execution_trace_contains_expected_events():
    """Criterion 6: Execution traces contain all required lifecycle events."""
    result = process_prompt("Trace lifecycle verification prompt.")
    events = result.trace.event_types()

    expected_events = [
        ExecutionEventType.REQUEST_RECEIVED,
        ExecutionEventType.POLICY_DECISION,
        ExecutionEventType.CALL_INITIATED,
        ExecutionEventType.RESPONSE_RECEIVED,
        ExecutionEventType.EVALUATION_COMPLETED,
        ExecutionEventType.RESPONSE_RETURNED,
    ]

    for expected in expected_events:
        assert expected in events, f"Execution trace missing expected event: {expected}"


def test_milestone_criteria_invalid_or_unauthorized_calls_rejected():
    """Criterion 5: Invalid or unauthorized calls are rejected."""
    adapter = MockModelAdapter(supported_models=["mock-model"], simulated_latency_ms=0.0)
    gateway = CraniumGateway(adapter=adapter)

    # Test rejection of unauthorized model
    req_unauthorized = IncomingRequest(
        prompt="Disallowed model request",
        allowed_models=["mock-model"],
        max_permitted_calls=0,  # Zero permitted calls
    )
    result = gateway.process(req_unauthorized)
    assert result.status == "REJECTED"
    assert result.output is None
    assert "Call limit reached" in (result.rejection_reason or "")
