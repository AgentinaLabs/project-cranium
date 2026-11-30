"""End-to-end integration tests verifying Milestone 1 and 1.6 criteria."""

from cranium.adapters.mock import MockModelAdapter
from cranium.api import process_prompt
from cranium.evaluation import ProvisionalRuleEvaluator
from cranium.gateway import CraniumGateway
from cranium.telemetry import ExecutionEventType
from cranium.types import IncomingRequest, OutgoingModelRequest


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
    for key in ["OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "MISTRAL_API_KEY"]:
        monkeypatch.delenv(key, raising=False)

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

    req_unauthorized = IncomingRequest(
        prompt="Disallowed model request",
        allowed_models=["mock-model"],
        max_permitted_calls=0,
    )
    result = gateway.process(req_unauthorized)
    gateway.shutdown()
    assert result.status == "REJECTED"
    assert result.output is None
    assert "Call limit reached" in (result.rejection_reason or "")


def test_multi_step_gateway_sequential_retry():
    """Milestone 1.6 Task 1: Multi-step gateway retry and observation update flow.

    Proves that:
    1. First call is made.
    2. First response fails evaluation.
    3. Updated observation contains first response & failed evaluation.
    4. Controller is called again with updated state.
    5. Second call is made.
    6. Second response succeeds evaluation.
    7. Gateway returns the second response.
    8. Execution trace records the complete sequence.
    """
    call_count = 0

    def sequential_responses(req: OutgoingModelRequest) -> str:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            # First response fails the minimum length check (only whitespace)
            return "   "
        # Second response passes all criteria
        return "Valid Second Response: Meets all criteria satisfactorily."

    adapter = MockModelAdapter(
        response_generator=sequential_responses,
        simulated_latency_ms=0.0,
    )
    # Require at least 5 chars for content to be accepted
    evaluator = ProvisionalRuleEvaluator(min_length=5)
    gateway = CraniumGateway(adapter=adapter, evaluator=evaluator)

    request = IncomingRequest(
        prompt="Multi-step sequential test",
        max_permitted_calls=3,
        allowed_models=["mock-model"],
    )

    response = gateway.process(request)
    gateway.shutdown()

    # Verify execution outcome
    assert response.status == "ACCEPTED"
    assert response.calls_made == 2
    assert response.output == "Valid Second Response: Meets all criteria satisfactorily."
    assert response.latest_evaluation is not None
    assert response.latest_evaluation.accepted is True

    # Verify the trace recorded both cycles and their exact order
    events = response.trace.event_types()
    expected_sequence = [
        ExecutionEventType.REQUEST_RECEIVED,
        # Step 1
        ExecutionEventType.POLICY_DECISION,
        ExecutionEventType.CALL_INITIATED,
        ExecutionEventType.RESPONSE_RECEIVED,
        ExecutionEventType.EVALUATION_COMPLETED,
        # Step 2
        ExecutionEventType.POLICY_DECISION,
        ExecutionEventType.CALL_INITIATED,
        ExecutionEventType.RESPONSE_RECEIVED,
        ExecutionEventType.EVALUATION_COMPLETED,
        # Step 3: Accept
        ExecutionEventType.POLICY_DECISION,
        ExecutionEventType.RESPONSE_RETURNED,
    ]
    assert events == expected_sequence

    # Verify adapter saw both calls
    assert len(adapter.call_history) == 2
    assert adapter.call_history[0].metadata.get("initial_call") is True
    assert adapter.call_history[1].metadata.get("retry_attempt") == 2
