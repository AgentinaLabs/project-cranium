"""Tests for Cranium Gateway access mediation and control loops."""

from cranium.adapters.mock import MockModelAdapter
from cranium.controller.base import PolicyEngine
from cranium.gateway import CraniumGateway
from cranium.telemetry import ExecutionEventType
from cranium.types import ControlAction, ControlDecision, IncomingRequest, ObservableState


class RecordingPolicy(PolicyEngine):
    """Custom policy that records every invocation to verify controller order."""

    def __init__(self) -> None:
        self.invocations: list[ObservableState] = []

    @property
    def policy_id(self) -> str:
        return "recording-policy"

    @property
    def policy_version(self) -> str:
        return "1.0.0"

    def select_action(self, state: ObservableState) -> ControlDecision:
        self.invocations.append(state)
        if state.latest_model_response is None:
            from cranium.types import OutgoingModelRequest

            return ControlDecision(
                action=ControlAction.CALL_MODEL,
                model_request=OutgoingModelRequest(
                    call_id="call-rec",
                    request_id=state.request_id,
                    model_id="mock-model",
                    prompt=state.current_prompt,
                ),
            )
        return ControlDecision(
            action=ControlAction.ACCEPT_RESPONSE,
            final_output=state.latest_model_response.content,
        )


def test_controller_invoked_before_model_call():
    """Verify that controller is invoked prior to executing any model call."""
    adapter = MockModelAdapter(simulated_latency_ms=0.0)
    policy = RecordingPolicy()
    gateway = CraniumGateway(adapter=adapter, policy=policy)

    request = IncomingRequest(prompt="Order check prompt", allowed_models=["mock-model"])
    response = gateway.process(request)

    assert response.status == "ACCEPTED"
    assert len(policy.invocations) == 2
    # First invocation occurred when no calls had been made yet
    assert policy.invocations[0].total_calls_made == 0
    assert policy.invocations[0].latest_model_response is None

    # Check trace event ordering
    events = response.trace.event_types()
    policy_idx = events.index(ExecutionEventType.POLICY_DECISION)
    call_idx = events.index(ExecutionEventType.CALL_INITIATED)
    assert policy_idx < call_idx, "POLICY_DECISION must precede CALL_INITIATED"


def test_model_accessed_strictly_through_adapter():
    """Verify that model access passes through the adapter."""
    adapter = MockModelAdapter(
        default_response="Intercepted by adapter",
        simulated_latency_ms=0.0,
    )
    gateway = CraniumGateway(adapter=adapter)

    request = IncomingRequest(prompt="Through adapter test")
    response = gateway.process(request)

    assert response.status == "ACCEPTED"
    assert len(adapter.call_history) == 1
    assert adapter.call_history[0].prompt == "Through adapter test"
    assert "Intercepted by adapter" in (response.output or "")


def test_unauthorized_call_rejected_by_gateway():
    """Verify that requesting a disallowed model is safely rejected by Cranium."""
    adapter = MockModelAdapter(supported_models=["mock-model"], simulated_latency_ms=0.0)

    # Custom policy attempting to use an unauthorized model
    class UnauthorizedModelPolicy(PolicyEngine):
        @property
        def policy_id(self) -> str:
            return "rogue-policy"

        @property
        def policy_version(self) -> str:
            return "1.0.0"

        def select_action(self, state: ObservableState) -> ControlDecision:
            from cranium.types import OutgoingModelRequest

            return ControlDecision(
                action=ControlAction.CALL_MODEL,
                model_request=OutgoingModelRequest(
                    call_id="call-rogue",
                    request_id=state.request_id,
                    model_id="disallowed-super-model",
                    prompt="Unauthorized call",
                ),
            )

    gateway = CraniumGateway(adapter=adapter, policy=UnauthorizedModelPolicy())
    request = IncomingRequest(prompt="Try rogue", allowed_models=["mock-model"])
    response = gateway.process(request)

    assert response.status == "REJECTED"
    assert response.output is None
    assert "Unauthorized model" in (response.rejection_reason or "")
    assert response.trace.has_event(ExecutionEventType.CALL_REJECTED)


def test_gateway_shutdown_closes_adapter_after_waiting():
    class CloseTrackingAdapter(MockModelAdapter):
        def __init__(self):
            super().__init__(simulated_latency_ms=0.0)
            self.closed = False

        def close(self):
            self.closed = True

    adapter = CloseTrackingAdapter()
    gateway = CraniumGateway(adapter=adapter)
    gateway.shutdown(wait=True)
    assert adapter.closed is True


def test_gateway_rejects_policy_fabricated_acceptance():
    """The gateway must not accept text that was not observed and evaluated."""

    class FabricatedAcceptPolicy(PolicyEngine):
        @property
        def policy_id(self) -> str:
            return "fabricated-accept-policy"

        @property
        def policy_version(self) -> str:
            return "1.0.0"

        def select_action(self, state: ObservableState) -> ControlDecision:
            return ControlDecision(
                action=ControlAction.ACCEPT_RESPONSE,
                final_output="fabricated answer",
            )

    adapter = MockModelAdapter(simulated_latency_ms=0.0)
    gateway = CraniumGateway(adapter=adapter, policy=FabricatedAcceptPolicy())
    response = gateway.process(IncomingRequest(prompt="Do not fabricate"))

    assert response.status == "ERROR"
    assert response.output is None
    assert response.calls_made == 0
    assert "without an accepted observed response" in (response.rejection_reason or "")


def test_gateway_rejects_call_with_mismatched_request_id():
    """An action cannot route a model call under a different request identifier."""

    class MismatchedRequestPolicy(PolicyEngine):
        @property
        def policy_id(self) -> str:
            return "mismatched-request-policy"

        @property
        def policy_version(self) -> str:
            return "1.0.0"

        def select_action(self, state: ObservableState) -> ControlDecision:
            from cranium.types import OutgoingModelRequest

            return ControlDecision(
                action=ControlAction.CALL_MODEL,
                model_request=OutgoingModelRequest(
                    call_id="call-mismatch",
                    request_id="another-request",
                    model_id="mock-model",
                    prompt=state.current_prompt,
                ),
            )

    adapter = MockModelAdapter(simulated_latency_ms=0.0)
    gateway = CraniumGateway(adapter=adapter, policy=MismatchedRequestPolicy())
    response = gateway.process(IncomingRequest(prompt="Request id validation"))

    assert response.status == "ERROR"
    assert response.calls_made == 0
    assert "does not match" in (response.rejection_reason or "")


def test_gateway_rejects_non_decision_policy_output():
    class InvalidReturnPolicy(RecordingPolicy):
        def select_action(self, state: ObservableState):
            return None

    gateway = CraniumGateway(
        adapter=MockModelAdapter(simulated_latency_ms=0.0),
        policy=InvalidReturnPolicy(),
    )
    response = gateway.process(IncomingRequest(prompt="Malformed policy output"))

    assert response.status == "ERROR"
    assert response.calls_made == 0
    assert "ControlDecision" in (response.rejection_reason or "")
    assert response.trace.has_event(ExecutionEventType.CALL_REJECTED)


def test_gateway_rejects_unknown_control_action():
    class UnknownActionPolicy(PolicyEngine):
        @property
        def policy_id(self) -> str:
            return "unknown-action-policy"

        @property
        def policy_version(self) -> str:
            return "1.0.0"

        def select_action(self, state: ObservableState) -> ControlDecision:
            return ControlDecision(action="CALL_MODEL")  # type: ignore[arg-type]

    gateway = CraniumGateway(
        adapter=MockModelAdapter(simulated_latency_ms=0.0),
        policy=UnknownActionPolicy(),
    )
    response = gateway.process(IncomingRequest(prompt="Unknown action"))

    assert response.status == "ERROR"
    assert response.calls_made == 0
    assert "unsupported control action" in (response.rejection_reason or "")


def test_gateway_rejects_conflicting_action_payload():
    class ConflictingPayloadPolicy(PolicyEngine):
        @property
        def policy_id(self) -> str:
            return "conflicting-payload-policy"

        @property
        def policy_version(self) -> str:
            return "1.0.0"

        def select_action(self, state: ObservableState) -> ControlDecision:
            from cranium.types import OutgoingModelRequest

            return ControlDecision(
                action=ControlAction.CALL_MODEL,
                model_request=OutgoingModelRequest(
                    call_id="call-conflict",
                    request_id=state.request_id,
                    model_id="mock-model",
                    prompt=state.current_prompt,
                ),
                final_output="should-not-be-present",
            )

    adapter = MockModelAdapter(simulated_latency_ms=0.0)
    gateway = CraniumGateway(adapter=adapter, policy=ConflictingPayloadPolicy())
    response = gateway.process(IncomingRequest(prompt="Conflicting action payload"))

    assert response.status == "ERROR"
    assert response.calls_made == 0
    assert not adapter.call_history
    assert "cannot include final_output" in (response.rejection_reason or "")


def test_gateway_converts_policy_exception_to_controlled_error():
    class RaisingPolicy(PolicyEngine):
        @property
        def policy_id(self) -> str:
            return "raising-policy"

        @property
        def policy_version(self) -> str:
            return "1.0.0"

        def select_action(self, state: ObservableState) -> ControlDecision:
            raise RuntimeError("sensitive implementation detail")

    gateway = CraniumGateway(
        adapter=MockModelAdapter(simulated_latency_ms=0.0),
        policy=RaisingPolicy(),
    )
    response = gateway.process(IncomingRequest(prompt="Policy exception"))

    assert response.status == "ERROR"
    assert response.calls_made == 0
    assert "RuntimeError" in (response.rejection_reason or "")
    assert "sensitive implementation detail" not in (response.rejection_reason or "")
