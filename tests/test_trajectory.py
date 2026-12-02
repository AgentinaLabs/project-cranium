"""Tests for complete, privacy-conscious executive-policy trajectories."""

import json
import os
from pathlib import Path

from cranium.adapters.mock import MockModelAdapter
from cranium.controller.base import PolicyEngine
from cranium.gateway import CraniumGateway
from cranium.trajectory import JsonlTrajectorySink
from cranium.types import (
    ControlAction,
    ControlDecision,
    IncomingRequest,
    ObservableState,
    OutgoingModelRequest,
)


class RetryOncePolicy(PolicyEngine):
    @property
    def policy_id(self) -> str:
        return "trajectory-retry"

    @property
    def policy_version(self) -> str:
        return "1.2.0"

    def select_action(self, state: ObservableState) -> ControlDecision:
        if state.latest_model_response is None or not state.latest_evaluation.accepted:
            return ControlDecision(
                action=ControlAction.CALL_MODEL,
                model_request=OutgoingModelRequest(
                    call_id=f"trajectory-call-{state.total_calls_made + 1}",
                    request_id=state.request_id,
                    model_id="mock-model",
                    prompt=state.current_prompt,
                    max_tokens=32,
                ),
                decision_metadata={
                    "attempt": state.total_calls_made + 1,
                    "private_note": "do not persist",
                },
            )
        return ControlDecision(
            action=ControlAction.ACCEPT_RESPONSE,
            final_output=state.latest_model_response.content,
        )


class RaisingPolicy(PolicyEngine):
    @property
    def policy_id(self) -> str:
        return "raising-policy"

    @property
    def policy_version(self) -> str:
        return "1.0.0"

    def select_action(self, state: ObservableState) -> ControlDecision:
        raise RuntimeError("must not be stored")


def test_successful_episode_records_observation_decision_execution_and_terminal_state(
    tmp_path: Path,
):
    path = tmp_path / "trajectories" / "episodes.jsonl"
    sink = JsonlTrajectorySink(path)
    adapter = MockModelAdapter(
        response_generator=lambda _request: "A private answer body",
        simulated_latency_ms=0.0,
    )
    gateway = CraniumGateway(adapter=adapter, policy=RetryOncePolicy(), trajectory_sink=sink)

    response = gateway.process(
        IncomingRequest(prompt="A private user prompt", request_id="trajectory-success")
    )

    assert response.status == "ACCEPTED"
    assert response.trajectory is not None
    trajectory = response.trajectory
    assert trajectory.request_id == "trajectory-success"
    assert trajectory.final_status == "ACCEPTED"
    assert trajectory.terminal_reason_code == "accepted"
    assert len(trajectory.steps) == 2

    call_step, accept_step = trajectory.steps
    assert call_step.action == "CALL_MODEL"
    assert call_step.execution_status == "call_completed"
    assert call_step.call["model_id"] == "mock-model"
    assert call_step.response["output_length"] == len("A private answer body")
    assert call_step.response["token_usage"] is not None
    assert call_step.resources_after["total_calls_made"] == 1
    assert call_step.terminal is False
    assert accept_step.action == "ACCEPT_RESPONSE"
    assert accept_step.execution_status == "accepted"
    assert accept_step.terminal is True
    assert response.metadata["trajectory_persisted"] is True

    stored = path.read_text(encoding="utf-8").splitlines()
    assert len(stored) == 1
    record = json.loads(stored[0])
    serialized = json.dumps(record)
    assert record["schema_version"] == 2
    assert record["final_status"] == "ACCEPTED"
    assert record["provider_attempts"] == 1
    assert record["call_budget"] == 3
    assert record["deadline_ms"] == 30000.0
    assert "A private user prompt" not in serialized
    assert "A private answer body" not in serialized
    assert "private_note" in serialized  # key name only, never its value
    assert "do not persist" not in serialized
    # POSIX permission bits are not enforced by os.open(mode=...) on Windows.
    # On Windows, the file inherits the parent directory's NTFS ACL instead.
    if os.name == "posix":
        assert path.stat().st_mode & 0o777 == 0o600


def test_retry_episode_records_each_observation_action_and_outcome():
    answers = iter(["   ", "A valid second answer."])
    adapter = MockModelAdapter(
        response_generator=lambda _request: next(answers),
        simulated_latency_ms=0.0,
    )
    gateway = CraniumGateway(adapter=adapter, policy=RetryOncePolicy())

    response = gateway.process(IncomingRequest(prompt="retry trajectory", max_permitted_calls=3))

    assert response.status == "ACCEPTED"
    assert response.trajectory is not None
    steps = response.trajectory.steps
    assert [step.action for step in steps] == ["CALL_MODEL", "CALL_MODEL", "ACCEPT_RESPONSE"]
    assert [step.execution_status for step in steps] == [
        "call_completed",
        "call_completed",
        "accepted",
    ]
    assert steps[0].evaluation["accepted"] is False
    assert steps[1].evaluation["accepted"] is True
    assert steps[0].resources_after["total_calls_made"] == 1
    assert steps[1].resources_after["total_calls_made"] == 2
    assert sum(step.terminal for step in steps) == 1
    assert steps[-1].terminal is True


def test_policy_exception_creates_terminal_trajectory_step():
    gateway = CraniumGateway(
        adapter=MockModelAdapter(simulated_latency_ms=0.0),
        policy=RaisingPolicy(),
    )
    response = gateway.process(IncomingRequest(prompt="policy failure"))

    assert response.status == "ERROR"
    assert response.trajectory is not None
    assert response.trajectory.terminal_reason_code == "policy_exception"
    assert len(response.trajectory.steps) == 1
    step = response.trajectory.steps[0]
    assert step.execution_status == "policy_failed"
    assert step.error_type == "RuntimeError"
    assert step.terminal is True


def test_trajectory_persistence_failure_does_not_change_model_result():
    class BrokenSink:
        def write(self, trajectory):
            raise OSError("sensitive path detail")

    gateway = CraniumGateway(
        adapter=MockModelAdapter(default_response="safe answer", simulated_latency_ms=0.0),
        trajectory_sink=BrokenSink(),
    )
    response = gateway.process(IncomingRequest(prompt="persistence failure"))

    assert response.status == "ACCEPTED"
    assert (response.output or "").startswith("safe answer")
    assert response.trajectory is not None
    assert response.metadata["trajectory_persisted"] is False
    assert response.metadata["trajectory_persistence_error_type"] == "OSError"
    assert "sensitive path detail" not in str(response.metadata)


def test_loop_limit_marks_last_transition_as_terminal():
    class AlwaysCallPolicy(PolicyEngine):
        @property
        def policy_id(self) -> str:
            return "always-call"

        @property
        def policy_version(self) -> str:
            return "1.0.0"

        def select_action(self, state: ObservableState) -> ControlDecision:
            return ControlDecision(
                action=ControlAction.CALL_MODEL,
                model_request=OutgoingModelRequest(
                    call_id=f"call-{state.step}",
                    request_id=state.request_id,
                    model_id="mock-model",
                    prompt=state.current_prompt,
                ),
            )

    gateway = CraniumGateway(
        adapter=MockModelAdapter(default_response="not accepted", simulated_latency_ms=0.0),
        policy=AlwaysCallPolicy(),
        max_loop_iterations=2,
    )
    response = gateway.process(IncomingRequest(prompt="loop limit"))

    assert response.status == "REJECTED"
    assert response.trajectory is not None
    assert response.trajectory.terminal_reason_code == "loop_limit"
    assert len(response.trajectory.steps) == 2
    assert response.trajectory.steps[-1].terminal is True


def test_trajectory_without_sink_is_returned_but_not_persisted():
    gateway = CraniumGateway(
        adapter=MockModelAdapter(default_response="answer", simulated_latency_ms=0.0)
    )
    response = gateway.process(IncomingRequest(prompt="in-memory only"))

    assert response.trajectory is not None
    assert response.metadata["trajectory_persisted"] is None


def test_pre_dispatch_call_rejection_is_recorded_without_dispatching_model():
    class DisallowedPolicy(PolicyEngine):
        @property
        def policy_id(self) -> str:
            return "disallowed-policy"

        @property
        def policy_version(self) -> str:
            return "1.0.0"

        def select_action(self, state: ObservableState) -> ControlDecision:
            return ControlDecision(
                action=ControlAction.CALL_MODEL,
                model_request=OutgoingModelRequest(
                    call_id="blocked-call",
                    request_id=state.request_id,
                    model_id="not-allowed",
                    prompt=state.current_prompt,
                ),
            )

    adapter = MockModelAdapter(supported_models=["mock-model"], simulated_latency_ms=0.0)
    gateway = CraniumGateway(adapter=adapter, policy=DisallowedPolicy())
    response = gateway.process(
        IncomingRequest(prompt="do not dispatch", allowed_models=["mock-model"])
    )

    assert response.status == "REJECTED"
    assert not adapter.call_history
    assert response.trajectory is not None
    assert response.trajectory.terminal_reason_code == "call_execution_failed"
    step = response.trajectory.steps[-1]
    assert step.execution_status == "call_failed"
    assert step.call["call_id"] == "blocked-call"
    assert step.error_type == "UnauthorizedCallError"
    assert step.terminal is True


def test_evaluator_exception_is_logged_as_terminal_error():
    class RaisingEvaluator:
        def evaluate(self, response):
            raise ValueError("private evaluator detail")

    gateway = CraniumGateway(
        adapter=MockModelAdapter(default_response="private model output", simulated_latency_ms=0.0),
        evaluator=RaisingEvaluator(),  # type: ignore[arg-type]
    )
    response = gateway.process(IncomingRequest(prompt="evaluation exception"))

    assert response.status == "ERROR"
    assert response.trajectory is not None
    assert response.trajectory.terminal_reason_code == "evaluation_exception"
    step = response.trajectory.steps[-1]
    assert step.execution_status == "evaluation_failed"
    assert step.error_type == "ValueError"
    assert step.response["output_length"] > 0
    assert "private model output" not in str(response.trajectory.to_dict())
    assert "private evaluator detail" not in str(response.trajectory.to_dict())


def test_malformed_call_configuration_is_still_safely_recorded():
    class MalformedCallPolicy(PolicyEngine):
        @property
        def policy_id(self) -> str:
            return "malformed-call-policy"

        @property
        def policy_version(self) -> str:
            return "1.0.0"

        def select_action(self, state: ObservableState) -> ControlDecision:
            return ControlDecision(
                action=ControlAction.CALL_MODEL,
                model_request=OutgoingModelRequest(
                    call_id="malformed-call",
                    request_id=state.request_id,
                    model_id="mock-model",
                    prompt=state.current_prompt,
                    stop_sequences=None,  # type: ignore[arg-type]
                ),
            )

    gateway = CraniumGateway(
        adapter=MockModelAdapter(simulated_latency_ms=0.0),
        policy=MalformedCallPolicy(),
    )
    response = gateway.process(IncomingRequest(prompt="malformed call config"))

    assert response.status == "REJECTED"
    assert response.trajectory is not None
    call_step = response.trajectory.steps[-1]
    assert call_step.execution_status == "call_failed"
    assert call_step.call["stop_sequence_count"] is None
    assert call_step.error_type == "UnauthorizedCallError"


def test_jsonl_sink_serializes_concurrent_appends_across_instances(tmp_path: Path):
    from concurrent.futures import ThreadPoolExecutor

    from cranium.trajectory import EpisodeTrajectoryRecorder

    path = tmp_path / "concurrent" / "episodes.jsonl"
    trajectories = []
    for index in range(24):
        recorder = EpisodeTrajectoryRecorder(f"request-{index}", "test-policy", "1.0")
        trajectories.append(
            recorder.finalize(
                final_status="REJECTED",
                terminal_reason_code="test_complete",
                calls_made=0,
                elapsed_seconds=0.0,
            )
        )

    def append_one(trajectory):
        JsonlTrajectorySink(path).write(trajectory)

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(append_one, trajectories))

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(trajectories)
    parsed = [json.loads(line) for line in lines]
    assert {item["request_id"] for item in parsed} == {f"request-{index}" for index in range(24)}
