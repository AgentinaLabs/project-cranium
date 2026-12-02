"""Privacy-conscious episode trajectory records for executive-policy analysis.

Trajectory records intentionally exclude raw prompts, model response bodies,
provider credentials, evaluator feedback text, and arbitrary policy metadata
values. They retain the structured observations and outcomes needed to inspect
control flow and later construct reviewed training datasets.
"""

from __future__ import annotations

import json
import math
import os
import threading
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from cranium.telemetry import sanitize_value
from cranium.types import (
    ControlDecision,
    EvaluationResult,
    ModelResponse,
    ObservableState,
    OutgoingModelRequest,
)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _finite_number(value: Any) -> int | float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _safe_identifier(value: Any) -> str | None:
    """Accept bounded string identifiers only and mask recognizable secrets."""
    if not isinstance(value, str):
        return None
    return str(sanitize_value(value[:128]))


def _token_usage_summary(response: ModelResponse) -> dict[str, Any]:
    usage = response.get_token_record()
    return {
        "prompt_tokens": _finite_number(usage.prompt_tokens),
        "completion_tokens": _finite_number(usage.completion_tokens),
        "total_tokens": _finite_number(usage.total_tokens),
        "is_estimated": bool(usage.is_estimated),
        "is_unknown": bool(usage.is_unknown),
    }


def _response_summary(response: ModelResponse | None) -> dict[str, Any] | None:
    if response is None:
        return None
    return {
        "call_id": _safe_identifier(response.call_id),
        "model_id": _safe_identifier(response.model_id),
        "finish_reason": _safe_identifier(response.finish_reason),
        "latency_ms": _finite_number(response.latency_ms),
        "output_length": len(response.content) if isinstance(response.content, str) else None,
        "token_usage": _token_usage_summary(response),
    }


def _evaluation_summary(evaluation: EvaluationResult | None) -> dict[str, Any] | None:
    if evaluation is None:
        return None
    return {
        "evaluation_id": _safe_identifier(evaluation.evaluation_id),
        "evaluator_name": _safe_identifier(evaluation.evaluator_name),
        "accepted": evaluation.accepted,
        "score": _finite_number(evaluation.score),
        # Metric names aid schema analysis without persisting arbitrary values.
        "metric_names": sorted(str(key) for key in evaluation.metrics),
    }


def _resource_snapshot(state: ObservableState | None) -> dict[str, Any] | None:
    if state is None:
        return None
    return {
        "total_calls_made": state.total_calls_made,
        "elapsed_time_seconds": _finite_number(state.elapsed_time_seconds),
        "remaining_call_budget": state.remaining_call_budget,
        "remaining_token_budget": state.remaining_token_budget,
        "cumulative_token_usage": state.cumulative_token_usage.to_dict(),
    }


def _observation_summary(state: ObservableState | None) -> dict[str, Any] | None:
    if state is None:
        return None
    return {
        "step": state.step,
        "total_calls_made": state.total_calls_made,
        "latest_response": _response_summary(state.latest_model_response),
        "latest_evaluation": _evaluation_summary(state.latest_evaluation),
        "resources": _resource_snapshot(state),
        # Deliberately do not include current_prompt, caller_id, or history text.
    }


def _call_summary(request: OutgoingModelRequest | None) -> dict[str, Any] | None:
    if request is None:
        return None
    return {
        "call_id": _safe_identifier(request.call_id),
        "request_id": _safe_identifier(request.request_id),
        "model_id": _safe_identifier(request.model_id),
        "temperature": _finite_number(request.temperature),
        "max_tokens": (
            request.max_tokens
            if isinstance(request.max_tokens, int) and not isinstance(request.max_tokens, bool)
            else None
        ),
        "timeout_seconds": _finite_number(request.timeout_seconds),
        "estimated_prompt_tokens": (
            request.estimated_prompt_tokens
            if isinstance(request.estimated_prompt_tokens, int)
            and not isinstance(request.estimated_prompt_tokens, bool)
            else None
        ),
        "stop_sequence_count": (
            len(request.stop_sequences) if isinstance(request.stop_sequences, list) else None
        ),
        # Prompt, system instruction, stop-sequence values, and arbitrary
        # request metadata are intentionally excluded.
    }


@dataclass(frozen=True)
class TrajectoryStep:
    """One observation-decision-execution-result transition."""

    step_index: int
    recorded_at: str
    observation: dict[str, Any] | None
    action: str | None
    policy_id: str
    policy_version: str
    decision_metadata_keys: tuple[str, ...]
    execution_status: str
    call: dict[str, Any] | None
    response: dict[str, Any] | None
    evaluation: dict[str, Any] | None
    resources_after: dict[str, Any] | None
    duration_ms: float
    error_type: str | None = None
    terminal: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready representation."""
        data = asdict(self)
        data["decision_metadata_keys"] = list(self.decision_metadata_keys)
        return data


@dataclass(frozen=True)
class EpisodeTrajectory:
    """Completed trajectory for one gateway request/episode."""

    trajectory_id: str
    request_id: str
    policy_id: str
    policy_version: str
    started_at: str
    completed_at: str
    final_status: str
    terminal_reason_code: str
    calls_made: int
    elapsed_seconds: float
    steps: tuple[TrajectoryStep, ...]
    # Schema v2 records the request constraints and outbound attempts needed
    # for auditable reward/cost reconstruction. None means unavailable (legacy).
    provider_attempts: int | None = None
    call_budget: int | None = None
    token_budget: int | None = None
    deadline_ms: float | None = None
    schema_version: int = 2

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready representation with stable field names."""
        return {
            "schema_version": self.schema_version,
            "trajectory_id": self.trajectory_id,
            "request_id": self.request_id,
            "policy": {"id": self.policy_id, "version": self.policy_version},
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "final_status": self.final_status,
            "terminal_reason_code": self.terminal_reason_code,
            "calls_made": self.calls_made,
            "successful_responses": self.calls_made,
            "provider_attempts": self.provider_attempts,
            "call_budget": self.call_budget,
            "token_budget": self.token_budget,
            "deadline_ms": self.deadline_ms,
            "elapsed_seconds": self.elapsed_seconds,
            "steps": [step.to_dict() for step in self.steps],
        }


class TrajectorySink(Protocol):
    """Storage contract for completed trajectories."""

    def write(self, trajectory: EpisodeTrajectory) -> None:
        """Persist one completed trajectory."""


_PATH_LOCKS: dict[str, threading.Lock] = {}
_PATH_LOCKS_GUARD = threading.Lock()


@contextmanager
def _interprocess_file_lock(target_path: Path):
    """Lock a sidecar file across local processes on Windows and POSIX."""
    lock_path = target_path.with_name(target_path.name + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as lock_handle:
        lock_handle.seek(0, os.SEEK_END)
        if lock_handle.tell() == 0:
            lock_handle.write(b"0")
            lock_handle.flush()
        lock_handle.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(lock_handle.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                lock_handle.seek(0)
                msvcrt.locking(lock_handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)


class JsonlTrajectorySink:
    """Append completed trajectories to a JSON Lines file.

    The file is created with owner-only permissions (0600) where supported.
    A process-local lock and an OS-level sidecar lock serialize writes from
    threads and concurrent local processes. Use a database/queue for distributed
    hosts or network filesystems with uncertain locking semantics.
    """

    def __init__(self, path: str | Path, *, fsync: bool = False) -> None:
        self.path = Path(path)
        self.fsync = fsync
        lock_key = str(self.path.resolve())
        with _PATH_LOCKS_GUARD:
            self._lock = _PATH_LOCKS.setdefault(lock_key, threading.Lock())

    def write(self, trajectory: EpisodeTrajectory) -> None:
        payload = (
            json.dumps(
                trajectory.to_dict(),
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            )
            + "\n"
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, _interprocess_file_lock(self.path):
            flags = os.O_APPEND | os.O_CREAT | os.O_WRONLY
            fd = os.open(self.path, flags, 0o600)
            try:
                # Enforce the intended permissions if the file pre-existed.
                try:
                    os.fchmod(fd, 0o600)
                except (AttributeError, OSError):
                    pass
                remaining = memoryview(payload.encode("utf-8"))
                while remaining:
                    written = os.write(fd, remaining)
                    if written <= 0:
                        raise OSError("Trajectory append made no forward progress.")
                    remaining = remaining[written:]
                if self.fsync:
                    os.fsync(fd)
            finally:
                os.close(fd)


class EpisodeTrajectoryRecorder:
    """Build a complete, content-minimized trajectory for one request."""

    def __init__(self, request_id: str, policy_id: str, policy_version: str) -> None:
        self.request_id = request_id
        self.policy_id = policy_id
        self.policy_version = policy_version
        self.trajectory_id = str(uuid.uuid4())
        self.started_at = _utc_now()
        self._steps: list[TrajectoryStep] = []

    def record_step(
        self,
        *,
        step_index: int,
        state_before: ObservableState | None,
        decision: ControlDecision | None,
        execution_status: str,
        duration_ms: float,
        state_after: ObservableState | None = None,
        response: ModelResponse | None = None,
        evaluation: EvaluationResult | None = None,
        call_request: OutgoingModelRequest | None = None,
        error_type: str | None = None,
        terminal: bool = False,
    ) -> None:
        action = None
        metadata_keys: tuple[str, ...] = ()
        if decision is not None:
            action = getattr(decision.action, "value", str(decision.action))
            if isinstance(decision.decision_metadata, dict):
                metadata_keys = tuple(sorted(str(key) for key in decision.decision_metadata))

        safe_duration_ms = max(0.0, _finite_number(duration_ms) or 0.0)
        self._steps.append(
            TrajectoryStep(
                step_index=step_index,
                recorded_at=_utc_now(),
                observation=_observation_summary(state_before),
                action=action,
                policy_id=_safe_identifier(self.policy_id) or "unknown-policy",
                policy_version=_safe_identifier(self.policy_version) or "unknown-version",
                decision_metadata_keys=metadata_keys,
                execution_status=execution_status,
                call=_call_summary(call_request),
                response=_response_summary(response),
                evaluation=_evaluation_summary(evaluation),
                resources_after=_resource_snapshot(state_after or state_before),
                duration_ms=safe_duration_ms,
                error_type=error_type,
                terminal=terminal,
            )
        )

    def finalize(
        self,
        *,
        final_status: str,
        terminal_reason_code: str,
        calls_made: int,
        elapsed_seconds: float,
        provider_attempts: int | None = None,
        call_budget: int | None = None,
        token_budget: int | None = None,
        deadline_ms: float | None = None,
    ) -> EpisodeTrajectory:
        """Close the episode and ensure exactly its final step is terminal."""
        if not self._steps:
            self._steps.append(
                TrajectoryStep(
                    step_index=1,
                    recorded_at=_utc_now(),
                    observation=None,
                    action=None,
                    policy_id=_safe_identifier(self.policy_id) or "unknown-policy",
                    policy_version=_safe_identifier(self.policy_version) or "unknown-version",
                    decision_metadata_keys=(),
                    execution_status="not_started",
                    call=None,
                    response=None,
                    evaluation=None,
                    resources_after=None,
                    duration_ms=max(0.0, elapsed_seconds * 1000),
                    error_type=None,
                    terminal=True,
                )
            )
        elif not self._steps[-1].terminal:
            self._steps[-1] = replace(self._steps[-1], terminal=True)

        return EpisodeTrajectory(
            trajectory_id=self.trajectory_id,
            request_id=_safe_identifier(self.request_id) or "unknown-request",
            policy_id=_safe_identifier(self.policy_id) or "unknown-policy",
            policy_version=_safe_identifier(self.policy_version) or "unknown-version",
            started_at=self.started_at,
            completed_at=_utc_now(),
            final_status=final_status,
            terminal_reason_code=terminal_reason_code,
            calls_made=calls_made,
            elapsed_seconds=max(0.0, elapsed_seconds),
            steps=tuple(self._steps),
            provider_attempts=provider_attempts,
            call_budget=call_budget,
            token_budget=token_budget,
            deadline_ms=deadline_ms,
            schema_version=2,
        )
