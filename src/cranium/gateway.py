"""Access Gateway for Project Cranium.

Serves as the single controlled entry point for all external requests. It
coordinates state construction, policy decisions, controlled model execution,
evaluation, resource accounting, event tracing, and episode trajectories.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from cranium.adapters.base import ModelAdapter
from cranium.controller.base import PolicyEngine
from cranium.controller.baseline import ProvisionalBaselinePolicy
from cranium.evaluation import ProvisionalRuleEvaluator, ResponseEvaluator
from cranium.execution import (
    CallExecutionError,
    CallTimeoutError,
    ControlledCallManager,
    TokenBudgetExceededError,
)
from cranium.observation import StateBuilder
from cranium.telemetry import ExecutionEventType, ExecutionTrace, redact_prompt
from cranium.trajectory import EpisodeTrajectory, EpisodeTrajectoryRecorder, TrajectorySink
from cranium.types import (
    ControlAction,
    ControlDecision,
    EvaluationResult,
    IncomingRequest,
    ModelResponse,
    ObservableState,
    OutgoingModelRequest,
)


@dataclass(frozen=True)
class GatewayResponse:
    """Standardized response returned to external callers."""

    request_id: str
    status: str  # "ACCEPTED", "REJECTED", "ERROR"
    output: str | None
    calls_made: int
    trace: ExecutionTrace
    latest_evaluation: EvaluationResult | None = None
    rejection_reason: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    trajectory: EpisodeTrajectory | None = None


class CraniumGateway:
    """The central access and mediation gateway for Project Cranium."""

    def __init__(
        self,
        adapter: ModelAdapter,
        policy: PolicyEngine | None = None,
        evaluator: ResponseEvaluator | None = None,
        preserve_full_prompts: bool = False,
        max_loop_iterations: int = 5,
        trajectory_sink: TrajectorySink | None = None,
    ) -> None:
        if max_loop_iterations < 1:
            raise ValueError("max_loop_iterations must be at least 1.")
        self.adapter = adapter
        self.call_manager = ControlledCallManager(adapter=adapter)
        self.policy = policy or ProvisionalBaselinePolicy()
        self.evaluator = evaluator or ProvisionalRuleEvaluator()
        self.preserve_full_prompts = preserve_full_prompts
        self.max_loop_iterations = max_loop_iterations
        self.trajectory_sink = trajectory_sink

    def shutdown(self, wait: bool = False) -> None:
        """Release call manager and, after workers finish, adapter resources."""
        self.call_manager.shutdown(wait=wait)
        if wait:
            close_adapter = getattr(self.adapter, "close", None)
            if callable(close_adapter):
                close_adapter()

    @staticmethod
    def _validate_decision_envelope(decision: Any) -> str | None:
        """Validate that a policy decision has one unambiguous action payload."""
        if not isinstance(decision, ControlDecision):
            return "Policy must return a ControlDecision instance."
        if not isinstance(decision.action, ControlAction):
            return "Policy returned an unsupported control action."
        if not isinstance(decision.decision_metadata, dict):
            return "Policy decision_metadata must be a dictionary."

        if decision.action == ControlAction.CALL_MODEL:
            if not isinstance(decision.model_request, OutgoingModelRequest):
                return "CALL_MODEL requires exactly one OutgoingModelRequest."
            if decision.final_output is not None or decision.rejection_reason is not None:
                return "CALL_MODEL cannot include final_output or rejection_reason."
        elif decision.action == ControlAction.ACCEPT_RESPONSE:
            if decision.model_request is not None or decision.rejection_reason is not None:
                return "ACCEPT_RESPONSE cannot include model_request or rejection_reason."
            if not isinstance(decision.final_output, str):
                return "ACCEPT_RESPONSE requires a string final_output."
        elif decision.action == ControlAction.REJECT_REQUEST:
            if decision.model_request is not None or decision.final_output is not None:
                return "REJECT_REQUEST cannot include model_request or final_output."
            if (
                not isinstance(decision.rejection_reason, str)
                or not decision.rejection_reason.strip()
            ):
                return "REJECT_REQUEST requires a non-empty rejection_reason."

        return None

    def process(self, request: IncomingRequest) -> GatewayResponse:
        """Process one request and return its response, event trace, and trajectory."""
        req_id = request.request_id or f"req-{uuid.uuid4().hex[:10]}"
        if not request.request_id:
            request = IncomingRequest(
                prompt=request.prompt,
                caller_id=request.caller_id,
                request_id=req_id,
                max_permitted_calls=request.max_permitted_calls,
                timeout_seconds=request.timeout_seconds,
                max_cumulative_tokens=request.max_cumulative_tokens,
                allowed_models=request.allowed_models,
                metadata=request.metadata,
                timestamp=request.timestamp,
            )

        start_monotonic = time.monotonic()
        request_deadline = start_monotonic + request.timeout_seconds
        policy_id = str(getattr(self.policy, "policy_id", type(self.policy).__name__))
        policy_version = str(getattr(self.policy, "policy_version", "unknown"))
        trajectory_recorder = EpisodeTrajectoryRecorder(req_id, policy_id, policy_version)

        trace = ExecutionTrace(
            request_id=req_id,
            preserve_full_prompts=self.preserve_full_prompts,
        )
        trace.record(
            ExecutionEventType.REQUEST_RECEIVED,
            details={
                "caller_id": request.caller_id,
                "prompt_summary": redact_prompt(
                    request.prompt, preserve_full=self.preserve_full_prompts
                ),
                "max_permitted_calls": request.max_permitted_calls,
                "max_cumulative_tokens": request.max_cumulative_tokens,
                "timeout_seconds": request.timeout_seconds,
                "allowed_models": request.allowed_models,
            },
        )

        state_builder = StateBuilder(request)
        step = 0
        calls_made = 0
        latest_response: ModelResponse | None = None
        latest_eval: EvaluationResult | None = None

        def current_state(current_step: int) -> ObservableState:
            return state_builder.build_state(
                step=current_step,
                total_calls_made=calls_made,
                latest_response=latest_response,
                latest_evaluation=latest_eval,
            )

        def record_trajectory_step(
            *,
            state_before: ObservableState | None,
            decision: ControlDecision | None,
            execution_status: str,
            step_started: float,
            state_after: ObservableState | None = None,
            response: ModelResponse | None = None,
            evaluation: EvaluationResult | None = None,
            call_request: OutgoingModelRequest | None = None,
            error_type: str | None = None,
            terminal: bool = False,
        ) -> None:
            trajectory_recorder.record_step(
                step_index=max(1, step),
                state_before=state_before,
                decision=decision,
                execution_status=execution_status,
                duration_ms=max(0.0, (time.monotonic() - step_started) * 1000),
                state_after=state_after,
                response=response,
                evaluation=evaluation,
                call_request=call_request,
                error_type=error_type,
                terminal=terminal,
            )

        def finish(
            *,
            status: str,
            output: str | None = None,
            rejection_reason: str | None = None,
            terminal_reason_code: str,
            metadata: dict[str, Any] | None = None,
        ) -> GatewayResponse:
            elapsed = max(0.0, time.monotonic() - start_monotonic)
            trajectory = trajectory_recorder.finalize(
                final_status=status,
                terminal_reason_code=terminal_reason_code,
                calls_made=calls_made,
                elapsed_seconds=elapsed,
                provider_attempts=sum(
                    event.event_type == ExecutionEventType.CALL_INITIATED for event in trace.events
                ),
                call_budget=request.max_permitted_calls,
                token_budget=request.max_cumulative_tokens,
                deadline_ms=request.timeout_seconds * 1000.0,
            )
            response_metadata = dict(metadata or {})
            response_metadata["trajectory_persisted"] = None
            if self.trajectory_sink is not None:
                try:
                    self.trajectory_sink.write(trajectory)
                    response_metadata["trajectory_persisted"] = True
                except Exception as exc:  # persistence must not change model outcome
                    response_metadata["trajectory_persisted"] = False
                    response_metadata["trajectory_persistence_error_type"] = type(exc).__name__
            return GatewayResponse(
                request_id=req_id,
                status=status,
                output=output,
                calls_made=calls_made,
                trace=trace,
                latest_evaluation=latest_eval,
                rejection_reason=rejection_reason,
                metadata=response_metadata,
                trajectory=trajectory,
            )

        while step < self.max_loop_iterations:
            step += 1
            step_started = time.monotonic()

            # Check the request-level wall deadline before selecting an action.
            now_mono = time.monotonic()
            if now_mono >= request_deadline:
                timeout_msg = (
                    f"Gateway request timeout exceeded ({request.timeout_seconds:.2f}s deadline)."
                )
                state = current_state(step)
                record_trajectory_step(
                    state_before=state,
                    decision=None,
                    execution_status="not_executed",
                    step_started=step_started,
                    state_after=state,
                    error_type="RequestDeadlineExceeded",
                    terminal=True,
                )
                trace.record(
                    ExecutionEventType.RESPONSE_RETURNED,
                    details={"status": "REJECTED", "reason": timeout_msg},
                )
                return finish(
                    status="REJECTED",
                    rejection_reason=timeout_msg,
                    terminal_reason_code="request_deadline_exceeded",
                    metadata={"total_steps": step, "elapsed_seconds": now_mono - start_monotonic},
                )

            state = current_state(step)

            # A policy failure is recorded as a terminal episode step.
            try:
                decision = self.policy.select_action(state)
            except Exception as exc:
                err_msg = f"Policy execution failed ({type(exc).__name__})."
                record_trajectory_step(
                    state_before=state,
                    decision=None,
                    execution_status="policy_failed",
                    step_started=step_started,
                    state_after=state,
                    error_type=type(exc).__name__,
                    terminal=True,
                )
                trace.record(
                    ExecutionEventType.CALL_REJECTED,
                    details={"step": step, "error": err_msg},
                )
                trace.record(
                    ExecutionEventType.RESPONSE_RETURNED,
                    details={"status": "ERROR", "reason": err_msg},
                )
                return finish(
                    status="ERROR",
                    rejection_reason=err_msg,
                    terminal_reason_code="policy_exception",
                    metadata={"total_steps": step},
                )

            decision_error = self._validate_decision_envelope(decision)
            if decision_error is not None:
                record_trajectory_step(
                    state_before=state,
                    decision=None,
                    execution_status="invalid_decision",
                    step_started=step_started,
                    state_after=state,
                    error_type="InvalidPolicyDecision",
                    terminal=True,
                )
                trace.record(
                    ExecutionEventType.CALL_REJECTED,
                    details={"step": step, "error": decision_error},
                )
                trace.record(
                    ExecutionEventType.RESPONSE_RETURNED,
                    details={"status": "ERROR", "reason": decision_error},
                )
                return finish(
                    status="ERROR",
                    rejection_reason=decision_error,
                    terminal_reason_code="invalid_policy_decision",
                    metadata={"total_steps": step},
                )

            trace.record(
                ExecutionEventType.POLICY_DECISION,
                details={
                    "step": step,
                    "action": decision.action.value,
                    "policy_id": policy_id,
                    "metadata": decision.decision_metadata,
                },
            )

            if decision.action == ControlAction.ACCEPT_RESPONSE:
                # A policy cannot manufacture an answer or bypass the evaluator.
                if (
                    latest_response is None
                    or latest_eval is None
                    or not latest_eval.accepted
                    or decision.final_output != latest_response.content
                ):
                    err_msg = (
                        "Policy attempted ACCEPT_RESPONSE without an accepted observed "
                        "response matching the evaluator-approved content."
                    )
                    record_trajectory_step(
                        state_before=state,
                        decision=decision,
                        execution_status="acceptance_rejected",
                        step_started=step_started,
                        state_after=state,
                        error_type="AcceptanceInvariantViolation",
                        terminal=True,
                    )
                    trace.record(
                        ExecutionEventType.CALL_REJECTED,
                        details={"error": err_msg, "step": step},
                    )
                    trace.record(
                        ExecutionEventType.RESPONSE_RETURNED,
                        details={"status": "ERROR", "reason": err_msg},
                    )
                    return finish(
                        status="ERROR",
                        rejection_reason=err_msg,
                        terminal_reason_code="acceptance_invariant_violation",
                        metadata={"total_steps": step},
                    )

                record_trajectory_step(
                    state_before=state,
                    decision=decision,
                    execution_status="accepted",
                    step_started=step_started,
                    state_after=state,
                    response=latest_response,
                    evaluation=latest_eval,
                    terminal=True,
                )
                trace.record(
                    ExecutionEventType.RESPONSE_RETURNED,
                    details={"status": "ACCEPTED", "calls_made": calls_made, "step": step},
                )
                return finish(
                    status="ACCEPTED",
                    output=decision.final_output,
                    terminal_reason_code="accepted",
                    metadata={
                        "total_steps": step,
                        "elapsed_seconds": time.monotonic() - start_monotonic,
                    },
                )

            if decision.action == ControlAction.REJECT_REQUEST:
                record_trajectory_step(
                    state_before=state,
                    decision=decision,
                    execution_status="rejected_by_policy",
                    step_started=step_started,
                    state_after=state,
                    terminal=True,
                )
                trace.record(
                    ExecutionEventType.RESPONSE_RETURNED,
                    details={
                        "status": "REJECTED",
                        "reason": decision.rejection_reason,
                        "calls_made": calls_made,
                    },
                )
                return finish(
                    status="REJECTED",
                    rejection_reason=decision.rejection_reason,
                    terminal_reason_code="rejected_by_policy",
                    metadata={
                        "total_steps": step,
                        "elapsed_seconds": time.monotonic() - start_monotonic,
                    },
                )

            # CALL_MODEL was already structurally validated above.
            call_request = decision.model_request
            assert call_request is not None
            if call_request.request_id != req_id:
                err_msg = (
                    "Policy issued CALL_MODEL with a request_id that does not match "
                    "the active gateway request."
                )
                record_trajectory_step(
                    state_before=state,
                    decision=decision,
                    execution_status="call_rejected",
                    step_started=step_started,
                    state_after=state,
                    call_request=call_request,
                    error_type="RequestIdMismatch",
                    terminal=True,
                )
                trace.record(
                    ExecutionEventType.CALL_REJECTED,
                    details={"error": err_msg, "step": step},
                )
                trace.record(
                    ExecutionEventType.RESPONSE_RETURNED,
                    details={"status": "ERROR", "reason": err_msg},
                )
                return finish(
                    status="ERROR",
                    rejection_reason=err_msg,
                    terminal_reason_code="call_request_mismatch",
                    metadata={"total_steps": step},
                )

            remaining_request_time = max(0.001, request_deadline - time.monotonic())
            call_timeout = min(call_request.timeout_seconds, remaining_request_time)
            cumulative_tokens = (
                None
                if state.cumulative_token_usage.is_unknown
                else (state.cumulative_token_usage.total_tokens or 0)
            )

            try:
                latest_response = self.call_manager.execute(
                    model_request=call_request,
                    original_request=request,
                    current_calls_made=calls_made,
                    current_cumulative_tokens=cumulative_tokens,
                    trace=trace,
                    effective_timeout=call_timeout,
                )
                calls_made += 1
            except (CallTimeoutError, TokenBudgetExceededError, CallExecutionError) as exc:
                err_type = type(exc).__name__
                record_trajectory_step(
                    state_before=state,
                    decision=decision,
                    execution_status="call_failed",
                    step_started=step_started,
                    state_after=current_state(step),
                    call_request=call_request,
                    error_type=err_type,
                    terminal=True,
                )
                trace.record(
                    ExecutionEventType.RESPONSE_RETURNED,
                    details={"status": "REJECTED", "error": str(exc)},
                )
                reason_code = (
                    "call_timeout"
                    if isinstance(exc, CallTimeoutError)
                    else "token_budget_exceeded"
                    if isinstance(exc, TokenBudgetExceededError)
                    else "call_execution_failed"
                )
                return finish(
                    status="REJECTED",
                    rejection_reason=str(exc),
                    terminal_reason_code=reason_code,
                    metadata={
                        "total_steps": step,
                        "elapsed_seconds": time.monotonic() - start_monotonic,
                    },
                )

            # The response and resource usage are recorded even if evaluation fails.
            try:
                latest_eval = self.evaluator.evaluate(latest_response)
            except Exception as exc:
                state_builder.record_step(
                    step=step,
                    action=ControlAction.CALL_MODEL.value,
                    response=latest_response,
                    evaluation=None,
                )
                after_state = current_state(step + 1)
                record_trajectory_step(
                    state_before=state,
                    decision=decision,
                    execution_status="evaluation_failed",
                    step_started=step_started,
                    state_after=after_state,
                    response=latest_response,
                    call_request=call_request,
                    error_type=type(exc).__name__,
                    terminal=True,
                )
                err_msg = f"Response evaluation failed ({type(exc).__name__})."
                trace.record(
                    ExecutionEventType.RESPONSE_RETURNED,
                    details={"status": "ERROR", "reason": err_msg},
                )
                return finish(
                    status="ERROR",
                    rejection_reason=err_msg,
                    terminal_reason_code="evaluation_exception",
                    metadata={"total_steps": step},
                )

            trace.record(
                ExecutionEventType.EVALUATION_COMPLETED,
                details={
                    "evaluation_id": latest_eval.evaluation_id,
                    "evaluator": latest_eval.evaluator_name,
                    "accepted": latest_eval.accepted,
                    "score": latest_eval.score,
                    "metrics": latest_eval.metrics,
                },
            )
            state_builder.record_step(
                step=step,
                action=ControlAction.CALL_MODEL.value,
                response=latest_response,
                evaluation=latest_eval,
            )
            after_state = current_state(step + 1)
            record_trajectory_step(
                state_before=state,
                decision=decision,
                execution_status="call_completed",
                step_started=step_started,
                state_after=after_state,
                response=latest_response,
                evaluation=latest_eval,
                call_request=call_request,
                terminal=False,
            )

        overflow_reason = (
            f"Execution exceeded maximum loop iterations ({self.max_loop_iterations})."
        )
        trace.record(
            ExecutionEventType.RESPONSE_RETURNED,
            details={"status": "REJECTED", "reason": overflow_reason},
        )
        return finish(
            status="REJECTED",
            rejection_reason=overflow_reason,
            terminal_reason_code="loop_limit",
            metadata={
                "total_steps": step,
                "elapsed_seconds": time.monotonic() - start_monotonic,
            },
        )
