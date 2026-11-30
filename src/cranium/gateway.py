"""Access Gateway for Project Cranium.

Serves as the single controlled entry point for all external requests.
Coordinates state construction, policy decision selection, call management,
evaluation, and telemetry tracing.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any

from cranium.adapters.base import ModelAdapter
from cranium.controller.base import PolicyEngine
from cranium.controller.baseline import ProvisionalBaselinePolicy
from cranium.evaluation import ProvisionalRuleEvaluator, ResponseEvaluator
from cranium.execution import CallExecutionError, ControlledCallManager
from cranium.observation import StateBuilder
from cranium.telemetry import ExecutionEventType, ExecutionTrace, redact_prompt
from cranium.types import (
    ControlAction,
    EvaluationResult,
    IncomingRequest,
    ModelResponse,
)


@dataclass(frozen=True)
class GatewayResponse:
    """Standardized response returned by the Cranium gateway to external callers."""

    request_id: str
    status: str  # "ACCEPTED", "REJECTED", "ERROR"
    output: str | None
    calls_made: int
    trace: ExecutionTrace
    latest_evaluation: EvaluationResult | None = None
    rejection_reason: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class CraniumGateway:
    """The central access and mediation gateway for Project Cranium."""

    def __init__(
        self,
        adapter: ModelAdapter,
        policy: PolicyEngine | None = None,
        evaluator: ResponseEvaluator | None = None,
        preserve_full_prompts: bool = False,
        max_loop_iterations: int = 5,
    ) -> None:
        self.adapter = adapter
        self.call_manager = ControlledCallManager(adapter=adapter)
        self.policy = policy or ProvisionalBaselinePolicy()
        self.evaluator = evaluator or ProvisionalRuleEvaluator()
        self.preserve_full_prompts = preserve_full_prompts
        self.max_loop_iterations = max_loop_iterations

    def process(self, request: IncomingRequest) -> GatewayResponse:
        """Process an external request through Cranium's executive control pipeline."""
        # Ensure a unique request ID exists
        req_id = request.request_id or f"req-{uuid.uuid4().hex[:10]}"
        if not request.request_id:
            # Create a shallow copy with assigned ID
            request = IncomingRequest(
                prompt=request.prompt,
                caller_id=request.caller_id,
                request_id=req_id,
                max_permitted_calls=request.max_permitted_calls,
                timeout_seconds=request.timeout_seconds,
                allowed_models=request.allowed_models,
                metadata=request.metadata,
                timestamp=request.timestamp,
            )

        trace = ExecutionTrace(request_id=req_id, preserve_full_prompts=self.preserve_full_prompts)
        trace.record(
            ExecutionEventType.REQUEST_RECEIVED,
            details={
                "caller_id": request.caller_id,
                "prompt_summary": redact_prompt(
                    request.prompt, preserve_full=self.preserve_full_prompts
                ),
                "max_permitted_calls": request.max_permitted_calls,
                "allowed_models": request.allowed_models,
            },
        )

        state_builder = StateBuilder(request)
        step = 0
        calls_made = 0
        latest_response: ModelResponse | None = None
        latest_eval: EvaluationResult | None = None

        while step < self.max_loop_iterations:
            step += 1

            # 1. Construct observable state
            state = state_builder.build_state(
                step=step,
                total_calls_made=calls_made,
                latest_response=latest_response,
                latest_evaluation=latest_eval,
            )

            # 2. Executive Policy selects next action
            decision = self.policy.select_action(state)
            trace.record(
                ExecutionEventType.POLICY_DECISION,
                details={
                    "step": step,
                    "action": decision.action.value,
                    "policy_id": self.policy.policy_id,
                    "metadata": decision.decision_metadata,
                },
            )

            # 3. Handle decision
            if decision.action == ControlAction.ACCEPT_RESPONSE:
                trace.record(
                    ExecutionEventType.RESPONSE_RETURNED,
                    details={
                        "status": "ACCEPTED",
                        "calls_made": calls_made,
                        "step": step,
                    },
                )
                return GatewayResponse(
                    request_id=req_id,
                    status="ACCEPTED",
                    output=decision.final_output,
                    calls_made=calls_made,
                    trace=trace,
                    latest_evaluation=latest_eval,
                    metadata={"total_steps": step},
                )

            elif decision.action == ControlAction.REJECT_REQUEST:
                trace.record(
                    ExecutionEventType.RESPONSE_RETURNED,
                    details={
                        "status": "REJECTED",
                        "reason": decision.rejection_reason,
                        "calls_made": calls_made,
                    },
                )
                return GatewayResponse(
                    request_id=req_id,
                    status="REJECTED",
                    output=None,
                    calls_made=calls_made,
                    trace=trace,
                    latest_evaluation=latest_eval,
                    rejection_reason=decision.rejection_reason,
                    metadata={"total_steps": step},
                )

            elif decision.action == ControlAction.CALL_MODEL:
                if decision.model_request is None:
                    err_msg = "Policy issued CALL_MODEL without providing OutgoingModelRequest."
                    trace.record(ExecutionEventType.CALL_REJECTED, details={"error": err_msg})
                    return GatewayResponse(
                        request_id=req_id,
                        status="ERROR",
                        output=None,
                        calls_made=calls_made,
                        trace=trace,
                        rejection_reason=err_msg,
                    )

                try:
                    # Controlled call execution
                    latest_response = self.call_manager.execute(
                        model_request=decision.model_request,
                        original_request=request,
                        current_calls_made=calls_made,
                        trace=trace,
                    )
                    calls_made += 1

                    # Evaluate observable response
                    latest_eval = self.evaluator.evaluate(latest_response)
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

                    # Update observable history
                    state_builder.record_step(
                        step=step,
                        action="CALL_MODEL",
                        response=latest_response,
                        evaluation=latest_eval,
                    )

                except CallExecutionError as exc:
                    trace.record(
                        ExecutionEventType.RESPONSE_RETURNED,
                        details={"status": "REJECTED", "error": str(exc)},
                    )
                    return GatewayResponse(
                        request_id=req_id,
                        status="REJECTED",
                        output=None,
                        calls_made=calls_made,
                        trace=trace,
                        rejection_reason=str(exc),
                        metadata={"total_steps": step},
                    )

        # Loop iteration limit reached without terminal decision
        overflow_reason = (
            f"Execution exceeded maximum loop iterations ({self.max_loop_iterations})."
        )
        trace.record(
            ExecutionEventType.RESPONSE_RETURNED,
            details={"status": "REJECTED", "reason": overflow_reason},
        )
        return GatewayResponse(
            request_id=req_id,
            status="REJECTED",
            output=None,
            calls_made=calls_made,
            trace=trace,
            latest_evaluation=latest_eval,
            rejection_reason=overflow_reason,
            metadata={"total_steps": step},
        )
