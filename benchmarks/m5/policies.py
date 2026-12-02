"""Reference policies used by the M5 synthetic benchmark.

These policies make the comparison strategies explicit. They are benchmark
baselines, not production policies.
"""

from __future__ import annotations

import uuid

from cranium.controller.base import PolicyEngine
from cranium.types import ControlAction, ControlDecision, ObservableState, OutgoingModelRequest


class FixedBudgetWrapperPolicy(PolicyEngine):
    """Static wrapper: spend the configured call budget, then inspect the last result.

    It deliberately does not stop early after an accepted intermediate response.
    This represents a fixed-budget retry strategy and exposes its resource trade-off.
    """

    @property
    def policy_id(self) -> str:
        return "m5-fixed-budget-wrapper"

    @property
    def policy_version(self) -> str:
        return "1.0.0"

    def select_action(self, state: ObservableState) -> ControlDecision:
        max_calls = int(state.active_constraints.get("max_permitted_calls", 1))
        if state.total_calls_made < max_calls:
            return _call_decision(state, self.policy_id)

        evaluation = state.latest_evaluation
        if (
            state.latest_model_response is not None
            and evaluation is not None
            and evaluation.accepted
        ):
            return ControlDecision(
                action=ControlAction.ACCEPT_RESPONSE,
                final_output=state.latest_model_response.content,
            )
        return ControlDecision(
            action=ControlAction.REJECT_REQUEST,
            rejection_reason="Fixed call budget exhausted without an accepted final result.",
        )


def _call_decision(state: ObservableState, policy_id: str) -> ControlDecision:
    allowed_models = state.active_constraints.get("allowed_models", [])
    if not allowed_models:
        return ControlDecision(
            action=ControlAction.REJECT_REQUEST,
            rejection_reason="No allowed model is configured for benchmark invocation.",
        )
    timeout = float(state.active_constraints.get("timeout_seconds", 10.0))
    request = OutgoingModelRequest(
        call_id=f"m5-{uuid.uuid4().hex[:12]}",
        request_id=state.request_id,
        model_id=allowed_models[0],
        prompt=state.current_prompt,
        temperature=0.0,
        max_tokens=128,
        timeout_seconds=timeout,
        metadata={"benchmark_policy": policy_id},
    )
    return ControlDecision(
        action=ControlAction.CALL_MODEL,
        model_request=request,
        decision_metadata={"benchmark_policy": policy_id},
    )
