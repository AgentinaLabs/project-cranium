"""Provisional baseline policy for Project Cranium.

NOTE: This baseline policy uses deterministic heuristic control rules to facilitate
testing and validation of the controlled call prototype. It IS NOT a reinforcement
learning policy and should not be labeled as such. The formal RL policy formulation
will be defined and implemented in subsequent research milestones.
"""

from __future__ import annotations

import uuid

from cranium.controller.base import PolicyEngine
from cranium.types import ControlAction, ControlDecision, ObservableState, OutgoingModelRequest


class ProvisionalBaselinePolicy(PolicyEngine):
    """Deterministic rule-based baseline policy for prototype verification.

    Implements a simple one-step controlled invocation:
    1. If no model call has been made and constraints permit, issues CALL_MODEL.
    2. If a model response is present and evaluated as accepted, issues ACCEPT_RESPONSE.
    3. If calls exceed active constraints without acceptable output, issues REJECT_REQUEST.
    """

    def __init__(
        self,
        default_model: str = "mock-model",
        temperature: float | None = 0.7,
        max_tokens: int = 1024,
    ) -> None:
        self.default_model = default_model
        self.temperature = temperature
        self.max_tokens = max_tokens

    @property
    def policy_id(self) -> str:
        return "provisional-baseline-heuristic"

    @property
    def policy_version(self) -> str:
        return "0.1.0-provisional"

    def select_action(self, state: ObservableState) -> ControlDecision:
        max_calls = state.active_constraints.get("max_permitted_calls", 1)
        allowed_models = state.active_constraints.get("allowed_models", [self.default_model])

        # Step 1: Check if quota already exceeded before any call
        if state.total_calls_made >= max_calls and state.latest_model_response is None:
            return ControlDecision(
                action=ControlAction.REJECT_REQUEST,
                rejection_reason=(
                    f"Call limit reached ({state.total_calls_made}/{max_calls}) "
                    "before initial invocation."
                ),
                decision_metadata={"policy": self.policy_id, "step": state.step},
            )

        # Step 2: If we have an observable model response, evaluate outcome
        if state.latest_model_response is not None:
            evaluation = state.latest_evaluation
            if evaluation is not None and evaluation.accepted:
                return ControlDecision(
                    action=ControlAction.ACCEPT_RESPONSE,
                    final_output=state.latest_model_response.content,
                    decision_metadata={
                        "policy": self.policy_id,
                        "evaluation_score": evaluation.score,
                        "calls_made": state.total_calls_made,
                    },
                )

            # If evaluation failed but budget remains, retry could be supported
            if state.total_calls_made < max_calls:
                # Issue another call attempt (retry with fallback prompt or variation)
                target_model = allowed_models[0] if allowed_models else self.default_model
                call_id = f"call-{uuid.uuid4().hex[:8]}"
                model_request = OutgoingModelRequest(
                    call_id=call_id,
                    request_id=state.request_id,
                    model_id=target_model,
                    prompt=state.current_prompt,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    metadata={"retry_attempt": state.total_calls_made + 1},
                )
                return ControlDecision(
                    action=ControlAction.CALL_MODEL,
                    model_request=model_request,
                    decision_metadata={
                        "policy": self.policy_id,
                        "reason": "retry_after_eval_failure",
                    },
                )

            # Budget exhausted and evaluation rejected
            return ControlDecision(
                action=ControlAction.REJECT_REQUEST,
                rejection_reason="Maximum calls reached without satisfying acceptance criteria.",
                decision_metadata={"policy": self.policy_id, "calls_made": state.total_calls_made},
            )

        # Step 3: Initial call required
        target_model = allowed_models[0] if allowed_models else self.default_model
        call_id = f"call-{uuid.uuid4().hex[:8]}"
        model_request = OutgoingModelRequest(
            call_id=call_id,
            request_id=state.request_id,
            model_id=target_model,
            prompt=state.current_prompt,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            metadata={"initial_call": True},
        )
        return ControlDecision(
            action=ControlAction.CALL_MODEL,
            model_request=model_request,
            decision_metadata={"policy": self.policy_id, "step": state.step},
        )
