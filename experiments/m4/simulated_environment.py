"""Synthetic-only environment for exercising the M4 PPO controller.

The success oracle is available only because this simulator creates the task
outcome. It is not a deployable evaluator for real LLM responses and must not be
used to claim semantic quality on real provider outputs.
"""

from __future__ import annotations

import random
import uuid

from cranium.adapters.base import ModelAdapter
from cranium.controller.base import PolicyEngine
from cranium.evaluation import ResponseEvaluator
from cranium.gateway import CraniumGateway, GatewayResponse
from cranium.types import (
    EvaluationResult,
    IncomingRequest,
    ModelResponse,
    OutgoingModelRequest,
)


class SimulatedTaskAdapter(ModelAdapter):
    """Generate success/failure outcomes from a seeded Bernoulli simulator."""

    def __init__(self, success_probability: float, seed: int) -> None:
        if not 0.0 <= success_probability <= 1.0:
            raise ValueError("success_probability must be in [0, 1]")
        self.success_probability = success_probability
        self.rng = random.Random(seed)
        self.calls = 0

    def supports_model(self, model_id: str) -> bool:
        return model_id == "sim-model"

    def execute_call(self, request: OutgoingModelRequest) -> ModelResponse:
        self.calls += 1
        success = self.rng.random() < self.success_probability
        content = (
            "Synthetic task outcome: success" if success else "Synthetic task outcome: unsuccessful"
        )
        prompt_tokens = max(1, len(request.prompt) // 4)
        completion_tokens = max(1, len(content) // 4)
        return ModelResponse(
            call_id=request.call_id,
            model_id=request.model_id,
            content=content,
            finish_reason="stop",
            token_usage={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            latency_ms=1.0,
            metadata={"simulated_task_success": success, "simulator_only": True},
        )


class SyntheticOracleEvaluator(ResponseEvaluator):
    """Read the simulator's hidden success flag; never use for production calls."""

    def evaluate(self, response: ModelResponse, criteria: dict | None = None) -> EvaluationResult:
        success = response.metadata.get("simulated_task_success") is True
        return EvaluationResult(
            evaluation_id=f"sim-eval-{uuid.uuid4().hex[:8]}",
            score=1.0 if success else 0.0,
            accepted=success,
            feedback="Synthetic oracle success." if success else "Synthetic oracle failure.",
            metrics={"simulated_task_success": success, "simulator_only": True},
            evaluator_name="SyntheticOracleEvaluator",
        )


def run_episode(
    policy: PolicyEngine,
    *,
    seed: int,
    success_probability: float = 0.35,
    max_calls: int = 3,
) -> tuple[GatewayResponse, float]:
    """Run one request-scoped simulator episode and return terminal reward."""
    adapter = SimulatedTaskAdapter(success_probability=success_probability, seed=seed)
    gateway = CraniumGateway(
        adapter=adapter,
        policy=policy,
        evaluator=SyntheticOracleEvaluator(),
        max_loop_iterations=max_calls + 2,
    )
    try:
        response = gateway.process(
            IncomingRequest(
                prompt="Synthetic benchmark task: produce a valid result.",
                caller_id="m4-simulator",
                max_permitted_calls=max_calls,
                timeout_seconds=2.0,
                max_cumulative_tokens=1000,
                allowed_models=["sim-model"],
                metadata={"simulator_only": True},
            )
        )
    finally:
        gateway.shutdown(wait=True)

    if response.status == "ACCEPTED" and response.latest_evaluation is not None:
        reward = 1.0 - 0.08 * response.calls_made
    else:
        reward = -0.60 - 0.04 * response.calls_made
    finish_episode = getattr(policy, "finish_episode", None)
    if callable(finish_episode):
        finish_episode(reward)
    return response, reward
