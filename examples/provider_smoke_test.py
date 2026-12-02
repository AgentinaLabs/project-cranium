"""Run one confirmed provider smoke request through the Cranium gateway.

This is a connectivity/response-contract check, not a quality benchmark. It
performs exactly one provider attempt and evaluates a fixed sentinel response.
Credentials are read only from the current process environment.

Example (after installing the selected optional provider SDK)::

    python -m examples.provider_smoke_test --provider gemini \
        --model gemini-3.5-flash-lite --confirm-live-run
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
import uuid
from collections.abc import Callable
from typing import Any

from cranium.adapters.base import ModelAdapter
from cranium.adapters.registry import create_provider_adapter, get_provider_spec, provider_names
from cranium.controller.baseline import ProvisionalBaselinePolicy
from cranium.evaluation import ResponseEvaluator
from cranium.gateway import CraniumGateway
from cranium.types import EvaluationResult, IncomingRequest, ModelResponse

SENTINEL = "CRANIUM_PROVIDER_SMOKE_OK"


class SentinelEvaluator(ResponseEvaluator):
    """Accept only the exact sentinel requested by this smoke experiment."""

    def evaluate(
        self, response: ModelResponse, criteria: dict[str, Any] | None = None
    ) -> EvaluationResult:
        exact_match = isinstance(response.content, str) and response.content.strip() == SENTINEL
        return EvaluationResult(
            evaluation_id=str(uuid.uuid4()),
            score=1.0 if exact_match else 0.0,
            accepted=exact_match,
            feedback=("Exact sentinel received." if exact_match else "Sentinel mismatch."),
            metrics={"exact_sentinel_match": exact_match},
            evaluator_name="CraniumProviderSmokeSentinel",
        )


def run_smoke_test(
    *,
    provider: str,
    model_id: str,
    timeout_seconds: float = 45.0,
    adapter_factory: Callable[[], ModelAdapter] | None = None,
) -> dict[str, Any]:
    """Make one bounded model call through Cranium and return a safe summary."""
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model_id must be a non-empty string")
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not math.isfinite(float(timeout_seconds))
        or timeout_seconds <= 0
        or timeout_seconds > 180
    ):
        raise ValueError("timeout_seconds must be finite, positive, and no greater than 180")

    spec = get_provider_spec(provider)
    factory = adapter_factory or (lambda: create_provider_adapter(provider))
    adapter = factory()
    if not adapter.supports_model(model_id):
        adapter.close()
        raise ValueError(
            f"Model '{model_id}' is not accepted by the {provider} adapter. "
            "Use an exact provider model identifier."
        )

    # Sampling parameters are omitted for provider portability. Provider-native
    # defaults can differ and are not claimed to be distribution-matched.
    policy = ProvisionalBaselinePolicy(
        default_model=model_id,
        temperature=None,
        max_tokens=32,
    )
    gateway = CraniumGateway(
        adapter=adapter,
        policy=policy,
        evaluator=SentinelEvaluator(),
        max_loop_iterations=3,
    )
    request_id = f"provider-smoke-{provider}-{uuid.uuid4().hex[:10]}"
    started = time.perf_counter()
    try:
        result = gateway.process(
            IncomingRequest(
                prompt=(
                    "For a provider connectivity check, reply with exactly this text and "
                    "nothing else: " + SENTINEL
                ),
                caller_id="cranium-provider-smoke",
                request_id=request_id,
                max_permitted_calls=1,
                timeout_seconds=timeout_seconds,
                max_cumulative_tokens=256,
                allowed_models=[model_id],
                metadata={"experiment": "provider_smoke", "provider": provider},
            )
        )
    finally:
        gateway.shutdown(wait=True)

    usage: dict[str, Any] | None = None
    trajectory = result.trajectory
    if trajectory is not None:
        seen_call_ids: set[str] = set()
        for step in trajectory.steps:
            response = step.response
            if not isinstance(response, dict):
                continue
            call_id = response.get("call_id")
            if isinstance(call_id, str) and call_id and call_id in seen_call_ids:
                continue
            if isinstance(call_id, str) and call_id:
                seen_call_ids.add(call_id)
            token_usage = response.get("token_usage")
            if isinstance(token_usage, dict):
                usage = token_usage

    exact_match = bool(
        result.status == "ACCEPTED"
        and result.output is not None
        and result.output.strip() == SENTINEL
        and result.latest_evaluation is not None
        and result.latest_evaluation.accepted
    )
    return {
        "provider": spec.provider_id,
        "model_id": model_id,
        "status": result.status,
        "request_id": request_id,
        "calls_made": result.calls_made,
        "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 3),
        "token_usage": usage,
        "response_check": "passed" if exact_match else "failed",
        "terminal_reason_code": (
            trajectory.terminal_reason_code if trajectory is not None else None
        ),
        "rejection_reason": result.rejection_reason,
        "sampling_mode": "provider_default_parameter_omitted",
        "limitations": [
            "One sentinel request verifies connectivity and response normalization only.",
            "It is not a task-quality, latency, cost, or provider-superiority benchmark.",
            (
                "A client timeout does not prove that provider-side generation was "
                "cancelled or unbilled."
            ),
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=provider_names(), required=True)
    parser.add_argument("--model", default=None)
    parser.add_argument("--timeout-seconds", type=float, default=45.0)
    parser.add_argument("--confirm-live-run", action="store_true")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if not args.confirm_live_run:
        parser.error("A live request is disabled unless --confirm-live-run is supplied.")
    spec = get_provider_spec(args.provider)
    model_id = (args.model or os.getenv(spec.model_env) or "").strip()
    if not model_id:
        parser.error(f"Supply --model or set {spec.model_env}.")
    if not os.getenv(spec.api_key_env) and not (
        args.provider == "gemini" and os.getenv("GOOGLE_API_KEY")
    ):
        parser.error(f"Set {spec.api_key_env} in the local process environment.")
    if not (0 < args.timeout_seconds <= 180):
        parser.error("--timeout-seconds must be greater than 0 and at most 180 seconds.")
    try:
        summary = run_smoke_test(
            provider=args.provider,
            model_id=model_id,
            timeout_seconds=args.timeout_seconds,
        )
    except Exception as exc:
        print(
            json.dumps(
                {
                    "provider": args.provider,
                    "model_id": model_id,
                    "status": "ERROR",
                    "error_type": type(exc).__name__,
                },
                indent=2,
            )
        )
        return 1
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if summary["response_check"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
