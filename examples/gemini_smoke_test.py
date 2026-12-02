"""Run one low-cost, Cranium-mediated Gemini Developer API smoke test.

Required environment variables:
    GEMINI_API_KEY: API key for a Google AI project with API access enabled.
    CRANIUM_GEMINI_MODEL: Exact Gemini model identifier enabled for that project.

This script deliberately performs only one request with a small output limit.
It does not print the API key or persist the prompt/response to disk.
"""

from __future__ import annotations

import os
import sys

from cranium import CraniumGateway, GeminiAdapter, IncomingRequest
from cranium.adapters.gemini import GeminiAdapterConfigurationError
from cranium.controller.baseline import ProvisionalBaselinePolicy

EXPECTED_OUTPUT = "CRANIUM_GEMINI_SMOKE_OK"


def matches_smoke_sentinel(output: str | None) -> bool:
    """Require the exact requested marker; structural non-empty checks are insufficient."""
    return output == EXPECTED_OUTPUT


def main() -> int:
    model_id = os.getenv("CRANIUM_GEMINI_MODEL", "").strip()
    if not model_id:
        print(
            "Set CRANIUM_GEMINI_MODEL to an enabled Gemini model identifier.",
            file=sys.stderr,
        )
        return 2

    if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        print(
            "Set GEMINI_API_KEY in this process environment before running the smoke test.",
            file=sys.stderr,
        )
        return 2

    try:
        adapter = GeminiAdapter()
    except GeminiAdapterConfigurationError as exc:
        print(f"Gemini adapter configuration failed: {exc}", file=sys.stderr)
        return 2

    policy = ProvisionalBaselinePolicy(
        default_model=model_id,
        temperature=0.2,
        max_tokens=128,
    )
    gateway = CraniumGateway(adapter=adapter, policy=policy)

    try:
        result = gateway.process(
            IncomingRequest(
                prompt=f"Reply with exactly this text and nothing else: {EXPECTED_OUTPUT}",
                allowed_models=[model_id],
                max_permitted_calls=1,
                timeout_seconds=15.0,
                max_cumulative_tokens=256,
            )
        )
    finally:
        gateway.shutdown(wait=True)

    print(f"status={result.status}")
    print(f"model={model_id}")
    print(f"calls_made={result.calls_made}")

    response_events = [
        event for event in result.trace.events if event.event_type.value == "RESPONSE_RECEIVED"
    ]
    if response_events:
        usage = response_events[-1].details.get("token_usage", {})
        print(f"token_usage={usage}")

    if result.status != "ACCEPTED":
        print(f"reason={result.rejection_reason or 'No accepted response.'}", file=sys.stderr)
        return 1

    if not matches_smoke_sentinel(result.output):
        print("response_check=failed (exact sentinel mismatch)", file=sys.stderr)
        return 1

    print("response_check=passed")
    print("Smoke test passed. One live provider call returned the exact sentinel through Cranium.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
