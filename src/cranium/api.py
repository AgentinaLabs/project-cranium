"""High-level public API entry point for Project Cranium."""

from __future__ import annotations

from typing import Any

from cranium.adapters.mock import MockModelAdapter
from cranium.gateway import CraniumGateway, GatewayResponse
from cranium.trajectory import TrajectorySink
from cranium.types import IncomingRequest


def create_gateway(
    adapter: Any | None = None,
    preserve_full_prompts: bool = False,
    trajectory_sink: TrajectorySink | None = None,
) -> CraniumGateway:
    """Factory to create a configured CraniumGateway instance.

    Defaults to the offline MockModelAdapter if no adapter is explicitly provided.
    """
    model_adapter = adapter or MockModelAdapter()
    return CraniumGateway(
        adapter=model_adapter,
        preserve_full_prompts=preserve_full_prompts,
        trajectory_sink=trajectory_sink,
    )


def process_prompt(
    prompt: str,
    caller_id: str = "anonymous",
    allowed_models: list[str] | None = None,
    max_permitted_calls: int = 3,
    adapter: Any | None = None,
) -> GatewayResponse:
    """Convenience function to dispatch a prompt through Cranium's gateway."""
    gateway = create_gateway(adapter=adapter)
    request = IncomingRequest(
        prompt=prompt,
        caller_id=caller_id,
        allowed_models=allowed_models or ["mock-model", "default"],
        max_permitted_calls=max_permitted_calls,
    )
    return gateway.process(request)
