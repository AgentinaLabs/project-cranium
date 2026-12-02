"""Lazy registry for the optional provider adapters supported by Cranium."""

from __future__ import annotations

from dataclasses import dataclass

from cranium.adapters.base import ModelAdapter


@dataclass(frozen=True)
class ProviderSpec:
    """Non-secret provider metadata used by CLIs and experiment runners."""

    name: str
    provider_id: str
    api_key_env: str
    model_env: str


PROVIDER_SPECS: dict[str, ProviderSpec] = {
    "gemini": ProviderSpec(
        name="gemini",
        provider_id="google_gemini_developer_api",
        api_key_env="GEMINI_API_KEY",
        model_env="CRANIUM_GEMINI_MODEL",
    ),
    "openai": ProviderSpec(
        name="openai",
        provider_id="openai_responses_api",
        api_key_env="OPENAI_API_KEY",
        model_env="CRANIUM_OPENAI_MODEL",
    ),
    "anthropic": ProviderSpec(
        name="anthropic",
        provider_id="anthropic_messages_api",
        api_key_env="ANTHROPIC_API_KEY",
        model_env="CRANIUM_ANTHROPIC_MODEL",
    ),
}


def get_provider_spec(provider: str) -> ProviderSpec:
    """Return a provider's safe, non-secret environment/configuration metadata."""
    try:
        return PROVIDER_SPECS[provider]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported provider '{provider}'. Choose one of {sorted(PROVIDER_SPECS)}."
        ) from exc


def create_provider_adapter(provider: str) -> ModelAdapter:
    """Construct one provider adapter, importing the optional SDK only on use."""
    if provider == "gemini":
        from cranium.adapters.gemini import GeminiAdapter

        return GeminiAdapter()
    if provider == "openai":
        from cranium.adapters.openai import OpenAIAdapter

        return OpenAIAdapter()
    if provider == "anthropic":
        from cranium.adapters.anthropic import AnthropicAdapter

        return AnthropicAdapter()
    get_provider_spec(provider)  # raises a useful, stable ValueError
    raise AssertionError("Unreachable provider registry branch")


def provider_names() -> tuple[str, ...]:
    """Return the stable provider choices exposed by CLIs."""
    return tuple(PROVIDER_SPECS)
