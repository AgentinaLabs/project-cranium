"""Provider-independent and provider-specific model adapters."""

from cranium.adapters.anthropic import AnthropicAdapter, AnthropicAdapterConfigurationError
from cranium.adapters.base import ModelAdapter
from cranium.adapters.gemini import GeminiAdapter, GeminiAdapterConfigurationError
from cranium.adapters.mock import MockModelAdapter
from cranium.adapters.openai import OpenAIAdapter, OpenAIAdapterConfigurationError
from cranium.adapters.registry import (
    ProviderSpec,
    create_provider_adapter,
    get_provider_spec,
    provider_names,
)

__all__ = [
    "AnthropicAdapter",
    "AnthropicAdapterConfigurationError",
    "GeminiAdapter",
    "GeminiAdapterConfigurationError",
    "MockModelAdapter",
    "ModelAdapter",
    "OpenAIAdapter",
    "OpenAIAdapterConfigurationError",
    "ProviderSpec",
    "create_provider_adapter",
    "get_provider_spec",
    "provider_names",
]
