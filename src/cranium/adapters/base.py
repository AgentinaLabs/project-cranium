"""Abstract base class for model adapters in Project Cranium."""

from __future__ import annotations

from abc import ABC, abstractmethod

from cranium.types import ModelResponse, OutgoingModelRequest


class ModelAdapter(ABC):
    """Provider-independent interface for Large Language Model backends.

    Concrete implementations adapt provider-specific APIs (or local/mock
    systems) to Cranium's standard request/response boundary.
    """

    @abstractmethod
    def execute_call(self, request: OutgoingModelRequest) -> ModelResponse:
        """Execute a controlled model request and return the observed ModelResponse."""
        pass

    @abstractmethod
    def supports_model(self, model_id: str) -> bool:
        """Check whether the adapter supports the requested model identifier."""
        pass

    def close(self) -> None:
        """Release provider resources owned by this adapter, if any."""
        return None
