"""Abstract base class for Cranium executive policy engines."""

from __future__ import annotations

from abc import ABC, abstractmethod

from cranium.types import ControlDecision, ObservableState


class PolicyEngine(ABC):
    """Abstract interface for Cranium's executive policy engine.

    Decouples the control decision mechanism from the execution gateway.
    Different control implementations (heuristic baselines, rule engines,
    and future formal Reinforcement Learning policies) adhere to this contract.
    """

    @property
    @abstractmethod
    def policy_id(self) -> str:
        """Unique identifier for this policy."""
        pass

    @property
    @abstractmethod
    def policy_version(self) -> str:
        """Semantic version of the policy implementation."""
        pass

    @abstractmethod
    def select_action(self, state: ObservableState) -> ControlDecision:
        """Evaluate the observable state and select the next executive control decision."""
        pass
