"""Project Cranium — Executive-Control Layer for Large Language Models."""

from cranium.adapters.anthropic import AnthropicAdapter, AnthropicAdapterConfigurationError
from cranium.adapters.base import ModelAdapter
from cranium.adapters.gemini import GeminiAdapter, GeminiAdapterConfigurationError
from cranium.adapters.mock import MockModelAdapter
from cranium.adapters.openai import OpenAIAdapter, OpenAIAdapterConfigurationError
from cranium.api import create_gateway, process_prompt
from cranium.controller.base import PolicyEngine
from cranium.controller.baseline import ProvisionalBaselinePolicy
from cranium.controller.persistence import (
    InMemoryPolicyPersistence,
    LocalFilePolicyPersistence,
    PolicyCheckpoint,
    PolicyPersistence,
)
from cranium.evaluation import ProvisionalRuleEvaluator, ResponseEvaluator
from cranium.execution import (
    CallExecutionError,
    CallLimitExceededError,
    CallTimeoutError,
    ControlledCallManager,
    TokenBudgetExceededError,
    UnauthorizedCallError,
)
from cranium.gateway import CraniumGateway, GatewayResponse
from cranium.observation import StateBuilder
from cranium.reward import (
    EpisodeCostMetrics,
    MeasurementQuality,
    OutcomeAssessment,
    OutcomeStatus,
    ProviderCostAssessment,
    RewardUnavailableError,
    RewardVector,
    RewardWeights,
    build_reward_vector,
)
from cranium.telemetry import ExecutionEvent, ExecutionEventType, ExecutionTrace
from cranium.trajectory import (
    EpisodeTrajectory,
    JsonlTrajectorySink,
    TrajectorySink,
    TrajectoryStep,
)
from cranium.types import (
    ControlAction,
    ControlDecision,
    EvaluationResult,
    IncomingRequest,
    InteractionMetadata,
    ModelResponse,
    ObservableState,
    OutgoingModelRequest,
    TokenUsageRecord,
)

__version__ = "0.1.0"

__all__ = [
    'AnthropicAdapter',
    'AnthropicAdapterConfigurationError',
    'CallExecutionError',
    'CallLimitExceededError',
    'CallTimeoutError',
    'ControlAction',
    'ControlDecision',
    'ControlledCallManager',
    'CraniumGateway',
    'DatasetBuildSummary',
    'DatasetIntegrityError',
    'EpisodeCostMetrics',
    'EpisodeTrajectory',
    'EvaluationResult',
    'ExecutionEvent',
    'ExecutionEventType',
    'ExecutionTrace',
    'GatewayResponse',
    'GeminiAdapter',
    'GeminiAdapterConfigurationError',
    'InMemoryPolicyPersistence',
    'IncomingRequest',
    'InteractionMetadata',
    'JsonlTrajectorySink',
    'LocalFilePolicyPersistence',
    'MeasurementQuality',
    'MockModelAdapter',
    'ModelAdapter',
    'ModelResponse',
    'ObservableState',
    'OpenAIAdapter',
    'OpenAIAdapterConfigurationError',
    'OutcomeAssessment',
    'OutcomeStatus',
    'OutgoingModelRequest',
    'PolicyCheckpoint',
    'PolicyEngine',
    'PolicyPersistence',
    'ProviderCostAssessment',
    'ProvisionalBaselinePolicy',
    'ProvisionalRuleEvaluator',
    'ResponseEvaluator',
    'RewardUnavailableError',
    'RewardVector',
    'RewardWeights',
    'StateBuilder',
    'TokenBudgetExceededError',
    'TokenUsageRecord',
    'TrajectorySink',
    'TrajectoryStep',
    'UnauthorizedCallError',
    'build_labeled_episode_dataset',
    'build_reward_vector',
    'create_gateway',
    'process_prompt',
    'write_labeled_episode_dataset',
]


_DATASET_EXPORTS = {
    "DatasetBuildSummary",
    "DatasetIntegrityError",
    "build_labeled_episode_dataset",
    "write_labeled_episode_dataset",
}


def __getattr__(name: str):
    """Load dataset helpers lazily to keep ``python -m cranium.dataset`` clean.

    The public top-level exports remain backwards compatible, but importing the
    package no longer pre-imports the dataset CLI module before runpy executes it.
    """
    if name in _DATASET_EXPORTS:
        from importlib import import_module

        module = import_module("cranium.dataset")
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
