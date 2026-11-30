"""Project Cranium — Executive-Control Layer for Large Language Models."""

from cranium.adapters.base import ModelAdapter
from cranium.adapters.mock import MockModelAdapter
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
from cranium.telemetry import ExecutionEvent, ExecutionEventType, ExecutionTrace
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
    # Execution & Exceptions
    "CallExecutionError",
    "CallLimitExceededError",
    "CallTimeoutError",
    # Core types
    "ControlAction",
    "ControlDecision",
    "ControlledCallManager",
    # Gateway & API
    "CraniumGateway",
    "EvaluationResult",
    # Telemetry
    "ExecutionEvent",
    "ExecutionEventType",
    "ExecutionTrace",
    "GatewayResponse",
    # Persistence
    "InMemoryPolicyPersistence",
    "IncomingRequest",
    "InteractionMetadata",
    "LocalFilePolicyPersistence",
    # Adapters
    "MockModelAdapter",
    "ModelAdapter",
    "ModelResponse",
    "ObservableState",
    "OutgoingModelRequest",
    "PolicyCheckpoint",
    # Controller
    "PolicyEngine",
    "PolicyPersistence",
    "ProvisionalBaselinePolicy",
    # Evaluation
    "ProvisionalRuleEvaluator",
    "ResponseEvaluator",
    # Observation
    "StateBuilder",
    "TokenBudgetExceededError",
    "TokenUsageRecord",
    "UnauthorizedCallError",
    "create_gateway",
    "process_prompt",
]
