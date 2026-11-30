"""Project Cranium — Executive-Control Layer for Large Language Models."""

from cranium.adapters.base import ModelAdapter
from cranium.adapters.mock import MockModelAdapter
from cranium.api import create_gateway, process_prompt
from cranium.controller.base import PolicyEngine
from cranium.controller.baseline import ProvisionalBaselinePolicy
from cranium.evaluation import ProvisionalRuleEvaluator, ResponseEvaluator
from cranium.execution import (
    CallExecutionError,
    CallLimitExceededError,
    ControlledCallManager,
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
)

__version__ = "0.1.0"

__all__ = [
    "CallExecutionError",
    "CallLimitExceededError",
    # Core types
    "ControlAction",
    "ControlDecision",
    # Execution & Exceptions
    "ControlledCallManager",
    # Gateway & API
    "CraniumGateway",
    "EvaluationResult",
    # Telemetry
    "ExecutionEvent",
    "ExecutionEventType",
    "ExecutionTrace",
    "GatewayResponse",
    "IncomingRequest",
    "InteractionMetadata",
    "MockModelAdapter",
    # Adapters
    "ModelAdapter",
    "ModelResponse",
    "ObservableState",
    "OutgoingModelRequest",
    # Controller
    "PolicyEngine",
    "ProvisionalBaselinePolicy",
    "ProvisionalRuleEvaluator",
    # Evaluation
    "ResponseEvaluator",
    # Observation
    "StateBuilder",
    "UnauthorizedCallError",
    "create_gateway",
    "process_prompt",
]
