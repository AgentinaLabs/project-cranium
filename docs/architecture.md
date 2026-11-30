# Project Cranium — System Architecture

## 1. High-Level Architectural Overview

Project Cranium mediates all interactions between external callers and underlying Large Language Models (LLMs). The underlying LLM is treated strictly as an unmodifiable black box. Cranium never inspects or alters internal neural activations, hidden states, or weights.

```
       +---------------------------------------------+
       |               External Caller               |
       +---------------------------------------------+
                              │
                     [IncomingRequest]
                              ▼
       +=============================================+
       |               Cranium Gateway               |
       |  (Single entry point, request orchestration)|
       +=============================================+
                              │
       +──────────────────────┼──────────────────────+
       │                                             │
       ▼                                             ▼
+───────────────────────────────+         +───────────────────────+
| State & Resource Construction |         | Execution Telemetry   |
| (ObservableState, monotonic   |         | (Records trace events |
|  elapsed time, token records) |         |  masks keys & secrets)|
+───────────────────────────────+         +───────────────────────+
               │                                     ▲
               ▼                                     │
+───────────────────────────────+                    │
|    Executive Policy Engine    |                    │
| (Provisional baseline policy; |                    │
|  clean interface for RL)      |                    │
+───────────────────────────────+                    │
               │                                     │
        [ControlDecision]                            │
               ▼                                     │
+───────────────────────────────+                    │
|    Controlled Call Manager    |────────────────────┘
| (Enforces quotas, permissions,|
|  deadlines, and token budget) |
+───────────────────────────────+
               │
     [OutgoingModelRequest]
               ▼
+───────────────────────────────+
|      Model Adapter Layer      |
| (Offline MockModelAdapter,    |
|  zero external credentials)   |
+───────────────────────────────+
               │
        [ModelResponse]
               ▼
+───────────────────────────────+
| Response Evaluator            |
| (Replaceable response eval,   |
|  heuristic structural checks) |
+───────────────────────────────+
```

## 2. Logical Components

1. **Interface & Access Gateway (`cranium.gateway`)**:
   Acts as the solitary controlled entry point. Validates inbound structure, assigns session/request identifiers, initializes execution telemetry, tracks request-wide deadlines, and coordinates the controlled interaction loop. External callers never access LLM provider endpoints or credentials directly.

2. **Observation & State Construction (`cranium.observation`)**:
   Synthesizes the `ObservableState` comprising interaction history, call counts, active constraints, latest model responses, evaluation results, and cumulative resource metrics (`cumulative_token_usage`, `elapsed_time_seconds`, `remaining_call_budget`, `remaining_token_budget`). Elapsed time is tracked using a monotonic clock (`time.monotonic()`). Strictly adheres to black-box boundaries—no hidden states, attention maps, or private chain-of-thought activations are represented.

3. **Executive Policy Engine (`cranium.controller`)**:
   Exposes an abstract `PolicyEngine` interface that takes an `ObservableState` and emits a `ControlDecision`. In Milestones 1 & 1.6, a `ProvisionalBaselinePolicy` provides deterministic heuristic control. It is designed to be replaced by formal Reinforcement Learning policies without breaking the execution flow.

4. **Controlled Call Manager (`cranium.execution`)**:
   Enforces call permissions, rate limits, token ceilings, permitted retries, request deadlines, and cumulative token budgets.
   - **Token Reservation & Reconciliation**: Before each model dispatch, the manager reserves capacity for estimated prompt tokens plus maximum output allowance. If the reservation exceeds the request's `max_cumulative_tokens`, the call is rejected prior to dispatch. Following execution, actual provider-reported usage is reconciled into cumulative accounting. Unknown usage is explicitly tagged and never assumed to be zero.
   - **Real-Time Timeout Enforcement**: Calls are bounded by explicit deadlines. If a call exceeds its deadline, the control layer raises `CallTimeoutError` and isolates the execution state so late responses arriving from abandoned threads cannot mutate the completed gateway state. (Note: For synchronous transports, the caller-facing deadline terminates the control wait, while underlying synchronous threads run to completion in isolation without state effect).

5. **Model Adapter Layer (`cranium.adapters`)**:
   Decouples Cranium from provider SDKs. Defines an abstract `ModelAdapter` and implements a standalone `MockModelAdapter` that requires zero API keys or network access, simulating completions, latencies, and token usage deterministically.

6. **Response Processing & Evaluation (`cranium.evaluation`)**:
   Processes observable LLM outputs and applies a replaceable `ResponseEvaluator`. The baseline evaluator inspects output structure, token counts, and basic criteria, outputting an `EvaluationResult` that is fed back into state observation.

7. **Execution Telemetry (`cranium.telemetry`)**:
   Captures ordered execution events (`REQUEST_RECEIVED`, `POLICY_DECISION`, `CALL_INITIATED`, `RESPONSE_RECEIVED`, `CALL_TIMED_OUT`, `EVALUATION_COMPLETED`, `RESPONSE_RETURNED`, `CALL_REJECTED`). Automatically masks sensitive credentials and avoids persisting raw conversational prompts by default to guarantee data privacy.

8. **Policy Learning & Persistence (`cranium.controller.persistence`)**:
   Maintains a conceptual separation between caller memory and Cranium's policy parameters. Provides atomic file persistence (`LocalFilePolicyPersistence`) and in-memory persistence (`InMemoryPolicyPersistence`) with structure and JSON validation.
