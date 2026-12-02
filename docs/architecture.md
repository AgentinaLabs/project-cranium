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
| (Offline Mock; optional Gemini)|
|  provider-specific SDK adapter |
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
   Exposes an abstract `PolicyEngine` interface that takes an `ObservableState` and emits a `ControlDecision`. The deterministic `ProvisionalBaselinePolicy` remains the reference baseline. An optional PyTorch PPO implementation (`PPOPolicy`) is available as an experimental M4 controller and learns only among the three high-level control actions with fixed model-call parameters.

4. **Controlled Call Manager (`cranium.execution`)**:
   Enforces call permissions, rate limits, token ceilings, permitted retries, request deadlines, and cumulative token budgets.
   - **Token Reservation & Reconciliation**: Before each model dispatch, the manager reserves capacity for estimated prompt tokens plus maximum output allowance. If the reservation exceeds the request's `max_cumulative_tokens`, the call is rejected prior to dispatch. Following execution, actual provider-reported usage is reconciled into cumulative accounting. Unknown usage is explicitly tagged and never assumed to be zero.
   - **Real-Time Timeout Enforcement**: Calls are bounded by explicit deadlines. If a call exceeds its deadline, the control layer raises `CallTimeoutError` and isolates the execution state so late responses arriving from abandoned threads cannot mutate the completed gateway state. (Note: For synchronous transports, the caller-facing deadline terminates the control wait, while underlying synchronous threads run to completion in isolation without state effect).

5. **Model Adapter Layer (`cranium.adapters`)**:
   Decouples Cranium from provider SDKs. Defines an abstract `ModelAdapter`, a standalone `MockModelAdapter` for deterministic offline testing, and optional `GeminiAdapter`, `OpenAIAdapter`, and `AnthropicAdapter` implementations using the providers' official Python SDKs. Provider SDKs are imported lazily and remain optional dependencies. Credentials stay outside the source tree and are read from process environment variables. Adapters normalize response text, finish metadata, token usage, latency, timeouts and safe provider errors into Cranium types. Provider-specific parameter differences are explicit: for example, the OpenAI Responses adapter rejects non-empty stop sequences rather than silently ignoring them. Cross-provider adapter compatibility remains pending the later contract-test and live-validation phase.

6. **Response Processing & Evaluation (`cranium.evaluation`)**:
   Processes observable LLM outputs and applies a replaceable `ResponseEvaluator`. The baseline evaluator inspects output structure, token counts, and basic criteria, outputting an `EvaluationResult` that is fed back into state observation.

7. **Execution Telemetry (`cranium.telemetry`)**:
   Captures ordered low-level execution events (`REQUEST_RECEIVED`, `POLICY_DECISION`, `CALL_INITIATED`, `RESPONSE_RECEIVED`, `CALL_TIMED_OUT`, `EVALUATION_COMPLETED`, `RESPONSE_RETURNED`, `CALL_REJECTED`).

8. **Episode Trajectory Recording (`cranium.trajectory`)**:
   Captures one structured observation-decision-execution-result transition per policy step, including evaluation outcome and resource snapshots before/after execution. The trajectory deliberately excludes raw prompts, model response bodies, evaluator feedback text, and arbitrary policy metadata values. Every completed `GatewayResponse` carries its in-memory `EpisodeTrajectory`. An optional `JsonlTrajectorySink` persists completed episodes as append-only JSON Lines records with owner-only file permissions. Storage failures are reported in response metadata and do not change the model-call result.

9. **Policy Learning & Persistence (`cranium.controller.persistence`)**:
   Maintains a conceptual separation between caller memory and Cranium's policy parameters. Provides atomic file persistence (`LocalFilePolicyPersistence`) and in-memory persistence (`InMemoryPolicyPersistence`) with structure and JSON validation.

## Experimental PPO Safety Boundary

The PPO controller applies an action mask, but the gateway independently checks that
`ACCEPT_RESPONSE` is backed by an observed response and an accepted evaluator result,
and that the accepted output matches the observed response content. The gateway also
checks that a call's request identifier matches the active request. Policy action masks
are not treated as the sole authorization boundary.

The initial PPO training harness uses a simulator-only oracle and does not establish
semantic quality for real LLM responses. The resulting checkpoint is not approved for
production model traffic.

## Episode Trajectory Persistence

Trajectory capture is enabled in memory for every gateway request. To persist the content-minimized records for later review or dataset construction, configure a JSONL sink explicitly:

```python
from cranium import CraniumGateway, JsonlTrajectorySink, MockModelAdapter

gateway = CraniumGateway(
    adapter=MockModelAdapter(),
    trajectory_sink=JsonlTrajectorySink("artifacts/trajectories/episodes.jsonl"),
)
try:
    response = gateway.process(request)
    print(response.trajectory.final_status)
    print(response.metadata["trajectory_persisted"])
finally:
    gateway.shutdown(wait=True)
```

Each JSONL line is one completed episode. The schema is versioned (`schema_version: 1`). The record includes policy identity, step observations, selected actions, call configuration metadata, response length and token-usage summary, evaluation outcome, resource changes, execution error class, and terminal reason code. It does **not** store prompt text, response content, evaluator feedback, stop-sequence values, or arbitrary policy metadata values. Request IDs are retained for correlation and should not contain personal data. The JSONL sink serializes writes within one process; deployments with multiple worker processes should route records through a centralized queue or database.

## Provider adapter implementations

The provider-neutral `ModelAdapter` contract is implemented by `MockModelAdapter`,
`GeminiAdapter`, `OpenAIAdapter`, and `AnthropicAdapter`. Provider SDKs remain
optional and are imported only when the corresponding adapter is constructed.
Provider credentials are supplied via process environment variables, never
embedded in requests or telemetry. See
`docs/engineering/m6_cross_provider_adapters.md` for parameter mappings,
provider-specific limitations and the matched M6 benchmark runner.
