# Project Cranium — System Architecture

## 1. High-Level Architectural Overview

Project Cranium mediates all interactions between external callers and underlying Large Language Models (LLMs). The underlying LLM is treated as a black box. Cranium never inspects or alters internal neural activations, hidden states, or weights.

```
       +---------------------------------------------+
       |               External Caller               |
       +---------------------------------------------+
                              |
                     IncomingRequest
                              v
       +=============================================+
       |               Cranium Gateway               |
       |  (Single entry point, authentication & ID)  |
       +=============================================+
                              |
       +----------------------+----------------------+
       |                                             |
       v                                             v
+-------------------------------+         +-----------------------+
| Observation & State Builder   |         | Execution Telemetry   |
| (Constructs ObservableState   |         | (Records event traces |
|  without internal activations)|         |  without secret logs) |
+-------------------------------+         +-----------------------+
               |                                     ^
               v                                     |
+-------------------------------+                    |
|    Executive Policy Engine    |                    |
| (Baseline heuristic or future |                    |
|  Reinforcement Learning agent)|                    |
+-------------------------------+                    |
               |                                     |
         ControlDecision                             |
               v                                     |
+-------------------------------+                    |
|     Controlled Call Manager   |--------------------+
| (Enforces quotas, limits,     |
|  permissions, and validation) |
+-------------------------------+
               |
     OutgoingModelRequest
               v
+-------------------------------+
|      Model Adapter Layer      |
| (Mock adapter or provider     |
|  implementations)             |
+-------------------------------+
               |
         ModelResponse
               v
+-------------------------------+
| Response Processing & Eval    |
| (Evaluates observable response|
|  against criteria)            |
+-------------------------------+
```

## 2. Logical Components

1. **Interface & Access Gateway (`cranium.gateway`)**:
   Acts as the solitary controlled entry point. Validates inbound structure, assigns session/request identifiers, initializes execution telemetry, and invokes the controlled interaction loop. External callers never access LLM provider endpoints or credentials directly.

2. **Observation & State Construction (`cranium.observation`)**:
   Synthesizes the `ObservableState` comprising interaction history, call counts, active constraints, latest model responses, and evaluation results. Strictly adheres to black-box boundaries—no hidden states, attention maps, or private chain-of-thought activations are represented.

3. **Executive Policy Engine (`cranium.controller`)**:
   Exposes an abstract `PolicyEngine` interface that takes an `ObservableState` and emits a `ControlDecision`. In Milestone 1, a `ProvisionalBaselinePolicy` provides deterministic heuristic control. It is designed to be replaced by formal Reinforcement Learning policies without breaking the execution flow.

4. **Controlled Call Manager (`cranium.execution`)**:
   Enforces call permissions, rate limits, token ceilings, permitted retries, and timeout constraints. If a call is invalid or unauthorized, it rejects the execution. When approved, it translates policy decisions into concrete model invocations through the adapter.

5. **Model Adapter Layer (`cranium.adapters`)**:
   Decouples Cranium from provider SDKs. Defines an abstract `ModelAdapter` and implements a standalone `MockModelAdapter` that requires zero API keys or network access, simulating completions, latencies, and token usage deterministically.

6. **Response Processing & Evaluation (`cranium.evaluation`)**:
   Processes observable LLM outputs and applies a replaceable `ResponseEvaluator`. The baseline evaluator inspects output structure, token counts, and basic criteria, outputting an `EvaluationResult` that is fed back into state observation.

7. **Execution Telemetry (`cranium.telemetry`)**:
   Captures ordered execution events (`REQUEST_RECEIVED`, `POLICY_DECISION`, `CALL_INITIATED`, `RESPONSE_RECEIVED`, `EVALUATION_COMPLETED`, `RESPONSE_RETURNED`, `CALL_REJECTED`). Automatically masks sensitive credentials and avoids persisting raw conversational prompts by default to guarantee data privacy.

8. **Policy Learning & Persistence (`cranium.controller.persistence`)**:
   Maintains a conceptual separation between caller memory and Cranium's policy parameters. In future milestones, this layer manages RL weights and replay buffers.
