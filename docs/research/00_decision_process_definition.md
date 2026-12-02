# Research Document 00: Formal Decision-Process Definition

## 1. Executive Summary & Scope
This document establishes the formal decision-process boundaries for Project Cranium's executive-control layer. Cranium operates as an independent mediation layer between external callers and underlying Large Language Models (LLMs), treating the LLM strictly as an unmodifiable black box. The objective is to define the RL agent, environment, observation space, action space, transition dynamics, and candidate reward dimensions without assuming internal model access or modifying model weights, treating the MDP formulation strictly as a conditional working hypothesis rather than an established conclusion.

## 2. System Component Boundaries & Interactions
To prevent conceptual ambiguity, the system architecture is decomposed into distinct operational entities:

1. **RL Agent (Adaptive Executive Policy - Proposed)**:
   - *Definition*: The future adaptive reinforcement learning policy (with learnable parameters $\theta$), implemented behind the existing `PolicyEngine` interface (`cranium.controller.base.PolicyEngine`). This policy is the learning agent; the gateway and call manager are not themselves the RL policy.
   - *Implemented Reality*: The current codebase implements `ProvisionalBaselinePolicy` (`cranium.controller.baseline.ProvisionalBaselinePolicy`), which is deterministic, rule-based, and does **not** learn or update parameters $\theta$. The current implementation does not yet possess an adaptive learned policy.
2. **External Interaction Process (Environment)**:
   - *Definition*: The external entities with which the RL agent interacts, comprising the external caller (`IncomingRequest`), `ModelAdapter` (the interface), `MockModelAdapter` (the offline simulator), and the actual LLM (the black-box model invoked by a future real provider adapter). (Note: `MockModelAdapter` is an offline simulation, not the underlying LLM itself).
   - *Role*: Generates responses, execution latencies, and output text streams in response to outgoing model requests.
3. **Response Evaluator (Feedback Mechanism)**:
   - *Definition*: The replaceable evaluation component (`cranium.evaluation.ResponseEvaluator`, e.g., `ProvisionalRuleEvaluator`).
   - *Role*: Evaluates observable model responses and outputs an `EvaluationResult` containing structural checks, acceptance status, and provisional scores. (Note: The current provisional evaluator performs surface structural checks, not validated task-quality measurements).
4. **ControlledCallManager (Execution & Safety Enforcement)**:
   - *Definition*: The resource and boundary enforcement layer (`cranium.execution.ControlledCallManager`).
   - *Role*: Enforces call quotas, model whitelists, real-time deadlines (`CallTimeoutError`), cumulative token budget reservation/reconciliation (`TokenBudgetExceededError`), and late-response thread isolation. Acts as an internal execution constraint that shapes which environment interactions are actually dispatched and therefore influences the resulting transition dynamics.
5. **CraniumGateway (Decision & Execution Coordination)**:
   - *Definition*: The central orchestration layer (`cranium.gateway.CraniumGateway`).
   - *Role*: Coordinates request entry, telemetry tracing (`ExecutionTrace`), state construction (`StateBuilder`), policy invocation, call dispatch, evaluation, and response normalization.

### Component Interaction Flow
The future RL agent is the adaptive executive policy exposed through `PolicyEngine`. `CraniumGateway` provides orchestration: it constructs the observation, invokes the policy, and coordinates evaluation and response handling. `ControlledCallManager` provides execution and constraint enforcement for model calls. The policy's selected action is therefore mediated by the gateway and call manager; those infrastructure components do not themselves constitute the learning policy. The resulting observable outputs and feedback are made available at the next decision step.

## 3. Formal Definitions & Mathematical Notation

### A. State Space ($\mathcal{S}$), Observation Space ($\mathcal{O}$), and Implemented Observation (`ObservableState`)
- **Mathematical MDP State Space ($\mathcal{S}$)**: In formal Markov Decision Process theory, $\mathcal{S}$ represents the true state space encompassing all underlying environment variables and internal dynamics.
- **Observation Space ($\mathcal{O}$)**: The mathematical space of observations available to the decision maker.
- **Implemented Observation Representation (`ObservableState`)**: The implemented observation at step $t$ ($o_t \in \mathcal{O}$) corresponds to the frozen-dataclass snapshot `ObservableState` (`src/cranium/types.py`; its nested dictionaries and lists are not deeply immutable), constructed by `StateBuilder` (`src/cranium/observation.py`). `ObservableState` is an observation representation in $\mathcal{O}$, not the true mathematical MDP state space $\mathcal{S}$.
- **Sufficient-Markov-State Assumption**: Using an observation-derived representation (for example, a future encoded representation $z_t$ computed from $o_t$ and available history) as an MDP state $s_t \in \mathcal{S}$ requires an explicitly justified **sufficient-Markov-state assumption** (i.e., assuming the transition and reward distributions depend only on $s_t$ and $a_t$). This is treated strictly as a modeling choice and working hypothesis, not an established mathematical fact.
- **Implemented Components**: `request_id`, `step`, `total_calls_made`, `caller_id`, `current_prompt`, `latest_model_response`, `latest_evaluation`, `history_summary`, `active_constraints`, `cumulative_token_usage` (`TokenUsageRecord`), `elapsed_time_seconds`, `remaining_call_budget`, and `remaining_token_budget`.

### B. Action Space ($\mathcal{A}$)
The action at step $t$ ($a_t \in \mathcal{A}$) corresponds to `ControlDecision` (`src/cranium/types.py`), driven by `ControlAction` enum:
- $\text{CALL\_MODEL}(m, p, \phi)$: Invoke model $m$ with prompt $p$ and inference parameters $\phi$ (temperature, max tokens, stop sequences, timeout). [Implemented]
- $\text{ACCEPT\_RESPONSE}(y)$: Accept model output $y$ as the terminal response. [Implemented]
- $\text{REJECT\_REQUEST}(r)$: Terminate the session with rejection reason $r$. [Implemented]

### C. Transition Dynamics ($\mathcal{P}$)
The transition function $P(s_{t+1} \mid s_t, a_t)$ maps the current state/observation representation and selected action to the subsequent state, governed by adapter execution latency, stochastic token generation, evaluator rule checks, and budget accounting.

### D. Candidate Reward Dimensions (Proposed, Not Implemented)
*Fact*: The reward function is **proposed, not implemented** in the current codebase.
*Hypothesis / Candidate Dimensions*: Future reinforcement learning formulations may evaluate trajectories across the following candidate reward dimensions:
1. **Task Success / Effectiveness**: Binary or scalar task completion metrics derived from evaluators.
2. **Reliability & Robustness**: Penalty for timeouts, unrecoverable errors, or failed constraint checks.
3. **Instruction Adherence**: Measure of whether model outputs follow prompt instructions.
4. **Token Cost Efficiency**: Penalties proportional to prompt and completion token consumption (`TokenUsageRecord`).
5. **Latency Penalties**: Penalties proportional to elapsed monotonic time (`elapsed_time_seconds`).
6. **Redundant Call Penalties**: Penalties for unnecessary intermediate calls before acceptance.

## 4. Distinguishing Implemented Facts, Assumptions, Hypotheses, and Proposed Decisions

| Category | Item | Description |
| :--- | :--- | :--- |
| **Implemented Fact** | Gateway & State Structures | `CraniumGateway`, `ObservableState`, `StateBuilder`, and `ControlledCallManager` are fully implemented in source code. |
| **Implemented Fact** | Action Space & Baseline Policy | `CALL_MODEL`, `ACCEPT_RESPONSE`, and `REJECT_REQUEST` are implemented actions, driven currently by a deterministic, non-learning `ProvisionalBaselinePolicy`. |
| **Assumption** | Sufficient-Markov-State Assumption | Treating `ObservableState` as a sufficient Markov state and assuming environment stationarity across decision steps are working assumptions, not established facts. |
| **Hypothesis** | Reward Dimensionality | Candidate reward dimensions (token cost, latency, task success) can effectively guide policy training (reward function is proposed, not implemented). |
| **Proposed Decision** | RL Agent Scope | Define the future adaptive executive policy behind `PolicyEngine` as the RL agent. Treat `CraniumGateway` and `ControlledCallManager` as orchestration and execution infrastructure mediating its interaction with the external process (Awaiting Researcher Approval). |

## 5. Unresolved Questions & Risks
1. **Unknown-Token Accounting Risk (partially mitigated in M3)**: When providers omit usage metrics, Cranium cannot infer actual usage. M3 changes missing counts to an explicit unknown record, exposes remaining token budget as unknown, and blocks further calls when a cumulative token ceiling is active. Provider-side work that continues after timeout may still have unknown cost/usage.
2. How should unobserved prompt-response token usage be penalized or imputed in transition dynamics?
3. What is the optimal representation of `history_summary` for reinforcement learning feature extractors?

## 6. Proposed Researcher Decisions & Approval Status
- **Decision 1**: Adopt the external executive-control formulation where the future adaptive executive policy behind `PolicyEngine` is the RL agent. The gateway and call manager mediate its interaction with the external process; the LLM/provider adapter and relevant external dynamics form the environment, while the evaluator supplies observable feedback.
  - *Approval Status*: **Awaiting Researcher Approval**.
