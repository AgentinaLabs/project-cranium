# Research Document 01: Formal Episode Definition

## 1. Executive Summary & Scope
This document defines the formal lifecycle of an execution episode within Project Cranium. An episode represents a discrete sequential decision trajectory beginning upon receipt of an external request (`IncomingRequest`). Under normally handled execution paths, it terminates when `CraniumGateway.process` returns a terminal `GatewayResponse`; unexpected exceptions not normalized by the gateway may propagate instead.

## 2. Episode Boundary & Lifecycle Definitions

### A. Episode Start & Indexing ($o_0$ vs Implementation Counter `step = 1`)
- **Initial Observation ($o_0$)**: The initial observation is constructed before the first policy decision. It corresponds to an `ObservableState` with `total_calls_made = 0`, `latest_model_response = None`, and an empty interaction history.
- **Candidate MDP State ($s_0$)**: Only if the conditional Markov-sufficiency assumption is adopted may the initial observation $o_0$ be treated as, or mapped to, a candidate MDP state $s_0$. The mathematical state and the implemented observation are not automatically identical.
- **Implementation Counter (`step = 1`)**: In `src/cranium/gateway.py`, the gateway initializes `step = 0` and increments it at the beginning of the first loop iteration, so the first constructed `ObservableState` carries `step = 1`.
*Distinction*: The mathematical decision index begins at $t = 0$ with observation $o_0$; the implementation counter labels that first decision iteration as `step = 1`.

### B. Decision Time Step & Sequential Execution
- **Scope of Execution**: The current system implementation does **not** support multi-turn conversational control across independent user requests. Instead, it supports **sequential, potentially multiple-call execution within one `IncomingRequest`** (i.e., making intermediate model calls, evaluating them, and refining or accepting/rejecting within a single request lifecycle).
- A mathematical decision time step $t$ corresponds to one iteration of the gateway control loop (`CraniumGateway.process`). At step $t$:
  1. The gateway constructs an observation $o_t$, represented in code by `ObservableState`.
  2. The policy engine emits a `ControlDecision` $a_t$.
  3. If $a_t = \text{CALL\_MODEL}$ and the call completes, the response is evaluated and step history is recorded, producing the next observation $o_{t+1}$. Under the conditional MDP assumption, observations may be represented as candidate states $s_t$ only if Markov sufficiency is justified.
  4. If $a_t \in \{\text{ACCEPT\_RESPONSE}, \text{REJECT\_REQUEST}\}$, the policy selects a terminal action and the episode terminates. Execution-triggered termination paths are described separately below.

### C. Terminal Outcomes: Policy-Selected vs. Execution-Triggered
- **A. Policy-Selected Terminal Actions**:
  - `ACCEPT_RESPONSE`: Explicitly accepted by policy.
  - `REJECT_REQUEST`: Explicitly rejected by policy.
- **B. Execution-Triggered Termination & Exception Normalization**:
  - `CraniumGateway.process` (`src/cranium/gateway.py`) explicitly catches and normalizes execution exceptions into a `GatewayResponse` with status `"REJECTED"`:
    1. `CallTimeoutError`: caught and normalized into `REJECTED`.
    2. `TokenBudgetExceededError`: caught and normalized into `REJECTED`.
    3. Other `CallExecutionError` subclasses (e.g., call budget rejections): caught and normalized into `REJECTED`.
  - Request-level wall-deadline expiration and gateway loop-iteration exhaustion (`max_loop_iterations` reached) also result in a `GatewayResponse` with status `"REJECTED"`.
  - If the policy selects `CALL_MODEL` without providing an `OutgoingModelRequest`, the gateway returns a `GatewayResponse` with status `"ERROR"`.
  - Generic unexpected adapter exceptions that do not inherit from `CallExecutionError` may escape gateway normalization.
- **Representation in Proposed RL Trajectory**: In a future reinforcement learning formulation, execution-triggered terminations may be represented as terminal or truncated trajectories with explicitly designed outcomes/rewards. Policy-selected terminal actions are distinct because they are decisions emitted by the policy. The exact treatment of failures, truncations, and rewards remains a research decision, not an implemented RL behavior.
- **Implementation Reality vs. Future Standardized Error Handling**: The actual codebase handles the listed execution exceptions through gateway response statuses and exceptions. Future work may define a more comprehensive error taxonomy and graceful-degradation behavior; these should not be presented as already implemented.

## 3. Actual Implementation References
- **Lifecycle Loop**: `cranium.gateway.CraniumGateway.process` (`src/cranium/gateway.py`).
- **State Building**: `cranium.observation.StateBuilder` (`src/cranium/observation.py`).
- **Timeouts & Budgets**: `cranium.execution.ControlledCallManager` (`src/cranium/execution.py`).

## 4. Distinguishing Implemented Facts, Assumptions, Hypotheses, and Proposed Decisions

| Category | Item | Description |
| :--- | :--- | :--- |
| **Implemented Fact** | Gateway Response Statuses & Sequential Execution | `CraniumGateway` returns `GatewayResponse` with status `"ACCEPTED"`, `"REJECTED"`, or `"ERROR"` supporting sequential multi-call execution within a single request. |
| **Implemented Fact** | Request Lifecycle | One `IncomingRequest` drives the while loop in `CraniumGateway.process` until termination. |
| **Implemented Fact** | Gateway Iteration Bound | The gateway loop is capped by `max_loop_iterations`; the request deadline is checked at loop boundaries, and model-call waiting is bounded by `ControlledCallManager`. |
| **Limitation** | End-to-End Wall-Clock Bound | Policy selection and response evaluation execute synchronously without separate time limits. A strict end-to-end wall-clock termination guarantee for every component is therefore not established. The model-call timeout bounds caller waiting, but a blocking worker thread may continue after timeout. |
| **Assumption** | Episode Termination | The proposed episodic formulation assumes that the execution process eventually returns control to the gateway; this is not an unconditional end-to-end timing guarantee. |
| **Hypothesis** | Request-Wide Episodes | Treating an `IncomingRequest` as a single episodic trajectory effectively captures sequential executive control. |
| **Proposed Decision** | Episode Boundary Definition | Define one `IncomingRequest` lifecycle as exactly one reinforcement learning episode (Awaiting Researcher Approval). |

## 5. Unresolved Questions
1. How should truncated episodes (due to timeout or token exhaustion) be discounted or penalized during RL training value estimation?
2. Should failed attempts that do not result in a final answer be treated as terminal failure states or negative-reward intermediate steps?

## 6. Proposed Researcher Decisions & Approval Status
- **Decision 1**: Define one `IncomingRequest` lifecycle as exactly one reinforcement learning episode.
  - *Approval Status*: **Awaiting Researcher Approval**.
