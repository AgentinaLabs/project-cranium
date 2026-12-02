# Research Document 05: Transition and Reward Design

**Milestone:** 2D — Transition and Reward Design
**Status:** Research draft; not an approved implementation specification
**Depends on:** Research Documents 00–04

## 1. Objective and Scope

This document describes the transition structure already implemented by `CraniumGateway` and proposes a reward-design framework for a future adaptive executive policy. It separates deterministic gateway control flow from stochastic external model/provider behavior, and distinguishes evaluator feedback, benchmark outcomes, execution costs, and RL reward.

The transition implementation exists in the current prototype. A learned transition model and an RL reward function do not. The candidate reward components below are proposals, not implemented behavior or calibrated weights.

## 2. Transition Process: Current Implementation

At each gateway decision iteration, the implemented process is:

1. Check the request-level deadline. If expired, return `GatewayResponse(status="REJECTED")`.
2. Construct an `ObservableState` using `StateBuilder`.
3. Ask `PolicyEngine.select_action(state)` for a `ControlDecision`.
4. Dispatch the selected action:
   - `ACCEPT_RESPONSE`: return an accepted `GatewayResponse`.
   - `REJECT_REQUEST`: return a rejected `GatewayResponse`.
   - `CALL_MODEL`: require an `OutgoingModelRequest`, then pass it to `ControlledCallManager.execute`.
5. If the call succeeds, increment `calls_made`, evaluate the response, record a successful response step, and return to the next gateway iteration.
6. If the policy loop reaches `max_loop_iterations` without a terminal action, return `REJECTED`.

### Successful model-call transition

For a valid `CALL_MODEL` action, the following stages occur:

- `ControlledCallManager.validate_call` checks call quota, model allow-list, adapter model support, non-empty prompt and estimated cumulative token reservation.
- The adapter is invoked. `MockModelAdapter` is deterministic by default and can simulate latency or use a configured response generator. A future real provider adapter may exhibit stochastic output, latency, usage reporting and provider errors.
- A successful `ModelResponse` is evaluated by the configured `ResponseEvaluator`.
- `StateBuilder.record_step` adds a successful response/evaluation summary and updates cumulative token fields.
- The next gateway iteration constructs the next `ObservableState`.

The current `ProvisionalRuleEvaluator` is a deterministic structural evaluator for a fixed response. It checks non-empty content, response length, finish reason and an optional required substring. It does not establish factual correctness, semantic task success or general instruction adherence.

### Execution-triggered transition outcomes

| Trigger | Current gateway behavior | RL-data interpretation to design |
|---|---|---|
| Policy selects `ACCEPT_RESPONSE` | Returns `ACCEPTED` | Policy-selected terminal transition |
| Policy selects `REJECT_REQUEST` | Returns `REJECTED` | Policy-selected terminal transition |
| Missing `OutgoingModelRequest` for `CALL_MODEL` | Returns `ERROR` | Invalid policy/action transition; record distinctly |
| `CallTimeoutError` | Caught and returned as `REJECTED` | Execution-triggered terminal failure/truncation; backend cost may be unknown |
| `TokenBudgetExceededError` | Caught and returned as `REJECTED` | Constraint-triggered terminal outcome |
| Other `CallExecutionError` subclasses (including unauthorized or call-limit errors) | Caught and returned as `REJECTED` | Constraint/execution failure; keep reason category |
| Request deadline exceeded at loop boundary | Returns `REJECTED` | Deadline-triggered terminal outcome |
| Maximum loop iterations reached | Returns `REJECTED` | Horizon/iteration truncation or failure; exact RL treatment is a research decision |
| Unexpected exception not inheriting from `CallExecutionError` | May propagate outside `GatewayResponse` normalization | Unnormalized failure; current episode logging is incomplete |

The model-call timeout bounds the gateway's wait. For a synchronous adapter, a worker thread may continue after the caller-facing timeout and its late response is isolated from gateway state. Thus user-facing latency, actual backend completion time and actual provider cost may differ.

### Accounting detail

`calls_made` is incremented only after `ControlledCallManager.execute` returns a successful response. A timeout or validation exception exits before this increment. The current request is then terminated by the gateway's exception handler, so no later decision occurs in that request, but the counter should not be confused with a count of all attempted or potentially billed remote invocations.

`StateBuilder.record_step` records successful response/evaluation steps; it does not currently create a complete trajectory event for every policy decision, rejected call, exception or terminal reason. Future experiments require a complete event record.

## 3. Formal Transition Notation

Under a candidate MDP representation `s_t` and action `a_t`, a transition model may be written as:

\[
P(s_{t+1}, d_{t+1}, e_{t+1} \mid s_t, a_t, c_t)
\]

where:

- `s_t` is a candidate sufficient state representation (not automatically `ObservableState`);
- `a_t` is the selected high-level action and any validated `CALL_MODEL` parameters;
- `d_{t+1}` indicates whether the trajectory is terminal or truncated;
- `e_{t+1}` is the observable execution outcome/event category;
- `c_t` is provider, model, evaluator and experimental context when it is not fixed by the experimental condition.

For a successful `CALL_MODEL`, a more explicit decomposition is:

\[
P(o_{t+1}, e_{t+1} \mid h_t, a_t, c_t)
\]

The gateway's validation and control-flow logic is largely deterministic given the current implementation state and request. The adapter response and latency are external outcomes. The future real-provider transition distribution must be measured empirically under documented provider/model/configuration conditions; it should not be inferred from the deterministic mock adapter.

For the conditional MDP hypothesis, if a candidate encoded state `s_t` is accepted as sufficient, then the transition and reward distributions should depend on that state, action and fixed/represented context rather than unmodeled prior history. If relevant hidden provider/runtime conditions remain unobserved, the POMDP analysis in Document 02 remains applicable.

## 4. Reward Is Separate from Evaluation

The current code has `EvaluationResult`, but it has no RL `Reward` type or reward function. Do not treat these as synonymous:

- **Evaluator result:** a component's assessment of an observed response according to its configured criteria.
- **Benchmark/task outcome:** a measurement against task ground truth, reference answers, tests, expert judgments or a documented evaluation protocol.
- **RL reward:** the numerical signal used to rank actions and optimize the future policy.

The existing `ProvisionalRuleEvaluator` returns a score of `1.0` or `0.0` according to structural checks. Using this directly as task-success reward would train the policy to satisfy those checks, not necessarily to produce correct or useful answers. A validated task-quality signal must be designed for each benchmark/task family.

## 5. Candidate Reward Components

The following components are candidates. The final reward definition, scales, and weights are unresolved.

### A. Task outcome / response quality

A terminal task reward should be grounded in a benchmark or validated evaluator that measures the intended outcome. It may be scalar or vector-valued depending on task type. `accepted=True` from the provisional structural evaluator is not sufficient evidence of semantic correctness.

### B. Resource costs

Potential costs include:

- input and output token consumption;
- provider monetary cost, when provider pricing and usage are known;
- user-facing request latency;
- number of model-call attempts;
- compute or operational overhead, if measurable and in scope.

The telemetry must distinguish exact, estimated and unknown usage. Unknown token usage or a timed-out request with uncertain provider-side completion must not silently become zero cost. A separately labeled estimate or censored/unknown cost record is preferable to a false exact value.

### C. Reliability and execution outcomes

Potential penalties or outcome labels include:

- invalid policy action;
- unauthorized model or unsupported parameters;
- token-budget violation;
- timeout or deadline expiration;
- adapter/provider error;
- terminal rejection;
- exhausted iteration horizon.

Some of these should be enforced as hard constraints by the gateway/call manager, not made tradeable through reward. A positive task reward must never make an unauthorized or unsafe invocation permissible.

### D. Abstention and rejection quality

`REJECT_REQUEST` should not receive a uniform penalty in every situation. Rejecting an unanswerable, disallowed or unsupported request may be preferable to producing a misleading answer. Conversely, rejecting an answerable request without need may reduce utility. A future benchmark should distinguish answerable, unanswerable, unsafe/disallowed and resource-infeasible cases if rejection quality is to be rewarded.

## 6. Candidate Reward Formulation

A transparent starting point for experimentation is a decomposed reward:

\[
r_t = r^{\text{task}}_t
- \lambda_{\text{tok}} c^{\text{tok}}_t
- \lambda_{\text{lat}} c^{\text{lat}}_t
- \lambda_{\text{call}} c^{\text{call}}_t
- \lambda_{\text{fail}} c^{\text{fail}}_t
\]

where each component is separately logged and `λ` coefficients are not selected in this document. The task term may be delivered at termination; resource costs may accrue per action/transition. Any implementation must define the time index precisely to avoid charging or rewarding the same event twice.

Before scalarizing, retain the vector of component outcomes for analysis. If objectives conflict materially (e.g., task quality versus cost versus latency), report the trade-off surface or Pareto comparisons where practical. If a scalar objective is required for a particular algorithm, justify the normalization and weights using explicit operational preferences and sensitivity analysis. A recent survey of multi-objective RL discusses these trade-offs and evaluation approaches (2026).

### Reward-design safeguards

1. **No reward from the provisional structural evaluator alone** as a substitute for task correctness.
2. **No arbitrary per-call positive reward** that could encourage unnecessary retries or infinite call-seeking behavior.
3. **No reward for verbosity or length by itself.**
4. **No uniform rejection penalty** without considering answerability, safety and feasibility.
5. **No double counting** the same token/latency/call cost in multiple components.
6. **Hard constraints remain hard constraints.** Unauthorized model access and invalid parameter bounds should be rejected by execution validation, not compensated by reward.
7. **Unknown cost remains unknown.** Any estimate must be labeled and subjected to sensitivity analysis.
8. **Reward components must be logged separately** so a policy exploiting a proxy can be diagnosed.

If reward shaping is later introduced, arbitrary shaping terms can change the optimal policy. Potential-based shaping has established policy-invariance conditions for MDPs; any shaping proposal should be checked against those conditions rather than added as an informal progress bonus (Ng, Harada & Russell, 1999).

## 7. Experimental Protocol Needed Before Reward Approval

Before training:

1. Define a task benchmark with ground-truth or validated outcome metrics.
2. Define answerability and safe-rejection labels where applicable.
3. Fix provider/model/evaluator/adapter versions within each experimental condition, or include changing context explicitly.
4. Log every decision, validated action, dispatch event, response, evaluator result, resource record and terminal reason.
5. Separate successful calls, failed attempts, timed-out calls and potentially billed backend work.
6. Specify how unknown/estimated token and monetary costs enter analysis.
7. Report task quality, acceptance/rejection quality, call count, token use, latency, monetary cost, timeouts and invalid-action rates separately.
8. Run reward-weight sensitivity analyses and compare against direct-call, static-wrapper and rule-based baselines.
9. Test reward/evaluator failure modes, including over-acceptance of structurally valid but semantically incorrect responses.

## 8. Unresolved Decisions

1. Which benchmark-derived signal will represent task success for the first experimental domain?
2. Should reward be vector-valued throughout experimentation, or scalarized for the first learning algorithm after component logging?
3. Which costs are reliably measurable for timed-out or late-completing calls?
4. Does a timed-out invocation consume an attempt quota and/or provider cost even when no response is returned?
5. How should max-loop termination, request deadline expiration and unhandled exceptions be categorized for training: terminal failure, truncation or invalid episode?
6. What acceptance evidence is necessary for each task type?
7. What reward weights or operational preferences are defensible, and how sensitive are results to them?

## 9. Recommendation and Approval Status

Keep transition logging separate from reward computation. Preserve hard execution constraints. For the first benchmark, use a validated task outcome signal and separately logged token, latency, call and failure costs; delay reward scalarization until task metrics and cost units are measured. Do not use `ProvisionalRuleEvaluator` as semantic task reward. This is a research recommendation only; no reward implementation or RL training is authorized by this document.

**Approval status:** Awaiting researcher review. No implementation changes are authorized by this research draft.

## 10. References

1. Ng, A. Y., Harada, D., & Russell, S. (1999). *Policy Invariance Under Reward Transformations: Theory and Application to Reward Shaping.* Proceedings of ICML. https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf. Establishes conditions under which potential-based reward shaping preserves optimal policies.
2. *Multi-objective reinforcement learning: a comprehensive survey of theories, algorithms, benchmarks and applications* (published online 21 May 2026). https://doi.org/10.1080/21642583.2026.2672169. Relevant to representing and evaluating conflicting objectives rather than hiding all trade-offs in an unexplained scalar.
