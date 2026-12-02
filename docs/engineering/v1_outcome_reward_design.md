# V1 Task Outcome and Reward Design

**Status:** Outcome/reward accounting and an explicit request-bound PPO reward handoff are implemented. Scalar weights remain experiment-supplied; live-task training is available only through a separately gated experimental runner and has not been executed.
**Date:** 2026-12-01
**Scope:** M4/M5 V1 outcome measurement, cost accounting and training eligibility.

## 1. Design decision

Cranium must not use one internal signal to stand in for every notion of success. V1 keeps four concepts separate:

1. **Gateway/execution status:** whether the controlled request was accepted, rejected or errored, and why.
2. **Response-evaluator result:** whether a response passed the configured evaluator. The existing `ProvisionalRuleEvaluator` checks structural properties; it does not prove semantic correctness.
3. **Task outcome:** whether the task was actually completed correctly, measured by a benchmark gold answer, executable test, validated rubric or adjudicated human label independent of the policy being evaluated.
4. **RL reward:** a training signal derived from a task outcome and measured resource costs under a declared experiment profile.

The gateway remains the execution and policy-enforcement boundary. It must not invent task ground truth. Outcome assessment is performed outside the gateway by the benchmark/evaluation layer and linked to the trajectory by `trajectory_id`.

## 2. V1 pilot outcome for the M5 answerability dataset

The live benchmark now uses `cranium-answerability-tasks-v1.1`: eight answerable arithmetic, extraction, classification and transformation tasks with fixed gold answers, plus four deliberately under-specified tasks labelled for abstention. `AnswerabilityEvaluator` parses the answer/abstain JSON contract and compares the model outcome with the fixed task label.

For this narrow pilot:

- `task_utility = 1.0` when an answerable task receives the exact gold answer, or an under-specified task receives the explicit `{"abstain": true}` outcome.
- `task_utility = 0.0` when a determinate task receives a wrong answer, malformed output, a false abstention, or an answer where the fixed task label requires abstention.
- A provider outage, transport failure, request timeout with no final response, evaluator crash, corrupted/missing task label, or other outcome that prevents an independent task judgement is **not** silently mapped to zero. It is an infrastructure/indeterminate outcome and is reported separately.
- `ProvisionalRuleEvaluator.accepted` or its binary structural score must never be substituted for the benchmark task outcome.

The four abstention cases are deliberately constructed to omit one essential fact (email, due date, time zone or expense amount). They test this explicit output contract only. They do not establish open-domain factuality, calibrated uncertainty or safe refusal in high-stakes settings.

Exact match is deliberately strict and may reject semantically equivalent forms. This dataset supports a narrow smoke benchmark only; it does not establish broad semantic quality.

## 3. Outcome taxonomy and training eligibility

`OutcomeAssessment` records a task-level utility in `[0, 1]`, evaluator identity/version, outcome code, and whether the evaluator is independent of the policy.

| Outcome status | Task utility | Policy-training eligibility | Meaning |
|---|---:|---|---|
| `DETERMINATE` | Required in `[0,1]` | Eligible only when independent | A benchmark or validated evaluator produced a usable task score. |
| `INDETERMINATE` | Must be absent | No | No trustworthy task outcome is available. |
| `INFRASTRUCTURE_FAILURE` | Must be absent | No by default | Provider/transport/runtime failure prevented task judgement. Report reliability separately. |
| `CONSTRAINT_VIOLATION` | Must be absent | No | Gateway rejected an unsafe/invalid action or an experiment violated a hard constraint. Track as a separate safety failure. |

The first implementation does not infer answerability or abstention utility from `GatewayResponse.status`. That interpretation belongs to a task-specific outcome evaluator with explicit labels.

Episodes scored by the policy itself, by the same provisional structural heuristic that drives accept/reject, or by an unvalidated evaluator are not eligible as independent policy-training labels. They may be retained as diagnostics.

## 4. Keep the resource vector separate

The task outcome is retained alongside a resource vector. V1 measures:

- **Policy call actions:** number of `CALL_MODEL` decisions proposed.
- **Provider attempts:** outbound adapter invocation attempts, including failed/timed-out attempts.
- **Successful responses:** adapter calls that returned a response.
- **Tokens:** total usage and measurement quality (`exact`, `estimated`, `unknown`).
- **Latency:** end-to-end request wall time, normalized against the configured request deadline where available.
- **Provider cost:** only when a versioned provider price schedule and usable token counts support a calculation; include currency and measurement quality.

Do not use `GatewayResponse.calls_made` as the count of provider attempts: the current gateway increments it only after a successful adapter response. A timed-out provider request may still be running or billable. Attempt count, caller-visible latency and actual provider-side completion/cost are separate facts.

Unknown usage or cost must remain `None`/unknown, never zero. Estimated values stay labelled estimated. For exact cost analysis, use exact token metadata and a documented price-schedule version. If a provider cannot confirm whether a timed-out request completed, mark provider-side cost as unknown/censored.

## 5. Reward vector before scalar reward

The initial V1 output is a multi-objective vector:

\[
\mathbf{J}(\pi) = (Q, -A, -T, -L, -C)
\]

where:

- `Q` is independent task utility (0 to 1 for the current exact-answer pilot);
- `A` is provider attempts, not just successful responses;
- `T` is measured token use;
- `L` is end-to-end latency;
- `C` is provider monetary cost when known.

The implementation in `src/cranium/reward.py` builds this vector and retains normalized ratios against configured call/token/deadline/cost budgets. It does **not** assign default scalar weights and does **not** wire rewards automatically into `CraniumGateway`. `PPOPolicy.finish_episode_from_reward_vector(...)` exposes an explicit request-bound handoff for the currently pending in-memory on-policy rollout; it does not replay persisted trajectories.

This is intentional. For the first live-provider pilot, compare task utility and each resource metric separately, report confidence intervals and per-category results, and identify Pareto-dominated strategies. Do not rank a lower-quality strategy as better merely because it is cheaper.

## 6. Optional scalarization contract (not yet approved for training)

PPO's current `finish_episode` interface expects one finite scalar. If a later experiment needs scalarization, it must explicitly supply `RewardWeights` and normalize every cost by a declared experimental budget:

\[
R = w_Q Q
- w_A\frac{A}{A_{\max}}
- w_T\frac{T}{T_{\max}}
- w_L\frac{L}{L_{\max}}
- w_C\frac{C}{C_{\max}}
\]

The code refuses to scalarize when:

- the task outcome is indeterminate, infrastructure-failed, a constraint violation, or not independent of the policy;
- a cost with non-zero weight is unknown or has no normalization budget;
- token/cost data is estimated but explicit permission to use estimated data was not set;
- the resulting reward is non-finite.

Weights are operational preferences, not mathematical constants. They must be selected from explicit product/service constraints (for example, maximum acceptable cost or latency) and sensitivity analysis. The current synthetic M4 coefficients (`1 - 0.08*calls` for accepted episodes and `-0.60 - 0.04*calls` otherwise) remain simulator-only; they are not V1 production reward weights.

## 7. Hard constraints are not reward trade-offs

The reward cannot make an invalid action permissible. Model allow-lists, request/call identifiers, parameter bounds, call quotas, deadlines and token ceilings remain enforced by the gateway and call manager. Constraint-violating episodes are recorded and excluded from ordinary policy-gradient training until the violation semantics have a separately reviewed treatment.

## 8. First live experiment protocol

For the current 12-task answerability dataset:

1. Use the same task, model/version, generation settings, evaluator and per-task call/token/deadline caps across comparison arms.
2. Keep direct single-call, conventional feedback retry, Cranium rule-based and PPO as separately reported strategies. The existing PPO checkpoint is synthetic-only and must be labelled exploratory/out-of-distribution.
3. Set `task_utility` from `AnswerabilityEvaluator`, fixed gold answers and expected-outcome labels—not from the provisional structural evaluator.
4. Track policy call actions, outbound attempts, successful responses, exact/estimated/unknown tokens, end-to-end latency and provider cost separately.
5. Mark provider/transport failures separately from incorrect answers. Report their rates; do not silently zero-fill task-quality or cost values.
6. Report paired per-task outcomes, category-level results, aggregate success, attempts, tokens, latency and cost with uncertainty intervals. Preserve model/version, evaluator version, task-set hash, run configuration and price-schedule version.
7. Treat the current 12 tasks and three-task default smoke run as a protocol check only. Expand the answerability and task categories, and predefine held-out tasks before claims of general effectiveness.

## 9. What is implemented now

- `OutcomeAssessment` validates provenance and bounded task utility.
- `EpisodeCostMetrics` distinguishes policy call actions, provider attempts and successful responses, and validates exact/estimated/unknown measurements.
- `RewardVector` builds a non-scalarized outcome/cost vector linked to `trajectory_id`.
- `RewardWeights` and `RewardVector.scalarize` support a future explicitly weighted experiment, but no default weights exist.
- Validation rejects unknown-as-zero token/cost accounting and non-independent or incomplete outcomes for training.
- Unit tests cover determinacy, evaluator independence, measurement provenance, normalization, optional scalarization and invalid inputs.

One real Gemini generation attempt was made before this evaluator update; Google returned HTTP 402 because the AI Studio Prepay balance showed ₹0.00. No successful real Gemini generation or live M5 benchmark was completed, and no real-task PPO training was started.

## 10. Explicit live-task PPO bridge (implementation only)

`experiments/m4/train_ppo_live.py` implements a separately gated bridge from a provider-backed gateway episode to the independent M5 evaluator, resource vector, explicit reward profile and in-memory PPO update. It requires a provider key/model, task IDs, `--confirm-live-run`, `--acknowledge-narrow-task-set`, a caller-provided worst-case request cap and a complete reward profile. The supplied `task_only_baseline.json` is an outcome-only reference profile, not a tuned efficiency reward. Provider-cost weight is rejected until exact per-episode billing reconciliation is available. Unknown execution failures and configured constraint violations are excluded from training. A candidate checkpoint is written only after an eligible PPO update.

Outcome scoring requires actual gateway delivery of the evaluator-approved response. An intermediate accepted evaluation followed by policy rejection is task utility 0, not success. Unknown execution terminal reasons are excluded rather than silently scored as wrong answers.

This runner has not been tested, compiled, linted or executed in the current build phase. No real-task PPO training has occurred.

## 11. Remaining approval gates

Before real-task PPO training:

1. Run the live Gemini smoke test and confirm token/latency/error metadata against actual provider responses.
2. Execute an expanded, pre-registered benchmark with independent task outcomes and held-out tasks.
3. Decide whether initial learning uses task utility alone under hard resource constraints, or a scalarized reward with explicitly justified weights. The current implementation supports explicit scalarization but supplies no defaults.
4. Independently review and expand answerability labels beyond the four constructed abstention examples before using abstention performance as a research claim.
5. Review trajectory completeness, especially attempted provider calls and timeouts whose backend completion/cost is uncertain.
6. Freeze evaluator versions and preserve all measurement provenance.

**Current decision:** keep gateway decisions separate from outcome/reward accounting. The explicit reward handoff and gated live-training runner are implementation scaffolding only. Do not execute real-task PPO training until live-provider evidence, evaluator labels, resource measurement, and the experiment's scalarization profile have been reviewed.
