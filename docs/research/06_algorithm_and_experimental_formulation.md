# Research Document 06: Algorithm Comparison and Experimental Formulation

**Milestone:** 2E — Algorithm Comparison and Experimental Formulation
**Status:** Research draft; no algorithm selected or implemented
**Depends on:** Research Documents 00–05

## 1. Objective

This document compares candidate learning formulations for Cranium's finite, request-scoped executive-control problem and defines a reproducible experimental strategy. It does not select an RL algorithm, define final hyperparameters, or authorize implementation. Those decisions require researcher approval of the state, action, transition and reward specifications.

The design is intentionally staged: first learn high-level decisions with fixed call parameters; only later consider parameterized action learning if experiments justify the added complexity.

## 2. Decision-Problem Characteristics Relevant to Algorithm Choice

The current prototype and proposed research formulation have the following properties:

- One `IncomingRequest` defines one candidate episode; a request may contain sequential decisions and multiple calls.
- `CraniumGateway` caps the number of loop iterations (`max_loop_iterations`, currently default 5 in configuration), but policy selection and evaluation have no separate execution-time cap.
- The currently implemented high-level action types are `CALL_MODEL`, `ACCEPT_RESPONSE` and `REJECT_REQUEST`.
- `CALL_MODEL` can carry categorical and numeric parameters, but the current baseline holds most parameters fixed.
- The candidate observation is structured but includes text, nested dictionaries, optional fields and incomplete history. Markov sufficiency is not established.
- The current `MockModelAdapter` is deterministic by default and does not establish real-provider transition quality or task-success reward.
- The current evaluator is structural rather than semantic.
- Real API interaction can be expensive and variable; data collection should therefore be staged and budgeted.

These characteristics favor beginning with a restricted, interpretable action space and a transparent baseline rather than immediately training a large continuous-control agent.

## 3. Candidate Learning Formulations

### A. Contextual bandit (diagnostic comparison only)

A contextual bandit selects an action from the current context and receives feedback, without modeling multi-step effects through future states in the same way as an MDP policy. It is a useful diagnostic if an experiment intentionally restricts each request to a single decision followed by a terminal outcome.

**Limitation for Cranium:** the proposed control loop allows a call, observation/evaluation feedback, and another decision within one request. If earlier actions change later observations, budgets and available choices, a one-step bandit does not capture that sequential effect. It should not replace the MDP formulation for multi-call episodes.

### B. Tabular Q-learning / SARSA (small discretized baseline)

A tabular value-based method is useful as a transparent reference if a very small state/action representation can be discretized without destructive information loss. It can help test the reward and transition interface before using deep function approximation.

**Limitations:** continuous resource variables and task-text features require discretization or abstraction; state explosion and aliasing are likely. A poor discretization can itself violate the intended Markov representation.

### C. DQN-family discrete value learning

DQN learns action values for a finite discrete action set using function approximation and replay-based training. It is a candidate if the initial action space is restricted to a small number of discrete high-level actions and call parameters remain fixed or pre-discretized (Mnih et al., 2015).

**Limitations:** canonical DQN assumes a discrete enumerable action set. It does not directly solve arbitrary continuous call-parameter selection. Its stability and sample efficiency depend on data quality, reward design, coverage and appropriate state representation.

### D. PPO with a categorical policy

PPO is an on-policy policy-gradient method that alternates environment sampling with optimization of a clipped surrogate objective (Schulman et al., 2017). A categorical policy head is compatible with a restricted discrete action set.

**Potential fit:** it provides a relatively direct route for learning a stochastic distribution over `CALL_MODEL`, `ACCEPT_RESPONSE` and `REJECT_REQUEST`, with action masking for unavailable actions.

**Limitations:** on-policy training typically requires fresh interaction data after policy updates. This can be costly when each episode uses real LLM API calls. PPO does not by itself solve partial observability or an invalid reward signal.

### E. Parameterized-action policy methods

If the policy must jointly choose a discrete action type and parameters specific to `CALL_MODEL`, parameterized-action methods are a closer formal match. Prior work defines a discrete set of action types, each with its own parameter vector, and learns both action selection and parameter selection (Hausknecht & Stone, 2016; Masson, Ranchod & Konidaris, 2016).

**Potential fit:** this directly reflects Cranium's `CALL_MODEL(model, prompt strategy, inference parameters)` branch.

**Limitations:** it increases action-space complexity and requires validated parameter bounds, action schemas, and more data. It should be considered only after a discrete high-level policy demonstrates value.

### F. SAC or other continuous-control actor-critic methods

SAC is an off-policy maximum-entropy actor-critic method with strong results in continuous-control benchmarks (Haarnoja et al., 2018). It is a candidate only if Cranium later has a meaningful continuous action parameter space and enough reliable experience to support off-policy learning.

**Limitations:** continuous-control machinery may be unjustified for a small, mostly categorical control problem. Its sample efficiency on a continuous benchmark does not establish suitability for LLM API mediation. Hybrid categorical/continuous variants introduce further design choices.

### G. Offline RL

Offline RL could reduce expensive live interaction if a sufficiently broad, trustworthy dataset of transitions from multiple policies exists.

**Current limitation:** logs from the deterministic baseline have narrow action support: the baseline chooses the first allowed model, reuses the same prompt, and has fixed call parameters. Such data cannot reliably evaluate actions that the baseline never tried. Offline learning also depends on complete, accurate action/reward logging and careful handling of distribution shift. It is not currently ready.

## 4. Candidate Algorithm Comparison

| Method | Action-space fit under restricted Stage A | Sample / data considerations | Current recommendation |
|---|---|---|---|
| Contextual bandit | High for a one-decision terminal experiment; low for sequential retries | Lower interaction depth, but omits long-horizon effects | Diagnostic only, not main formulation |
| Tabular Q-learning / SARSA | High if state and action are very small and discretized | Transparent, but state abstraction/discretization may lose information | Useful sanity-check baseline if compact state is defensible |
| DQN-family | High for a fixed finite action set | Off-policy replay can reuse data; needs adequate action coverage and stable reward | Candidate for discrete-action comparison |
| PPO categorical | High for a small discrete action set | On-policy data collection can increase live API cost | Candidate for first learned-policy implementation |
| Parameterized-action method | High if learning action-specific call parameters | More complex and needs bounded parameter definitions | Defer until Stage A results justify it |
| SAC / continuous actor-critic | Low for a primarily categorical action space; possible for later continuous parameters | Off-policy, but more complex and sensitive to action/reward scaling | Defer; not justified initially |
| Offline RL | Depends on logged action coverage | Existing deterministic baseline logs are narrow and may not support counterfactual actions | Defer until a multi-policy dataset exists |

No method is selected in this document. The algorithm should be selected only after the experiment fixes a defensible representation, legal actions, transition logging and reward signal.

## 5. Recommended Experimental Baselines

For a controlled first evaluation, compare these arms under the same task set and model conditions:

1. **Direct LLM call:** caller invokes the model once without Cranium mediation. Apply the benchmark evaluator after the response for measurement.
2. **Static one-call wrapper:** Cranium mediates one fixed call with no adaptive retry/selection. This isolates fixed wrapper overhead from adaptive control.
3. **Current rule-based baseline:** the existing `ProvisionalBaselinePolicy` with the same configured evaluator and call constraints. It accepts a structurally accepted response or retries with the same prompt/parameters while calls remain.
4. **Random legal-action baseline:** diagnostic only, with actions sampled from the valid-action set; it helps identify whether apparent gains exceed uninformed action selection.
5. **Learned RL policy:** introduced only after the policy has been trained on a training split and frozen before held-out evaluation.

The first three are the essential comparisons. Random action selection is a diagnostic, not a competitive baseline. An RL policy must not be compared against a weaker model configuration or a different task set.

## 6. Experimental Hypotheses

The following are testable hypotheses, not expected results:

- **H1 — Quality/cost trade-off:** under matched model and task conditions, adaptive Cranium control may improve the task-quality versus resource-cost trade-off relative to direct and static-call baselines.
- **H2 — Call efficiency:** an adaptive policy may reduce unnecessary model-call attempts relative to the rule-based baseline without materially degrading validated task outcomes.
- **H3 — Constraint reliability:** a learned policy with gateway-enforced legal actions should maintain constraint compliance; invalid-action rates should be reported separately rather than hidden in aggregate reward.
- **H4 — Generalization:** performance may change across task categories, provider/model versions and latency conditions; cross-condition transfer must be measured separately from in-condition performance.

Define practical non-inferiority/effect thresholds before testing. Do not declare success from reward curves alone.

## 7. Metrics and Reporting

### Primary task outcomes

- Benchmark task success / correctness under a documented ground-truth or validated rubric.
- Appropriate acceptance and rejection rates, including false acceptance and false rejection where labels exist.
- Task-specific quality scores, reported by task category.

### Efficiency outcomes

- Input, output and total tokens (with exact/estimated/unknown counts distinguished).
- Monetary API cost using a versioned provider price schedule.
- End-to-end user-facing latency (median, p90/p95 and tail failures).
- Successful calls and attempted calls per request.

### Reliability and safety outcomes

- Timeout, provider-error, deadline and budget-exhaustion rates.
- Invalid-action and gateway-validation rejection rates.
- Unauthorized/unsupported parameter attempts.
- Appropriate refusal/abstention performance where applicable.

Report task quality and resource metrics separately. A single scalar score must not conceal a serious loss in correctness or increase in unsafe acceptance.

## 8. Dataset, Splits and Fairness Controls

1. Create a versioned task dataset with prompt, task category, answerability, expected outcome/evaluation rubric and any required reference artifacts.
2. Split by task/example (and by source/user where relevant), not by individual timestep. All transitions from one request episode must remain in the same split.
3. Use training data only for policy fitting and preprocessing choices; use validation data for design/hyperparameter selection; reserve a held-out test set for final reporting.
4. Within each experimental condition, hold provider, model/version, system instruction, inference parameters, evaluator version and request constraints fixed across the comparison arms.
5. Use paired prompts and matched settings across arms. Repeat stochastic model calls where needed and randomize run order to reduce time/capacity confounding.
6. Record provider/model versions and response metadata. If the provider does not expose a stable version, state that limitation and treat time/version drift as a threat to validity.
7. Set the same maximum call/token/deadline budgets for arms where the comparison claims a resource-constrained advantage. Also report an unconstrained or separately budgeted result only if explicitly labeled.
8. Determine sample size using pilot variance and a predeclared minimum practically meaningful effect. Do not invent a fixed sample count without a power/precision rationale.

## 9. Statistical Analysis and Reproducibility

- Report paired differences between methods on the same task examples.
- Include confidence intervals and effect sizes for quality, cost and latency outcomes.
- Use bootstrap resampling at the request/task level, not timestep level, when appropriate to the outcome distribution.
- Report performance by task category and aggregate results; avoid an aggregate-only claim that hides subgroup failures.
- Run multiple training seeds for learned policies and report variation across seeds.
- Record source commit, configuration snapshot, dependency versions, dataset hash/version, policy/encoder/evaluator versions, training seed, provider/model details and run metadata.
- Freeze the learned policy before test-set evaluation; do not repeatedly tune on the test set.
- Retain component metrics and logs needed to diagnose reward exploitation or unexpected behavior.

## 10. Staged Execution Plan

### Phase 0 — Reproducible offline control tests

Use unit tests and a deterministic/mock environment to validate state/action interfaces, legal-action logic, transition serialization, episode termination, and reward bookkeeping. This phase tests software mechanics; it does not demonstrate real LLM task-quality improvement.

### Phase 1 — Fixed-condition provider characterization

After a real provider adapter is implemented, measure the model's baseline quality, latency, token usage, pricing and variability on a small pilot dataset. Fix the experimental condition and evaluator before training.

### Phase 2 — Baseline comparison

Run direct-call, static-wrapper and rule-based baselines with matched constraints. Establish paired pilot distributions and an attainable sample-size plan.

### Phase 3 — Restricted learned-policy experiment

Only after M2 approval, implement one candidate discrete-action method, train/validate using the defined reward and representation, freeze it, and evaluate against the same test set and baselines.

### Phase 4 — Action-space and state ablations

If Phase 3 shows repeatable value, evaluate prompt-strategy/model-parameter choices, history features, action masking, and reward components one at a time.

### Phase 5 — Cross-condition generalization

Test new task categories, model/provider versions or latency conditions in explicitly separated experiments. This is not part of initial in-condition performance claims.

## 11. Recommendation and Approval Status

The most defensible first experiment is a restricted discrete high-level action problem with fixed `CALL_MODEL` parameters, a validated task outcome metric, hard gateway constraints and complete trajectory logging. Compare DQN-family and categorical PPO only after a compact, defensible feature representation and benchmark are available. Treat parameterized-action algorithms and continuous-control methods as later candidates. Do not train from the existing baseline logs as if they contained broad action coverage.

This is a staged research recommendation, not an algorithm selection or implementation authorization.

**Approval status:** Awaiting researcher review. No RL algorithm has been selected or implemented.

## 12. References

1. Mnih, V., et al. (2015). *Human-level control through deep reinforcement learning.* Nature, 518, 529–533. https://doi.org/10.1038/nature14236. Foundational DQN work for finite discrete action selection with deep value approximation.
2. Schulman, J., et al. (2017). *Proximal Policy Optimization Algorithms.* arXiv:1707.06347. https://arxiv.org/abs/1707.06347. Introduces PPO's clipped policy-gradient method.
3. Hausknecht, M., & Stone, P. (2016). *Deep Reinforcement Learning in Parameterized Action Space.* ICLR. https://arxiv.org/abs/1511.04143. Studies discrete action types with action-specific continuous parameters.
4. Masson, W., Ranchod, P., & Konidaris, G. (2016). *Reinforcement Learning with Parameterized Actions.* AAAI. https://arxiv.org/abs/1509.01644. Studies learning in MDPs with parameterized actions.
5. Haarnoja, T., Zhou, A., Abbeel, P., & Levine, S. (2018). *Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor.* ICML, PMLR 80, 1861–1870. https://proceedings.mlr.press/v80/haarnoja18b.html. Relevant to continuous-action off-policy actor-critic methods.
