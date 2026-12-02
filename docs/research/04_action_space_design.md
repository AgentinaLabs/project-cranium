# Research Document 04: Action-Space Design

**Milestone:** 2C — Action-Space Design
**Status:** Research draft; not an approved implementation specification
**Depends on:** Research Documents 00–03

## 1. Objective and Scope

This document defines a candidate action-space contract for the future adaptive executive policy in Project Cranium. It maps the current implemented action interface, separates high-level control decisions from model-call parameters, identifies legal-action constraints, and records validation gaps that must be addressed before a learned policy can safely control execution.

No reinforcement-learning algorithm is selected here. No new action is implemented by this document. The current source remains a three-action deterministic prototype.

## 2. Current Implemented Action Interface

The current `ControlAction` enum in `src/cranium/types.py` contains exactly three values:

1. `CALL_MODEL`
2. `ACCEPT_RESPONSE`
3. `REJECT_REQUEST`

The policy returns a `ControlDecision`, also in `src/cranium/types.py`:

- `action: ControlAction`
- `model_request: OutgoingModelRequest | None`
- `final_output: str | None`
- `rejection_reason: str | None`
- `decision_metadata: dict[str, Any]`

For a `CALL_MODEL` decision, the request parameters are carried by `OutgoingModelRequest`:

- `model_id`
- `prompt`
- `system_instruction`
- `temperature`
- `max_tokens`
- `stop_sequences`
- `timeout_seconds`
- `estimated_prompt_tokens`
- `metadata`

The type also carries request/call identifiers. These identifiers support correlation and telemetry; they are not meaningful learnable action parameters by themselves.

### Current baseline behavior

`ProvisionalBaselinePolicy` is deterministic and currently:

- selects the first identifier in `active_constraints.allowed_models` (or its configured default when the list is empty);
- sends `state.current_prompt` unchanged;
- uses the policy instance's configured `temperature` and `max_tokens`;
- accepts the latest response when the provisional evaluator reports `accepted=True`;
- retries after a failed evaluation when the call budget remains, using the same prompt and configured parameters;
- rejects when the call budget is exhausted after a failed evaluation.

Therefore, the current baseline does not learn action selection, optimize inference parameters, or revise prompts based on feedback.

## 3. Candidate Hierarchical / Parameterized Action Formulation

A natural candidate is a factored action with a discrete high-level action type and parameters attached only to the `CALL_MODEL` branch:

\[
 a_t \in \mathcal{A}(o_t) =
 \{\text{ACCEPT},\ \text{REJECT}\}
 \cup \{\text{CALL}(m_t, q_t, \eta_t)\}
\]

where:

- `ACCEPT` selects a valid candidate response as the terminal output;
- `REJECT` terminates the request with a reason;
- `CALL` requests another controlled invocation and is parameterized by model choice `m_t`, prompt/instruction choice `q_t`, and supported inference/execution parameters `η_t`.

The action type is discrete. The `CALL` branch may contain categorical, bounded continuous, and bounded integer parameters. This is a **parameterized or hybrid action-space candidate**, not a commitment to any particular RL algorithm. Prior work treats this general structure as a discrete action choice paired with action-specific parameters; it is relevant as a modeling pattern, not evidence that one algorithm is best for Cranium (Hausknecht & Stone, 2016; Masson et al., 2016).

### Candidate parameter groups for `CALL`

| Parameter group | Candidate choices | Current interface support | Design status |
|---|---|---|---|
| Model selection | One model from request-allowed and adapter-supported models | `model_id`; whitelist and adapter support checks exist | Supported structurally; learned selection not implemented |
| Prompt choice | Keep original prompt; choose a controlled prompt template/strategy; optionally add a bounded feedback instruction | `prompt`, `system_instruction` | Interface can carry text; policy currently keeps original prompt unchanged. Any prompt-revision policy needs explicit scope, provenance and safety rules |
| Temperature | Select from a bounded provider-supported range or a small predeclared set | `temperature` | Field exists; numeric/provider-specific validation is not currently enforced in `ControlledCallManager` |
| Output budget | Select a bounded maximum output-token allowance | `max_tokens` | Field exists and is used for token-budget reservation; positivity and provider capability validation are not currently enforced centrally |
| Stop sequences | Select from a validated allowed set | `stop_sequences` | Field exists; validation/capability checks are not currently centralized |
| Call timeout | Select a bounded per-call timeout no greater than remaining request deadline | `timeout_seconds` | Field exists; gateway applies a remaining-deadline cap, but general positivity/range validation is not explicit |
| Prompt-token estimate | Prefer manager-derived estimate; permit explicit override only for trusted adapters/configurations | `estimated_prompt_tokens` | Field exists; caller/policy-supplied estimate is not currently validated for non-negativity or accuracy |

The initial experimental action space should be deliberately small. Exposing every text string and every possible floating-point parameter to a policy from the beginning creates a large, weakly constrained search space and makes causal interpretation difficult. Begin with fixed or discretized parameter choices; expand only when experiments demonstrate a need.

## 4. Legal Actions, Constraints, and Action Masking

The policy should select only actions that are valid in the current request and execution context. Define a legal-action set or action mask:

\[
 \mathcal{A}_{\mathrm{legal}}(o_t, c_t) \subseteq \mathcal{A}
\]

The mask is a deterministic consequence of request constraints, adapter capabilities, state and safety rules; it is not a learned reward signal.

### Candidate legality rules

**`CALL_MODEL` is legal only when:**

1. A permitted model identifier is available and supported by the configured adapter.
2. The prompt is non-empty and within any configured size limit.
3. At least one call remains under the request's call quota.
4. The request deadline has not expired and the selected call timeout is positive and bounded by remaining time.
5. The token reservation can be made under the cumulative token budget, accounting explicitly for unknown/estimated usage.
6. All inference parameters are within the provider adapter's declared capabilities and validated bounds.

**`ACCEPT_RESPONSE` is legal only when:**

1. A candidate response exists.
2. The relevant evaluator/acceptance contract permits acceptance for the current task.
3. The terminal output is explicitly defined and non-ambiguous (normally the latest accepted response, rather than an unrelated arbitrary string).

The current `CraniumGateway` trusts the supplied `ControlDecision`; it does not independently enforce all of these semantic action rules. In particular, it dispatches `CALL_MODEL` without a `model_request` as `ERROR`, and it does not centrally reject `ACCEPT_RESPONSE` solely because no latest response or accepted evaluation exists. Future hardening should validate decisions at the gateway boundary.

**`REJECT_REQUEST`** should remain the always-available safe terminal action, with a structured reason/category suitable for telemetry and later analysis.

### Current enforcement versus missing validation

| Constraint / validation | Existing code behavior | Gap before learned control |
|---|---|---|
| Model whitelist | Checks model ID against `IncomingRequest.allowed_models` | Expose legal model choices to the policy before selection |
| Adapter capability | Calls `adapter.supports_model(model_id)` | Expose parameter capability metadata, not just model support |
| Empty prompt | Rejected by call validation | Add explicit prompt-size and instruction-size bounds if needed |
| Call count | ControlledCallManager checks current count against maximum | Define whether an attempted timeout counts as a consumed attempt in episode/resource accounting |
| Cumulative token budget | Estimates prompt plus maximum output and reserves before dispatch | Preserve exact/estimated/unknown accounting; do not treat partial usage as exact remaining budget |
| Timeout | Gateway caps call wait by remaining request deadline | Validate positive timeouts and record whether underlying provider work was cancelled or merely abandoned |
| Temperature / max tokens / stop sequences | Fields are passed through request interface | Add provider-aware schemas, ranges, type validation and rejection tests |
| Accept preconditions | No complete gateway-level validation | Require a valid candidate response and acceptance provenance |
| Action schema | Enum and dataclasses define broad structure | Add a typed action validator and stable action/version metadata |

Action masking is a standard technique for excluding invalid actions from policy selection, but a mask must represent genuinely unavailable or prohibited actions. An overly restrictive mask can remove useful behavior; mask rules therefore need tests and separate reporting (Huang & Ontañón, 2022).

## 5. Recommended Initial Action-Space Staging

The following staged design is recommended for research discussion:

### Stage A — Preserve the three high-level actions

Keep the current high-level decision categories:

- `CALL_MODEL`
- `ACCEPT_RESPONSE`
- `REJECT_REQUEST`

This maintains continuity with the existing gateway and baseline comparisons.

### Stage B — Constrain `CALL_MODEL` parameters

For the first adaptive experiments:

- restrict model choice to the explicitly permitted, adapter-supported set;
- keep the original prompt fixed initially, unless a separate experiment specifically tests prompt strategies;
- use a small predeclared set of output-budget choices;
- use a small predeclared set or fixed value for temperature;
- keep stop sequences fixed unless task requirements justify varying them;
- derive timeout from remaining request time and a configured policy limit;
- have the execution layer compute or validate token reservations rather than trusting the learned policy's estimate.

This staged setup allows the first adaptive policy to learn whether/when to call, accept or reject without simultaneously learning unconstrained prompt generation and a large continuous parameter space.

### Stage C — Expand only with ablation evidence

Potential later experiments may add:

- model-selection optimization;
- discrete prompt strategies or bounded prompt edits;
- finer-grained output-budget and temperature choices;
- provider-specific parameter control.

Each added parameter group should be introduced with an ablation so that its contribution can be distinguished from the effect of the policy itself.

## 6. Trajectory and Action Logging Requirements

For every decision, the experimental record should include:

- episode/request ID for joining only;
- decision index;
- observation/encoder schema version;
- selected high-level action;
- the complete validated action parameters for `CALL_MODEL` (with secrets redacted);
- legal-action mask or the reason an action was unavailable;
- whether the action was accepted by gateway validation;
- dispatch outcome (not dispatched, succeeded, timed out, rejected, provider error);
- actual call count and whether a failed attempt consumes quota;
- observed response/evaluation and resource usage with exact/estimated/unknown status;
- terminal or truncation reason.

Do not use identifiers or timestamps as arbitrary policy action parameters. They belong in provenance/telemetry fields.

## 7. Unresolved Research Decisions

1. Should the first learned policy optimize only the three high-level actions with a fixed call configuration, or also select from a small discrete set of model-call parameters?
2. Should the action space include prompt-strategy selection in the first experiment, or should prompt content remain fixed to isolate executive call control?
3. Which provider parameters can be normalized across adapters, and which must remain provider-specific?
4. Should call attempts that time out consume the same call quota as successful completions? Current accounting increments `calls_made` after a successful `execute` return; a timeout exits through exception handling before that increment.
5. What acceptance evidence is sufficient to make `ACCEPT_RESPONSE` legal across task types, given that the current evaluator is structural only?
6. Which action constraints should be hard execution-layer rules versus policy-visible masks?

## 8. Recommendation and Approval Status

Retain the three existing high-level actions and model `CALL_MODEL` as a bounded parameterized branch. Start the first adaptive experiment with a deliberately restricted parameter set; do not expose unconstrained prompt rewriting or arbitrary continuous parameters initially. Add a gateway-level action validator and explicit action masks before training a learned controller. This is a proposed design only and requires researcher approval.

**Approval status:** Awaiting researcher review. No implementation changes are authorized by this research draft.

## 9. References

1. Hausknecht, M., & Stone, P. (2016). *Deep Reinforcement Learning in Parameterized Action Space.* International Conference on Learning Representations (ICLR). https://arxiv.org/abs/1511.04143. Introduces a discrete action type paired with action-specific continuous parameters.
2. Masson, W., Ranchod, P., & Konidaris, G. (2016). *Reinforcement Learning with Parameterized Actions.* Proceedings of the AAAI Conference on Artificial Intelligence, 30(1). https://arxiv.org/abs/1509.01644. Studies MDPs with distinct parameterized actions.
3. Huang, S., & Ontañón, S. (2022). *A Closer Look at Invalid Action Masking in Policy Gradient Algorithms.* The International FLAIRS Conference Proceedings, 35. https://doi.org/10.32473/flairs.v35i.130584. Analyzes masking invalid actions in policy-gradient methods.
