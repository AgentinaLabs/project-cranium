# Research Document 03: State-Space and Observation Design

**Milestone:** 2B — State-Space / Observation Design
**Status:** Research draft; not an approved implementation specification
**Depends on:** Research Documents 00–02

## 1. Objective and Scope

This document proposes a disciplined representation strategy for the information available to Project Cranium's future adaptive executive policy. It distinguishes (1) raw implementation observations, (2) an encoded policy input, and (3) a mathematical MDP state or POMDP belief state. These objects must not be treated as interchangeable.

The immediate goal is not to implement a neural encoder or an RL algorithm. It is to identify relevant information, record what the current implementation supplies, expose information gaps, and define experiments that can assess whether a candidate representation is sufficiently Markov for a selected experimental setting.

The working hypothesis remains conditional: a sufficiently informative representation may support an MDP formulation under controlled experimental conditions. If unobserved variables materially affect future transitions or rewards, a POMDP or another partially observed formulation remains necessary.

## 2. Representation Layers and Notation

Use the following notation consistently:

- `o_t`: raw observation available to the policy at decision time `t`; currently represented by `ObservableState`.
- `h_t`: observable interaction history, e.g. `(o_0, a_0, o_1, ..., a_{t-1}, o_t)`.
- `z_t = φ(o_t, h_t, c_t)`: candidate encoded representation supplied to a future policy. `φ` is a versioned observation encoder; `c_t` denotes relevant experimental or provider context when it is not fixed externally.
- `s_t`: candidate MDP state, which may be identified with `z_t` only if a Markov-sufficiency assumption is justified for the modeled process.
- `b_t`: belief distribution over latent environment states, if a POMDP formulation is required and a model or estimator for belief updates is available.

The encoder `φ` is a representation function, not the RL policy. It may be deterministic and hand-designed initially. Learning the encoder is a separate research choice and must not be assumed merely because the policy is learned.

A compact representation is desirable for policy learning, but compression must not discard information that changes the conditional distribution of future observations or rewards under the same action.

## 3. Current Implementation: Observable Inputs and Gaps

The current `ObservableState` is constructed by `StateBuilder.build_state` from the incoming request, the latest successful model response and evaluation, recorded call history, and resource measurements.

| Feature group | Current fields / source | What is available now | Gap or caution |
|---|---|---|---|
| Request identity | `request_id`, `caller_id` | Request and caller identifiers | Identifiers are not automatically decision-relevant features. High-cardinality IDs can cause memorization and create privacy concerns. Prefer policy class or authorized caller attributes only if justified. |
| Request content | `current_prompt` | Original request prompt | The prompt remains constant across retries in the current baseline. Raw text is not a numeric feature; any text encoder must be fixed/versioned for controlled experiments. |
| Decision progress | `step`, `total_calls_made` | Current gateway iteration and number of completed calls | First implementation step is labelled `1`, while mathematical time starts at `t=0`. Normalize and document this mapping. |
| Constraints | `active_constraints` | Maximum permitted calls, allowed model identifiers, request timeout, cumulative token ceiling | Constraints are available, but not all execution configuration is exposed as typed, normalized features. |
| Latest output | `latest_model_response` | Most recent model ID, content, finish reason, token usage, latency and metadata | Only the latest response is directly retained in this field. Historical full content is not in `history_summary`. |
| Evaluation feedback | `latest_evaluation` | Provisional accepted flag, score, feedback, metrics and evaluator name | Current evaluator is structural/heuristic, not a validated semantic task-quality measure. |
| History | `history_summary` | Per-call step, action label, timestamp, call ID, model ID, token record and evaluation outcome | Records successful response steps; it is not a complete action-observation log. Terminal decisions and execution failures are not appended as history entries here. |
| Resource usage | `cumulative_token_usage` | Prompt, completion and total counts plus estimated/unknown flags | The original M1.6 baseline could overstate remaining budget when usage was unknown. The M3 integration work now exposes remaining budget as unknown and blocks subsequent budgeted calls when prior usage cannot be verified. |
| Time | `elapsed_time_seconds`; `active_constraints.timeout_seconds` | Monotonic elapsed time and request timeout | Remaining time can be derived, but an explicit remaining-deadline feature would be clearer. Policy/evaluator execution does not have its own separate deadline. |
| Call budget | `remaining_call_budget` | Calls remaining under the request quota | Useful resource feature; should be normalized alongside the raw count and maximum. |
| Token budget | `remaining_token_budget` | A numeric remaining value when a cumulative token limit exists | Should carry an explicit confidence/knownness state. A number computed from incomplete usage must not be treated as exact. |
| Provider / experiment context | Partial response metadata and model IDs | Some adapter/model metadata can be observed | Provider version, endpoint, sampling configuration and evaluator version are not currently represented as a complete standardized context record. |

### Important implementation details

1. `ProvisionalBaselinePolicy` currently uses a small subset of `ObservableState`: call count and maximum calls, allowed models, latest response/evaluation, current prompt, and request ID. It is a deterministic baseline, not a learned policy.
2. The baseline retry constructs another `OutgoingModelRequest` using the same `current_prompt`, configured temperature and maximum tokens; it does not revise the prompt based on evaluation feedback.
3. `StateBuilder.record_step` adds a history entry after a successful model response/evaluation. It does not create a complete event for every policy decision or every failure path.
4. In the M1.6 baseline, `ModelResponse.token_usage` defaulted to a dictionary of zeros. An adapter that omitted usage could therefore be interpreted as reporting exact zero usage. M3 changes the default to an empty mapping so missing usage is represented as unknown.
5. In the M1.6 baseline, `build_state()` calculated a numeric remaining-token budget even when cumulative usage was unknown. M3 now exposes that remaining budget as `None` and prevents another call when a request-wide token ceiling is active but prior usage cannot be verified.

These M3 corrections are engineering changes, not evidence that unknown usage can be recovered. They deliberately fail closed under an active cumulative token budget; requests without a token ceiling can continue while preserving unknown usage metadata.

## 4. Candidate Feature Schema

The following groups are candidates for a future policy representation. They are not all currently implemented. Each feature must be justified by an explicit relationship to future transitions or reward, and be included only when observable and permitted.

### A. Request and task context

- Task/request class, if a stable and reproducible taxonomy can be defined.
- Prompt length or estimated input-token count.
- Fixed-version semantic representation of the request, if task meaning is required for a decision and the privacy/cost trade-off is accepted.
- Request constraints and execution objective.

Do not use raw `request_id` or raw `caller_id` as general policy features. Do not assume that prompt embeddings improve control; compare them with simpler text-derived and task-class features under controlled evaluation.

### B. Control progress

- Decision index and completed model-call count.
- Maximum and remaining call budget.
- Previous action and previous execution outcome.
- Whether the current decision follows an initial call, a retry, or a recovery path.

The previous action should be recorded explicitly in the trajectory/event log rather than reconstructed from incidental fields.

### C. Latest response and evaluator feedback

- Finish reason and structural validity indicators.
- Response length and available usage metadata.
- Evaluator acceptance, score, feedback category and evaluator/version identifier.
- A task-quality score only when supplied by a separately validated evaluator or benchmark protocol.

The provisional structural evaluator must not be presented as factuality, correctness, instruction-following, or general quality measurement.

### D. Resource and deadline context

- Elapsed time and explicit remaining request deadline.
- Completed calls and remaining call budget.
- Prompt/completion/total token usage, together with exact/estimated/unknown status.
- Remaining token budget only when its accounting confidence is explicit.
- Cost estimates only when provider pricing and usage are available and the price schedule is versioned.

For unknown token usage, represent unknownness as a categorical/boolean feature and avoid treating a partial count as an exact remaining budget. A conservative enforcement policy is an execution-layer decision; the encoder must preserve the uncertainty rather than hide it.

### E. Model and experimental context

- Provider and model identifier/version.
- Relevant inference parameters (e.g., temperature, output limit) and evaluator version.
- Adapter and benchmark condition identifiers.
- Observable throttling/rate-limit signals, if exposed by provider APIs.

For a single-provider experiment, provider/model/evaluator settings may instead be fixed by the experimental protocol. For cross-provider generalization, the relevant context must be represented or the evaluation must explicitly test out-of-distribution transfer. Do not mix changing providers or evaluators into a supposedly stationary condition without accounting for them.

### F. History representation

Retain a structured event sequence containing, at minimum:

- observation/decision index;
- selected action and action parameters;
- call dispatch outcome;
- observable response summary;
- evaluator result;
- resource usage and knownness flags;
- terminal or truncation reason.

Whether to retain full prompt/response text, fixed embeddings, or compact summaries is an empirical and privacy-sensitive design decision. The current `history_summary` is not a complete substitute for this event sequence. In particular, current `EvaluationResult` feedback is not an implemented RL reward; the reward definition remains separate and proposed.

## 4A. Illustrative Candidate Structured Feature Schema

The following is a starting schema for discussion, not a final fixed vector or an assertion that every field is necessary. It favors transparent structured features before adding learned text representations.

| Feature name | Type | Source / derivation | Availability |
|---|---|---|---|
| `decision_index` | nonnegative integer | Mathematical decision index; map implementation `step` to zero-based index explicitly | Derivable |
| `calls_completed` | nonnegative integer | `ObservableState.total_calls_made` | Current |
| `calls_remaining` | nonnegative integer | `ObservableState.remaining_call_budget` | Current |
| `call_limit` | nonnegative integer | `active_constraints.max_permitted_calls` | Current |
| `elapsed_seconds` | nonnegative float | `ObservableState.elapsed_time_seconds` | Current |
| `deadline_remaining_seconds` | nonnegative float | `timeout_seconds - elapsed_seconds`, bounded below by zero | Derivable at current gateway boundary |
| `deadline_remaining_fraction` | float in `[0, 1]` | Remaining deadline divided by request timeout, with explicit handling for invalid/zero timeout | Derivable |
| `has_model_response` | boolean | Whether `latest_model_response` exists | Current |
| `latest_finish_reason` | categorical / missing | `latest_model_response.finish_reason` | Current |
| `latest_response_length` | nonnegative integer | Length of latest observable response, under a documented unit | Derivable |
| `latest_evaluation_accepted` | boolean / missing | `latest_evaluation.accepted` | Current |
| `latest_evaluation_score` | numeric / missing | `latest_evaluation.score` | Current; interpret only with evaluator identity |
| `evaluator_id` | categorical | `latest_evaluation.evaluator_name` or fixed condition metadata | Partial |
| `previous_call_latency_ms` | nonnegative float / missing | `latest_model_response.latency_ms` | Current |
| `cumulative_prompt_tokens` | nonnegative integer / missing | `cumulative_token_usage.prompt_tokens` | Current but may be partial |
| `cumulative_completion_tokens` | nonnegative integer / missing | `cumulative_token_usage.completion_tokens` | Current but may be partial |
| `cumulative_total_tokens` | nonnegative integer / missing | `cumulative_token_usage.total_tokens` | Current but may be partial |
| `token_usage_status` | enum: `exact`, `estimated`, `unknown` | `TokenUsageRecord` flags | Current |
| `token_budget_limit` | nonnegative integer / unbounded | `active_constraints.max_cumulative_tokens` | Current |
| `token_budget_remaining` | nonnegative integer / missing | Remaining budget calculation | Current but must carry uncertainty status; do not treat as exact when usage is unknown/partial |
| `previous_action` | categorical / missing | Last selected policy action | Not explicitly represented in `ObservableState`; requires event logging or derivation from a complete trace |
| `task_class` | categorical / missing | Versioned task taxonomy | Not currently implemented |
| `provider_model_context` | structured categorical metadata | Provider, model/version and relevant inference configuration | Not standardized currently; may be fixed by experiment instead |

A first structured feature baseline should not include arbitrary `request_id`, `call_id`, raw `caller_id`, or wall-clock timestamp encodings. Such fields are useful for joins, provenance and tracing, but are not automatically meaningful predictive inputs. Where caller or tenant characteristics genuinely affect permissions or dynamics, use explicitly authorized, semantically defined attributes rather than raw identity strings.

Text-derived features (for example fixed embeddings of the request or latest response) are optional extensions. Their encoder, model version, truncation rules and preprocessing must be fixed and reported for each experiment. Keep task semantics separate from policy feedback: an evaluator's `accepted` flag is not itself a validated measure of answer correctness.

## 5. Candidate Encoder Contract

A future `ObservationEncoder` should be a separate, versioned component with a contract conceptually equivalent to:

`encode(observation, observable_history, experiment_context) -> EncodedObservation`

The encoder should:

1. Be deterministic for a fixed version and input, unless stochasticity is explicitly modeled.
2. Preserve typed missingness and uncertainty; never silently replace unknown resource data with zero.
3. Normalize numeric features using parameters fitted only on training data and frozen for validation/test episodes.
4. Avoid using request IDs, call IDs, timestamps as arbitrary numeric IDs, or raw personal identifiers as predictive shortcuts.
5. Record encoder version, feature schema version and preprocessing parameters in experiment metadata.
6. Keep raw observation logs distinct from policy features so future encoders can be compared without losing the original evidence.
7. Avoid including private LLM internal states or hidden reasoning; only supported interface-level observations may be used.

The encoder need not be a neural network. A transparent typed feature vector is a valid first baseline. Text embeddings, learned abstractions or recurrent history encoders are optional candidates and require controlled comparison.

## 6. Markov-Sufficiency Evaluation Plan

No finite hand-selected feature list proves the Markov property. The following evaluation plan can provide empirical evidence for or against a candidate representation within a defined experimental distribution.

### Test 1: One-step predictive comparison

Collect trajectories under a fixed provider/model/evaluator/configuration condition. Train comparable held-out predictors for next observation features and immediate reward using:

- candidate encoded state and action `(z_t, a_t)`; and
- richer available history and action `(h_t, a_t)`.

Compare predictive log loss or another task-appropriate proper scoring rule, calibration, and uncertainty intervals on held-out episodes. A reproducible improvement from history indicates that the candidate state may omit predictive information. Failure to detect improvement does not prove Markov sufficiency.

### Test 2: State-aliasing analysis

Find distinct histories that map to the same or near-identical `z_t`. Under matched actions and experimental conditions, compare their next-observation and reward distributions. Systematic differences suggest that the representation merges histories that are not behaviorally equivalent for the decision problem.

### Test 3: Feature ablations

Remove one feature group at a time (resource state, response/evaluator feedback, model context, history) and repeat predictive evaluation. This identifies which groups carry measurable predictive information in the chosen environment. Predictive importance alone does not establish causal relevance or policy value.

### Test 4: Context and distribution-shift checks

Repeat tests under controlled changes in model version, evaluator version, latency regime, or provider. Either keep these factors fixed or include them as context. Report in-distribution and cross-condition results separately.

### Experimental safeguards

- Split train/validation/test data by complete request episode, not by individual timestep, to avoid leakage between steps of the same request.
- Keep provider, model, evaluator, encoder and reward versions explicit in metadata.
- Use repeated seeds or repeated collection runs where feasible.
- Predefine sample size, comparison metrics and practical effect thresholds before interpreting a non-significant result as evidence of sufficiency.
- Treat results as conditional on the tested policy/data-collection distribution; a representation adequate under a deterministic baseline may be inadequate under a future adaptive policy that visits different states.

## 7. Candidate Recommendation (Not Yet Approved)

1. Preserve `ObservableState` as the raw interface-level observation for the current prototype.
2. Add a separate, versioned encoding layer only after the feature schema and logging contract are agreed.
3. Begin with transparent structured numeric/categorical features and explicit missingness/uncertainty flags. Keep task-text representations as a controlled optional feature group rather than a mandatory component.
4. Improve trajectory logging so policy actions, execution outcomes, and terminal reasons can be reconstructed without inferring them from incomplete `history_summary` entries.
5. Evaluate candidate Markov sufficiency empirically before declaring `z_t` to be an MDP state. If partial observability persists and an environment model is available, investigate belief-state estimation; do not assume a generic sequence encoder is a belief state.

**Approval status:** Awaiting researcher review. No implementation changes are authorized by this research draft.

## 8. References

1. Chadès, I., Pascal, L. V., Nicol, S., Fletcher, C. S., & Ferrer-Mestres, J. (2021). *A primer on partially observable Markov decision processes (POMDPs).* Methods in Ecology and Evolution, 12(11), 2058–2072. https://doi.org/10.1111/2041-210X.13692. Particularly relevant to the distinction between imperfect observations, full histories and belief-state sufficient statistics.
2. Allen, C., Parikh, N., Gottesman, O., & Konidaris, G. (2021). *Learning Markov State Abstractions for Deep Reinforcement Learning.* Advances in Neural Information Processing Systems 34. https://proceedings.neurips.cc/paper_files/paper/2021/hash/454cecc4829279e64d624cd8a8c9ddf1-Abstract.html. Relevant because an abstract representation learned from rich observations is not guaranteed to preserve the Markov property.
3. Monahan, G. E. (1982). *State of the Art—A Survey of Partially Observable Markov Decision Processes: Theory, Models, and Algorithms.* Management Science, 28(1), 1–16. https://doi.org/10.1287/mnsc.28.1.1. Foundational survey of POMDP theory and algorithms.
