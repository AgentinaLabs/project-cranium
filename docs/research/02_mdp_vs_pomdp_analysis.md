# Research Document 02: MDP versus POMDP Analysis

## 1. Executive Summary & Scope
This document analyzes whether Cranium's executive-control problem should be formulated as a Markov Decision Process (MDP) or a Partially Observable Markov Decision Process (POMDP). It rigorously evaluates the Markov sufficiency of the current state representation (`ObservableState` and `history_summary`), avoiding premature claims of full observability and evaluating the impact of summarized history, model identity, inference parameters, and provider conditions under the explicit premise that MDP is a conditional working hypothesis rather than an established conclusion.

## 2. Mathematical Notation & State vs. Observation Terminology

### A. Notation Consistency
Throughout this formulation, we use the following consistent notation:
- $x_t$: Underlying environment state, potentially latent.
- $o_t$: Observation available to Cranium, constructed by `StateBuilder` from the request, interaction history, observable model response, evaluation feedback, and resource measurements.
- $s_t$: State in a candidate MDP formulation (e.g., derived from `ObservableState`).
- $a_t$: Executive-control action (`ControlDecision`).
- $r_t$: Reward.
- $h_t$: Complete observable interaction history available through time $t$, written as $h_t = (o_0, a_0, o_1, a_1, \dots, a_{t-1}, o_t)$. This history contains observations and actions, not direct access to latent environment states.

### B. State vs. Observation Distinction
- **Underlying Environment State ($x_t$)**: The true, complete environment state encompassing all internal variables, latent background conditions, and complete histories.
- **Observation Available to Cranium ($o_t$)**: The concrete observable slice of information constructed within Cranium from request data, interaction history, model outputs, evaluator feedback, and resource measurements, then presented to the decision-making policy.
- **Implemented Observation Representation (`ObservableState`)**: The concrete data structure (`src/cranium/types.py`) constructed by `StateBuilder`.

### C. Analysis of State Sufficiency & Limitations in Cranium
`ObservableState` (`src/cranium/types.py`) encapsulates current prompt, latest response, latest evaluation, resource tracking, and `history_summary`. We evaluate Markov sufficiency across multiple operational dimensions:
1. **Summarized vs. Complete Interaction History**: `history_summary` stores step-level metadata dicts rather than full multi-turn conversational prompt-response text sequences.
2. **Historical Responses No Longer Present in `latest_model_response`**: `latest_model_response` holds only the most recent model output.

## 3. Stochasticity, Partial Observability, Formulations, and Configuration

### A. Distinguishing Stochasticity from Partial Observability
- **Random LLM Generation**: Stochastic token generation by the underlying black-box LLM introduces stochasticity into the environment's response. **Random LLM generation does not automatically imply a POMDP.**
- **Random Network Latency**: Variable response times introduce temporal stochasticity. **Random network latency does not automatically imply a POMDP.**
- **Stochastic Transitions in Ordinary MDPs**: Stochastic transitions (e.g., probabilistic generation or latency) can exist fully within an ordinary MDP, where transition probabilities $P(s_{t+1} \mid s_t, a_t)$ capture stochastic outcomes without hidden unobserved states.
- **When POMDP Becomes Relevant**: A POMDP becomes relevant when unobserved environment conditions (e.g., hidden rate-limit quotas, unobserved provider throttling states) affect future transitions or rewards and cannot be represented sufficiently in the available state.

### B. Candidate MDP Formulation
- **Assumption of Sufficient State**: A candidate MDP formulation assumes that a sufficient state representation $s_t$ exists.
- **Markov-Sufficiency Assumption**: `ObservableState` is the current raw observation $o_t$. A future encoded representation $z_t = \phi(o_t, h_t, c_t)$ derived from the observation, available history, and relevant context may be used as a candidate state representation $s_t$ only under an explicitly justified, conditional **Markov-sufficiency assumption**. The encoder and feature schema are treated in Research Document 03.
- **The Markov Property**: Under this assumption, the joint distribution of the next state and reward satisfies:
  $$P(s_{t+1}, r_{t+1} \mid h_t, a_t) = P(s_{t+1}, r_{t+1} \mid s_t, a_t)$$
  This is treated strictly as a working hypothesis, not an established mathematical fact.

### C. Candidate POMDP Formulation
- **Latent State vs. Observation**: In a candidate POMDP, we distinguish the latent environment state $x_t$ from the observation $o_t$.
- **Transition and Observation Distributions**: The system dynamics are defined separately by a latent-state transition distribution $P(x_{t+1} \mid x_t, a_t)$ and an observation distribution $P(o_{t+1} \mid x_{t+1}, a_t)$. The latter describes the observation generated after the next latent state is reached.
- **Orthogonality of LLM Weights**: We **do not** equate hidden LLM internal model weights with hidden environmental state relevant to executive control. LLM internal weights are internal to the black-box model and orthogonal to the external environment state space.

### D. History Encoders
- **Role of Sequence Encoders**: Recurrent, attention-based, or sequence-based encoders (such as RNNs, Transformers, or history summarizers) may process available history $h_t$ to construct richer feature representations or approximate belief-state information. However, **they do not automatically recover omitted information, guarantee a sufficient Markov state, or convert a POMDP into an MDP**. Any claim that a particular encoder improves Markov sufficiency is a hypothesis requiring empirical validation.

### E. Provider and Experiment Configuration
- **Experimental Conditions**: We retain the distinction between:
  1. **Strictly fixing** provider, model, and evaluator configurations within an experimental condition (to ensure stationarity).
  2. **Representing configurations as contextual variables** in the state for cross-condition policy generalization.
- **Impact**: Changing these variables without explicit state representation introduces non-stationarity into transition and reward dynamics.

## 4. Actual Implementation References
- State/Observation structure: `cranium.types.ObservableState`.
- History tracking: `cranium.observation.StateBuilder.record_step`.
- Policy evaluation: `cranium.controller.base.PolicyEngine`.
- Adapter abstractions & simulation: `cranium.adapters.base.ModelAdapter`, `cranium.adapters.mock.MockModelAdapter`.

## 5. Distinguishing Implemented Facts, Assumptions, Hypotheses, and Proposed Decisions

| Category | Item | Description |
| :--- | :--- | :--- |
| **Implemented Fact** | State Exposure | `ObservableState` exposes prompt, latest response, history summary, and resource metrics. |
| **Working Hypothesis** | Markov Sufficiency (Conditional MDP) | Treat MDP as a conditional working hypothesis (modeling assumption) that a suitable representation derived from `ObservableState` and available history can provide sufficient information for external executive control, pending empirical verification. |
| **Hypothesis** | History Representation | Summarized `history_summary` may omit information relevant to future transitions or rewards. Sequence encoders may provide richer history representations, but whether they improve Markov sufficiency is an empirical question and is not guaranteed. |
| **Proposed Decision** | Working MDP Formulation | Adopt MDP as the conditional working hypothesis while retaining POMDP as a candidate if environmental partial observability proves significant, without forcing a final conclusion (Awaiting Researcher Approval). |

## 6. Unresolved Questions & Risks (Unresolved Mathematical Questions)
1. **Markov Sufficiency Verification**: How can we empirically test whether `ObservableState` (with `history_summary`) satisfies the Markov property or whether omitted conversational context introduces measurable non-Markovian bias in policy gradient estimates?
2. **Belief State Approximation in POMDP**: If partial observability is present due to unobserved token generation states or backend throttling, what class of belief-state estimators or memory architectures (e.g., history encoders) is required without violating external mediation boundaries?
3. **Non-Stationarity Bounds**: What are the analytical bounds on policy regret when transition dynamics shift due to provider version updates or stochastic latency variations?

## 7. Proposed Researcher Decisions & Approval Status
- **Decision 1**: Adopt an **MDP formulation** as the conditional working hypothesis, treating `ObservableState` as sufficient for external control under a modeling assumption, while keeping POMDP in reserve if unobserved external environment dynamics prove dominant.
  - *Approval Status*: **Awaiting Researcher Approval**.
