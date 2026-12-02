# Project Cranium V1 — Experiment Preregistration Template

**Document status:** Planning template only. Complete and freeze before any confirmatory live-provider experiment.

This template is not evidence of effectiveness and does not choose reward coefficients. It defines what must be specified before a run so that results can be interpreted reproducibly.

## 1. Research question and claims

**Primary research question:** Under matched task, model, generation, and execution-budget conditions, does a Cranium-controlled executive policy improve independently measured task completion compared with direct invocation and conventional feedback retry?

**Secondary questions:**

- Does control reduce provider attempts, token consumption, end-to-end latency, or reconciled provider cost while maintaining task quality?
- Does the rule-based controller outperform a one-shot call or conventional retry on the selected task distribution?
- Does a learned PPO controller improve over the rule-based controller on held-out tasks after training on a separate task set?
- Do findings transfer across provider/model families under a matched protocol?

Do not use “better than LLMs” or “superior to conventional LLMs” as the hypothesis. The comparison is between interaction/control strategies using identified models and task distributions.

## 2. Hypotheses

Complete before data collection:

- **H1 (primary):** Cranium rule-based/PPO control changes independently scored task-completion probability versus the direct single-call baseline under the same per-task model and hard call/token/deadline limits.
- **H2 (secondary):** Any observed task-quality change is accompanied by a measurable change in attempts, tokens, latency, or reconciled cost.
- **H3 (learned policy):** PPO improves on the rule-based controller on held-out task IDs, not merely training episodes.
- **H4 (generalization):** The direction and magnitude of controller effects are examined across providers/models; provider-to-provider differences are descriptive unless capability matching and statistical design support stronger inference.

Before a confirmatory run, state the smallest practically meaningful effect and whether non-inferiority in task quality is required for an efficiency claim.

## 3. Strategy arms

Use the same task IDs and, within a provider/model comparison, the same exact model ID and generation settings:

1. `direct_single_call`
2. `conventional_retry`
3. `cranium_rule`
4. `ppo`

Record policy/checkpoint identity and version. The current synthetic PPO checkpoint is exploratory and must not be treated as a real-task-trained policy.

## 4. Task data and split

Record:

- Dataset ID, immutable version, SHA-256, task IDs and label source.
- Task categories, answerability status, gold-answer/abstention rubric and reviewer.
- Training, validation and final test task IDs (disjoint by task identity).
- Any prompt/template changes and evaluator version.

Do not train and report final generalization performance on the same task IDs. The current 12-task constructed dataset is a smoke/pilot set; it is not large enough to support broad generalization claims. Expand and independently review task labels before confirmatory experiments.

## 5. Outcomes and estimands

**Primary task outcome:** independently adjudicated task success. For the current exact-answer pilot, success means the exact gold answer on answerable tasks or the labelled explicit abstention on under-specified tasks.

**Answerability-specific outcomes:** exact-answer rate on answerable tasks, correct-abstention recall on unanswerable tasks, abstention precision, false abstention rate, answer-on-unanswerable rate, invalid-output rate.

**Resource outcomes (report separately):** policy call actions, provider attempts (including failed attempts), successful responses, exact/estimated/unknown tokens, end-to-end latency, reconciled or estimated provider cost with currency/source/version.

Do not collapse task quality and resources into one score unless an experiment has preregistered explicit weights and justified normalization budgets. Unknown values remain unknown. Infrastructure failures and hard-constraint violations are reported separately, not silently treated as incorrect task answers or zero cost.

## 6. Execution controls and randomization

Record exact model/provider IDs, SDK versions, API version where applicable, temperature, output limit, stop sequences, timeout, call/token budgets, total run cap, retry protocol, prompt template, and benchmark runner version.

Randomize strategy execution order within each task or use a documented counterbalanced order. Record timestamps and provider service errors. Apply the same per-task constraints to every applicable strategy. Set a strict worst-case provider-call cap before execution.

## 7. PPO training protocol

Record:

- Initialization checkpoint, hash, source and whether it was synthetic-trained.
- PPO hyperparameters, random seeds, number of episodes and optimizer updates.
- Explicit reward profile JSON and SHA-256.
- Outcome evaluator ID/version and independent label provenance.
- Exclusion counts/reasons for infrastructure errors, constraints, unknown token usage and non-independent labels.
- Task-level train/validation/test split and checkpoint-selection rule.

Do not tune or select checkpoints using the final test tasks. Do not replay privacy-minimized JSONL trajectories as PPO rollouts; they omit behavior log-probabilities, value estimates and action masks. Use only the current on-policy rollout/reward handoff or a separately designed offline RL format with the required provenance.

## 8. Statistical analysis plan

For exploratory pilots, report counts, rates, Wilson intervals, per-task outcomes, and paired task-level differences. Do not claim superiority from a 3-task smoke test or from confidence intervals computed as though repeated calls to the same task were independent examples.

For a confirmatory comparison, determine sample size/power before data collection. For paired binary outcomes, consider McNemar-style paired analysis; for task-clustered uncertainty, use a task-level paired bootstrap or another preregistered cluster-aware method. Account for multiple primary comparisons. Report the effect size, interval, assumptions and exclusions, not just p-values.

Provider comparisons with different model families are confounded by model capability. Treat them as descriptive unless a capability-matching protocol and suitable design are established.

## 9. Missing data and failure handling

- HTTP/auth/billing/provider outages: infrastructure outcome, no task-utility label unless a valid final task response was independently observed and the protocol explicitly permits it.
- Request/call/token/loop limit reached: constraint violation; report separately.
- Unknown token usage: do not convert to zero; exclude from token-weighted scalarization.
- Unknown provider cost: do not convert to zero; do not report estimated cost as invoice-reconciled cost.
- Malformed or missing evaluator label: indeterminate; exclude from ordinary policy training.
- Partial/incomplete episodes: keep diagnostic record and explicit exclusion reason.

## 10. Reproducibility and artifacts

Preserve source commit or working-copy archive hash, Python/OS/SDK versions, provider/model identifiers, API version, task dataset hash, evaluation/reward profile hashes, seed, budgets, report JSON, compact CSV, privacy-minimized trajectory JSONL, separate outcome labels, reward vectors, checkpoint hash, price schedule version, and any provider billing reconciliation records.

Never commit API keys, payment data, personally identifying task content, or unrestricted raw responses. Use the project’s privacy-minimized records unless a separately reviewed dataset policy authorizes more.

## 11. Result interpretation and publication claims

Separate the following levels of evidence:

1. **Implementation:** components and safety boundaries exist.
2. **Software verification:** unit/integration/CI tests pass for a named source commit and environment.
3. **Provider integration:** real provider requests succeed with measured metadata and known limitations.
4. **Experimental evidence:** matched, reproducible comparisons on an appropriately sized independently labelled task set.
5. **Generalization evidence:** held-out task/provider/model evaluations support a bounded transfer claim.

A publication must state the tested models, providers, dates, datasets, evaluators, budgets, baselines, statistical methods, exclusions and limitations. Do not turn implementation completion or a passing test suite into a claim of improved LLM quality.
