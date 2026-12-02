# M4 — Explicitly Gated Live-Task PPO Training Bridge

**Implementation status:** Source and configuration are present in the implementation-first working copy. The runner has **not been tested, executed, or used to train a live-task checkpoint**. The user requested building first and running tests later.

## 1. Purpose and boundary

`experiments/m4/train_ppo_live.py` is a controlled bridge from a real gateway episode to a current on-policy PPO update:

1. A selected provider adapter makes model calls through `CraniumGateway`.
2. The 12-task M5 answerability evaluator independently scores exact-answer and explicit-abstention outcomes against fixed task labels.
3. The gateway emits a schema-v2 privacy-minimized `EpisodeTrajectory`.
4. `EpisodeCostMetrics` reconstructs provider attempts, successful responses, token measurement quality, budgets, and elapsed time without filling unknown usage with zero.
5. The runner creates an `OutcomeAssessment` and request-bound `RewardVector`.
6. Only an eligible vector with an explicit reward profile may finish the *currently open in-memory PPO rollout*.
7. PPO updates are performed only on completed current-policy rollouts. Persisted trajectories are not replayed as PPO data because the privacy-minimized schema intentionally omits the behavior log probabilities, values, and action masks required by PPO.

Task utility is awarded only if the gateway actually delivers a result (`ACCEPTED`) and the independent answerability evaluator approves it. An intermediate accepted evaluator result followed by a policy rejection receives zero task utility. Unknown execution errors are excluded rather than assigned an ordinary task-failure reward. Configured call/token/deadline/loop constraints are represented as constraint violations and excluded from training.

## 2. Explicit reward profile

The CLI requires `--reward-profile`. It has no implicit scalar reward coefficients. Every field is required; unknown fields are rejected. The JSON Schema is `configs/reward_profiles/reward_profile.schema.json`.

`configs/reward_profiles/task_only_baseline.json` is supplied as a **task-only baseline**, not a recommended final reward function. It puts all scalar weight on independently labelled task utility and zero weight on attempts, tokens, latency, and provider cost. This is useful to establish an outcome-only baseline, but it does not optimize resource efficiency.

Provider cost must currently have a zero scalar weight in this live trainer because exact per-episode billing reconciliation is not wired into the gateway training path. Estimated cost is not silently substituted for exact cost. Token/latency weights can be enabled only when the required measurements and normalization budgets exist; unknown measurements make an episode ineligible for that scalarization.

## 3. Invocation contract

The runner is disabled unless both `--confirm-live-run` and `--acknowledge-narrow-task-set` are supplied. A local provider API key, model ID, explicit reward profile, task IDs, and worst-case request cap are required. The trainer supplies temperature `0.0` for Gemini and omits it for OpenAI and Anthropic. OpenAI model families may vary in support for sampling parameters, and Anthropic Messages API `2026-10-21` removed them. The selected value/mode is recorded in `training_run.json`. The caller must ensure the cap is at least:

`number_of_tasks × epochs × max_calls_per_task`

The current answerability set has eight answerable tasks and four constructed abstention tasks. It is not a representative training corpus and should be treated only as an engineering pilot. The experiment may overfit and cannot support broad performance claims.

Example command (for a later explicitly authorized run, not executed as part of this build):

```powershell
python -m experiments.m4.train_ppo_live `
  --provider gemini `
  --model gemini-3.5-flash-lite `
  --task-file benchmarks/m5/live_tasks.json `
  --split-manifest benchmarks/m5/splits/legacy-pilot/split_manifest.json `
  --split train `
  --epochs 1 `
  --max-calls-per-task 3 `
  --max-total-calls 21 `
  --max-cumulative-tokens 2048 `
  --max-output-tokens 128 `
  --reward-profile configs/reward_profiles/task_only_baseline.json `
  --checkpoint-in artifacts/m4/ppo_simulator.pt `
  --checkpoint-out artifacts/m4/ppo_live_candidate.pt `
  --confirm-live-run `
  --acknowledge-narrow-task-set
```

Do not run this example until provider billing, credentials, model availability, the reward profile, request cap, and data-handling requirements have been reviewed. A live request incurs provider usage and may cost money.

## 4. Artifacts

Each run writes to a new timestamped directory under `experiments/m4/live_runs/` unless an explicit output directory is supplied. A non-empty output directory is rejected to avoid mixing runs. Artifacts include:

- `trajectories.jsonl` — privacy-minimized gateway episodes.
- `outcomes.jsonl` — separate independent task outcome labels.
- `reward_vectors.jsonl` — non-scalarized multi-objective measurements.
- `episodes.jsonl` — episode-level training eligibility and resource summaries.
- `updates.jsonl` — PPO update metrics.
- `reward_dataset/` — joined, provenance-preserving analysis dataset plus manifest.
- `training_run.json` — configuration, dataset hash, reward weights, cap use, eligibility counts, limitations and checkpoint status.

If no eligible rollout is updated, no candidate checkpoint is written. An existing checkpoint is not overwritten merely because an attempted run had no trainable episodes.

## 5. Important limitations

- The task set is narrow and constructed; independent human review and a broader task distribution are required before meaningful real-task PPO claims.
- The current evaluator is deterministic exact-answer/explicit-abstention scoring, not an open-domain semantic evaluator.
- PPO uses terminal-only episode reward in this initial bridge.
- Provider cost is not scalarized because exact billing reconciliation is unavailable here.
- Training and benchmark evaluation on the same 12-task set are not held-out generalization evidence.
- A candidate checkpoint produced by this experiment must be compared with direct and rule-based baselines on held-out tasks before it is considered useful.
- This runner is implementation scaffolding until it is validated and explicitly run; no real-task training has yet occurred.

## External dataset provenance

The live PPO trainer accepts `--task-file` (default: `benchmarks/m5/live_tasks.json`). Its `training_run.json` now records the selected dataset ID, exact source-file SHA-256, source filename, full dataset task count and selected training task IDs. This prevents a custom task file from being mislabeled as the built-in `cranium-answerability-tasks-v1.1` dataset. The current task collection is still too small for a valid train/validation/test design; a new dataset must use disjoint task IDs across training, validation and final test before any generalization claim.

## Train/validation/test isolation

For reproducible training, generate a task split manifest with `python -m benchmarks.m5.split_dataset`. When using `--split-manifest`, this trainer requires `--split train`; it rejects validation or test selection. The manifest is checked against the exact task-file SHA-256 before training and its digest/task IDs are persisted in `training_run.json`. Validation and test tasks must remain held out from policy updates. See `docs/engineering/m5_train_validation_test_splits.md`. The checked-in legacy 12-task split is an engineering smoke fixture only and is not appropriate for research training or generalization claims.


For M4 live training, prefer `--split-manifest <path> --split train`. The trainer rejects validation/test selection. Direct `--task-ids` selection without a frozen manifest now requires the explicit `--allow-unpartitioned-task-selection` development/debug override; do not use that override for a research result.
