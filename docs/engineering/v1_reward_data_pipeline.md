# M4/M5 — Reward-Labelled Episode Dataset and PPO Handoff

**Status:** Implementation added to the working copy. Test execution and live-provider validation are intentionally deferred to the next verification phase.

## 1. Why this layer exists

Cranium already emits privacy-minimized episode trajectories and separately accepts independent `OutcomeAssessment` labels. The missing buildable component was a governed join between those files, resource-cost reconstruction, explicit exclusion handling and a reproducible output manifest.

The new `cranium.dataset` module provides that join without editing or mutating original trajectory records.

## 2. Trajectory schema v2

Each new gateway trajectory records, in addition to its existing step sequence:

- `provider_attempts`: number of `CALL_INITIATED` execution events;
- `successful_responses`: number of responses returned by the adapter (`calls_made` remains as the backwards-compatible field);
- `call_budget`: request-level permitted call count;
- `token_budget`: optional request-level cumulative token ceiling;
- `deadline_ms`: request-wide deadline in milliseconds.

These are control/measurement fields only. Raw prompts, response content, evaluator feedback, credentials and arbitrary metadata values remain excluded.

Schema v1 records are still readable for diagnostics, but the labelled-dataset builder excludes them from reward-vector construction because provider-attempt and normalization-bound data are not available.

## 3. Outcome-label input format

The outcomes JSONL file contains one independent label per trajectory. Each line is an `OutcomeAssessment` JSON object, for example:

```json
{"trajectory_id":"<trajectory-id>","task_id":"math-001","status":"determinate","task_utility":1.0,"evaluator_id":"gold-answer-key","evaluator_version":"1.0.0","independent_of_policy":true,"outcome_code":"exact_match"}
```

Only a task-specific benchmark evaluator, independently reviewed label, or other declared source of ground truth should produce `independent_of_policy=true`. A policy's own acceptance decision or the provisional structural evaluator is not an independent label.

## 4. Dataset builder

Run after collecting trajectories and independent labels:

```powershell
python -m cranium.dataset `
  --trajectories artifacts/trajectories/episodes.jsonl `
  --outcomes artifacts/labels/outcomes.jsonl `
  --output-dir artifacts/datasets/reward-labelled-v1
```

It writes:

- `reward_labelled_episodes.jsonl`: one row per trajectory, including eligible and excluded rows;
- `manifest.json`: input hashes, output hash, counts, exclusions, and schema/builder versions.

The builder rejects duplicate trajectory IDs or duplicate outcome labels. Missing labels, legacy trajectory schemas, incomplete resource fields, indeterminate outcomes, infrastructure failures, constraint violations and non-independent labels remain visible as excluded rows with explicit codes. Orphan outcome labels are listed in the manifest.

An optional third JSONL file can contain externally reconciled or explicitly estimated provider cost. Its record shape is:

```json
{"trajectory_id":"<trajectory-id>","provider_cost":0.00012,"measurement":"estimated","currency":"USD","source_id":"provider-price-source","source_version":"2026-12-02","provider_cost_budget":0.01}
```

`measurement` must be `exact` for reconciled billing usage or `estimated` for a versioned price schedule. The source and version are mandatory. Unknown cost is represented by omitting that trajectory from the provider-cost file; it is never recorded as zero.

The optional input is supplied with `--provider-costs artifacts/labels/provider_costs.jsonl`.

## 5. Measurement semantics

- Provider attempts come from the gateway's `CALL_INITIATED` events, not `calls_made`.
- Successful responses remain distinct from attempts.
- If an attempt did not yield a response, aggregate token usage is unknown because provider-side work may still have occurred.
- A token measurement is exact only when every successful response has exact usage and no unmatched attempt exists. Estimated usage remains estimated. Missing or unknown usage is never converted to zero.
- Provider monetary cost remains unknown unless separately reconciled from provider billing data and attached by an explicitly versioned cost process.
- Latency is the gateway's measured elapsed time; the request deadline is separately recorded for normalization.

## 6. PPO handoff: current on-policy rollouts only

`PPOPolicy.finish_episode_from_reward_vector(reward_vector, weights, request_id=...)` is the explicit path for assigning an independent reward to the current in-memory PPO rollout.

It requires:

1. an actual `RewardVector`;
2. explicit `RewardWeights` (no defaults are provided);
3. a training-eligible independent outcome (enforced by `RewardVector.scalarize`);
4. a request ID matching the policy's currently pending rollout.

The policy also prevents mixing two unfinished request rollouts and exposes `discard_pending_episode` for episodes that must not enter training.

**This does not make persisted JSONL trajectories replayable PPO data.** The privacy-minimized stored trajectory deliberately does not persist behavior log-probabilities, critic values or action masks. The labelled dataset is for audit, analysis, eligibility review and future dataset design. Standard PPO updates must use current on-policy rollouts captured by the policy under the behavior version that generated them.

## 7. What this does not claim

- It does not choose scalar reward weights.
- It does not automatically reward or penalize gateway actions.
- It does not train PPO from old JSONL trajectories.
- It does not infer independent task correctness from `GatewayResponse.status`.
- It does not estimate provider cost from unversioned or unknown prices.
- It does not replace the live Gemini benchmark or the later cross-provider evaluation.

The code and tests are included in this build delivery. Test execution is deliberately deferred per the implementation-first work sequence.

## Live benchmark artefacts

The M5 live runner writes three separate sidecars for Cranium-managed strategies: `trajectories.jsonl`, `outcomes.jsonl`, and, only when supplied with a versioned explicit token price schedule, `provider_costs.jsonl`. The outcome writer marks provider/runtime errors as infrastructure failures and leaves task utility absent. The dataset builder verifies trajectory/request association before the RewardVector can be handed to a live PPO rollout.
