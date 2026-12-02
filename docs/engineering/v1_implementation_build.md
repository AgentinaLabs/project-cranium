# Project Cranium V1 — Implementation-First Build Handoff

**Build date:** 2026-12-02
**Status:** Source/documentation implementation package prepared; validation intentionally deferred.

This handoff records the additional buildable components added after the previously validated M5 answerability snapshot. It is deliberately not a test report. No project tests, compilation, linting, CLI commands, SDK calls, or provider requests were run during this implementation-first build.

## Added implementation areas

### 1. Reward-labelled data pipeline

- `src/cranium/dataset.py` joins schema-versioned, privacy-minimized episode trajectory JSONL with independent outcome assessments and optional provider-cost assessments.
- The builder validates unique trajectory and request identities, binds labels to both IDs, records unmatched/orphan/missing labels and exclusion reasons, and writes input/output SHA-256 provenance.
- Unknown token usage and provider cost remain unknown. Repeated response summaries are deduplicated by call ID; conflicting or unidentifiable summaries prevent exact token attribution.
- The builder refuses to reuse a non-empty output directory.
- Historical privacy-minimized trajectories remain analysis records, not PPO replay data, because they intentionally omit behavior log-probabilities, values and action masks.

### 2. PPO reward handoff and gated live-task trainer

- `PPOPolicy.finish_episode_from_reward_vector` accepts only an eligible `RewardVector`, explicit `RewardWeights`, and the request ID that matches the currently pending in-memory rollout.
- `experiments/m4/train_ppo_live.py` provides an opt-in bridge from one independently assessed gateway episode to its current on-policy PPO update.
- The experiment requires explicit provider/model, task IDs, reward profile, maximum provider-call cap, live-run confirmation and narrow-task-set acknowledgement.
- Task utility is credited only when an independently approved answer or abstention is actually delivered by the gateway. Infrastructure failures and execution-constraint violations are excluded rather than mislabeled as wrong answers.
- Provider-cost scalarization is prohibited until exact per-episode billing reconciliation exists. A candidate checkpoint is written only after an eligible PPO update and is not allowed to overwrite an existing checkpoint/output directory.
- The included task-only profile is an outcome-only reference profile, not a tuned or recommended final objective. No final reward coefficients have been selected.

### 3. M5 outcome and artifact improvements

- Live benchmark outcomes are divided into `determinate`, `infrastructure_failure`, and `constraint_violation` classes.
- Task-quality denominators include only determinate task outcomes. Infrastructure and execution-constraint exclusions are counted separately.
- The live benchmark can write separate privacy-minimized trajectory and independent outcome sidecars, plus optional versioned estimated-cost records.
- Direct-vs-controller paired differences use only common task IDs with determinate outcomes on both arms. Failure/exclusion counts are retained separately.
- Non-empty output directories are rejected to avoid accidental mixing or overwriting of experiment artifacts.

### 4. M6 additional provider adapters and matched runner

- `OpenAIAdapter` uses the OpenAI Responses API, disables SDK retries, applies per-call timeout, sets `store=False`, normalizes observable text/usage/latency, and rejects non-empty stop sequences because that API path does not expose an equivalent stop-sequence parameter.
- `AnthropicAdapter` uses the Anthropic Messages API, disables SDK retries, applies per-call timeout and normalizes message text/usage. The selected API version `2026-10-21` does not accept sampling controls; explicit temperature is rejected rather than silently ignored.
- Provider SDK imports are lazy; credentials are read from environment variables or explicit constructor arguments and are never stored in source.
- `benchmarks/m6/cross_provider_runner.py` reuses the M5 answerability tasks and strategy arms, with explicit model and request caps plus a live-run confirmation gate.
- `benchmarks/m6/analyze_runs.py` checks dataset hashes and matched protocol configuration and computes descriptive paired comparisons on common determinate outcomes only.
- Provider-native defaults can differ; the benchmark does not claim identical sampling distributions or capability equivalence between models.

### 5. Provider smoke test and release/CI materials

- `examples/provider_smoke_test.py` provides a single-request, exact-sentinel connectivity test for Gemini, OpenAI or Anthropic, requiring explicit live-run confirmation.
- `.github/workflows/manual-validation.yml` adds a manually triggered Windows/Ubuntu validation workflow. It runs no provider requests and has not been triggered.
- Added contributor guidance, changelog, release checklist, experiment preregistration template, provider integration/benchmark docs and the deferred validation plan.

## Not delivered or not established

- No successful real Gemini generation has been observed; the user's previous generation attempt returned HTTP 402 while AI Studio Prepay showed a zero balance. Billing issues are outside this build handoff.
- No OpenAI or Anthropic credentials or live requests have been used.
- No real-provider M5 benchmark or M6 cross-provider comparison has been performed.
- No real-task PPO checkpoint has been trained; the existing checkpoint is synthetic-trained only.
- No PPO superiority, better factuality, open-domain uncertainty calibration, latency or cost benefit has been established.
- No completed research analysis or paper exists. M7 depends on reproducible evidence.
- The M2A–M2E research workstream remains intentionally skipped, as directed by the project owner.

## Offline validation completed (2026-12-02)

The expanded implementation was tested after the build handoff. The first run exposed four failures in a dataset fixture/invariant test, an incorrect expected provider-attempt count, an error-message assertion, and an M6 lazy-factory assertion. Those were corrected. A module-execution warning was also removed by lazily exposing dataset helpers from the package root.

- Python 3.13.5 / Linux: **200 tests passed**.
- Coverage: 82.8% line coverage and 69.0% branch coverage.
- Python compileall: passed.
- Four CLI help/import checks: passed.
- Wheel build: passed with build isolation disabled.
- Workflow YAML parse: passed.
- Ruff: not run because Ruff is absent and package-index DNS resolution prevents installation.
- Live Gemini/OpenAI/Anthropic requests: not run. Provider SDKs were absent from the validation environment; fake-client contract tests passed.
- Full expanded-build Windows regression: pending. The prior 148/148 Windows result belongs to the previous M5 snapshot.

The machine-wide `pip check` command reports an unrelated pre-existing `moviepy`/Pillow version conflict; Pillow is not a Project Cranium dependency.

See `docs/engineering/v1_validation_report.md` and `docs/engineering/v1_validation_plan.md` for the full record and remaining gates.

## Publication status

This package is a local working-copy build and has not been pushed to GitHub. The integration rejected feature-branch creation with HTTP 403 `Resource not accessible by integration`; no branch or PR was created. GitHub `main` remains at `4df3c122430e14933e762097f4e51efd01672489`. The delivery patch is based on the latest Windows-compatible M5 answerability snapshot used as the build baseline, not a new remote GitHub commit.
