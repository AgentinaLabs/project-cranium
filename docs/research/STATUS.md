# Project Cranium V1 — Engineering and Research Status

**Status date:** 2026-12-02
**Repository:** `AgentinaLabs/project-cranium`
**Working source:** latest integrated M3–M7 implementation-first snapshot, including SQuAD 2.0 importer groundwork.

This status file distinguishes implementation, offline software verification, live-provider evidence, and research findings. The implementation-first build has now entered offline validation. Current results below apply to the corrected working copy described in the validation report; they do not imply live-provider compatibility or research effectiveness.

## 1. Milestone overview

| Milestone | Scope | Working-copy status | Evidence boundary |
|---|---|---|---|
| M1 | Repository foundation and controlled-call gateway | Complete | Previously published on GitHub `main`. |
| M1.6 | Resource observability, deadlines, token budgets, persistence and sequential retry | Complete | Previously published on GitHub `main`; baseline recorded 38 passing tests. |
| M2A–M2E | Formal decision-process, episode, state, action, reward and algorithm research | Intentionally skipped | Draft notes remain for traceability; they are not approved specifications or an active implementation prerequisite. |
| M3 | Gemini Developer API integration | Adapter and hardened smoke-test source implemented | Model discovery succeeded from the user's Windows environment. First live generation attempt returned HTTP 402 because AI Studio Prepay balance was ₹0.00. No successful live generation has been observed. |
| M4 | PPO executive controller, reward pipeline and real-task training bridge | Synthetic PPO prototype, explicit reward-vector handoff, provenance checks and a gated provider-selectable on-policy trainer implemented | Offline tests pass. Live trainer has not been executed. No real-task checkpoint has been trained; current PPO checkpoint is synthetic-trained only. |
| M5 | Answerability evaluator, benchmark, trajectories and reward-labelled data | Synthetic benchmark executed; 12-task answerability harness, trajectory/outcome sidecars and dataset builder implemented | Live benchmark has not completed. Constructed exact-answer/abstention labels are narrow and do not prove open-domain factuality or uncertainty calibration. |
| M6 | OpenAI/Anthropic adapters and cross-provider comparisons | Optional OpenAI Responses and Anthropic Messages adapters, provider registry, common benchmark runner, matched-report analyzer and exploratory paired-statistics layer implemented | Offline contract and analyzer tests pass. Provider SDK installation/contract checks, live calls and cross-provider experiments have not been performed. |
| M7 | Research analysis and paper preparation | Experiment-preregistration template drafted | Empirical analysis and paper remain not started; they depend on reproducible real-provider evidence. |

## 2. Current architectural additions

### Gateway and trajectory foundation

- The gateway validates policy decision envelopes and outgoing model-call parameters before dispatch.
- Completed requests produce privacy-minimized, schema-versioned `EpisodeTrajectory` records.
- Raw prompts, generated response bodies, evaluator feedback, stop-sequence values and arbitrary policy-metadata values are excluded from the default trajectory.
- The opt-in JSONL sink serializes threads and local processes on Windows/POSIX. Distributed hosts and network filesystems still need a centralized storage service.
- Trajectories are diagnostic/review records, not replay-ready PPO data; behavior log-probabilities, value estimates and action masks are intentionally not persisted.

### Independent outcomes, resource accounting and PPO handoff

- `src/cranium/reward.py` keeps task outcome, resource measurements and reward vectors separate. Unknown tokens/costs are never silently converted to zero.
- `src/cranium/dataset.py` joins trajectory schema-v2 JSONL with independent `OutcomeAssessment` labels and optional provider-cost assessments. It records exclusions, orphan/missing labels and file hashes.
- Repeated response summaries on call and terminal-accept steps are de-duplicated by call ID for token accounting. Conflicting or unidentifiable response records remain unknown.
- `PPOPolicy.finish_episode_from_reward_vector(...)` finishes only the currently open on-policy rollout with an eligible, independent, request-bound reward vector and explicit weights.
- Persisted privacy-minimized trajectories are not replayed as PPO rollouts.

### M4 live-task training bridge

`experiments/m4/train_ppo_live.py` is a deliberately gated experiment. It requires provider/model selection, a local key, an explicit reward profile, task IDs, an explicit worst-case call cap, live-run confirmation and acknowledgement that the dataset is narrow. Task utility is credited only if the gateway actually delivers an independently approved answer/abstention. Infrastructure errors and execution constraints are excluded. Provider-cost scalarization is blocked until exact per-episode billing reconciliation exists. The runner does not overwrite an existing checkpoint or a non-empty output directory, and does not write a candidate checkpoint unless at least one eligible PPO update occurs.

The supplied `configs/reward_profiles/task_only_baseline.json` is an outcome-only reference profile, not a tuned reward function. No final reward coefficients have been selected.

### M5 answerability benchmark

Dataset `cranium-answerability-tasks-v1.1` contains eight answerable exact-key tasks and four intentionally under-specified abstention tasks. The output contract is one JSON object: `{"answer":"..."}` or `{"abstain":true}`. The deterministic evaluator reports exact-answer and abstention metrics separately. This is a narrow constructed pilot, not a broad reasoning/factuality dataset.

Live benchmark reports classify each task outcome as determinate, infrastructure failure, or constraint violation. Quality rates use determinate outcomes as the denominator; infrastructure and constraint counts are reported separately. Provider errors must not be counted as wrong answers.

### M6 provider support and matched analysis

- Gemini, OpenAI Responses API and Anthropic Messages API adapters implement the provider-neutral `ModelAdapter` contract.
- Provider SDK retries are disabled so Cranium owns attempt accounting; timeouts are passed to SDK clients; provider errors are normalized without exposing raw exception bodies.
- OpenAI Responses calls set `store=False`; unsupported non-empty stop sequences are rejected rather than silently ignored.
- Anthropic uses SDK 2.x and Messages API version `2026-10-21`. That API version does not accept sampling parameters such as temperature, top-p or top-k; Cranium omits/rejects them.
- M6 omits explicit sampling parameters for all providers and records that provider-native defaults may differ; this is not a claim of identical sampling distributions.
- `benchmarks/m6/analyze_runs.py` validates dataset hashes, task/strategy coverage and matched run configuration. Paired task-success differences use only tasks with determinate outcomes for both providers; infrastructure failures and constraint violations are shown separately.
- The analyzer now reports paired win/loss/tie counts, exact McNemar p-values, deterministic task-level bootstrap intervals, and Holm-adjusted p-values across provider-pair-by-strategy comparisons. This is exploratory analysis code, not a confirmatory study; the 12-task pilot cannot support a superiority claim, and a power rationale plus broader held-out dataset are still required.
- Cross-provider results do not establish causality or provider superiority; model capability matching and appropriate experimental design remain necessary.

### M7 research planning

`docs/research/v1_experiment_preregistration_template.md` provides a preregistration structure for research question, hypotheses, baselines, splits, outcome/resource metrics, budgets, missing-data rules, statistical analysis and reproducibility. It is a planning artifact, not a completed literature review or paper.

## 2A. Gemini provider-attempt accounting correction (2026-12-02)

The official Google Gen AI Python SDK documents that `generate_content` can automatically continue a response by sending hidden follow-up requests when the model returns `CONTINUATION`. Cranium must count each provider request against its call budget and policy decisions. The Gemini adapter now passes `automatic_continuation=False`, records that choice in response metadata, and requires `google-genai>=2.34.0,<3.0.0` (the version tag used to verify the configuration field). This keeps incomplete responses inside Cranium's control loop instead of allowing SDK-managed requests to bypass its call manager. The adapter contract test asserts the setting. This remains offline contract validation; no SDK-level/live request was executed in the current environment.

## 3. Offline validation results (2026-12-02)

The latest M6 statistical-analysis update was validated in a Linux environment using Python **3.13.5**:

- `python -m pytest -q`: **205 passed**.
- Coverage run: **82.8% line coverage** (1,865 / 2,137 statements/lines reported), **69.0% branch coverage** (476 / 690 branches).
- `python -m compileall -q src tests experiments benchmarks`: passed.
- CLI help/import checks: passed for M6 cross-provider runner, provider smoke test, dataset builder and live PPO trainer. The dataset CLI's runpy warning was removed by making top-level dataset exports lazy.
- M6 matched analyzer: unit tests passed; a synthetic matched-report CLI smoke test produced both JSON and CSV outputs, including small-sample warnings. No real provider reports were used.
- Wheel build: passed with `python -m pip wheel . --no-deps --no-build-isolation`.
- Workflow YAML parsed successfully.
- Ruff: **not run**. Ruff was unavailable in the runtime, and package-index DNS resolution prevented installation. The updated GitHub Actions workflow will run Ruff once the source is published and CI can install development extras.
- Optional provider SDKs (`google-genai`, `openai`, `anthropic`) were not installed in this validation runtime. Adapter tests used injected fake clients; SDK-level and live-provider compatibility remain unverified.
- `pip check` reported an unrelated environment conflict: installed `moviepy 2.2.1` requires `pillow<12`, while the shared validation environment has `pillow 12.3.0`. Pillow is not a Project Cranium dependency.

The first expanded-build run found four failures. They were corrected as follows: the dataset fixture now represents both provider attempts as two explicit `CALL_MODEL` dispatches; a single successful dispatch is correctly recorded as one provider attempt (not two); the dataset overwrite error text matches the public assertion; and the M6 test verifies the intended lazy-factory behavior rather than expecting a class object. A further CLI warning was removed by lazy-loading the public dataset exports. The final corrected suite passed 200/200.

The user's last Windows run (148/148) applies to the previous M5 answerability snapshot, not the latest 230-test build. **The 205-test build still needs Windows validation** using the local Windows environment or the GitHub Actions matrix after publication. `.github/workflows/manual-validation.yml` is configured for push, pull-request, and manual validation on Ubuntu/Windows with an 80% coverage gate, compilation, Ruff, and wheel build. It has not yet been triggered on GitHub because the expanded source has not been published. The `dev` extra now includes `pytest-cov>=6.0.0`.

## 4. Real-provider status

- Gemini model listing succeeded using the user's local Project Agentina API key.
- The first generation attempt with `gemini-3.5-flash-lite` returned HTTP 402. AI Studio Billing showed Prepay was required and the Prepay AI Studio transaction page showed no transactions; no successful generation response has been received.
- The ₹1,000 Google Cloud Postpay payment/credit was deliberately set aside by the user; this project work does not attempt to move, spend or refund it.
- No OpenAI or Anthropic credentials/live requests have been used.
- No M5 live benchmark, live PPO training, or M6 generalization run has been completed.

## 5. Recorded synthetic result

The existing M4/M5 synthetic experiment trained PPO for 1,200 episodes and evaluated 500 held-out episodes at each synthetic success-probability condition (0.15, 0.35 and 0.65). PPO matched the rule-based controller on success rate, average calls and terminal reward in all three recorded conditions. It did not demonstrate an improvement and incurred additional local policy-inference overhead. This is not evidence of real-provider effectiveness.

## 6. Remaining work

1. Run the latest 230-test build on Windows and under GitHub Actions on Windows/Ubuntu; Linux offline tests/compile have passed. Complete Ruff and optional-dependency SDK checks when package access is available.
2. Complete one real Gemini generation smoke test after the user has a usable AI Studio Prepay balance; verify actual response, token metadata, latency, timeout and adapter cleanup.
3. Run the capped M5 live benchmark and inspect trajectories, independent labels, determinate-outcome coverage, infrastructure/constraint exclusions and resource use.
4. Expand and independently review the answerability dataset before confirmatory claims; the current 12 tasks are a pilot only.
5. Validate the new reward dataset builder and live PPO bridge. Choose no new reward weights until measured quality/resource trade-offs justify them.
6. Run provider contract smoke tests for OpenAI and Anthropic, then matched M6 pilots with exact model identifiers and explicit protocol metadata. Pairwise quality differences use only common determinate tasks; failures/exclusions remain separate.
7. Evaluate real-task PPO against direct and rule-based baselines on held-out task IDs; do not assume PPO is useful because training succeeds.
8. Run the M6 analyzer on real matched provider runs, review its exploratory paired tests/intervals, establish a sample-size/power rationale, and obtain held-out replication before any confirmatory claim.
9. Complete cross-provider generalization (M6) and research paper preparation (M7) only when the data supports it.
10. Finalize release documentation, CI, security review, package/reproducibility manifests and publish reviewed source changes to GitHub.

## 7. Publication boundary

The later M3-M7 additions and the latest validation fixes remain in the working-copy archive; they have not been pushed to GitHub. The connected GitHub integration reports repository push permission at the repository metadata level, but branch creation was rejected with HTTP 403 `Resource not accessible by integration`. GitHub `main` remains at `4df3c122430e14933e762097f4e51efd01672489`; no feature branch or PR was created. Never commit API keys, local environment files, payment data, raw unreviewed responses, caches, virtual environments or machine-specific output directories. The synthetic PPO checkpoint remains an experimental artifact, not a real-task model.

## 3A. External task-dataset provenance update (2026-12-02)

The M5 benchmark, M6 cross-provider runner and M4 live PPO trainer now accept `--task-file`. Every dataset file must declare a versioned `dataset_id`; task records are validated for unique IDs and answer/abstention gold-label consistency. The repository includes `benchmarks/m5/task_dataset.schema.json` as the authoring schema. CLI reports record the exact source-file SHA-256, dataset ID and filename. M4 training records also retain the full dataset task count and selected training task IDs. Programmatic M5/M6 callers without an explicit source dataset are labelled `cranium-programmatic-task-set-v1` instead of being incorrectly attributed to the built-in dataset. The evaluator implementation version is now independent of the dataset version.

This closes a provenance/portability gap; it does not expand or independently validate the task set. The built-in dataset remains 12 constructed tasks, no train/validation/test partition is approved, and no new live runs were executed.

Latest offline validation after this change: **210 tests passed**, **82.81% line coverage**, **69.0% branch coverage**; compileall, four CLI help/import checks, TOML parsing, JSON Schema validation of the built-in dataset and wheel build passed. Ruff was not available. Windows, CI-hosted optional SDK installation, and all live-provider checks remain pending.


## Train/validation/test split infrastructure (2026-12-02)

Implemented deterministic split manifests bound to exact dataset bytes, stratification by expected outcome, optional leakage-group isolation, pairwise task-ID disjointness checks, manifest-content SHA-256 verification, and split provenance in M4/M5/M6 runner outputs. M4 manifest-based training accepts only the train partition. The existing 12-task constructed dataset can be split for pipeline verification, but its 7/3/2 train/validation/test allocation is exploratory only and explicitly barred from confirmatory claims. No new labels were authored, no independent annotation review was performed, and no live model or PPO training experiment was run.


### SQuAD 2.0 ingestion groundwork (2026-12-02)

An offline importer is implemented for SQuAD 2.0, which provides both answerable and
unanswerable passage-grounded QA examples. The importer records exact local source SHA-256,
source split, CC BY-SA 4.0 attribution/license, conversion changes, and deterministic
class-balanced sampling; it retains all answer spans and assigns article-level leakage
groups. M5 evaluation now reports SQuAD-style normalized exact match and token F1, with
task success still restricted to exact match or correct abstention. M4/M5/M6 run records
carry source provenance. The actual corpus has not been downloaded or generated in this
runtime, so no external examples have yet been added to the repository or evaluated.
This is implementation support, not evidence of improved Cranium effectiveness.


### Latest integrated snapshot verification (2026-12-02)

The latest working-copy snapshot, including the SQuAD 2.0 importer and answer-span validation, was re-run on Linux/Python 3.13.5:

- Full suite: **230 passed**, 0 failed.
- Coverage: **82.81% line**, **69.0% branch**; the configured 80% line-coverage gate passed.
- Latest source files remain implementation-first. Windows and GitHub Actions validation, Ruff, optional SDK installation and live-provider experiments remain pending.
- The SQuAD importer was tested with a synthetic SQuAD-shaped fixture only. The real SQuAD 2.0 corpus has not been downloaded or converted, and no SQuAD examples are included.
- No real-task PPO checkpoint, live M5/M6 results or empirical evidence of Cranium superiority exists.

Publication boundary: the GitHub-connected integration still rejects branch creation with HTTP 403. The only public branch found is `main`; this working-copy snapshot remains unpublished.
