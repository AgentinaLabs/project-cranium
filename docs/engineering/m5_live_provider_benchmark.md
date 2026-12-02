# M5 — Live Provider Benchmark Harness

**Implementation status:** The answerability evaluator and live-run harness were covered by the preceding 148-test snapshot. The current implementation-first build adds outcome-class reporting, trajectory/outcome sidecars and cross-provider reuse; those additions have not yet been tested or executed. **No live provider benchmark has completed.**

## Objective

Compare four ways of using the same Gemini model on a small, auditable objective-answer task set:

1. `direct_single_call`: one direct provider call.
2. `conventional_retry`: a conventional application retry loop that appends a short failure reminder and the prior answer.
3. `cranium_rule`: the existing `ProvisionalBaselinePolicy` behind the Cranium Gateway. It repeats the original prompt after evaluator failure.
4. `ppo`: the M4 PPO policy behind the Gateway. Its checkpoint was trained in the synthetic environment, so live behavior is exploratory and out of distribution.

All strategies use the same model identifier, temperature (0.0), maximum output tokens, evaluator and selected tasks. The generation prompt is identical on the first attempt. Retry prompts differ by design: the conventional wrapper supplies feedback; the current Cranium baseline does not yet revise prompts.

## Task set and evaluator

`benchmarks/m5/live_tasks.json` (dataset `cranium-answerability-tasks-v1.1`) contains 12 short tasks: eight answerable arithmetic, structured-extraction, classification and transformation tasks with fixed gold strings, plus four deliberately under-specified tasks with an expected abstention label.

The output contract is exactly one of:

```json
{"answer":"your answer as a string"}
```

or

```json
{"abstain":true}
```

The evaluator accepts a correct exact answer for answerable tasks and the explicit abstention object for under-specified tasks. It separately reports exact-answer rate, correct abstentions, incorrect abstentions, answers supplied for unanswerable tasks and invalid output schemas. This avoids a model-as-judge dependency and keeps scoring auditable. The labels are fixed in the dataset before evaluation. This is a narrow, constructed answerability check, not a comprehensive evaluation of language understanding, explanation quality, factuality or open-domain uncertainty calibration. Exact matching can reject semantically equivalent answers.

## Resource and safety controls

- Live calls are disabled unless `--confirm-live-run` is supplied.
- `--max-total-calls` is required. The CLI calculates the worst-case request count before the first provider call and refuses to run if the cap is too small.
- Default selection is three tasks and four strategies, with at most three calls per task: worst-case 30 adapter requests.
- Output tokens and per-call timeouts are bounded.
- Cranium and conventional retry arms stop further retries when token usage is unknown or the cumulative token reservation cannot be verified.
- API credentials are read from `GEMINI_API_KEY` or `GOOGLE_API_KEY`; do not pass credentials as CLI arguments, save them in the repository, or share them in chat.
- Raw response text is not saved unless `--save-responses` is explicitly supplied. The default report stores hashes and evaluation metadata.
- Costs are left unset unless both input and output prices per million tokens are explicitly supplied. If provider usage is unknown, the task's cost estimate is null.

The request cap counts calls attempted by the adapter layer, including calls that fail at the provider/transport boundary. It is not a guaranteed monetary spending cap.

## Run locally

Install optional dependencies:

```powershell
pip install -e ".[dev,gemini,rl]"
```

Set credentials securely in the current PowerShell session (the secure prompt avoids putting the key in the command history):

```powershell
$secure = Read-Host "Gemini API key" -AsSecureString
$bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
try { $env:GEMINI_API_KEY = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($bstr) }
finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr) }
$env:CRANIUM_GEMINI_MODEL = "<your-enabled-Gemini-model-id>"
```

The initial small run is explicitly capped at 30 adapter requests:

```powershell
python -m benchmarks.m5.live_runner --confirm-live-run --max-total-calls 30
```

The default three tasks are `math_mul_01`, `extract_missing_email_01`, and `sort_numbers_01`, deliberately mixing two answerable cases with one abstention case. To run a smaller/cheaper experiment, choose fewer strategies or tasks and lower the call maximum. For example, one task, direct versus Cranium rule, two calls maximum:

```powershell
python -m benchmarks.m5.live_runner `
  --confirm-live-run `
  --task-ids math_mul_01 `
  --strategies direct_single_call,cranium_rule `
  --max-calls-per-task 2 `
  --max-total-calls 3
```

`--model` can be supplied directly instead of `CRANIUM_GEMINI_MODEL`. Do not assume a model alias remains available; use a model ID enabled for the account.

## Outputs

Each run writes:

- `report.json`: configuration, dataset hash, strategy summaries, task-level results, attempts, response hashes and limitations.
- `results.csv`: compact task-by-strategy result rows.
- `trajectories.jsonl`: privacy-minimized schema-v2 `EpisodeTrajectory` records for the `cranium_rule` and `ppo` arms only.
- `outcomes.jsonl`: separate task-level `OutcomeAssessment` labels from the fixed, policy-independent answerability key. Provider/runtime errors remain infrastructure failures with no task utility.
- `provider_costs.jsonl`: written only when the run is given both input/output token prices and a versioned `--price-schedule-id`. These are labelled estimates, not billing-reconciled exact charges. Unknown token usage produces no cost estimate.

Each task row is classified as `determinate`, `infrastructure_failure`, or `constraint_violation`. Task-quality rates use determinate outcomes as the denominator; provider/auth/billing/runtime errors and configured budget/deadline violations are reported separately and are not scored as wrong answers. An experiment that completes after any infrastructure failure must retain the attempt/resource record. Reported measures include overall expected-outcome success with Wilson 95% intervals, exact-answer rate on answerable tasks, abstention precision/recall on explicitly labelled abstention cases, incorrect answers, unnecessary abstentions, answers given on unanswerable tasks, invalid output counts, requests attempted, successful responses, known prompt/completion token counts, unknown usage counts, model latency, end-to-end wall latency, and optional price estimates.

## Interpretation limits

- A three-task run is a smoke test, not enough to support a statistical superiority claim.
- Infrastructure failures and constraint violations are excluded from the task-quality denominator and must be shown in the coverage counts; do not interpret a low outcome-coverage rate as a low model-quality score.
- The exact-answer plus abstention evaluator is deliberately narrow and cannot substantiate broad LLM quality claims or open-domain uncertainty calibration.
- A real Gemini run is still one provider/model. Cross-provider generalization requires separate adapters and matched conditions.
- PPO was trained in a synthetic environment. Live-provider PPO behavior must be treated as exploratory; if it performs poorly, that is evidence of a sim-to-real gap, not a reason to hide the result.
- Direct one-shot, conventional retry, rule-based Cranium and PPO have different control capabilities by design. Compare task success together with all request, token, cost and latency costs.
- Provider model version is recorded per response where available. Report the exact model identifier and observed version when presenting results.

## Reward-labelled dataset preparation

After a live run produces `trajectories.jsonl` and `outcomes.jsonl`, build an audited dataset with:

```powershell
python -m cranium.dataset `
  --trajectories <run-folder>\trajectories.jsonl `
  --outcomes <run-folder>\outcomes.jsonl `
  --output-dir artifacts\datasets\m5-live-reward-labelled
```

If the run produced `provider_costs.jsonl`, also pass `--provider-costs <run-folder>\provider_costs.jsonl`. The builder joins by trajectory ID, checks request-ID consistency, records SHA-256 hashes and exclusion reasons, and leaves unknown token/cost measurements unknown. The result is an audit/analysis dataset; it is not an offline PPO replay buffer. PPO still needs the matching live on-policy rollout in memory and a separately approved `RewardWeights` profile.

## Versioned external task datasets

The M5 runner accepts `--task-file <path>` so an expanded, independently reviewed dataset can be evaluated without replacing the original 12-task pilot. The same option is supported by the M6 cross-provider runner and the M4 live PPO training bridge. Dataset files must declare a unique, non-empty `dataset_id`; see `benchmarks/m5/task_dataset.schema.json` for the authoring schema. Task IDs must be unique within the file, and every task must have an explicit `expected_outcome` and consistent gold answer (`string` for `answer`, `null` for `abstain`).

Examples:

```powershell
python -m benchmarks.m5.live_runner `
  --task-file benchmarks/m5/custom_tasks_v2.json `
  --task-ids arithmetic_001 `
  --strategies direct_single_call,cranium_rule `
  --max-calls-per-task 1 `
  --max-total-calls 2 `
  --confirm-live-run
```

```powershell
python -m benchmarks.m6.cross_provider_runner `
  --provider openai `
  --model <exact-model-id> `
  --task-file benchmarks/m5/custom_tasks_v2.json `
  --task-ids arithmetic_001 `
  --strategies direct_single_call,cranium_rule `
  --max-calls-per-task 1 `
  --max-total-calls 2 `
  --confirm-live-run
```

```powershell
# First generate a reviewed train/validation/test manifest for the expanded dataset.
python -m benchmarks.m5.split_dataset `
  --task-file benchmarks/m5/custom_tasks_v2.json `
  --output-dir benchmarks/m5/splits/custom_tasks_v2 `
  --seed 20261202

python -m experiments.m4.train_ppo_live `
  --provider gemini `
  --model <exact-model-id> `
  --task-file benchmarks/m5/custom_tasks_v2.json `
  --split-manifest benchmarks/m5/splits/custom_tasks_v2/split_manifest.json `
  --split train `
  --max-total-calls <approved-worst-case-cap> `
  --reward-profile configs/reward_profiles/task_only_baseline.json `
  --confirm-live-run `
  --acknowledge-narrow-task-set
```

For CLI runs, reports store the SHA-256 of the exact dataset file bytes, its dataset ID and filename. Split-aware runs also store the split-manifest hash, partition name and selected task IDs; the M6 analyzer rejects reports from different split manifests or mixed split/non-split selections. This makes dataset edits detectable and ensures M6 rejects reports from different dataset versions. Programmatic callers that supply tasks directly receive a deterministic hash of the normalized task records unless they provide the source-file hash explicitly. The original built-in dataset remains unchanged and is still only a narrow engineering pilot; external dataset support does not itself validate new task labels or make a benchmark confirmatory. Keep train, validation and final-test tasks disjoint when preparing an expanded dataset.


## External SQuAD 2.0 dataset support

The task loader accepts optional `gold_answers` (multiple reference answer spans) and
optional top-level `provenance` metadata. The built-in `AnswerabilityEvaluator` uses
SQuAD-style normalized exact match and maximum token F1 across accepted references.
Correct task success still requires normalized exact match; F1 is separately reported
as a partial-overlap metric. Abstention scoring remains based on the independent
`expected_outcome` label.

Use the offline importer and source/license instructions in
`benchmarks/m5/datasets/README.md`. Its article-level `leakage_group` values should be
retained when generating split manifests. The converter does not download data, and it
does not authorize redistribution outside the source license. M4, M5 and M6 reports carry
the dataset provenance object when present.
