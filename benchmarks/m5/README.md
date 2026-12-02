# M5 — Benchmarking

M5 has two distinct stages. Keep their claims separate.

## Synthetic controller benchmark

Run:

```bash
pip install -e '.[dev,rl]'
python -m benchmarks.m5.runner --episodes 500
```

This evaluates controller mechanics against a seeded Bernoulli simulator with a simulator-only oracle. Its results do not measure LLM semantic quality or real provider cost. The executed synthetic results are in `RESULTS.md` and `results/`.

## Live Gemini provider benchmark

The opt-in live benchmark compares:

- Direct one-shot provider invocation.
- A conventional application retry loop with feedback.
- Cranium's existing rule-based policy.
- The experimental PPO policy trained in the synthetic environment.

The task set is `live_tasks.json` (dataset `cranium-answerability-tasks-v1.1`): eight answerable tasks with fixed exact-answer keys and four deliberately under-specified tasks whose expected outcome is abstention. The output contract is either `{"answer":"..."}` or `{"abstain":true}`. The evaluator reports exact-answer accuracy separately from correct and incorrect abstentions. This is an auditable answerability smoke test, not an open-domain factuality or calibration benchmark.

The initial default run selects three tasks, including one abstention case, and has a worst-case request count of 30. The CLI requires both explicit live-run confirmation and a request cap before it will make provider calls.

Read `docs/engineering/m5_live_provider_benchmark.md` before running:

```powershell
pip install -e ".[dev,gemini,rl]"
python -m benchmarks.m5.live_runner --confirm-live-run --max-total-calls 30
```

Set `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) and `CRANIUM_GEMINI_MODEL` in the local environment. Never commit or share the API key. The harness does not save raw responses unless `--save-responses` is selected.

The live task set is an initial smoke benchmark only. It is not sufficient for a broad LLM superiority claim. Abstention labels apply only to the constructed under-specified examples and do not establish open-domain uncertainty calibration. The PPO arm is out of distribution because its current checkpoint was trained in a synthetic environment.


## Custom versioned task datasets

M5, M6 and the live M4 PPO trainer accept `--task-file <path>`. Custom dataset JSON must declare a unique `dataset_id`; task IDs must be unique; each task must declare `expected_outcome` as `answer` or `abstain`; and gold answers must be a non-empty string for answer tasks or `null` for abstention tasks. See `task_dataset.schema.json`.

The runners record the dataset ID and SHA-256 of the exact source file bytes. M6's matched analyzer uses both fields to prevent comparisons across different dataset versions. Do not edit a dataset after a run and reuse its old dataset ID. Create a new versioned ID for every label or prompt change. Dataset-file support is infrastructure only: task labels and split assignments still require review. The built-in 12-task set remains a narrow engineering pilot.

Example for one task and two strategies (worst-case two adapter attempts):

```powershell
python -m benchmarks.m5.live_runner `
  --task-file benchmarks/m5/custom_tasks_v2.json `
  --task-ids arithmetic_001 `
  --strategies direct_single_call,cranium_rule `
  --max-calls-per-task 1 `
  --max-total-calls 2 `
  --confirm-live-run
```

## Reproducible train/validation/test partitions

Generate a source-hash-bound split manifest without making provider calls:

```bash
python -m benchmarks.m5.split_dataset \
  --task-file benchmarks/m5/live_tasks.json \
  --output-dir benchmarks/m5/splits/legacy-pilot \
  --seed 20261202
```

The generated manifest freezes disjoint task-ID assignments and is required alongside `--split train`, `--split validation`, or `--split test` to select a partition in M4/M5/M6. Do not combine split-manifest selection with `--task-ids`. M4 manifest-based live training accepts only `train`; validation and test remain held out. Each run stores the split-manifest SHA-256 and source-dataset SHA-256.

Datasets can use optional `leakage_group` annotations to keep paraphrases, sibling tasks, common source records or shared templates in one partition. If those annotations are absent, only task-ID disjointness is guaranteed and the manifest records a warning. The included 12-task split is strictly exploratory (7 train, 3 validation, 2 test) and must not be used for confirmatory claims. See `docs/engineering/m5_train_validation_test_splits.md` before designing an expanded dataset.


## External SQuAD 2.0 answerability corpus

M5 includes an offline importer for the Stanford SQuAD 2.0 corpus. See
[`datasets/README.md`](datasets/README.md) for source acquisition, conversion,
article-grouped train/validation/test splitting, and license/attribution requirements.
The importer retains multiple accepted answer spans and source-file SHA-256 provenance.
The evaluator reports normalized exact match and token F1; task success still requires
exact match or a correctly labelled abstention. The generated SQuAD-derived dataset is
not checked into this repository; raw source files and generated corpora are ignored by Git.
