# M5/M4/M6 task split manifests

**Status:** Implemented offline split infrastructure; the legacy 12-task split is exploratory only.

## Purpose

A single dataset file can now be partitioned into disjoint `train`, `validation`, and `test` task sets. The split manifest is bound to the exact source dataset bytes by SHA-256, has its own content hash, records task IDs and class/category counts, and is validated before an M4, M5, or M6 runner consumes a split.

This prevents accidental source-file substitution, duplicate task IDs across partitions, and accidental use of a different manifest after an experiment has been configured.

## Generate a split manifest

From the repository root:

```bash
python -m benchmarks.m5.split_dataset \
  --task-file benchmarks/m5/live_tasks.json \
  --output-dir benchmarks/m5/splits/legacy-pilot \
  --seed 20261202 \
  --train-ratio 0.6 \
  --validation-ratio 0.2 \
  --test-ratio 0.2
```

The output directory must be empty. The command writes:

- `split_manifest.json` — the source-bound, content-hashed split record;
- `train_task_ids.txt`;
- `validation_task_ids.txt`;
- `test_task_ids.txt`.

Split assignment uses seed-derived SHA-256 ordering and is deterministic across platforms for the same dataset bytes, algorithm version, seed, and ratios. By default tasks are stratified by the fixed `expected_outcome` label.

## Leakage groups

Datasets may optionally include a `leakage_group` string on every task. Tasks sharing a group are kept in one partition. Use this for paraphrases, variants, multiple questions derived from the same source record, or tasks generated from a common template when those relationships could leak information across partitions.

Example:

```json
{
  "task_id": "invoice_due_date_01",
  "category": "answerability",
  "expected_outcome": "abstain",
  "prompt": "...",
  "gold_answer": null,
  "leakage_group": "invoice-record-family-01"
}
```

Either every task must supply a non-empty `leakage_group` or none may supply it. If a class has fewer than three independent groups, group-aware three-way splitting fails closed rather than putting the same group in more than one partition. The group-aware allocator uses a seed-derived constrained search and verifies class coverage in every split.

If no `leakage_group` is supplied, the tool only guarantees task-ID disjointness. The manifest warns that semantic/template independence still needs human review.

## Use a split

M4 live PPO training is constrained to the train partition when a manifest is used:

```bash
python -m experiments.m4.train_ppo_live \
  --provider gemini --model YOUR_MODEL_ID \
  --task-file benchmarks/m5/live_tasks.json \
  --split-manifest benchmarks/m5/splits/legacy-pilot/split_manifest.json \
  --split train \
  --max-total-calls YOUR_APPROVED_CAP \
  --reward-profile path/to/reviewed_reward_profile.json \
  --confirm-live-run --acknowledge-narrow-task-set
```

M5 and M6 can use validation or test partitions using the same `--task-file`, `--split-manifest`, and `--split` arguments. Do not pass `--task-ids` at the same time as a split manifest. Each generated run record stores the split ID, split name, manifest SHA-256, source dataset SHA-256, and selected task IDs.

A manifest is accepted only if its content hash is valid, the selected task file has the same dataset ID and exact source SHA-256, its partitions are pairwise disjoint, and every source task appears exactly once. Group-aware manifests are additionally checked for group isolation.

## Legacy pilot result and limitations

The checked-in `benchmarks/m5/live_tasks.json` has only 12 constructed tasks. The generated 60/20/20 exploratory split contains 7 train, 3 validation, and 2 test tasks. Every split contains both answer and abstain labels, but this is far too small for a meaningful held-out performance estimate, PPO generalization claim, model ranking, or confirmatory research result.

The split manifest deliberately sets `exploratory_only=true` and `confirmatory_use_permitted=false`. The task labels are not independently adjudicated by this split tool. Do not treat the 2-task test partition as a final benchmark. Before research use, expand the dataset, annotate task-family leakage groups, independently review labels, freeze the protocol, and justify sample size/power using the intended primary outcome.

No provider calls or training are performed by the split-generation command.


## SQuAD 2.0 group-aware input preparation

For a first externally sourced answerability corpus, use the offline SQuAD 2.0 importer
documented in `benchmarks/m5/datasets/README.md`. The generated tasks retain all source
answer spans and group by source article title. Use those `leakage_group` values in the
frozen split manifest; this prevents questions from the same article appearing across
training, validation and test partitions. The importer balances the selected answer and
abstention classes, so report this sampling design and do not interpret its class
proportions as naturally occurring prevalence.
