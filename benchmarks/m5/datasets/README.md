# M5 external answerability datasets

This folder contains dataset acquisition/conversion documentation. Raw downloaded
corpora and generated large task files are intentionally ignored by Git; they must
be retained locally and identified by SHA-256 in each dataset's provenance block.

## SQuAD 2.0 adapter

Cranium now includes `benchmarks.m5.import_squad_v2`, an offline converter for the
official Stanford SQuAD 2.0 JSON files. SQuAD 2.0 is a useful first external source
because it includes both answerable questions and adversarially written questions
that cannot be answered from the provided passage. This supports passage-grounded
answerability/abstention evaluation, not open-domain knowledge or general factuality.

### Obtain the source files

Download one of the two official Stanford files to a local, untracked directory:

- Train: <https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v2.0.json>
- Validation: <https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json>
- Dataset home: <https://rajpurkar.github.io/SQuAD-explorer/>

The source is distributed under **CC BY-SA 4.0**. Read `SQUAD2_ATTRIBUTION.md`
before redistributing converted data. Do not put raw source files or API credentials
in the repository.

### Convert a deterministic balanced subset

From the repository root:

```powershell
New-Item -ItemType Directory -Force .\benchmarks\m5\datasets\raw | Out-Null
Invoke-WebRequest `
  -Uri "https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v2.0.json" `
  -OutFile ".\benchmarks\m5\datasets\raw\train-v2.0.json"

python -m benchmarks.m5.import_squad_v2 `
  --input .\benchmarks\m5\datasets\raw\train-v2.0.json `
  --source-split train `
  --dataset-id cranium-squad2-train-v1 `
  --max-per-class 600 `
  --seed 20261202 `
  --output .\benchmarks\m5\datasets\generated\squad2-train-v1.json
```

`--max-per-class 600` selects up to 600 answerable and 600 unanswerable questions.
Use `--max-per-class 0` to include every source example. The selection is deterministic
and class-balanced, not prevalence-preserving. Each task retains all distinct gold
answer spans and receives an article-level `leakage_group` so questions from the same
Wikipedia article remain in one partition. Task IDs and article groups include a short
hash suffix to avoid collisions caused by slug normalization.

Then create the frozen train/validation/test manifest:

```powershell
python -m benchmarks.m5.split_dataset `
  --task-file .\benchmarks\m5\datasets\generated\squad2-train-v1.json `
  --output-dir .\benchmarks\m5\datasets\generated\squad2-train-v1-splits `
  --seed 20261202 `
  --train-ratio 0.6 `
  --validation-ratio 0.2 `
  --test-ratio 0.2
```

The splitter rejects insufficient independent article groups or missing outcome
classes. Review the manifest's group counts and warnings before using any partition.
The generated manifest remains exploratory until the task sample, labels, article
independence and protocol have been reviewed and frozen. Do not change source labels
or tasks after producing runs; create a new dataset ID and manifest instead.

### Evaluation semantics

The task schema supports `gold_answers`, preserving all distinct reference spans.
M5 uses SQuAD-style normalization (lowercase, punctuation/article removal), normalized
exact match, and maximum token F1 over reference spans. Task success and controller
acceptance still require exact match (or a correctly labelled abstention); F1 is a
separate partial-overlap metric and does not silently turn a wrong answer into success.
The evaluation report identifies evaluator version `cranium-answerability-evaluator-v1.1`.

### Important limits

- SQuAD 2.0 evaluates answerability relative to a supplied passage, not whether an
  LLM knows an answer from its general parametric knowledge.
- Its data distribution and Wikipedia passage style do not represent all Cranium use
  cases or production sectors.
- A class-balanced sample changes the source answerable/unanswerable prevalence.
- Multiple questions from a common article are grouped together, but this does not
  prove that semantically equivalent questions cannot occur across articles.
- SQuAD answer spans are annotator references; token F1 and exact match are not a
  complete semantic correctness measure.
- A small subset is an integration dataset only. Use an independently reviewed,
  sufficiently large, frozen test set for confirmatory comparisons.

The Stanford site publishes the training and development (dev) files and does not
release the official SQuAD 2.0 test labels publicly. The importer calls the public dev
file `validation`; any subsequent Cranium split called `test` is an internal article-held-
out partition, **not** Stanford's hidden official test set.
