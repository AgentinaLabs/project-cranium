# M6 — Matched Cross-Provider Report Analysis

**Implementation status:** The report analyzer and exploratory paired-statistics layer are implemented. Unit tests and an end-to-end CLI smoke run using synthetic matched reports pass. No real provider report has been analyzed yet.

`benchmarks/m6/analyze_runs.py` consumes completed M5/M6 `report.json` files; it does not contact providers. It requires at least two different provider IDs and rejects reports unless they share:

- task dataset ID and exact task-dataset SHA-256;
- exact task ID set;
- exact benchmark strategy set;
- per-task call cap, cumulative token budget, per-call timeout, maximum output tokens, sampling-parameter mode/value, M6 protocol version, and overall request cap;
- strategy-order seed and the per-task strategy execution order;
- complete one-row-per-task-per-strategy result coverage.

It emits a JSON comparison and a CSV of task-paired outcome differences for each strategy and provider pair. Every row must include a `task_outcome_class`: `determinate`, `infrastructure_failure`, or `constraint_violation`. The paired quality difference uses only tasks that are determinate for both providers; excluded counts for infrastructure failures and constraint violations are retained separately. This prevents a provider outage or local execution-budget violation from being treated as a wrong answer. The report also labels the comparison exploratory and warns whenever fewer than 30 matched determinate tasks are available.

For each provider-pair-by-strategy comparison, the analyzer now also reports paired win/loss/tie counts, the mean paired task-success difference, a two-sided exact McNemar p-value, a 95% task-level percentile-bootstrap interval (10,000 resamples), and a Holm-adjusted p-value across all comparisons in the analysis. The bootstrap resamples tasks as paired units and uses a deterministic seed derived from the strategy, providers and matched task IDs. Results include the method metadata and small-sample warnings. The report labels these statistics **exploratory**, not confirmatory.

Example (after at least two provider runs have completed):

```powershell
python -m benchmarks.m6.analyze_runs `
  --reports benchmarks/m6/gemini/<run>/report.json `
            benchmarks/m6/openai/<run>/report.json `
            benchmarks/m6/anthropic/<run>/report.json `
  --output-dir benchmarks/m6/comparisons/first_matched_pilot
```

M6 omits sampling parameters for all providers to avoid unsupported fields in the current Anthropic API. Provider-native defaults may differ, and the report records this limitation. A matched report also requires the same task dataset hash, strategy order, seed and execution budgets; it does not claim that model capabilities are identical. The analyzer does **not** establish that the selected models are capability-matched or support a causal claim. Exact McNemar tests assume independent task units; related tasks or category-level clustering can violate that assumption. The current 12-task constructed set is far too small for a confirmatory superiority claim or a general LLM benchmark, regardless of the reported intervals or p-values. A sample-size/power rationale, broader independently reviewed tasks, frozen protocols and held-out replication are still required. Provider-specific price schedules and cached-token rates still require separate reconciliation.


For split-aware runs, retain the `split_provenance` block in each report and verify matching manifest SHA-256 and task IDs before pairing provider outputs. A report without split provenance should not be silently joined to a split-manifest experiment.
