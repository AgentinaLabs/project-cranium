# Project Cranium V1 — Release Completion Checklist

This checklist defines a practical V1 release gate. The presence of source files, a passing unit-test suite, or a successful provider smoke request alone does not constitute V1 completion.

## A. Source and architecture

- [ ] Core gateway is the only model-execution entry point for managed calls.
- [ ] Policy decision and outgoing request validation are reviewed.
- [ ] Gemini, OpenAI and Anthropic adapters implement the same `ModelAdapter` contract.
- [ ] Credential handling, provider retry ownership, timeout semantics and SDK cleanup are reviewed.
- [ ] Trajectory schema and process-safe local persistence are documented; production storage decision is recorded.
- [ ] Outcome, cost and reward records are provenance-bound and unknown values remain unknown.
- [x] M5/M6/M4 CLI task-file inputs record versioned dataset IDs and exact source-file SHA-256 provenance.
- [ ] Real-task PPO uses current on-policy rollouts; historical privacy-minimized trajectories are not replayed as PPO experience.
- [ ] Every live experiment has a preregistered protocol, call cap, separate output directory and safe artifact policy.

## B. Software verification

- [ ] Full suite passes on Windows and Linux from the same source commit.
- [ ] Ruff passes.
- [ ] Python compilation/import checks pass.
- [ ] Optional dependency combinations are checked: core-only, Gemini, OpenAI, Anthropic, all providers, and RL.
- [ ] Failure paths are covered: credentials absent, HTTP/auth/billing errors, timeouts, partial/unknown usage, invalid policy actions, budget exhaustion and persistence failures.
- [ ] Coverage is measured and reviewed; line/branch coverage is not inferred from test count.
- [ ] Manual GitHub Actions validation workflow passes on Windows and Ubuntu.

## C. Provider integration

- [ ] One bounded, exact-sentinel smoke test passes for each provider to be included in V1.
- [ ] Returned model ID/version, finish reason, usage metadata, timeout handling and cleanup are recorded.
- [ ] Provider billing/usage records are reviewed; estimated token-price calculations are not called reconciled costs.
- [ ] Timed-out provider generation cancellation and billing uncertainty are explicitly recorded.

## D. Experimental validation

- [ ] Answerability task labels are independently reviewed; dataset version and SHA-256 are frozen.
- [ ] Task categories and answerable/unanswerable coverage are sufficiently broad for the intended claim.
- [ ] Direct, conventional-retry, rule-based Cranium and PPO strategies use a documented matched protocol.
- [ ] Training, validation and final test task IDs are disjoint and bound to a frozen source-dataset/split-manifest SHA-256.
- [ ] Related tasks, paraphrases and common-source variants have leakage-group annotations; group isolation is verified.
- [ ] Expanded benchmark labels are independently reviewed; the checked-in 12-task split remains exploratory only.
- [ ] Reward profile and normalization budgets are justified and frozen before confirmatory runs.
- [ ] Independent task success, false abstentions, answer-on-unanswerable errors, invalid outputs and evaluator exclusions are reported separately.
- [ ] Call attempts, tokens, latency and reconciled cost are reported separately from task quality.
- [ ] Statistical analysis, sample-size/power rationale and uncertainty intervals are documented. (Exploratory M6 code now emits exact paired tests, bootstrap intervals and Holm adjustment; an adequate powered protocol and real held-out results remain outstanding.)
- [ ] PPO is retained only if it demonstrates reproducible benefit over the rule-based baseline on held-out tasks; otherwise report the negative result.
- [ ] Cross-provider comparisons account for model capability and provider-default generation differences.

## E. Publication and release

- [ ] GitHub source reflects the exact validated release commit.
- [ ] No API keys, local `.env`, payment details, raw sensitive responses, caches or virtual environments are committed.
- [ ] README, architecture, security, operating instructions, benchmark protocol and limitations are current.
- [ ] Candidate PPO checkpoint is labelled with training dataset, provider/model, reward profile, seed and evaluation report.
- [ ] Release notes separate implementation status, software verification, provider integration and research evidence.
- [ ] Resume/application claims match the evidence actually obtained; do not claim superiority without supporting results.

V1 is release-ready only when the applicable gates above are completed and the final claims are consistent with the observed evidence. Unavailable providers may be listed as optional adapters rather than claimed as live-validated integrations.


## External dataset and answer-span validation gates

- [ ] Acquire and hash a permitted SQuAD 2.0 source split locally; verify the source
      license and preserve attribution before redistribution.
- [ ] Generate a deterministic balanced task dataset with all gold answer spans and
      article-level leakage groups using `benchmarks.m5.import_squad_v2`.
- [ ] Review source counts, selected counts, article-group distribution and task prompts.
- [ ] Freeze the exact dataset JSON SHA-256 and article-grouped split manifest before any
      live experiment; keep validation/test IDs out of M4 training.
- [ ] Confirm matched M6 reports use the same evaluator version, dataset hash and split.
- [ ] Report normalized exact match, token F1, abstention quality, cost, latency, and
      infrastructure failures separately. Do not equate token overlap with factuality.
