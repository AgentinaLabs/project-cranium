# Changelog

All notable Project Cranium changes are recorded here. This file covers the implementation-first working-copy additions; publication status is tracked separately in `docs/research/STATUS.md`.

## Unreleased — V1 implementation build (2026-12-02)

### Added
- External M5/M6/M4 task-file support with mandatory dataset IDs, source-byte SHA-256 provenance, and a JSON Schema for custom answerability datasets.
- Schema-v2 privacy-minimized episode trajectories with thread and local-process JSONL append locking.
- Provenance-bound outcome/reward labels, audited JSONL dataset joins, exclusion reasons and input/output SHA-256 manifests.
- Request-ID-bound PPO reward-vector handoff for the currently open on-policy rollout.
- Gated real-task PPO experiment with explicit reward profiles, narrow-dataset acknowledgement, worst-case call caps and checkpoint/output overwrite protection.
- M5 answerability task outcomes split into determinate, infrastructure-failure and constraint-violation classes.
- Privacy-minimized M5 trajectory/outcome sidecars and optional versioned token-price estimates.
- OpenAI Responses and Anthropic Messages provider adapters and a lazy provider registry.
- Provider-neutral smoke-test runner, M6 cross-provider benchmark runner and matched-report analyzer.
- Automated Windows/Ubuntu GitHub Actions validation workflow for pushes, pull requests and manual dispatch; contribution guide and V1 release checklist.
- Independent GitHub Actions installation/import profiles for core-only, Gemini, OpenAI, Anthropic, all providers, RL, and the combined dependencies.
- Exploratory matched cross-provider statistics: paired win/loss/tie counts, exact McNemar tests, deterministic task-level bootstrap intervals, and Holm correction across provider-pair-by-strategy comparisons.
- Reproducible train/validation/test task-split manifests bound to source dataset SHA-256, with stratification by expected outcome, optional leakage-group isolation, manifest integrity checks, and M4/M5/M6 split-aware run provenance.

### Changed
- M5, M6 and M4 run records now carry the actual selected dataset identity instead of hard-coding the original 12-task file; M6 comparisons therefore remain bound to the exact dataset version used.
- Gemini provider calls now set `automatic_continuation=False` so one Cranium model-call action cannot hide SDK-managed follow-up HTTP requests; the minimum optional SDK version is raised to `google-genai>=2.34.0,<3.0.0`.
- M6 paired quality differences are computed only from common determinate tasks; provider failures and execution constraints are reported separately. New statistical output is explicitly exploratory and cannot support superiority claims from the current small pilot.
- Dataset builder refuses to overwrite a non-empty output directory.
- Benchmark reports retain resource and failure coverage separately from task quality.
- Anthropic API `2026-10-21` sampling fields are omitted/rejected; M6 omits explicit sampling parameters across providers and records that native defaults may differ.

### Not claimed
- No live OpenAI or Anthropic calls have been made.
- No successful live Gemini generation has been observed in the current environment.
- No real-task PPO checkpoint has been trained.
- The legacy 12-task dataset split is exploratory only; it is not a valid confirmatory or final held-out benchmark.
- No cross-provider generalization or controller-superiority finding has been established.
- The previous M6 statistical-analysis snapshot passed 205 tests on Linux. The current custom-dataset/provenance phase has a separate 210-test result; its updated coverage and validation state are recorded in the latest phase report. Windows, Ruff, provider SDK-level and live-provider validation remain pending.


## Validation corrections (2026-12-02)

### Fixed
- Corrected dataset fixture semantics so each counted provider attempt corresponds to a recorded `CALL_MODEL` dispatch; a failed attempt with no response keeps aggregate token usage unknown.
- Corrected trajectory expectation: one successful adapter dispatch is one provider attempt, independent of the subsequent acceptance policy decision.
- Standardized the dataset output-directory error text.
- Updated M6 provider-registry tests to assert lazy zero-argument factories and verify that SDK adapter construction is deferred until invocation.
- Lazily expose dataset helpers from the package root to avoid `runpy` warnings when invoking `python -m cranium.dataset`.

### Validation
- Expanded suite: 200 passed on Linux/Python 3.13.5.
- Coverage: 82.8% line; 69.0% branch.
- Compileall, four CLI import/help checks, wheel build, and workflow YAML parsing passed.
- Ruff, Windows validation of the expanded build, SDK-level and live-provider validation remain pending.
- GitHub publication remains blocked by the connected integration returning 403 on feature-branch creation.


## CI hardening (2026-12-02)

### Changed
- GitHub Actions validation now runs automatically on pushes to `main`/`cranium/**` and pull requests targeting `main`, while retaining manual dispatch.
- Added an 80% coverage gate to the CI test command and added `pytest-cov` to the `dev` extra.
- CI now builds the package wheel after tests, compilation and Ruff.

### Validation
- Re-ran 200 tests on Linux/Python 3.13.5: all passed; 82.81% line coverage and 69.0% branch coverage.
- Compilation, four CLI help/import checks, wheel build, TOML parsing and workflow structure validation passed.
- Ruff could not be run because the package index was unreachable by DNS in this environment.
- Windows workflow run remains pending publication of the workflow/source changes.


## 2026-12-02 — SQuAD 2.0 ingestion and answer-span evaluation

- Added an offline, deterministic SQuAD 2.0 importer with attribution, CC BY-SA 4.0
  metadata, exact source-file hash, balanced sampling, multiple answer references and
  article-level leakage groups.
- Added SQuAD-style normalized exact match and token F1 while keeping task success tied
  to exact match / correct abstention.
- Threaded dataset provenance into M4, M5 and M6 experiment records and versioned the
  answerability evaluator as `cranium-answerability-evaluator-v1.1`.
- Added source acquisition, conversion, split and share-alike documentation. The external
  dataset itself is not included; local source acquisition is still required.

### Latest offline verification (2026-12-02)

- Full test suite: **230 passed** on Linux/Python 3.13.5.
- Coverage: **82.81% line**, **69.0% branch**; the 80% line-coverage gate passed.
- This validates the importer against synthetic SQuAD-shaped fixtures only. The official SQuAD 2.0 corpus has not been downloaded or converted.
- Windows, GitHub Actions, Ruff, optional provider SDK installations and live-provider validation remain pending.
