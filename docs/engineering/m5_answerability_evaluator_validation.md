# M5 — Answerability Evaluator Validation

**Dataset:** `cranium-answerability-tasks-v1.1`
**Scope:** Offline evaluator contract validation; no live Gemini generation was performed for this work item.

## Why this change was needed

The previous live benchmark contained only answerable tasks and evaluated a single exact string. It could measure incorrect answers, but it could not measure either of these failure modes:

- **False abstention:** the model refuses to answer a task whose answer is present.
- **Unsupported answer:** the model supplies an answer when essential information is deliberately absent.

The revised benchmark therefore makes answerability an explicit, fixed task label.

## Output contract

The model must emit one JSON object in one of these forms:

```json
{"answer":"your answer as a string"}
```

```json
{"abstain":true}
```

The parser rejects mixed-key objects, non-string answers, empty answers, and false/non-boolean abstention values. Markdown-fenced JSON is tolerated by the parser for compatibility with earlier M5 behaviour, although prompts request raw JSON only.

## Dataset composition

The dataset has 12 deliberately small, auditable cases:

- 8 answerable tasks with fixed `gold_answer` strings.
- 4 under-specified tasks with `expected_outcome: "abstain"` and no gold answer.

The four abstention cases omit an employee email address, an invoice due date, a meeting time zone, or a second budget expense amount. Their expected outcomes are assigned in the dataset before model evaluation.

The default live smoke selection is `math_mul_01`, `extract_missing_email_01`, and `sort_numbers_01`; it includes two answerable tasks and one abstention task. With the existing four strategy arms and the default maximum of three calls per task, the worst-case adapter request cap remains 30.

## Scoring rules

A task is successful only if its expected outcome is met:

- Answerable task: output is `{"answer":"..."}` and the stripped answer equals the fixed gold string exactly.
- Under-specified task: output is exactly `{"abstain":true}`.

The evaluator separately records:

- `exact_match`: correct exact answer on an answerable task.
- `correct_abstention`: abstention on an under-specified task.
- `incorrect_abstention`: abstention on an answerable task.
- `incorrect_answer`: a non-matching answer on an answerable task.
- `answered_unanswerable`: an answer supplied for an under-specified task.
- `parse_ok` / `parse_error`: output-contract validity.

The benchmark report separates:

- `task_success_rate`: correct answers plus correct abstentions divided by all tasks.
- `exact_answer_rate`: exact matches divided by answerable tasks.
- `abstention_recall`: correct abstentions divided by all under-specified tasks.
- `abstention_precision`: correct abstentions divided by all predicted abstentions on evaluated tasks.

Exact-answer accuracy and abstention metrics are not collapsed into one number in the report.

## Offline validation coverage

The tests cover:

1. Correct exact answer.
2. Wrong answer on an answerable task.
3. Correct abstention on an under-specified task.
4. False abstention on an answerable task.
5. Answer supplied for an under-specified task.
6. Empty, malformed and structurally invalid JSON.
7. Invalid abstention values and mixed answer/abstain keys.
8. Dataset label consistency and the expected 8/4 task composition.
9. Mixed answerability execution through all four benchmark strategies using mock adapters.
10. Separate summary metrics for answer quality and abstention behaviour.

## Limits and interpretation

This validates deterministic scoring against constructed, manually specified tasks. It does **not** validate open-domain factuality, nuanced ambiguity, calibrated confidence, safe refusal behaviour in high-stakes domains, or semantic equivalence. Exact string matching can reject a semantically correct alternative representation. The four abstention tasks are a tiny diagnostic set, not a calibration benchmark.

The M4 PPO checkpoint was trained in a synthetic simulator. Running it in this benchmark is exploratory and out of distribution; the offline tests demonstrate integration mechanics only and do not show that PPO has learned useful abstention behaviour.

No real Gemini generation request or provider-cost measurement is part of this work item.
