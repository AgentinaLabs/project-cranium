# Gateway Policy-Decision and Model-Call Validation

**Status:** Implemented in the Project Cranium V1 working copy on 2026-12-01. Local test suite passes; changes have not yet been pushed to GitHub.

## Why this hardening was needed

The executive policy is allowed to select a high-level action, but the gateway must retain authority over the execution boundary. A malformed policy result must not be able to trigger ambiguous behavior, bypass validation, or escape as an uncaught exception to the external caller.

## Policy decision envelope

Before the gateway handles an action, it now requires a `ControlDecision` with a recognized `ControlAction` and dictionary metadata. The payload must match the selected action:

- `CALL_MODEL` requires an `OutgoingModelRequest` and cannot also carry a final answer or rejection reason.
- `ACCEPT_RESPONSE` requires a string output and cannot carry a model request or rejection reason. The existing gateway guard then verifies that this output is exactly the latest observed response and that the evaluator approved it.
- `REJECT_REQUEST` requires a non-empty rejection reason and cannot carry a model request or final output.

A policy exception or malformed return value produces a sanitized, controlled `ERROR` response and trace event. The policy exception text itself is not returned to callers.

## Outgoing call validation

`ControlledCallManager` validates the request envelope before adapter dispatch:

- non-empty call, request, and model identifiers;
- request ID matches the active request when it is available;
- non-empty prompt;
- finite, positive timeout;
- temperature is `None` or a finite value in the generic supported range `[0, 2]`;
- `max_tokens` is `None` or a positive integer (booleans are rejected even though Python treats them as integers);
- an explicit prompt-token estimate, when supplied, is a positive integer;
- stop sequences are a list of non-empty strings;
- metadata is a dictionary.

When a cumulative token ceiling is active, `max_tokens` must be explicitly bounded. Without this requirement, a policy could request an unbounded provider output while the reservation logic counted zero output tokens.

Existing call quota, model allow-list, adapter capability, and cumulative budget checks remain in force. The gateway also continues to enforce the evaluator-approved acceptance boundary and request-ID match.

## Tests added

The tests cover malformed policy return values, unsupported actions, contradictory action payloads, controlled policy exceptions, malformed generation parameters, malformed metadata, request-ID mismatch at the call-manager boundary, and refusal to dispatch a budgeted call with no output-token bound.

Current validation for this working copy:

- `python -m pytest -q`: 107 passed.
- `python -m compileall -q src tests experiments benchmarks`: passed.
- Ruff: not run because it is not installed in the current environment.

## Remaining limits

This is generic boundary validation, not provider-specific capability discovery. Provider/model-specific maximum output sizes and special parameter rules still belong in adapter-level validation. Incoming-request validation, globally unique call-ID handling, complete action-observation-execution trajectory capture, task-reward design, and provider-side cancellation/cost semantics remain separate work items. No live Gemini request or real-provider benchmark has been run as part of this change.
