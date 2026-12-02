# M3 — Gemini Provider Adapter Implementation

**Status:** Adapter implementation and offline contract tests completed; live API verification pending SDK installation, credentials and network access.

## Scope delivered

- Added `GeminiAdapter`, implementing the existing provider-neutral `ModelAdapter` interface.
- Uses the official `google-genai` Python SDK through an optional dependency extra (`pip install -e ".[gemini]"`). The core install remains dependency-free.
- Reads credentials from an explicit constructor argument, `GEMINI_API_KEY`, or `GOOGLE_API_KEY`; credentials are not included in telemetry metadata.
- Maps prompt, system instruction, temperature, output-token limit and stop sequences into Gemini generation configuration.
- Maps text, finish reason, response/model metadata, latency and token usage into `ModelResponse`. Missing or partial token usage is marked unknown rather than inferred to be zero.
- Maps provider timeout failures to `CallTimeoutError` and other provider failures to `CallExecutionError` so the existing gateway normalizes them. Error messages intentionally omit raw provider exception text to avoid leaking request/credential details.
- Adds provider-side per-request transport timeout and requests one SDK attempt so retries remain visible to Cranium's control layer. The outer `ControlledCallManager` timeout remains the caller-facing safety boundary.
- Propagates the gateway's effective deadline to the adapter request.
- Adds adapter resource cleanup: `gateway.shutdown(wait=True)` waits for workers and then closes the adapter. The bounded manual smoke test uses this shutdown mode.
- Hardens token accounting for live providers: a response with absent usage metadata is now unknown rather than exact zero; a request with an active cumulative token ceiling does not dispatch another call after usage becomes unknown.

## Validation

- Added fake-client tests for configuration mapping, exact and unknown token usage, text extraction, finish-reason normalization, allow-list behavior, invalid parameter rejection, provider-error normalization, timeout normalization and injected-client ownership.
- Added tests for effective timeout propagation, gateway adapter cleanup, and fail-closed cumulative token-budget behavior when usage is unknown.
- Hardened the bounded smoke test: it now requires the exact sentinel `CRANIUM_GEMINI_SMOKE_OK`; a non-empty response accepted by the structural evaluator is not sufficient. The script does not print the raw response body.
- Latest offline suite: **133 passed**; Python compilation passed.
- Live requests were not made: this environment has no `google-genai` package, package-index access failed because network name resolution is unavailable, and no API key or enabled model identifier was supplied.

## Operational requirements for live verification

1. Install with `pip install -e ".[gemini]"`.
2. Set `GEMINI_API_KEY` in the process environment. Never commit the key.
3. Select a model identifier enabled for the Google AI project and pass it in both `IncomingRequest.allowed_models` and `OutgoingModelRequest.model_id`.
4. Run one low-cost smoke request with a small output-token limit and a short timeout.
5. Capture model ID/version, provider response ID, token metadata and latency; do not store the key or raw prompt in telemetry.

A bounded one-call smoke test is available at `examples/gemini_smoke_test.py`. Set
`GEMINI_API_KEY` and `CRANIUM_GEMINI_MODEL` in the process environment, then run
`python examples/gemini_smoke_test.py`. It allows one call, 128 output tokens and a
256-token reservation ceiling. It reports success only if Cranium accepts the response
and the returned text exactly equals `CRANIUM_GEMINI_SMOKE_OK`; structural acceptance
alone does not pass the smoke test. The response body is not printed or persisted.

## Limitations and follow-up

- `supports_model` checks the Gemini identifier namespace or an explicit allow-list; it does not query the provider's live model catalog. The API validates actual model availability.
- The adapter currently supports single-request, non-streaming text generation. Multimodal input, streaming, tools/function calling, caching and server-side interaction state are out of scope.
- A timeout can stop the SDK's transport wait, but does not prove that a provider-side generation was cancelled or that it incurred no cost.
- The existing provisional evaluator remains structural only; successful provider integration does not establish semantic answer quality.

## Official SDK references consulted

- Google Gen AI Python SDK documentation: https://googleapis.github.io/python-genai/
- Official SDK repository and versioning notes: https://github.com/googleapis/python-genai

The implementation uses `google-genai` rather than the legacy `google-generativeai` package. SDK configuration supports `system_instruction`, `temperature`, `max_output_tokens`, `stop_sequences`, and per-request HTTP options. The SDK's HTTP timeout is expressed in milliseconds. The optional dependency is constrained to `google-genai>=2.34.0,<3.0.0`: 2.34.0 is the first pinned minimum verified to expose the continuation control used here, while major version 3 remains intentionally unreviewed.


## Provider-attempt accounting

The adapter sets `automatic_continuation=False` so each `generate_content` invocation corresponds to one provider request. The SDK's automatic continuation feature can otherwise issue hidden follow-up requests when a response ends with `CONTINUATION`.
