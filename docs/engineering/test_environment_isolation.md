# Test Environment Isolation — Gemini API Key

The test `test_gemini_adapter_requires_key_for_owned_client` verifies the missing-credentials path. A developer may keep `GEMINI_API_KEY` or `GOOGLE_API_KEY` configured in their shell while running the complete test suite.

The test uses pytest's `monkeypatch.delenv(..., raising=False)` for both supported environment variables. Pytest restores their original values automatically after the test. This makes the test deterministic without requiring the developer to remove real credentials from the shell, and without sending any request to Google.

Run the full suite from the repository root:

```powershell
python -m pytest -q
```

The test intentionally does not inspect, print, persist or transmit the configured API key.
