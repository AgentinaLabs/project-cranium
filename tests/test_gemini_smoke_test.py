"""Offline checks for the bounded live Gemini smoke-test gate."""

from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "examples" / "gemini_smoke_test.py"
SPEC = importlib.util.spec_from_file_location("gemini_smoke_test", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
SMOKE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SMOKE)


def test_smoke_sentinel_requires_exact_match():
    assert SMOKE.matches_smoke_sentinel("CRANIUM_GEMINI_SMOKE_OK") is True
    assert SMOKE.matches_smoke_sentinel(" CRANIUM_GEMINI_SMOKE_OK") is False
    assert SMOKE.matches_smoke_sentinel("CRANIUM_GEMINI_SMOKE_OK.") is False
    assert SMOKE.matches_smoke_sentinel("A different answer") is False
    assert SMOKE.matches_smoke_sentinel(None) is False


def test_smoke_exits_before_client_creation_when_model_is_missing(monkeypatch, capsys):
    monkeypatch.delenv("CRANIUM_GEMINI_MODEL", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    assert SMOKE.main() == 2
    assert "CRANIUM_GEMINI_MODEL" in capsys.readouterr().err


def test_smoke_exits_before_client_creation_when_api_key_is_missing(monkeypatch, capsys):
    monkeypatch.setenv("CRANIUM_GEMINI_MODEL", "gemini-test-model")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    assert SMOKE.main() == 2
    assert "GEMINI_API_KEY" in capsys.readouterr().err
