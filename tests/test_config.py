from __future__ import annotations

import pytest
from pydantic import ValidationError

from flint.config import Settings


def test_settings_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "FLINT_LLM_MODEL",
        "FLINT_FALLBACK_MODEL",
        "FLINT_LLM_TEMPERATURE",
        "FLINT_LLM_TIMEOUT_SECONDS",
        "FLINT_MAX_REPAIR_ATTEMPTS",
        "FLINT_RECURSION_LIMIT",
    ):
        monkeypatch.delenv(key, raising=False)

    s = Settings(_env_file=None)
    assert s.llm_model == "openai:gpt-4o-mini"
    assert s.fallback_model == "google_genai:gemini-3.5-flash-lite"
    assert s.llm_temperature == 0.0
    assert s.llm_timeout_seconds == 60
    assert s.max_repair_attempts == 2
    assert s.recursion_limit == 12


def test_settings_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FLINT_LLM_MODEL", "openai:gpt-4o")
    monkeypatch.setenv("FLINT_FALLBACK_MODEL", "")
    monkeypatch.setenv("FLINT_LLM_TEMPERATURE", "0.2")
    monkeypatch.setenv("FLINT_LLM_TIMEOUT_SECONDS", "30")
    monkeypatch.setenv("FLINT_MAX_REPAIR_ATTEMPTS", "3")
    monkeypatch.setenv("FLINT_RECURSION_LIMIT", "16")

    s = Settings(_env_file=None)
    assert s.llm_model == "openai:gpt-4o"
    assert s.fallback_model is None
    assert s.llm_temperature == 0.2
    assert s.llm_timeout_seconds == 30
    assert s.max_repair_attempts == 3
    assert s.recursion_limit == 16


def test_settings_rejects_invalid_bounds() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, llm_temperature=3.0)

    with pytest.raises(ValidationError):
        Settings(_env_file=None, llm_timeout_seconds=0)

    with pytest.raises(ValidationError):
        Settings(_env_file=None, max_repair_attempts=-1)
