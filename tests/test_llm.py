from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from pydantic import BaseModel

from flint import llm as llm_module
from flint.llm import TokenUsageCallback, get_llm


class _DummySpec(BaseModel):
    name: str


def test_get_llm_wires_primary_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    primary_mock = MagicMock(name="primary")
    backup_mock = MagicMock(name="backup")
    combined_mock = MagicMock(name="combined")
    primary_mock.with_fallbacks.return_value = combined_mock

    calls: list[tuple[str, float, int]] = []

    def fake_init(model: str, temperature: float, timeout: int):
        calls.append((model, temperature, timeout))
        return primary_mock if len(calls) == 1 else backup_mock

    monkeypatch.setattr(llm_module, "init_chat_model", fake_init)
    monkeypatch.setattr(llm_module.settings, "llm_model", "openai:gpt-4o-mini")
    monkeypatch.setattr(llm_module.settings, "fallback_model", "google_genai:gemini-3.5-flash-lite")
    monkeypatch.setattr(llm_module.settings, "llm_temperature", 0.0)
    monkeypatch.setattr(llm_module.settings, "llm_timeout_seconds", 60)

    result = get_llm()
    assert result is combined_mock
    assert calls == [
        ("openai:gpt-4o-mini", 0.0, 60),
        ("google_genai:gemini-3.5-flash-lite", 0.0, 60),
    ]
    primary_mock.with_fallbacks.assert_called_once_with([backup_mock])


def test_get_llm_without_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    primary_mock = MagicMock(name="primary")
    monkeypatch.setattr(llm_module, "init_chat_model", lambda *args, **kwargs: primary_mock)
    monkeypatch.setattr(llm_module.settings, "fallback_model", None)

    result = get_llm()
    assert result is primary_mock
    primary_mock.with_fallbacks.assert_not_called()


def test_get_llm_with_structured_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    primary_mock = MagicMock(name="primary")
    structured_primary = MagicMock(name="structured_primary")
    primary_mock.with_structured_output.return_value = structured_primary

    monkeypatch.setattr(llm_module, "init_chat_model", lambda *args, **kwargs: primary_mock)
    monkeypatch.setattr(llm_module.settings, "fallback_model", None)
    monkeypatch.setattr(llm_module.settings, "llm_model", "openai:gpt-4o-mini")

    result = get_llm(schema=_DummySpec)
    primary_mock.with_structured_output.assert_called_once_with(
        _DummySpec,
        method="function_calling",
        strict=False,
    )
    assert result is structured_primary


def test_token_usage_callback_accumulates_usage_and_model() -> None:
    cb = TokenUsageCallback()
    gen1 = SimpleNamespace(
        message=SimpleNamespace(
            usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
            response_metadata={"model_name": "gpt-4o-mini-2024-07-18"},
        )
    )
    gen2 = SimpleNamespace(
        message=SimpleNamespace(
            usage_metadata={"input_tokens": 20, "output_tokens": 10, "total_tokens": 30},
            response_metadata={"model": "gemini-3.5-flash-lite"},
        )
    )

    cb.on_llm_end(SimpleNamespace(generations=[[gen1]]))
    cb.on_llm_end(SimpleNamespace(generations=[[gen2]]))

    assert cb.get_token_usage() == {
        "prompt_tokens": 30,
        "completion_tokens": 15,
        "total_tokens": 45,
    }
    assert cb.model_used == "gemini-3.5-flash-lite"


@pytest.mark.integration
def test_live_openai_key_smoke(monkeypatch: pytest.MonkeyPatch) -> None:
    """Live smoke test verifying the configured primary key in .env works."""
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setattr(llm_module.settings, "fallback_model", None)

    cb = TokenUsageCallback()
    resp = get_llm().invoke("Reply with exactly: OK", config={"callbacks": [cb]})
    assert "OK" in str(resp.content).upper()
    assert cb.get_token_usage()["total_tokens"] > 0
    assert cb.model_used != ""
