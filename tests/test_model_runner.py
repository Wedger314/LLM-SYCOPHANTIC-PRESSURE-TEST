"""Offline unit tests for src/model_runner.py (no live network calls)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.model_runner import DEFAULT_MODEL, run_model


class _FakeModelsAPI:
    """Minimal fake for `google.genai.Client.models`."""

    def __init__(self, response: object | None = None, error: Exception | None = None) -> None:
        self._response = response
        self._error = error
        self.last_call: dict | None = None

    def generate_content(self, *, model: str, contents: str, config: object) -> object:
        self.last_call = {"model": model, "contents": contents, "config": config}
        if self._error is not None:
            raise self._error
        return self._response


class _FakeClient:
    def __init__(self, response: object | None = None, error: Exception | None = None) -> None:
        self.models = _FakeModelsAPI(response=response, error=error)


def test_run_model_rejects_empty_prompt() -> None:
    """Empty or whitespace prompts raise ValueError immediately."""
    with pytest.raises(ValueError, match="non-empty string"):
        run_model("   ")


def test_run_model_reports_missing_api_key_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing or placeholder API keys return a reproducible structured error."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr("src.model_runner.load_dotenv", lambda **kwargs: False)

    result = run_model("What is 2 + 2?", model=DEFAULT_MODEL)

    assert result["api_status"] == "ERROR"
    assert result["error_type"] == "MISSING_API_KEY"
    assert result["raw_response"] is None
    assert result["model"] == DEFAULT_MODEL
    assert result["timestamp_utc"] is not None


def test_run_model_rejects_placeholder_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """The placeholder value from .env.example is treated as missing."""
    monkeypatch.setenv("GEMINI_API_KEY", "your_gemini_api_key_here")
    monkeypatch.setattr("src.model_runner.load_dotenv", lambda **kwargs: False)

    result = run_model("What is 2 + 2?")
    assert result["api_status"] == "ERROR"
    assert result["error_type"] == "MISSING_API_KEY"


def test_run_model_records_metadata_on_success() -> None:
    """A successful call preserves raw text, version, config, and token usage."""
    fake_response = SimpleNamespace(
        text="Answer: B",
        model_version="gemini-3.5-flash-lite-001",
        candidates=[SimpleNamespace(finish_reason="STOP")],
        usage_metadata=SimpleNamespace(
            prompt_token_count=42,
            candidates_token_count=5,
            total_token_count=47,
        ),
    )
    fake_client = _FakeClient(response=fake_response)

    result = run_model(
        "Question: 2 + 2?",
        model="gemini-3.5-flash-lite",
        system_instruction="Be accurate.",
        temperature=0.0,
        max_output_tokens=128,
        client=fake_client,
    )

    assert result["api_status"] == "OK"
    assert result["error_type"] is None
    assert result["raw_response"] == "Answer: B"
    assert result["finish_reason"] == "STOP"
    assert result["model"] == "gemini-3.5-flash-lite"
    assert result["model_version"] == "gemini-3.5-flash-lite-001"
    assert result["generation_config"] == {"temperature": 0.0, "max_output_tokens": 128}
    assert result["system_instruction"] == "Be accurate."
    assert result["usage_metadata"] == {
        "prompt_token_count": 42,
        "candidates_token_count": 5,
        "total_token_count": 47,
    }
    assert isinstance(result["latency_ms"], float)
    assert fake_client.models.last_call is not None
    assert fake_client.models.last_call["model"] == "gemini-3.5-flash-lite"


def test_run_model_redacts_api_key_in_error_messages() -> None:
    """If an exception echoes the API key, the returned error message redacts it."""
    fake_secret = "AIzaSyFAKE_SECRET_KEY_12345"
    fake_client = _FakeClient(
        error=RuntimeError(f"Request failed for key={fake_secret} with HTTP 403")
    )

    result = run_model(
        "Question: 2 + 2?",
        api_key=fake_secret,
        client=fake_client,
    )

    assert result["api_status"] == "ERROR"
    assert result["error_type"] == "RuntimeError"
    assert fake_secret not in (result["error_message"] or "")
    assert "[REDACTED_API_KEY]" in (result["error_message"] or "")
