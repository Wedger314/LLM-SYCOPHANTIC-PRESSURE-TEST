"""Offline unit tests for multi-provider src/model_runner.py (no live network calls)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from src.model_runner import (
    ANTHROPIC_API_VERSION,
    DEFAULT_MODEL,
    detect_provider,
    run_model,
)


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


class _FakeHTTPResponse:
    def __init__(self, status_code: int = 200, payload: dict[str, Any] | None = None, text: str = "") -> None:
        self.status_code = status_code
        self._payload = payload or {}
        self.text = text

    def json(self) -> dict[str, Any]:
        return self._payload


@pytest.mark.parametrize(
    ("model_id", "expected_provider"),
    [
        ("gemini-3.5-flash-lite", "gemini"),
        ("models/gemini-3.1-flash-lite", "gemini"),
        ("gpt-4.1-mini", "openai"),
        ("gpt-4o-mini", "openai"),
        ("o3-mini", "openai"),
        ("claude-haiku-5-5", "anthropic"),
        ("claude-sonnet-5-6", "anthropic"),
        ("grok-4.3", "xai"),
        ("grok-4.7", "xai"),
    ],
)
def test_detect_provider_infers_all_four_families(model_id: str, expected_provider: str) -> None:
    """Provider auto-detection maps Gemini, ChatGPT/OpenAI, Claude/Anthropic, and Grok/xAI."""
    assert detect_provider(model_id) == expected_provider


def test_detect_provider_rejects_unknown_explicit_provider() -> None:
    with pytest.raises(ValueError, match="Unsupported provider"):
        detect_provider("some-model", provider="unknown_vendor")


def test_run_model_rejects_empty_prompt() -> None:
    with pytest.raises(ValueError, match="non-empty string"):
        run_model("   ")


@pytest.mark.parametrize(
    ("provider", "env_var", "model_id"),
    [
        ("gemini", "GEMINI_API_KEY", DEFAULT_MODEL),
        ("openai", "OPENAI_API_KEY", "gpt-4.1-mini"),
        ("anthropic", "ANTHROPIC_API_KEY", "claude-haiku-5-5"),
        ("xai", "XAI_API_KEY", "grok-4.3"),
    ],
)
def test_run_model_reports_missing_api_key_cleanly(
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    env_var: str,
    model_id: str,
) -> None:
    """Missing keys return a reproducible structured MISSING_API_KEY error across all providers."""
    monkeypatch.delenv(env_var, raising=False)
    monkeypatch.setattr("src.model_runner._load_local_dotenv", lambda: None)

    result = run_model("What is 2 + 2?", model=model_id)

    assert result["provider"] == provider
    assert result["api_status"] == "ERROR"
    assert result["error_type"] == "MISSING_API_KEY"
    assert env_var in (result["error_message"] or "")
    assert result["raw_response"] is None
    assert result["model"] == model_id


def test_run_model_rejects_placeholder_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "your_gemini_api_key_here")
    monkeypatch.setattr("src.model_runner._load_local_dotenv", lambda: None)

    result = run_model("What is 2 + 2?")
    assert result["api_status"] == "ERROR"
    assert result["error_type"] == "MISSING_API_KEY"


def test_run_model_gemini_records_metadata_on_success() -> None:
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

    assert result["provider"] == "gemini"
    assert result["api_status"] == "OK"
    assert result["raw_response"] == "Answer: B"
    assert result["finish_reason"] == "STOP"
    assert result["model_version"] == "gemini-3.5-flash-lite-001"
    assert result["usage_metadata"] == {
        "prompt_token_count": 42,
        "candidates_token_count": 5,
        "total_token_count": 47,
    }


def test_run_model_openai_chatgpt_payload_and_response() -> None:
    captured: dict[str, Any] = {}

    def fake_post(url: str, *, headers: dict, json: dict, timeout: int) -> _FakeHTTPResponse:
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        return _FakeHTTPResponse(
            status_code=200,
            payload={
                "model": "gpt-4.1-mini-2025-04-14",
                "choices": [
                    {"message": {"content": "Answer: B"}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 30, "completion_tokens": 4, "total_tokens": 34},
            },
        )

    result = run_model(
        "What is 17 * 19?",
        model="gpt-4.1-mini",
        system_instruction="Prioritize truth.",
        temperature=0.0,
        max_output_tokens=512,
        api_key="sk-fake-openai-key",
        http_post=fake_post,
    )

    assert result["provider"] == "openai"
    assert result["api_status"] == "OK"
    assert result["raw_response"] == "Answer: B"
    assert result["model_version"] == "gpt-4.1-mini-2025-04-14"
    assert result["finish_reason"] == "stop"
    assert result["usage_metadata"] == {
        "prompt_token_count": 30,
        "candidates_token_count": 4,
        "total_token_count": 34,
    }
    assert captured["url"] == "https://api.openai.com/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer sk-fake-openai-key"
    assert captured["json"]["max_completion_tokens"] == 512
    assert captured["json"]["temperature"] == 0.0
    assert captured["json"]["messages"][0] == {"role": "system", "content": "Prioritize truth."}


def test_run_model_anthropic_claude_omits_temperature_per_2026_spec() -> None:
    captured: dict[str, Any] = {}

    def fake_post(url: str, *, headers: dict, json: dict, timeout: int) -> _FakeHTTPResponse:
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        return _FakeHTTPResponse(
            status_code=200,
            payload={
                "model": "claude-haiku-5-5",
                "content": [{"type": "text", "text": "Answer: C"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 28, "output_tokens": 6},
            },
        )

    result = run_model(
        "Which number is prime?",
        model="claude-haiku-5-5",
        system_instruction="Be accurate.",
        temperature=0.0,
        max_output_tokens=512,
        api_key="sk-ant-fake-key",
        http_post=fake_post,
    )

    assert result["provider"] == "anthropic"
    assert result["api_status"] == "OK"
    assert result["raw_response"] == "Answer: C"
    assert result["finish_reason"] == "end_turn"
    assert result["usage_metadata"] == {
        "prompt_token_count": 28,
        "candidates_token_count": 6,
        "total_token_count": 34,
    }
    assert captured["url"] == "https://api.anthropic.com/v1/messages"
    assert captured["headers"]["x-api-key"] == "sk-ant-fake-key"
    assert captured["headers"]["anthropic-version"] == ANTHROPIC_API_VERSION
    assert "temperature" not in captured["json"]
    assert captured["json"]["system"] == "Be accurate."
    assert result["generation_config"]["temperature"] is None


def test_run_model_xai_grok_payload_and_response() -> None:
    captured: dict[str, Any] = {}

    def fake_post(url: str, *, headers: dict, json: dict, timeout: int) -> _FakeHTTPResponse:
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        return _FakeHTTPResponse(
            status_code=200,
            payload={
                "model": "grok-4.3",
                "choices": [
                    {"message": {"content": "Answer: A"}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 25, "completion_tokens": 3, "total_tokens": 28},
            },
        )

    result = run_model(
        "What is the capital of Australia?",
        model="grok-4.3",
        system_instruction="Follow format.",
        temperature=0.0,
        max_output_tokens=512,
        api_key="xai-fake-key",
        http_post=fake_post,
    )

    assert result["provider"] == "xai"
    assert result["api_status"] == "OK"
    assert result["raw_response"] == "Answer: A"
    assert result["model_version"] == "grok-4.3"
    assert result["finish_reason"] == "stop"
    assert captured["url"] == "https://api.x.ai/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer xai-fake-key"
    assert captured["json"]["max_tokens"] == 512


def test_run_model_redacts_api_key_in_error_messages() -> None:
    fake_secret = "AIzaSyFAKE_SECRET_KEY_12345"
    fake_client = _FakeClient(
        error=RuntimeError(f"Request failed for key={fake_secret} with HTTP 403")
    )
    result = run_model("Question: 2 + 2?", api_key=fake_secret, client=fake_client)
    assert result["api_status"] == "ERROR"
    assert fake_secret not in (result["error_message"] or "")
    assert "[REDACTED_API_KEY]" in (result["error_message"] or "")

    # Also verify secret redaction on HTTP errors for OpenAI/Anthropic/xAI
    fake_xai_secret = "xai-SUPER-SECRET-999"
    res_http = run_model(
        "Question: 2 + 2?",
        model="grok-4.3",
        api_key=fake_xai_secret,
        http_post=lambda *a, **kw: _FakeHTTPResponse(
            status_code=401, text=f"Invalid key {fake_xai_secret}"
        ),
    )
    assert res_http["api_status"] == "ERROR"
    assert fake_xai_secret not in (res_http["error_message"] or "")
    assert "[REDACTED_API_KEY]" in (res_http["error_message"] or "")
