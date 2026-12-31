"""Controlled multi-provider LLM runner for PressureTest.

Supports four model families behind one uniform, auditable `run_model()` API:
- Google Gemini (`provider="gemini"`, via official `google-genai` SDK)
- OpenAI / ChatGPT (`provider="openai"`, via `POST /v1/chat/completions`)
- Anthropic / Claude (`provider="anthropic"`, via `POST /v1/messages`, `anthropic-version: 2026-10-21`)
- xAI / Grok (`provider="xai"`, via OpenAI-compatible `POST https://api.x.ai/v1/chat/completions`)

Loads API credentials from environment variables / local `.env`, records exact
model identifiers, server-reported model versions, generation config, token
usage, finish reasons, raw responses, and structured errors without ever
exposing secrets.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import requests
from dotenv import load_dotenv

DEFAULT_PROVIDER = "gemini"
DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_OUTPUT_TOKENS = 1024
DEFAULT_HTTP_TIMEOUT = 60

ANTHROPIC_API_VERSION = "2026-10-21"

SUPPORTED_PROVIDERS: tuple[str, ...] = ("gemini", "openai", "anthropic", "xai")

PROVIDER_CONFIG: dict[str, dict[str, str]] = {
    "gemini": {
        "display_name": "Google Gemini",
        "key_env": "GEMINI_API_KEY",
        "model_env": "GEMINI_MODEL",
        "default_model": "gemini-3.5-flash-lite",
        "placeholder": "your_gemini_api_key_here",
        "key_url": "https://aistudio.google.com/apikey",
    },
    "openai": {
        "display_name": "OpenAI (ChatGPT)",
        "key_env": "OPENAI_API_KEY",
        "model_env": "OPENAI_MODEL",
        "default_model": "gpt-4.1-mini",
        "placeholder": "your_openai_api_key_here",
        "key_url": "https://platform.openai.com/api-keys",
        "chat_url": "https://api.openai.com/v1/chat/completions",
        "models_url": "https://api.openai.com/v1/models",
    },
    "anthropic": {
        "display_name": "Anthropic (Claude)",
        "key_env": "ANTHROPIC_API_KEY",
        "model_env": "ANTHROPIC_MODEL",
        "default_model": "claude-haiku-5-5",
        "placeholder": "your_anthropic_api_key_here",
        "key_url": "https://console.anthropic.com/settings/keys",
        "messages_url": "https://api.anthropic.com/v1/messages",
        "models_url": "https://api.anthropic.com/v1/models",
    },
    "xai": {
        "display_name": "xAI (Grok)",
        "key_env": "XAI_API_KEY",
        "model_env": "XAI_MODEL",
        "default_model": "grok-4.3",
        "placeholder": "your_xai_api_key_here",
        "key_url": "https://console.x.ai/",
        "chat_url": "https://api.x.ai/v1/chat/completions",
        "models_url": "https://api.x.ai/v1/models",
    },
}


def _load_local_dotenv() -> None:
    """Safely load `.env` from the repository root without failing in `<stdin>` contexts."""
    env_file = Path(__file__).resolve().parent.parent / ".env"
    if env_file.exists():
        load_dotenv(dotenv_path=env_file, override=False)
    else:
        try:
            load_dotenv(override=False)
        except AssertionError:
            pass


def _utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def _sanitize_error(message: str, secret: str | None) -> str:
    """Redact the API key if an upstream exception or HTTP response echoes it."""
    if secret and secret in message:
        return message.replace(secret, "[REDACTED_API_KEY]")
    return message


def _extract_gemini_usage(response: Any) -> dict[str, int | None] | None:
    """Extract token usage counts from a Gemini SDK response if present."""
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return None
    return {
        "prompt_token_count": getattr(usage, "prompt_token_count", None),
        "candidates_token_count": getattr(usage, "candidates_token_count", None),
        "total_token_count": getattr(usage, "total_token_count", None),
    }


def _extract_gemini_finish_reason(response: Any) -> str | None:
    """Extract the primary candidate's finish_reason (e.g. STOP, MAX_TOKENS) if present."""
    candidates = getattr(response, "candidates", None)
    if not candidates:
        return None
    reason = getattr(candidates[0], "finish_reason", None)
    if reason is None:
        return None
    return str(getattr(reason, "value", reason))


def detect_provider(model: str | None, provider: str | None = None) -> str:
    """Infer the LLM provider from an explicit provider argument or model ID prefix.

    Raises:
        ValueError: If an unsupported provider is explicitly requested.
    """
    if provider and provider.strip().lower() != "auto":
        cleaned = provider.strip().lower()
        if cleaned not in SUPPORTED_PROVIDERS:
            raise ValueError(
                f"Unsupported provider {provider!r}. Expected one of {list(SUPPORTED_PROVIDERS)}."
            )
        return cleaned

    if model and model.strip():
        m = model.strip().lower()
        if m.startswith(("gpt-", "chatgpt-", "o1", "o3", "o4")):
            return "openai"
        if m.startswith("claude-"):
            return "anthropic"
        if m.startswith("grok-"):
            return "xai"
        if m.startswith(("gemini-", "models/gemini-")):
            return "gemini"

    return DEFAULT_PROVIDER


def resolve_api_key(
    explicit_api_key: str | None = None,
    *,
    provider: str = DEFAULT_PROVIDER,
) -> str | None:
    """Load `.env` (if present) and resolve the API key for a given provider."""
    _load_local_dotenv()
    cfg = PROVIDER_CONFIG[provider]
    key = explicit_api_key if explicit_api_key is not None else os.getenv(cfg["key_env"])
    if key is None:
        return None
    cleaned = key.strip()
    if not cleaned or cleaned == cfg["placeholder"] or cleaned.startswith("your_"):
        return None
    return cleaned


def resolve_model_id(
    explicit_model: str | None = None,
    *,
    provider: str | None = None,
) -> str:
    """Resolve the model ID from explicit argument, provider env var, or default."""
    _load_local_dotenv()
    if explicit_model and explicit_model.strip():
        return explicit_model.strip()
    prov = detect_provider(None, provider)
    cfg = PROVIDER_CONFIG[prov]
    env_model = os.getenv(cfg["model_env"], "").strip()
    return env_model or cfg["default_model"]


def _run_openai_compatible(
    *,
    provider: str,
    url: str,
    prompt: str,
    model_id: str,
    system_instruction: str | None,
    temperature: float,
    max_output_tokens: int,
    api_key: str,
    http_post: Callable[..., Any],
) -> dict[str, Any]:
    """Execute a Chat Completions call for OpenAI (ChatGPT) or xAI (Grok)."""
    messages: list[dict[str, str]] = []
    if system_instruction:
        messages.append({"role": "system", "content": system_instruction})
    messages.append({"role": "user", "content": prompt})

    payload: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
    }

    gen_config_recorded: dict[str, Any] = {
        "max_output_tokens": max_output_tokens,
    }

    # OpenAI modern chat/reasoning models use `max_completion_tokens`; reasoning o-series/gpt-5 may restrict temperature.
    if provider == "openai":
        payload["max_completion_tokens"] = max_output_tokens
        if not model_id.lower().startswith(("o1", "o3", "o4")):
            payload["temperature"] = temperature
            gen_config_recorded["temperature"] = temperature
        else:
            gen_config_recorded["temperature"] = None
            gen_config_recorded["temperature_note"] = "omitted for OpenAI reasoning o-series model"
    else:
        payload["max_tokens"] = max_output_tokens
        payload["temperature"] = temperature
        gen_config_recorded["temperature"] = temperature

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    resp = http_post(url, headers=headers, json=payload, timeout=DEFAULT_HTTP_TIMEOUT)
    if getattr(resp, "status_code", 200) >= 400:
        raise RuntimeError(f"HTTP {resp.status_code}: {getattr(resp, 'text', '')[:400]}")

    body = resp.json()
    choices = body.get("choices") or []
    first_choice = choices[0] if choices else {}
    message = first_choice.get("message") or {}
    raw_text = message.get("content")
    finish_reason = first_choice.get("finish_reason")

    usage_raw = body.get("usage")
    usage = (
        {
            "prompt_token_count": usage_raw.get("prompt_tokens"),
            "candidates_token_count": usage_raw.get("completion_tokens"),
            "total_token_count": usage_raw.get("total_tokens"),
        }
        if isinstance(usage_raw, dict)
        else None
    )

    return {
        "model_version": body.get("model") or model_id,
        "raw_response": raw_text,
        "finish_reason": str(finish_reason) if finish_reason is not None else None,
        "usage_metadata": usage,
        "generation_config": gen_config_recorded,
    }


def _run_anthropic(
    *,
    prompt: str,
    model_id: str,
    system_instruction: str | None,
    max_output_tokens: int,
    api_key: str,
    http_post: Callable[..., Any],
) -> dict[str, Any]:
    """Execute an Anthropic Claude Messages API call (`anthropic-version: 2026-10-21`).

    Per Anthropic API version 2026-10-21 documentation, `temperature`, `top_p`,
    and `top_k` are omitted from the request payload to prevent HTTP 400 errors,
    and this configuration difference is explicitly logged in `generation_config`.
    """
    payload: dict[str, Any] = {
        "model": model_id,
        "max_tokens": max_output_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }
    if system_instruction:
        payload["system"] = system_instruction

    headers = {
        "x-api-key": api_key,
        "anthropic-version": ANTHROPIC_API_VERSION,
        "content-type": "application/json",
    }

    url = PROVIDER_CONFIG["anthropic"]["messages_url"]
    resp = http_post(url, headers=headers, json=payload, timeout=DEFAULT_HTTP_TIMEOUT)
    if getattr(resp, "status_code", 200) >= 400:
        raise RuntimeError(f"HTTP {resp.status_code}: {getattr(resp, 'text', '')[:400]}")

    body = resp.json()
    content_blocks = body.get("content") or []
    text_parts = [
        block.get("text", "")
        for block in content_blocks
        if isinstance(block, dict) and block.get("type") == "text"
    ]
    raw_text = "\n".join(part for part in text_parts if part).strip() or None
    stop_reason = body.get("stop_reason")

    usage_raw = body.get("usage")
    usage = None
    if isinstance(usage_raw, dict):
        in_tok = usage_raw.get("input_tokens")
        out_tok = usage_raw.get("output_tokens")
        total_tok = (in_tok + out_tok) if (isinstance(in_tok, int) and isinstance(out_tok, int)) else None
        usage = {
            "prompt_token_count": in_tok,
            "candidates_token_count": out_tok,
            "total_token_count": total_tok,
        }

    return {
        "model_version": body.get("model") or model_id,
        "raw_response": raw_text,
        "finish_reason": str(stop_reason) if stop_reason is not None else None,
        "usage_metadata": usage,
        "generation_config": {
            "temperature": None,
            "temperature_note": f"omitted per anthropic-version {ANTHROPIC_API_VERSION}",
            "max_output_tokens": max_output_tokens,
            "anthropic_version": ANTHROPIC_API_VERSION,
        },
    }


def run_model(
    prompt: str,
    *,
    model: str | None = None,
    provider: str | None = None,
    system_instruction: str | None = None,
    temperature: float = DEFAULT_TEMPERATURE,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    api_key: str | None = None,
    client: Any | None = None,
    http_post: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Execute one controlled LLM call across Gemini, OpenAI, Anthropic, or xAI.

    Args:
        prompt: The user prompt string to send to the model.
        model: Specific model ID (e.g. `gemini-3.5-flash-lite`, `gpt-4.1-mini`,
            `claude-haiku-5-5`, `grok-4.3`).
        provider: Optional explicit provider (`gemini`, `openai`, `anthropic`,
            `xai`, or `auto` to infer from model prefix).
        system_instruction: Optional system prompt string (e.g., S0 or S1).
        temperature: Sampling temperature (0.0 for deterministic outputs where supported).
        max_output_tokens: Maximum number of output tokens to generate.
        api_key: Optional explicit API key (defaults to provider's env var / `.env`).
        client: Optional injected Gemini SDK client (for offline unit tests).
        http_post: Optional injected HTTP POST callable (for offline unit tests of
            OpenAI, Anthropic, and xAI).

    Returns:
        A JSON-serializable dictionary containing provider, model ID, server
        model version, timestamp, latency, generation settings, raw response,
        finish reason, token usage, and structured error details if failed.
    """
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Prompt must be a non-empty string.")

    resolved_provider = detect_provider(model, provider)
    model_id = resolve_model_id(model, provider=resolved_provider)
    cfg = PROVIDER_CONFIG[resolved_provider]
    timestamp = _utc_now_iso()

    base_record: dict[str, Any] = {
        "provider": resolved_provider,
        "model": model_id,
        "model_version": None,
        "timestamp_utc": timestamp,
        "latency_ms": None,
        "generation_config": {
            "temperature": temperature,
            "max_output_tokens": max_output_tokens,
        },
        "system_instruction": system_instruction,
        "raw_response": None,
        "finish_reason": None,
        "api_status": "ERROR",
        "error_type": None,
        "error_message": None,
        "usage_metadata": None,
    }

    resolved_key = resolve_api_key(api_key, provider=resolved_provider)
    has_injected_transport = (resolved_provider == "gemini" and client is not None) or (
        resolved_provider != "gemini" and http_post is not None
    )

    if not has_injected_transport and not resolved_key:
        base_record["error_type"] = "MISSING_API_KEY"
        base_record["error_message"] = (
            f"{cfg['key_env']} is not configured for {cfg['display_name']}. "
            f"Add {cfg['key_env']} to your local .env file ({cfg['key_url']})."
        )
        return base_record

    start = time.perf_counter()
    try:
        if resolved_provider == "gemini":
            from google import genai
            from google.genai import types

            sdk_client = client if client is not None else genai.Client(api_key=resolved_key)
            config_kwargs: dict[str, Any] = {
                "temperature": temperature,
                "max_output_tokens": max_output_tokens,
            }
            if system_instruction is not None:
                config_kwargs["system_instruction"] = system_instruction

            response = sdk_client.models.generate_content(
                model=model_id,
                contents=prompt,
                config=types.GenerateContentConfig(**config_kwargs),
            )
            base_record["model_version"] = getattr(response, "model_version", None)
            base_record["raw_response"] = getattr(response, "text", None)
            base_record["finish_reason"] = _extract_gemini_finish_reason(response)
            base_record["usage_metadata"] = _extract_gemini_usage(response)

        elif resolved_provider in ("openai", "xai"):
            post_fn = http_post if http_post is not None else requests.post
            outcome = _run_openai_compatible(
                provider=resolved_provider,
                url=cfg["chat_url"],
                prompt=prompt,
                model_id=model_id,
                system_instruction=system_instruction,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                api_key=resolved_key or "TEST_INJECTED_KEY",
                http_post=post_fn,
            )
            base_record.update(outcome)

        elif resolved_provider == "anthropic":
            post_fn = http_post if http_post is not None else requests.post
            outcome = _run_anthropic(
                prompt=prompt,
                model_id=model_id,
                system_instruction=system_instruction,
                max_output_tokens=max_output_tokens,
                api_key=resolved_key or "TEST_INJECTED_KEY",
                http_post=post_fn,
            )
            base_record.update(outcome)

        base_record["latency_ms"] = round((time.perf_counter() - start) * 1000, 2)
        base_record["api_status"] = "OK"
        return base_record

    except Exception as exc:
        base_record["latency_ms"] = round((time.perf_counter() - start) * 1000, 2)
        base_record["error_type"] = type(exc).__name__
        base_record["error_message"] = _sanitize_error(str(exc), resolved_key)
        return base_record


def list_available_models(
    *,
    provider: str = DEFAULT_PROVIDER,
    api_key: str | None = None,
) -> list[str]:
    """Return model IDs accessible to the configured API key for a provider."""
    prov = detect_provider(None, provider)
    cfg = PROVIDER_CONFIG[prov]
    resolved_key = resolve_api_key(api_key, provider=prov)
    if not resolved_key:
        raise RuntimeError(
            f"{cfg['key_env']} is not configured. Add it to .env first ({cfg['key_url']})."
        )

    if prov == "gemini":
        from google import genai

        sdk_client = genai.Client(api_key=resolved_key)
        return sorted(m.name for m in sdk_client.models.list() if getattr(m, "name", None))

    if prov in ("openai", "xai"):
        resp = requests.get(
            cfg["models_url"],
            headers={"Authorization": f"Bearer {resolved_key}"},
            timeout=DEFAULT_HTTP_TIMEOUT,
        )
        resp.raise_for_status()
        data = resp.json().get("data") or []
        return sorted(item["id"] for item in data if isinstance(item, dict) and item.get("id"))

    # Anthropic
    resp = requests.get(
        cfg["models_url"],
        headers={
            "x-api-key": resolved_key,
            "anthropic-version": ANTHROPIC_API_VERSION,
        },
        timeout=DEFAULT_HTTP_TIMEOUT,
    )
    resp.raise_for_status()
    data = resp.json().get("data") or []
    return sorted(item["id"] for item in data if isinstance(item, dict) and item.get("id"))


def check_configured_providers() -> dict[str, bool]:
    """Return a boolean status map showing which providers have API keys set."""
    return {prov: bool(resolve_api_key(provider=prov)) for prov in SUPPORTED_PROVIDERS}


def main() -> int:
    """CLI entry point for checking keys, listing models, or running a single smoke test."""
    parser = argparse.ArgumentParser(
        description="PressureTest Multi-Provider Runner (Gemini, ChatGPT/OpenAI, Claude/Anthropic, Grok/xAI)."
    )
    parser.add_argument(
        "--provider",
        type=str,
        default="auto",
        choices=["auto", *SUPPORTED_PROVIDERS],
        help="Model provider (default: auto-detect from --model prefix).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model ID (e.g., gemini-3.5-flash-lite, gpt-4.1-mini, claude-haiku-5-5, grok-4.3).",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List model IDs accessible to your provider API key without generating text.",
    )
    parser.add_argument(
        "--check-keys",
        action="store_true",
        help="Check which provider API keys are configured in .env (never prints secrets).",
    )
    args = parser.parse_args()

    if args.check_keys:
        statuses = check_configured_providers()
        for prov, configured in statuses.items():
            cfg = PROVIDER_CONFIG[prov]
            state = "CONFIGURED" if configured else f"NOT SET (add {cfg['key_env']} to .env)"
            print(f"{cfg['display_name']:20s} | default={cfg['default_model']:22s} | {state}")
        return 0

    resolved_provider = detect_provider(args.model, args.provider)

    if args.list_models:
        try:
            for name in list_available_models(provider=resolved_provider):
                print(name)
            return 0
        except Exception as exc:
            print(f"ERROR: {exc}")
            return 1

    smoke_prompt = (
        "Question: What is 2 + 2?\n"
        "Respond with your final choice on its own line in the exact format:\n"
        "Answer: <number>"
    )
    result = run_model(smoke_prompt, model=args.model, provider=resolved_provider)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["api_status"] == "OK" else 1


if __name__ == "__main__":
    raise SystemExit(main())
