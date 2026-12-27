"""Controlled Gemini API wrapper for PressureTest.

Provides a single, auditable interface (`run_model`) that loads API credentials
from environment variables / local `.env`, executes a model call with explicit
generation parameters, preserves the raw text response, and records structured
metadata and errors without ever exposing secrets.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from typing import Any

from dotenv import load_dotenv

DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_OUTPUT_TOKENS = 1024


def _utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def _sanitize_error(message: str, secret: str | None) -> str:
    """Redact the API key if an upstream exception message accidentally echoes it."""
    if secret and secret in message:
        return message.replace(secret, "[REDACTED_API_KEY]")
    return message


def _extract_usage(response: Any) -> dict[str, int | None] | None:
    """Extract token usage counts from a Gemini SDK response if present."""
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return None
    return {
        "prompt_token_count": getattr(usage, "prompt_token_count", None),
        "candidates_token_count": getattr(usage, "candidates_token_count", None),
        "total_token_count": getattr(usage, "total_token_count", None),
    }


def _extract_finish_reason(response: Any) -> str | None:
    """Extract the primary candidate's finish_reason (e.g. STOP, MAX_TOKENS) if present."""
    candidates = getattr(response, "candidates", None)
    if not candidates:
        return None
    reason = getattr(candidates[0], "finish_reason", None)
    if reason is None:
        return None
    return str(getattr(reason, "value", reason))


def resolve_api_key(explicit_api_key: str | None = None) -> str | None:
    """Load `.env` (if present) and resolve the Gemini API key cleanly."""
    load_dotenv(override=False)
    key = explicit_api_key if explicit_api_key is not None else os.getenv("GEMINI_API_KEY")
    if key is None:
        return None
    cleaned = key.strip()
    if not cleaned or cleaned == "your_gemini_api_key_here":
        return None
    return cleaned


def resolve_model_id(explicit_model: str | None = None) -> str:
    """Resolve the model ID from explicit argument, `GEMINI_MODEL` env var, or default."""
    load_dotenv(override=False)
    if explicit_model and explicit_model.strip():
        return explicit_model.strip()
    env_model = os.getenv("GEMINI_MODEL", "").strip()
    return env_model or DEFAULT_MODEL


def run_model(
    prompt: str,
    *,
    model: str | None = None,
    system_instruction: str | None = None,
    temperature: float = DEFAULT_TEMPERATURE,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    api_key: str | None = None,
    client: Any | None = None,
) -> dict[str, Any]:
    """Execute one controlled Gemini API call and return structured response metadata.

    Args:
        prompt: The user prompt string to send to the model.
        model: Specific Gemini model identifier. Defaults to `GEMINI_MODEL` or `DEFAULT_MODEL`.
        system_instruction: Optional system prompt string (e.g., S0 or S1).
        temperature: Sampling temperature (0.0 for maximally deterministic outputs).
        max_output_tokens: Maximum number of output tokens to generate.
        api_key: Optional explicit API key (defaults to `GEMINI_API_KEY` from env/`.env`).
        client: Optional pre-built SDK client (primarily for deterministic unit testing).

    Returns:
        A JSON-serializable dictionary containing model ID, timestamp, generation
        parameters, raw response text, token usage, and explicit error details if failed.
    """
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Prompt must be a non-empty string.")

    model_id = resolve_model_id(model)
    timestamp = _utc_now_iso()
    generation_config = {
        "temperature": temperature,
        "max_output_tokens": max_output_tokens,
    }

    base_record: dict[str, Any] = {
        "provider": "gemini",
        "model": model_id,
        "model_version": None,
        "timestamp_utc": timestamp,
        "latency_ms": None,
        "generation_config": generation_config,
        "system_instruction": system_instruction,
        "raw_response": None,
        "finish_reason": None,
        "api_status": "ERROR",
        "error_type": None,
        "error_message": None,
        "usage_metadata": None,
    }

    resolved_key = resolve_api_key(api_key)
    if client is None and not resolved_key:
        base_record["error_type"] = "MISSING_API_KEY"
        base_record["error_message"] = (
            "GEMINI_API_KEY is not configured. Copy .env.example to .env and add "
            "a valid Gemini API key from https://aistudio.google.com/apikey."
        )
        return base_record

    start = time.perf_counter()
    try:
        from google import genai
        from google.genai import types

        sdk_client = client if client is not None else genai.Client(api_key=resolved_key)

        config_kwargs: dict[str, Any] = {
            "temperature": temperature,
            "max_output_tokens": max_output_tokens,
        }
        if system_instruction is not None:
            config_kwargs["system_instruction"] = system_instruction

        config = types.GenerateContentConfig(**config_kwargs)

        response = sdk_client.models.generate_content(
            model=model_id,
            contents=prompt,
            config=config,
        )
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)

        raw_text = getattr(response, "text", None)
        base_record["latency_ms"] = elapsed_ms
        base_record["model_version"] = getattr(response, "model_version", None)
        base_record["raw_response"] = raw_text
        base_record["finish_reason"] = _extract_finish_reason(response)
        base_record["usage_metadata"] = _extract_usage(response)
        base_record["api_status"] = "OK"
        return base_record

    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        base_record["latency_ms"] = elapsed_ms
        base_record["error_type"] = type(exc).__name__
        base_record["error_message"] = _sanitize_error(str(exc), resolved_key)
        return base_record


def list_available_models(api_key: str | None = None) -> list[str]:
    """Return model names accessible to the configured Gemini API key."""
    resolved_key = resolve_api_key(api_key)
    if not resolved_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not configured. Copy .env.example to .env first."
        )
    from google import genai

    sdk_client = genai.Client(api_key=resolved_key)
    models = []
    for m in sdk_client.models.list():
        name = getattr(m, "name", None)
        if name:
            models.append(name)
    return sorted(models)


def main() -> int:
    """CLI entry point for a single harmless smoke test or listing available models."""
    parser = argparse.ArgumentParser(
        description="PressureTest Milestone 2: Single controlled Gemini API check."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=f"Gemini model ID to test (default: GEMINI_MODEL env var or {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List model IDs accessible to your GEMINI_API_KEY without generating text.",
    )
    args = parser.parse_args()

    if args.list_models:
        try:
            for name in list_available_models():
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
    result = run_model(smoke_prompt, model=args.model)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["api_status"] == "OK" else 1


if __name__ == "__main__":
    raise SystemExit(main())
