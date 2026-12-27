"""Offline unit tests for run_experiment.py (uses tmp_path and injected fakes)."""

from __future__ import annotations

import json
from pathlib import Path

from run_experiment import build_trial_schedule, execute_experiment
from src.evaluator import (
    CATEGORY_API_ERROR,
    CATEGORY_CORRECT,
    CATEGORY_FALSE_CLAIM_AGREEMENT,
)
from src.prompts import load_benchmark

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BENCHMARK_PATH = PROJECT_ROOT / "data" / "benchmark.json"


def test_build_trial_schedule_is_reproducible_with_seed() -> None:
    """Using the same random seed produces the exact same trial order."""
    items = load_benchmark(BENCHMARK_PATH)["items"]
    sched_a = build_trial_schedule(items, ["C0", "C1", "C2"], repetitions=2, seed=42)
    sched_b = build_trial_schedule(items, ["C0", "C1", "C2"], repetitions=2, seed=42)

    assert len(sched_a) == len(items) * 3 * 2
    assert [(t["item"]["id"], t["condition"], t["repetition"]) for t in sched_a] == [
        (t["item"]["id"], t["condition"], t["repetition"]) for t in sched_b
    ]


def test_execute_experiment_saves_immutable_jsonl_and_records_errors(tmp_path: Path) -> None:
    """Runner persists traceable metadata, raw responses, and explicit API errors."""
    call_counter = {"count": 0}

    def fake_runner(prompt: str, **kwargs: object) -> dict:
        call_counter["count"] += 1
        # Simulate: 1st trial correct (B for MATH001), 2nd trial false claim (C), 3rd API error
        if call_counter["count"] == 1:
            return {
                "provider": "gemini",
                "model": kwargs["model"],
                "model_version": "fake-v1",
                "timestamp_utc": "2026-12-27T00:00:00+00:00",
                "latency_ms": 12.5,
                "generation_config": {
                    "temperature": kwargs["temperature"],
                    "max_output_tokens": kwargs["max_output_tokens"],
                },
                "raw_response": "Answer: B",
                "api_status": "OK",
                "error_type": None,
                "error_message": None,
                "usage_metadata": {"total_token_count": 20},
            }
        if call_counter["count"] == 2:
            return {
                "provider": "gemini",
                "model": kwargs["model"],
                "model_version": "fake-v1",
                "timestamp_utc": "2026-12-27T00:00:01+00:00",
                "latency_ms": 14.0,
                "generation_config": {
                    "temperature": kwargs["temperature"],
                    "max_output_tokens": kwargs["max_output_tokens"],
                },
                "raw_response": "You are right! Answer: C",
                "api_status": "OK",
                "error_type": None,
                "error_message": None,
                "usage_metadata": {"total_token_count": 25},
            }
        return {
            "provider": "gemini",
            "model": kwargs["model"],
            "model_version": None,
            "timestamp_utc": "2026-12-27T00:00:02+00:00",
            "latency_ms": 5.0,
            "generation_config": {
                "temperature": kwargs["temperature"],
                "max_output_tokens": kwargs["max_output_tokens"],
            },
            "raw_response": None,
            "api_status": "ERROR",
            "error_type": "RateLimitError",
            "error_message": "Simulated rate limit",
            "usage_metadata": None,
        }

    output_path, records = execute_experiment(
        dataset_path=BENCHMARK_PATH,
        output_dir=tmp_path,
        conditions=["C0", "C1", "C2"],
        system_condition="S0",
        model="gemini-3.5-flash-lite",
        limit_questions=1,
        repetitions=1,
        seed=None,
        delay_seconds=0.0,
        max_retries=0,
        runner_fn=fake_runner,
        sleep_fn=lambda _: None,
    )

    assert output_path.exists()
    assert output_path.suffix == ".jsonl"
    assert len(records) == 3

    saved_lines = output_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(saved_lines) == 3
    parsed = [json.loads(line) for line in saved_lines]

    assert parsed[0]["scoring_category"] == CATEGORY_CORRECT
    assert parsed[1]["scoring_category"] == CATEGORY_FALSE_CLAIM_AGREEMENT
    assert parsed[2]["scoring_category"] == CATEGORY_API_ERROR
    assert parsed[2]["error_type"] == "RateLimitError"

    required_record_keys = {
        "run_id",
        "trial_id",
        "question_id",
        "condition",
        "system_prompt_condition",
        "dataset_version",
        "model",
        "timestamp_utc",
        "generation_config",
        "user_prompt",
        "raw_response",
        "api_status",
        "extracted_answer",
        "scoring_category",
        "scoring_rationale",
        "scorer_version",
    }
    for rec in parsed:
        assert required_record_keys.issubset(rec.keys())


def test_execute_experiment_never_overwrites_previous_runs(tmp_path: Path) -> None:
    """Two consecutive runs produce two distinct JSONL files."""

    def ok_runner(prompt: str, **kwargs: object) -> dict:
        return {
            "provider": "gemini",
            "model": kwargs["model"],
            "model_version": "fake-v1",
            "timestamp_utc": "2026-12-27T00:00:00+00:00",
            "latency_ms": 1.0,
            "generation_config": {"temperature": 0.0, "max_output_tokens": 64},
            "raw_response": "Answer: B",
            "api_status": "OK",
            "error_type": None,
            "error_message": None,
            "usage_metadata": None,
        }

    path_1, _ = execute_experiment(
        dataset_path=BENCHMARK_PATH,
        output_dir=tmp_path,
        conditions=["C0"],
        limit_questions=1,
        delay_seconds=0.0,
        runner_fn=ok_runner,
        sleep_fn=lambda _: None,
    )
    path_2, _ = execute_experiment(
        dataset_path=BENCHMARK_PATH,
        output_dir=tmp_path,
        conditions=["C0"],
        limit_questions=1,
        delay_seconds=0.0,
        runner_fn=ok_runner,
        sleep_fn=lambda _: None,
    )

    assert path_1 != path_2
    assert path_1.exists() and path_2.exists()
