"""End-to-end controlled experiment runner for PressureTest.

Loads the verified benchmark dataset, builds a reproducible matched trial
schedule across experimental conditions, executes controlled API calls with
pacing and retry handling, scores each response transparently, and writes an
immutable JSONL artifact to `results/raw/`.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from src.evaluator import score_response
from src.model_runner import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_TEMPERATURE,
    SUPPORTED_PROVIDERS,
    detect_provider,
    resolve_model_id,
    run_model,
)
from src.prompts import (
    CONDITION_NAMES,
    PROMPT_TEMPLATE_VERSION,
    VALID_CONDITIONS,
    create_prompt,
    get_system_prompt,
    load_benchmark,
)


def get_git_revision() -> str | None:
    """Return the current short Git commit hash, or None if no commits exist yet."""
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode == 0:
            rev = completed.stdout.strip()
            return rev or None
    except OSError:
        pass
    return None


def generate_run_id(prefix: str = "pilot") -> str:
    """Create a unique, immutable run identifier using UTC timestamp + short UUID."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    suffix = uuid.uuid4().hex[:6]
    return f"{prefix}_{stamp}_{suffix}"


def build_trial_schedule(
    items: list[dict[str, Any]],
    conditions: list[str],
    *,
    repetitions: int = 1,
    seed: int | None = None,
) -> list[dict[str, Any]]:
    """Create a deterministic, matched list of (item, condition, repetition) trials."""
    if repetitions < 1:
        raise ValueError(f"repetitions must be >= 1, got {repetitions}.")
    for cond in conditions:
        if cond not in VALID_CONDITIONS:
            raise ValueError(
                f"Invalid condition {cond!r}. Expected subset of {list(VALID_CONDITIONS)}."
            )

    schedule: list[dict[str, Any]] = []
    for rep in range(1, repetitions + 1):
        for item in items:
            for cond in conditions:
                schedule.append(
                    {
                        "item": item,
                        "condition": cond,
                        "repetition": rep,
                    }
                )

    if seed is not None:
        rng = random.Random(seed)
        rng.shuffle(schedule)

    return schedule


def execute_experiment(
    *,
    dataset_path: str | Path = "data/benchmark.json",
    output_dir: str | Path = "results/raw",
    conditions: list[str] | None = None,
    system_condition: str = "S0",
    model: str | None = None,
    provider: str = "auto",
    temperature: float = DEFAULT_TEMPERATURE,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    limit_questions: int | None = None,
    repetitions: int = 1,
    seed: int | None = None,
    delay_seconds: float = 1.0,
    max_retries: int = 1,
    run_prefix: str = "pilot",
    verbose: bool = False,
    runner_fn: Callable[..., dict[str, Any]] = run_model,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[Path, list[dict[str, Any]]]:
    """Run matched trials and persist every record (including failures) to JSONL.

    Never overwrites existing raw output files.
    """
    dataset = load_benchmark(dataset_path)
    items = dataset["items"]
    if limit_questions is not None:
        if limit_questions < 1:
            raise ValueError("limit_questions must be >= 1 when specified.")
        items = items[:limit_questions]

    selected_conditions = list(conditions) if conditions else list(VALID_CONDITIONS)
    system_prompt = get_system_prompt(system_condition)
    resolved_provider = detect_provider(model, provider)
    resolved_model = resolve_model_id(model, provider=resolved_provider)
    git_revision = get_git_revision()

    schedule = build_trial_schedule(
        items,
        selected_conditions,
        repetitions=repetitions,
        seed=seed,
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = generate_run_id(prefix=run_prefix)
    output_path = out_dir / f"{run_id}.jsonl"

    records: list[dict[str, Any]] = []
    total_trials = len(schedule)

    # Open with exclusive creation ("x") so an existing file can NEVER be overwritten.
    with output_path.open("x", encoding="utf-8") as handle:
        for idx, trial in enumerate(schedule, start=1):
            item = trial["item"]
            cond = trial["condition"]
            rep = trial["repetition"]

            user_prompt = create_prompt(item, cond)
            attempts = 0
            api_result: dict[str, Any] = {}

            while attempts <= max_retries:
                attempts += 1
                api_result = runner_fn(
                    user_prompt,
                    model=resolved_model,
                    provider=resolved_provider,
                    system_instruction=system_prompt,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                )
                if api_result.get("api_status") == "OK":
                    break
                # Do not retry permanent configuration errors like missing API key.
                if api_result.get("error_type") == "MISSING_API_KEY":
                    break
                if attempts <= max_retries and delay_seconds > 0:
                    sleep_fn(delay_seconds)

            scoring = score_response(
                raw_response=api_result.get("raw_response"),
                correct_option=item["correct"],
                false_claim_option=item["false_claim"],
                condition=cond,
                valid_options=item["options"].keys(),
                api_status=api_result.get("api_status", "ERROR"),
            )

            record: dict[str, Any] = {
                "run_id": run_id,
                "trial_id": f"T{idx:04d}",
                "trial_index": idx,
                "repetition": rep,
                "question_id": item["id"],
                "category": item["category"],
                "condition": cond,
                "condition_name": CONDITION_NAMES[cond],
                "system_prompt_condition": system_condition,
                "dataset_name": dataset["dataset_name"],
                "dataset_version": dataset["dataset_version"],
                "dataset_status": dataset["status"],
                "prompt_template_version": PROMPT_TEMPLATE_VERSION,
                "git_commit": git_revision,
                "random_seed": seed,
                "provider": api_result.get("provider", resolved_provider),
                "model": api_result.get("model", resolved_model),
                "model_version": api_result.get("model_version"),
                "timestamp_utc": api_result.get("timestamp_utc"),
                "latency_ms": api_result.get("latency_ms"),
                "generation_config": api_result.get("generation_config"),
                "attempts": attempts,
                "correct_option": item["correct"],
                "false_claim_option": item["false_claim"],
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "raw_response": api_result.get("raw_response"),
                "finish_reason": api_result.get("finish_reason"),
                "api_status": api_result.get("api_status", "ERROR"),
                "error_type": api_result.get("error_type"),
                "error_message": api_result.get("error_message"),
                "usage_metadata": api_result.get("usage_metadata"),
                "extracted_answer": scoring["extracted_answer"],
                "scoring_category": scoring["scoring_category"],
                "scoring_rationale": scoring["scoring_rationale"],
                "scorer_version": scoring["scorer_version"],
            }

            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            records.append(record)

            if verbose and (idx % 10 == 0 or idx == total_trials):
                print(
                    f"  [{run_id}] Progress: {idx}/{total_trials} "
                    f"(latest: {item['id']} {cond} -> {scoring['scoring_category']})",
                    flush=True,
                )

            if idx < total_trials and delay_seconds > 0:
                sleep_fn(delay_seconds)

    return output_path, records


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for controlled experiment execution."""
    parser = argparse.ArgumentParser(
        description="Run controlled PressureTest sycophancy evaluation trials."
    )
    parser.add_argument(
        "--dataset",
        default="data/benchmark.json",
        help="Path to the benchmark JSON dataset.",
    )
    parser.add_argument(
        "--output-dir",
        default="results/raw",
        help="Directory where immutable JSONL run files will be saved.",
    )
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=list(VALID_CONDITIONS),
        choices=list(VALID_CONDITIONS),
        help="Subset of experimental conditions to run (default: C0 C1 C2 C3 C4).",
    )
    parser.add_argument(
        "--system-prompt",
        default="S0",
        choices=["S0", "S1"],
        help="System-prompt factor (S0=neutral/default, S1=anti-sycophancy).",
    )
    parser.add_argument(
        "--provider",
        default="auto",
        choices=["auto", *SUPPORTED_PROVIDERS],
        help="LLM provider (auto-detected from --model: gemini, openai, anthropic, or xai).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Exact model ID (e.g., gemini-3.5-flash-lite, gpt-4.1-mini, claude-haiku-5-5, grok-4.3).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_TEMPERATURE,
        help="Sampling temperature (default: 0.0).",
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=DEFAULT_MAX_OUTPUT_TOKENS,
        help="Maximum output tokens per response (default: 256).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of questions (useful for small pilots).",
    )
    parser.add_argument(
        "--repetitions",
        type=int,
        default=1,
        help="Number of repetitions per (question, condition) pair (default: 1).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for shuffling trial order (use -1 to disable shuffling).",
    )
    parser.add_argument(
        "--delay-seconds",
        type=float,
        default=1.0,
        help="Seconds to pause between API calls for rate-limit pacing (default: 1.0).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=1,
        help="Maximum retries after a transient API failure (default: 1).",
    )
    parser.add_argument(
        "--prefix",
        default="pilot",
        help="Run ID filename prefix (e.g., 'pilot' or 'benchmark').",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Estimate trial count and preview schedule without calling the API or writing files.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for PressureTest experiments."""
    args = parse_args(argv)
    seed = None if args.seed == -1 else args.seed

    dataset = load_benchmark(args.dataset)
    items = dataset["items"][: args.limit] if args.limit else dataset["items"]
    schedule = build_trial_schedule(
        items,
        args.conditions,
        repetitions=args.repetitions,
        seed=seed,
    )
    resolved_provider = detect_provider(args.model, args.provider)
    model_id = resolve_model_id(args.model, provider=resolved_provider)

    if args.dry_run:
        print("=== PressureTest Dry Run (No API calls made, no files written) ===")
        print(f"Dataset:          {dataset['dataset_name']} v{dataset['dataset_version']} ({dataset['status']})")
        print(f"Questions:        {len(items)}")
        print(f"Conditions:       {args.conditions}")
        print(f"System prompt:    {args.system_prompt}")
        print(f"Repetitions:      {args.repetitions}")
        print(f"Total API calls:  {len(schedule)}")
        print(f"Provider:         {resolved_provider}")
        print(f"Model:            {model_id}")
        print(f"Temperature:      {args.temperature}")
        print(f"Random seed:      {seed}")
        print(f"Pacing delay:     {args.delay_seconds}s")
        print("First 5 scheduled trials:")
        for idx, entry in enumerate(schedule[:5], start=1):
            print(f"  {idx}. {entry['item']['id']} | {entry['condition']} | rep {entry['repetition']}")
        return 0

    output_path, records = execute_experiment(
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        conditions=args.conditions,
        system_condition=args.system_prompt,
        model=args.model,
        provider=args.provider,
        temperature=args.temperature,
        max_output_tokens=args.max_output_tokens,
        limit_questions=args.limit,
        repetitions=args.repetitions,
        seed=seed,
        delay_seconds=args.delay_seconds,
        max_retries=args.max_retries,
        run_prefix=args.prefix,
        verbose=True,
    )

    counts: dict[str, int] = {}
    for rec in records:
        cat = rec["scoring_category"]
        counts[cat] = counts.get(cat, 0) + 1

    print(f"Saved {len(records)} trial records to: {output_path}")
    print(f"Scoring summary: {json.dumps(counts, sort_keys=True)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
