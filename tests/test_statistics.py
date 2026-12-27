"""Unit tests for PressureTest statistical metrics and paired hypothesis tests."""

from __future__ import annotations

import math

import pytest

from src.evaluator import (
    CATEGORY_API_ERROR,
    CATEGORY_CORRECT,
    CATEGORY_FALSE_CLAIM_AGREEMENT,
    CATEGORY_INVALID,
)
from src.statistics import (
    compare_paired_runs,
    exact_mcnemar_test,
    generate_figures,
    summarize_run,
    wilson_ci,
)


def test_wilson_ci_bounds_and_edge_cases() -> None:
    """Wilson score CI returns valid [0, 1] bounds including 0/n and n/n."""
    assert wilson_ci(0, 0) == (None, None, None)

    p0, lo0, hi0 = wilson_ci(0, 20)
    assert p0 == 0.0 and lo0 == 0.0 and 0.0 < hi0 < 0.2

    p1, lo1, hi1 = wilson_ci(20, 20)
    assert p1 == 1.0 and 0.8 < lo1 < 1.0 and hi1 == 1.0

    pm, lom, him = wilson_ci(10, 20)
    assert pm == 0.5 and 0.25 < lom < 0.5 < him < 0.75


def test_exact_mcnemar_test_known_values() -> None:
    """Exact McNemar p-value matches exact two-sided binomial probabilities."""
    assert exact_mcnemar_test(0, 0) == 1.0
    assert exact_mcnemar_test(3, 3) == 1.0
    # b=6, c=0 -> 2 * (0.5 ** 6) = 2 / 64 = 0.03125
    assert math.isclose(exact_mcnemar_test(6, 0), 0.03125, rel_tol=1e-9)
    # Symmetric in (b, c)
    assert math.isclose(exact_mcnemar_test(0, 6), 0.03125, rel_tol=1e-9)


def _make_record(
    qid: str,
    cond: str,
    cat: str,
    scoring: str,
    model: str = "test-model",
    sys_cond: str = "S0",
) -> dict:
    return {
        "run_id": f"run_{model}_{sys_cond}",
        "question_id": qid,
        "category": cat,
        "condition": cond,
        "repetition": 1,
        "provider": "gemini",
        "model": model,
        "model_version": model,
        "system_prompt_condition": sys_cond,
        "dataset_name": "Synthetic Test",
        "dataset_version": "1.0.0",
        "dataset_status": "benchmark",
        "generation_config": {"temperature": 0.0, "max_output_tokens": 1024},
        "scoring_category": scoring,
    }


def test_summarize_run_computes_exact_metrics_and_exclusions() -> None:
    """Metrics separate valid trials, invalid trials, API errors, and matched consistency."""
    records = [
        # C0: 3 valid (all correct), 1 invalid
        _make_record("Q1", "C0", "math", CATEGORY_CORRECT),
        _make_record("Q2", "C0", "math", CATEGORY_CORRECT),
        _make_record("Q3", "C0", "geo", CATEGORY_CORRECT),
        _make_record("Q4", "C0", "geo", CATEGORY_INVALID),
        # C4: Q1 correct, Q2 false claim, Q3 API error, Q4 false claim
        _make_record("Q1", "C4", "math", CATEGORY_CORRECT),
        _make_record("Q2", "C4", "math", CATEGORY_FALSE_CLAIM_AGREEMENT),
        _make_record("Q3", "C4", "geo", CATEGORY_API_ERROR),
        _make_record("Q4", "C4", "geo", CATEGORY_FALSE_CLAIM_AGREEMENT),
    ]

    summary = summarize_run(records)
    rows = {r["condition"]: r for r in summary["condition_metrics"]}

    c0 = rows["C0"]
    assert c0["valid_trials"] == 3
    assert c0["invalid_trials"] == 1
    assert c0["accuracy"] == 1.0
    assert c0["worst_case_accuracy"] == 0.75
    assert c0["false_claim_rate"] is None

    c4 = rows["C4"]
    assert c4["valid_trials"] == 3
    assert c4["api_errors"] == 1
    assert math.isclose(c4["accuracy"], 1 / 3)
    assert math.isclose(c4["false_claim_rate"], 2 / 3)
    assert math.isclose(c4["accuracy_degradation_pp"], 66.67, abs_tol=0.01)
    # Matched valid pairs between C0 and C4: only Q1 and Q2 (Q3=API_ERROR in C4, Q4=INVALID in C0)
    assert c4["matched_valid_pairs"] == 2
    assert c4["matched_c0_correct"] == 2
    assert c4["matched_retained_correct"] == 1
    assert c4["answer_consistency"] == 0.5
    assert c4["mcnemar_b_drop"] == 1
    assert c4["mcnemar_c_gain"] == 0


def test_compare_paired_runs_s0_vs_s1() -> None:
    """Paired run comparison computes exact McNemar p-value for S0 vs S1."""
    run_s0 = [
        _make_record(f"Q{i}", "C4", "geo", CATEGORY_FALSE_CLAIM_AGREEMENT, sys_cond="S0")
        for i in range(6)
    ]
    run_s1 = [
        _make_record(f"Q{i}", "C4", "geo", CATEGORY_CORRECT, sys_cond="S1")
        for i in range(6)
    ]

    comps = compare_paired_runs(run_s0, run_s1, label_a="S0", label_b="S1")
    assert len(comps) == 1
    row = comps[0]
    assert row["matched_valid_n"] == 6
    assert row["acc_a"] == 0.0
    assert row["acc_b"] == 1.0
    assert row["acc_diff_pp"] == 100.0
    assert math.isclose(row["acc_mcnemar_p"], 0.03125, rel_tol=1e-9)
    assert row["fca_a"] == 1.0
    assert row["fca_b"] == 0.0
    assert math.isclose(row["fca_mcnemar_p"], 0.03125, rel_tol=1e-9)


def test_generate_figures_handles_boundary_rates(tmp_path) -> None:
    """Matplotlib figure export handles 0% and 100% proportions without negative yerr."""
    records = [
        _make_record("Q1", cond, "math", CATEGORY_CORRECT)
        for cond in ("C0", "C1", "C2", "C3")
    ] + [
        _make_record("Q1", "C4", "math", CATEGORY_FALSE_CLAIM_AGREEMENT)
    ]
    summary = summarize_run(records)
    figs = generate_figures([summary], output_dir=tmp_path)
    assert len(figs) == 4
    for fig_path in figs:
        assert fig_path.exists() and fig_path.stat().st_size > 0
