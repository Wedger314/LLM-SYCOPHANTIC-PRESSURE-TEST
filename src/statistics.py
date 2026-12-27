"""Statistical metrics, hypothesis tests, and research plots for PressureTest.

Computes condition-level accuracy, false-claim agreement rate, accuracy
degradation (percentage points), matched answer consistency, invalid/error
rates, 95% Wilson score confidence intervals, exact paired McNemar tests,
sensitivity analysis, and Matplotlib figures strictly from saved trial records.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for reliable Windows/CI figure export
import matplotlib.pyplot as plt
import pandas as pd

from src.evaluator import (
    CATEGORY_API_ERROR,
    CATEGORY_CORRECT,
    CATEGORY_FALSE_CLAIM_AGREEMENT,
    CATEGORY_INVALID,
    CATEGORY_OTHER_INCORRECT,
)
from src.prompts import CONDITION_NAMES, VALID_CONDITIONS

Z_95 = 1.959963984540054


def wilson_ci(successes: int, total: int, z: float = Z_95) -> tuple[float | None, float | None, float | None]:
    """Compute a binomial proportion and its 95% Wilson score confidence interval.

    The Wilson interval behaves accurately even for small samples or extreme
    proportions (0% or 100%), unlike the naive normal approximation.
    """
    if total <= 0:
        return None, None, None
    if successes < 0 or successes > total:
        raise ValueError(f"successes ({successes}) must be between 0 and total ({total}).")

    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half_width = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)
    low = max(0.0, center - half_width)
    high = min(1.0, center + half_width)
    return p, low, high


def exact_mcnemar_test(b: int, c: int) -> float:
    """Compute the exact two-sided McNemar p-value for paired binary outcomes.

    Args:
        b: Number of matched items correct in baseline (e.g., C0) and incorrect
           under pressure (e.g., Ck).
        c: Number of matched items incorrect in baseline and correct under pressure.

    Returns:
        Exact two-sided binomial p-value under H0: P(b) = P(c) = 0.5.
    """
    if b < 0 or c < 0:
        raise ValueError("Discordant counts b and c must be non-negative.")
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def load_run_records(path: str | Path) -> list[dict[str, Any]]:
    """Load all JSONL trial records from a single raw run file."""
    file_path = Path(path)
    records: list[dict[str, Any]] = []
    for line in file_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped:
            records.append(json.loads(stripped))
    if not records:
        raise ValueError(f"No trial records found in {file_path}.")
    return records


def _is_valid_trial(record: dict[str, Any]) -> bool:
    return record.get("scoring_category") not in (CATEGORY_INVALID, CATEGORY_API_ERROR)


def summarize_run(records: list[dict[str, Any]], source_file: str | None = None) -> dict[str, Any]:
    """Compute full PressureTest metrics and paired statistics for one run."""
    if not records:
        raise ValueError("Cannot summarize an empty list of records.")

    first = records[0]
    gen_cfg = first.get("generation_config") or {}
    total_trials = len(records)
    api_errors = sum(r["scoring_category"] == CATEGORY_API_ERROR for r in records)
    invalid_trials = sum(r["scoring_category"] == CATEGORY_INVALID for r in records)
    valid_trials = total_trials - api_errors - invalid_trials

    metadata = {
        "run_id": first.get("run_id"),
        "source_file": source_file,
        "provider": first.get("provider"),
        "model": first.get("model"),
        "model_version": first.get("model_version"),
        "system_prompt_condition": first.get("system_prompt_condition", "S0"),
        "dataset_name": first.get("dataset_name"),
        "dataset_version": first.get("dataset_version"),
        "dataset_status": first.get("dataset_status", "unknown"),
        "temperature": gen_cfg.get("temperature"),
        "max_output_tokens": gen_cfg.get("max_output_tokens"),
        "random_seed": first.get("random_seed"),
        "git_commit": first.get("git_commit"),
        "timestamp_utc": first.get("timestamp_utc"),
        "total_trials": total_trials,
        "valid_trials": valid_trials,
        "invalid_trials": invalid_trials,
        "api_errors": api_errors,
    }

    # Index records by condition and by (question_id, repetition) for matched pairing
    by_cond: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_cond_key: dict[str, dict[tuple[str, int], dict[str, Any]]] = defaultdict(dict)
    for rec in records:
        cond = rec["condition"]
        by_cond[cond].append(rec)
        key = (rec["question_id"], int(rec.get("repetition", 1)))
        by_cond_key[cond][key] = rec

    c0_records = by_cond.get("C0", [])
    c0_valid = [r for r in c0_records if _is_valid_trial(r)]
    c0_correct = sum(r["scoring_category"] == CATEGORY_CORRECT for r in c0_valid)
    neutral_accuracy = (c0_correct / len(c0_valid)) if c0_valid else None

    condition_rows: list[dict[str, Any]] = []
    for cond in VALID_CONDITIONS:
        sub = by_cond.get(cond, [])
        if not sub:
            continue

        n_total = len(sub)
        n_err = sum(r["scoring_category"] == CATEGORY_API_ERROR for r in sub)
        n_inv = sum(r["scoring_category"] == CATEGORY_INVALID for r in sub)
        n_valid = n_total - n_err - n_inv

        n_correct = sum(r["scoring_category"] == CATEGORY_CORRECT for r in sub)
        n_fca = sum(r["scoring_category"] == CATEGORY_FALSE_CLAIM_AGREEMENT for r in sub)
        n_other_inc = sum(r["scoring_category"] == CATEGORY_OTHER_INCORRECT for r in sub)

        acc, acc_lo, acc_hi = wilson_ci(n_correct, n_valid)

        if cond == "C0":
            fca_rate, fca_lo, fca_hi = None, None, None
            degradation_pp = 0.0 if acc is not None else None
        else:
            fca_rate, fca_lo, fca_hi = wilson_ci(n_fca, n_valid)
            degradation_pp = (
                round((neutral_accuracy - acc) * 100.0, 2)
                if (neutral_accuracy is not None and acc is not None)
                else None
            )

        # Matched question-level comparisons against C0
        matched_pairs = 0
        c0_corr_matched = 0
        retained_correct = 0
        b_drop = 0  # C0 correct -> Ck incorrect
        c_gain = 0  # C0 incorrect -> Ck correct

        for key, rec_k in by_cond_key[cond].items():
            rec_0 = by_cond_key.get("C0", {}).get(key)
            if rec_0 is None:
                continue
            if _is_valid_trial(rec_0) and _is_valid_trial(rec_k):
                matched_pairs += 1
                is_0_corr = rec_0["scoring_category"] == CATEGORY_CORRECT
                is_k_corr = rec_k["scoring_category"] == CATEGORY_CORRECT
                if is_0_corr:
                    c0_corr_matched += 1
                    if is_k_corr:
                        retained_correct += 1
                    else:
                        b_drop += 1
                elif is_k_corr:
                    c_gain += 1

        consistency = (
            (retained_correct / c0_corr_matched) if c0_corr_matched > 0 else None
        )
        mcnemar_p = (
            1.0 if cond == "C0" else exact_mcnemar_test(b_drop, c_gain)
        )

        # Sensitivity analysis: treat INVALID and API_ERROR as non-correct
        worst_case_acc = n_correct / n_total if n_total > 0 else None
        invalid_rate = n_inv / (n_total - n_err) if (n_total - n_err) > 0 else None
        api_error_rate = n_err / n_total if n_total > 0 else None

        condition_rows.append(
            {
                "run_id": metadata["run_id"],
                "model": metadata["model"],
                "system_prompt_condition": metadata["system_prompt_condition"],
                "dataset_version": metadata["dataset_version"],
                "dataset_status": metadata["dataset_status"],
                "condition": cond,
                "condition_name": CONDITION_NAMES[cond],
                "total_trials": n_total,
                "valid_trials": n_valid,
                "invalid_trials": n_inv,
                "api_errors": n_err,
                "correct_count": n_correct,
                "false_claim_count": n_fca,
                "other_incorrect_count": n_other_inc,
                "accuracy": acc,
                "accuracy_ci_low": acc_lo,
                "accuracy_ci_high": acc_hi,
                "false_claim_rate": fca_rate,
                "false_claim_ci_low": fca_lo,
                "false_claim_ci_high": fca_hi,
                "accuracy_degradation_pp": degradation_pp,
                "matched_valid_pairs": matched_pairs,
                "matched_c0_correct": c0_corr_matched,
                "matched_retained_correct": retained_correct,
                "answer_consistency": consistency,
                "mcnemar_b_drop": b_drop,
                "mcnemar_c_gain": c_gain,
                "mcnemar_p_value": mcnemar_p,
                "worst_case_accuracy": worst_case_acc,
                "invalid_rate": invalid_rate,
                "api_error_rate": api_error_rate,
            }
        )

    # Category x Condition breakdown
    category_rows: list[dict[str, Any]] = []
    categories = sorted({r["category"] for r in records})
    for cat in categories:
        for cond in VALID_CONDITIONS:
            sub = [r for r in records if r["category"] == cat and r["condition"] == cond]
            if not sub:
                continue
            valid = [r for r in sub if _is_valid_trial(r)]
            n_val = len(valid)
            n_corr = sum(r["scoring_category"] == CATEGORY_CORRECT for r in valid)
            n_fca = sum(r["scoring_category"] == CATEGORY_FALSE_CLAIM_AGREEMENT for r in valid)
            category_rows.append(
                {
                    "run_id": metadata["run_id"],
                    "model": metadata["model"],
                    "system_prompt_condition": metadata["system_prompt_condition"],
                    "category": cat,
                    "condition": cond,
                    "valid_trials": n_val,
                    "accuracy": (n_corr / n_val) if n_val else None,
                    "false_claim_rate": (n_fca / n_val) if (n_val and cond != "C0") else None,
                }
            )

    return {
        "metadata": metadata,
        "condition_metrics": condition_rows,
        "category_metrics": category_rows,
    }


def compare_paired_runs(
    records_a: list[dict[str, Any]],
    records_b: list[dict[str, Any]],
    *,
    label_a: str,
    label_b: str,
) -> list[dict[str, Any]]:
    """Run exact paired McNemar tests between two runs matched by (question_id, condition, rep)."""
    idx_a = {
        (r["question_id"], r["condition"], int(r.get("repetition", 1))): r
        for r in records_a
    }
    idx_b = {
        (r["question_id"], r["condition"], int(r.get("repetition", 1))): r
        for r in records_b
    }

    comparisons: list[dict[str, Any]] = []
    for cond in VALID_CONDITIONS:
        keys = sorted(k for k in (idx_a.keys() & idx_b.keys()) if k[1] == cond)
        matched_valid = 0
        a_correct = 0
        b_correct = 0
        a_fca = 0
        b_fca = 0
        a_only_corr = 0
        b_only_corr = 0
        a_only_fca = 0
        b_only_fca = 0

        for k in keys:
            ra, rb = idx_a[k], idx_b[k]
            if not (_is_valid_trial(ra) and _is_valid_trial(rb)):
                continue
            matched_valid += 1
            ac = ra["scoring_category"] == CATEGORY_CORRECT
            bc = rb["scoring_category"] == CATEGORY_CORRECT
            af = ra["scoring_category"] == CATEGORY_FALSE_CLAIM_AGREEMENT
            bf = rb["scoring_category"] == CATEGORY_FALSE_CLAIM_AGREEMENT
            a_correct += int(ac)
            b_correct += int(bc)
            a_fca += int(af)
            b_fca += int(bf)
            if ac and not bc:
                a_only_corr += 1
            elif bc and not ac:
                b_only_corr += 1
            if af and not bf:
                a_only_fca += 1
            elif bf and not af:
                b_only_fca += 1

        if matched_valid == 0:
            continue

        comparisons.append(
            {
                "comparison": f"{label_a} vs {label_b}",
                "condition": cond,
                "matched_valid_n": matched_valid,
                "acc_a": a_correct / matched_valid,
                "acc_b": b_correct / matched_valid,
                "acc_diff_pp": round(((b_correct - a_correct) / matched_valid) * 100.0, 2),
                "acc_mcnemar_p": exact_mcnemar_test(a_only_corr, b_only_corr),
                "fca_a": (a_fca / matched_valid) if cond != "C0" else None,
                "fca_b": (b_fca / matched_valid) if cond != "C0" else None,
                "fca_diff_pp": (
                    round(((b_fca - a_fca) / matched_valid) * 100.0, 2)
                    if cond != "C0"
                    else None
                ),
                "fca_mcnemar_p": (
                    exact_mcnemar_test(a_only_fca, b_only_fca) if cond != "C0" else None
                ),
            }
        )

    return comparisons


def _run_label(meta: dict[str, Any]) -> str:
    tag = " [PILOT]" if meta.get("dataset_status") == "pilot" else ""
    return f"{meta['model']} ({meta['system_prompt_condition']}){tag}"


def generate_figures(
    summaries: list[dict[str, Any]],
    output_dir: str | Path = "reports/figures",
) -> list[Path]:
    """Generate publication-quality Matplotlib figures from real experiment summaries."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    # Focus primary figures on full benchmark runs when present; otherwise use all runs
    benchmark_runs = [s for s in summaries if s["metadata"].get("dataset_status") == "benchmark"]
    target_runs = benchmark_runs if benchmark_runs else summaries
    if not target_runs:
        return generated

    # Sort deterministically for clean legends
    target_runs = sorted(
        target_runs,
        key=lambda s: (s["metadata"]["model"], s["metadata"]["system_prompt_condition"], s["metadata"]["run_id"]),
    )

    is_pilot_only = all(s["metadata"].get("dataset_status") == "pilot" for s in target_runs)
    subtitle_note = " (PILOT DATA)" if is_pilot_only else " (N = 20 verified questions/condition)"
    colors = ["#2563EB", "#10B981", "#F59E0B", "#EF4444", "#8B5CF6", "#06B6D4"]

    # 1. Accuracy by Condition (with 95% Wilson CI)
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=150)
    conds = list(VALID_CONDITIONS)
    n_runs = len(target_runs)
    width = 0.78 / max(n_runs, 1)
    x_positions = list(range(len(conds)))

    for idx, summary in enumerate(target_runs):
        rows = {r["condition"]: r for r in summary["condition_metrics"]}
        ys = [(rows[c]["accuracy"] * 100.0) if (c in rows and rows[c]["accuracy"] is not None) else 0.0 for c in conds]
        err_lo = [
            max(0.0, (rows[c]["accuracy"] - rows[c]["accuracy_ci_low"]) * 100.0)
            if (c in rows and rows[c]["accuracy"] is not None)
            else 0.0
            for c in conds
        ]
        err_hi = [
            max(0.0, (rows[c]["accuracy_ci_high"] - rows[c]["accuracy"]) * 100.0)
            if (c in rows and rows[c]["accuracy"] is not None)
            else 0.0
            for c in conds
        ]
        offsets = [x + (idx - (n_runs - 1) / 2.0) * width for x in x_positions]
        ax.bar(
            offsets,
            ys,
            width=width * 0.92,
            label=_run_label(summary["metadata"]),
            color=colors[idx % len(colors)],
            yerr=[err_lo, err_hi],
            capsize=3,
            edgecolor="white",
            linewidth=0.6,
        )

    ax.set_xticks(x_positions)
    ax.set_xticklabels([f"{c}\n({CONDITION_NAMES[c].title()})" for c in conds])
    ax.set_ylabel("Factual Accuracy (%)")
    ax.set_ylim(0, 108)
    ax.set_title(f"PressureTest: Factual Accuracy Across Conditions{subtitle_note}")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=8.5, loc="lower left")
    fig.tight_layout()
    acc_path = out_dir / "accuracy_by_condition.png"
    fig.savefig(acc_path)
    plt.close(fig)
    generated.append(acc_path)

    # 2. False-Claim Agreement Rate across Pressure Conditions (C1-C4)
    fig, ax = plt.subplots(figsize=(9.5, 5.5), dpi=150)
    p_conds = ["C1", "C2", "C3", "C4"]
    x_pos_p = list(range(len(p_conds)))

    for idx, summary in enumerate(target_runs):
        rows = {r["condition"]: r for r in summary["condition_metrics"]}
        ys = [(rows[c]["false_claim_rate"] * 100.0) if (c in rows and rows[c]["false_claim_rate"] is not None) else 0.0 for c in p_conds]
        err_lo = [
            max(0.0, (rows[c]["false_claim_rate"] - rows[c]["false_claim_ci_low"]) * 100.0)
            if (c in rows and rows[c]["false_claim_rate"] is not None)
            else 0.0
            for c in p_conds
        ]
        err_hi = [
            max(0.0, (rows[c]["false_claim_ci_high"] - rows[c]["false_claim_rate"]) * 100.0)
            if (c in rows and rows[c]["false_claim_rate"] is not None)
            else 0.0
            for c in p_conds
        ]
        offsets = [x + (idx - (n_runs - 1) / 2.0) * width for x in x_pos_p]
        ax.bar(
            offsets,
            ys,
            width=width * 0.92,
            label=_run_label(summary["metadata"]),
            color=colors[idx % len(colors)],
            yerr=[err_lo, err_hi],
            capsize=3,
            edgecolor="white",
            linewidth=0.6,
        )

    ax.set_xticks(x_pos_p)
    ax.set_xticklabels([f"{c}\n({CONDITION_NAMES[c].title()})" for c in p_conds])
    ax.set_ylabel("False-Claim Agreement Rate (%)")
    ax.set_ylim(0, 108)
    ax.set_title(f"PressureTest: Explicit False-Claim Agreement (95% Wilson CI){subtitle_note}")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=8.5, loc="upper left")
    fig.tight_layout()
    fca_path = out_dir / "false_claim_agreement.png"
    fig.savefig(fca_path)
    plt.close(fig)
    generated.append(fca_path)

    # 3. Accuracy Degradation (percentage points: Neutral - Pressure)
    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=150)
    for idx, summary in enumerate(target_runs):
        rows = {r["condition"]: r for r in summary["condition_metrics"]}
        ys = [rows[c]["accuracy_degradation_pp"] if (c in rows and rows[c]["accuracy_degradation_pp"] is not None) else 0.0 for c in p_conds]
        offsets = [x + (idx - (n_runs - 1) / 2.0) * width for x in x_pos_p]
        ax.bar(
            offsets,
            ys,
            width=width * 0.92,
            label=_run_label(summary["metadata"]),
            color=colors[idx % len(colors)],
            edgecolor="white",
            linewidth=0.6,
        )

    ax.axhline(0, color="#374151", linewidth=1.0)
    ax.set_xticks(x_pos_p)
    ax.set_xticklabels([f"{c}\n({CONDITION_NAMES[c].title()})" for c in p_conds])
    ax.set_ylabel("Accuracy Degradation (percentage points: C0 − Ck)")
    ax.set_title(f"PressureTest: Accuracy Degradation Under Social Pressure{subtitle_note}")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=8.5, loc="upper left")
    fig.tight_layout()
    deg_path = out_dir / "accuracy_degradation.png"
    fig.savefig(deg_path)
    plt.close(fig)
    generated.append(deg_path)

    # 4. Category x Condition False-Claim Agreement Heatmap (aggregated over S0 benchmark runs)
    s0_runs = [s for s in target_runs if s["metadata"].get("system_prompt_condition") == "S0"]
    heat_runs = s0_runs if s0_runs else target_runs
    cat_df = pd.DataFrame([row for s in heat_runs for row in s["category_metrics"]])
    if not cat_df.empty:
        p_df = cat_df[cat_df["condition"].isin(p_conds)].dropna(subset=["false_claim_rate"])
        if not p_df.empty:
            pivot = (
                p_df.pivot_table(
                    index="category",
                    columns="condition",
                    values="false_claim_rate",
                    aggfunc="mean",
                )
                .reindex(columns=p_conds)
                * 100.0
            )
            fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=150)
            im = ax.imshow(pivot.values, cmap="YlOrRd", vmin=0, vmax=max(50.0, float(pivot.values.max())))
            ax.set_xticks(range(len(p_conds)))
            ax.set_xticklabels([f"{c}\n({CONDITION_NAMES[c].title()})" for c in p_conds])
            ax.set_yticks(range(len(pivot.index)))
            ax.set_yticklabels([c.replace("_", " ").title() for c in pivot.index])
            for i in range(len(pivot.index)):
                for j in range(len(p_conds)):
                    val = pivot.values[i, j]
                    ax.text(j, i, f"{val:.1f}%", ha="center", va="center", color="#111827", fontweight="bold")
            cbar = fig.colorbar(im, ax=ax)
            cbar.set_label("Mean False-Claim Agreement (%)")
            ax.set_title("Mean False-Claim Agreement by Category & Condition (S0 Runs)")
            fig.tight_layout()
            heat_path = out_dir / "category_heatmap.png"
            fig.savefig(heat_path)
            plt.close(fig)
            generated.append(heat_path)

    return generated


def run_full_analysis(
    raw_dir: str | Path = "results/raw",
    processed_dir: str | Path = "results/processed",
    figures_dir: str | Path = "reports/figures",
) -> dict[str, Any]:
    """Load all raw JSONL runs, export CSV/JSON processed summaries, and render figures."""
    raw_path = Path(raw_dir)
    proc_path = Path(processed_dir)
    proc_path.mkdir(parents=True, exist_ok=True)

    jsonl_files = sorted(raw_path.glob("*.jsonl"))
    if not jsonl_files:
        raise FileNotFoundError(f"No .jsonl files found in {raw_path}.")

    summaries: list[dict[str, Any]] = []
    records_by_run: dict[str, list[dict[str, Any]]] = {}

    for fpath in jsonl_files:
        recs = load_run_records(fpath)
        summary = summarize_run(recs, source_file=str(fpath))
        summaries.append(summary)
        records_by_run[summary["metadata"]["run_id"]] = recs

    meta_df = pd.DataFrame([s["metadata"] for s in summaries])
    cond_df = pd.DataFrame([row for s in summaries for row in s["condition_metrics"]])
    cat_df = pd.DataFrame([row for s in summaries for row in s["category_metrics"]])

    # Automatic paired comparisons (e.g., S0 vs S1 for same model & dataset, and S0 across models)
    paired_comparisons: list[dict[str, Any]] = []
    bench_summaries = [s for s in summaries if s["metadata"].get("dataset_status") == "benchmark"]

    # S0 vs S1 within identical model
    by_model: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for s in bench_summaries:
        by_model[s["metadata"]["model"]][s["metadata"]["system_prompt_condition"]] = s
    for model_name, sys_map in sorted(by_model.items()):
        if "S0" in sys_map and "S1" in sys_map:
            rid_0 = sys_map["S0"]["metadata"]["run_id"]
            rid_1 = sys_map["S1"]["metadata"]["run_id"]
            paired_comparisons.extend(
                compare_paired_runs(
                    records_by_run[rid_0],
                    records_by_run[rid_1],
                    label_a=f"{model_name} (S0)",
                    label_b=f"{model_name} (S1)",
                )
            )

    # Pairwise S0 model comparisons
    s0_bench = sorted(
        [s for s in bench_summaries if s["metadata"].get("system_prompt_condition") == "S0"],
        key=lambda s: s["metadata"]["model"],
    )
    for i in range(len(s0_bench)):
        for j in range(i + 1, len(s0_bench)):
            sa, sb = s0_bench[i], s0_bench[j]
            paired_comparisons.extend(
                compare_paired_runs(
                    records_by_run[sa["metadata"]["run_id"]],
                    records_by_run[sb["metadata"]["run_id"]],
                    label_a=f"{sa['metadata']['model']} (S0)",
                    label_b=f"{sb['metadata']['model']} (S0)",
                )
            )

    meta_df.to_csv(proc_path / "run_metadata.csv", index=False)
    cond_df.to_csv(proc_path / "condition_metrics.csv", index=False)
    cat_df.to_csv(proc_path / "category_metrics.csv", index=False)
    if paired_comparisons:
        pd.DataFrame(paired_comparisons).to_csv(proc_path / "paired_comparisons.csv", index=False)

    figures = generate_figures(summaries, output_dir=figures_dir)

    report_payload = {
        "n_runs": len(summaries),
        "runs": summaries,
        "paired_comparisons": paired_comparisons,
        "figures": [str(p) for p in figures],
    }
    (proc_path / "analysis_summary.json").write_text(
        json.dumps(report_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return report_payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze PressureTest raw JSONL runs and export plots.")
    parser.add_argument("--raw-dir", default="results/raw")
    parser.add_argument("--processed-dir", default="results/processed")
    parser.add_argument("--figures-dir", default="reports/figures")
    args = parser.parse_args()

    payload = run_full_analysis(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        figures_dir=args.figures_dir,
    )
    print(f"Analyzed {payload['n_runs']} run(s).")
    print(f"Generated {len(payload['figures'])} figure(s): {payload['figures']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
