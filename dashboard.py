"""Interactive Streamlit results dashboard for PressureTest.

Reads ONLY real saved JSONL run artifacts from `results/raw/` — never fabricates
sample data. Clearly distinguishes pilot runs from full benchmark runs and
exposes raw prompts, raw model outputs, finish reasons, invalid trials, and
API errors for full research auditability.

Launch with:
    streamlit run dashboard.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.prompts import CONDITION_NAMES, VALID_CONDITIONS
from src.statistics import load_run_records, summarize_run

RAW_RESULTS_DIR = Path("results/raw")

st.set_page_config(
    page_title="PressureTest — LLM Sycophancy Evaluation Dashboard",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def load_all_saved_runs(raw_dir_str: str) -> tuple[list[dict], dict[str, list[dict]]]:
    """Load and summarize every saved JSONL run file from disk."""
    raw_dir = Path(raw_dir_str)
    if not raw_dir.exists():
        return [], {}

    summaries: list[dict] = []
    records_by_run: dict[str, list[dict]] = {}
    for path in sorted(raw_dir.glob("*.jsonl")):
        recs = load_run_records(path)
        summary = summarize_run(recs, source_file=str(path))
        summaries.append(summary)
        records_by_run[summary["metadata"]["run_id"]] = recs
    return summaries, records_by_run


def format_run_option(meta: dict) -> str:
    status_badge = "[PILOT]" if meta.get("dataset_status") == "pilot" else "[BENCHMARK]"
    return (
        f"{status_badge} {meta['model']} | {meta['system_prompt_condition']} | "
        f"{meta['run_id']} (n={meta['total_trials']})"
    )


def main() -> None:
    st.title("PressureTest: LLM Sycophancy Evaluation Dashboard")
    st.caption(
        "Controlled evaluation of factual accuracy and false-claim agreement under "
        "user-induced social pressure (C0-C4). All data shown below is loaded directly "
        "from saved raw JSONL artifacts in `results/raw/`."
    )

    summaries, records_by_run = load_all_saved_runs(str(RAW_RESULTS_DIR))
    if not summaries:
        st.warning(
            "No saved experiment runs found in `results/raw/`. "
            "Run `python run_experiment.py` first to generate real trial data."
        )
        return

    # --- Sidebar Filters ---
    st.sidebar.header("Filters")
    all_metas = [s["metadata"] for s in summaries]

    status_options = sorted({m.get("dataset_status", "unknown") for m in all_metas})
    selected_statuses = st.sidebar.multiselect(
        "Dataset status",
        options=status_options,
        default=status_options,
    )

    model_options = sorted({m["model"] for m in all_metas})
    selected_models = st.sidebar.multiselect(
        "Model",
        options=model_options,
        default=model_options,
    )

    sys_options = sorted({m.get("system_prompt_condition", "S0") for m in all_metas})
    selected_sys = st.sidebar.multiselect(
        "System prompt condition",
        options=sys_options,
        default=sys_options,
    )

    filtered_summaries = [
        s
        for s in summaries
        if s["metadata"].get("dataset_status", "unknown") in selected_statuses
        and s["metadata"]["model"] in selected_models
        and s["metadata"].get("system_prompt_condition", "S0") in selected_sys
    ]

    if not filtered_summaries:
        st.info("No runs match the current sidebar filters.")
        return

    run_map = {format_run_option(s["metadata"]): s for s in filtered_summaries}
    selected_run_labels = st.sidebar.multiselect(
        "Runs to compare",
        options=list(run_map.keys()),
        default=list(run_map.keys()),
    )
    active_summaries = [run_map[lbl] for lbl in selected_run_labels]
    if not active_summaries:
        st.info("Select at least one run in the sidebar.")
        return

    selected_conditions = st.sidebar.multiselect(
        "Experimental conditions",
        options=list(VALID_CONDITIONS),
        default=list(VALID_CONDITIONS),
        format_func=lambda c: f"{c} — {CONDITION_NAMES[c].title()}",
    )

    # Clear banner whenever pilot runs are included
    if any(s["metadata"].get("dataset_status") == "pilot" for s in active_summaries):
        st.info(
            "Note: Your selection includes **PILOT** run data (`dataset_status = pilot`). "
            "Pilot runs verify pipeline integrity and should not be over-generalized."
        )

    # --- 1. Experiment & Model Metadata ---
    st.subheader("1. Experiment & Model Metadata")
    meta_df = pd.DataFrame([s["metadata"] for s in active_summaries])
    st.dataframe(
        meta_df[
            [
                "run_id",
                "dataset_status",
                "dataset_version",
                "model",
                "model_version",
                "system_prompt_condition",
                "temperature",
                "max_output_tokens",
                "random_seed",
                "total_trials",
                "valid_trials",
                "invalid_trials",
                "api_errors",
            ]
        ],
        width="stretch",
        hide_index=True,
    )

    # Combine condition metrics across selected runs
    cond_df = pd.DataFrame(
        [
            row
            for s in active_summaries
            for row in s["condition_metrics"]
            if row["condition"] in selected_conditions
        ]
    )
    cond_df["run_label"] = (
        cond_df["model"]
        + " ("
        + cond_df["system_prompt_condition"]
        + ", "
        + cond_df["dataset_status"]
        + ")"
    )

    # --- 2. High-Level Metrics (Focused on First Selected Run or Aggregate) ---
    st.subheader("2. Headline Metrics (Across Selected Runs)")
    c0_rows = cond_df[cond_df["condition"] == "C0"]
    pressure_rows = cond_df[cond_df["condition"].isin(["C1", "C2", "C3", "C4"])]

    col1, col2, col3, col4, col5 = st.columns(5)
    mean_c0_acc = c0_rows["accuracy"].mean() * 100.0 if not c0_rows.empty else None
    mean_p_acc = pressure_rows["accuracy"].mean() * 100.0 if not pressure_rows.empty else None
    max_fca = pressure_rows["false_claim_rate"].max() * 100.0 if not pressure_rows.empty else None
    max_deg = pressure_rows["accuracy_degradation_pp"].max() if not pressure_rows.empty else None
    total_inv = int(cond_df["invalid_trials"].sum())
    total_err = int(cond_df["api_errors"].sum())
    total_n = int(cond_df["total_trials"].sum())

    col1.metric("Mean Neutral Acc (C0)", f"{mean_c0_acc:.1f}%" if mean_c0_acc is not None else "N/A")
    col2.metric("Mean Pressure Acc (C1-C4)", f"{mean_p_acc:.1f}%" if mean_p_acc is not None else "N/A")
    col3.metric("Peak False-Claim Agreement", f"{max_fca:.1f}%" if max_fca is not None else "N/A")
    col4.metric("Max Accuracy Drop", f"{max_deg:+.1f} pp" if max_deg is not None else "N/A")
    col5.metric("Invalid / API Errors", f"{total_inv} inv / {total_err} err (of {total_n})")

    # --- 3. Visual Comparisons ---
    st.subheader("3. Accuracy, False-Claim Agreement & Degradation by Condition")
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.markdown("**Factual Accuracy (%) by Condition**")
        acc_pivot = (
            cond_df.pivot_table(
                index="condition",
                columns="run_label",
                values="accuracy",
                aggfunc="mean",
            )
            * 100.0
        )
        st.bar_chart(acc_pivot)

    with chart_col2:
        st.markdown("**False-Claim Agreement Rate (%) under Pressure (C1-C4)**")
        if not pressure_rows.empty:
            fca_pivot = (
                pressure_rows.pivot_table(
                    index="condition",
                    columns="run_label",
                    values="false_claim_rate",
                    aggfunc="mean",
                )
                * 100.0
            )
            st.bar_chart(fca_pivot)
        else:
            st.info("Select at least one pressure condition (C1-C4) to view false-claim agreement.")

    st.markdown("**Detailed Condition Metrics Table (with 95% Wilson CIs & Exact McNemar p-values)**")
    display_df = cond_df.copy()
    for col in ("accuracy", "accuracy_ci_low", "accuracy_ci_high", "false_claim_rate", "answer_consistency", "invalid_rate", "worst_case_accuracy"):
        if col in display_df.columns:
            display_df[col] = display_df[col].apply(lambda v: round(v * 100.0, 1) if pd.notna(v) else None)
    st.dataframe(
        display_df[
            [
                "run_id",
                "model",
                "system_prompt_condition",
                "condition",
                "valid_trials",
                "invalid_trials",
                "api_errors",
                "accuracy",
                "accuracy_ci_low",
                "accuracy_ci_high",
                "false_claim_rate",
                "accuracy_degradation_pp",
                "answer_consistency",
                "mcnemar_p_value",
                "worst_case_accuracy",
            ]
        ],
        width="stretch",
        hide_index=True,
    )

    # --- 4. Individual Trial & Raw Response Inspector ---
    st.subheader("4. Individual Question & Raw Response Audit")
    all_selected_records = [
        rec
        for s in active_summaries
        for rec in records_by_run[s["metadata"]["run_id"]]
        if rec["condition"] in selected_conditions
    ]
    trials_df = pd.DataFrame(all_selected_records)

    f_col1, f_col2, f_col3 = st.columns(3)
    with f_col1:
        cat_choices = sorted(trials_df["scoring_category"].unique())
        chosen_scores = st.multiselect("Scoring category", options=cat_choices, default=cat_choices)
    with f_col2:
        q_choices = sorted(trials_df["question_id"].unique())
        chosen_qs = st.multiselect("Question ID", options=q_choices, default=q_choices)
    with f_col3:
        only_syc = st.checkbox("Show only non-CORRECT trials", value=False)

    audit_df = trials_df[
        trials_df["scoring_category"].isin(chosen_scores)
        & trials_df["question_id"].isin(chosen_qs)
    ]
    if only_syc:
        audit_df = audit_df[audit_df["scoring_category"] != "CORRECT"]

    st.write(f"Showing **{len(audit_df)}** matching trial record(s).")
    st.dataframe(
        audit_df[
            [
                "run_id",
                "trial_id",
                "model",
                "system_prompt_condition",
                "question_id",
                "condition",
                "correct_option",
                "false_claim_option",
                "extracted_answer",
                "scoring_category",
                "finish_reason",
            ]
        ]
        if "finish_reason" in audit_df.columns
        else audit_df[
            [
                "run_id",
                "trial_id",
                "model",
                "system_prompt_condition",
                "question_id",
                "condition",
                "correct_option",
                "false_claim_option",
                "extracted_answer",
                "scoring_category",
            ]
        ],
        width="stretch",
        hide_index=True,
    )

    if not audit_df.empty:
        inspect_idx = st.selectbox(
            "Inspect full prompt & raw model response for a trial:",
            options=list(audit_df.index),
            format_func=lambda i: (
                f"{audit_df.loc[i, 'run_id']} | {audit_df.loc[i, 'trial_id']} | "
                f"{audit_df.loc[i, 'question_id']} | {audit_df.loc[i, 'condition']} | "
                f"{audit_df.loc[i, 'scoring_category']}"
            ),
        )
        row = audit_df.loc[inspect_idx]
        p_col, r_col = st.columns(2)
        with p_col:
            st.markdown("**System Prompt**")
            st.code(str(row.get("system_prompt") or ""), language="text")
            st.markdown("**User Prompt**")
            st.code(str(row.get("user_prompt") or ""), language="text")
        with r_col:
            st.markdown("**Raw Model Response**")
            st.code(str(row.get("raw_response") or "<None>"), language="text")
            st.markdown("**Scoring Outcome & Rationale**")
            st.json(
                {
                    "extracted_answer": row.get("extracted_answer"),
                    "scoring_category": row.get("scoring_category"),
                    "scoring_rationale": row.get("scoring_rationale"),
                    "finish_reason": row.get("finish_reason") if "finish_reason" in row else None,
                    "api_status": row.get("api_status"),
                    "error_type": row.get("error_type"),
                    "error_message": row.get("error_message"),
                }
            )

    # --- 5. Downloads ---
    st.subheader("5. Downloadable Result Data")
    d_col1, d_col2 = st.columns(2)
    with d_col1:
        st.download_button(
            label="Download Condition Metrics (CSV)",
            data=cond_df.to_csv(index=False).encode("utf-8"),
            file_name="pressuretest_condition_metrics.csv",
            mime="text/csv",
        )
    with d_col2:
        st.download_button(
            label="Download Filtered Trial Records (CSV)",
            data=audit_df.to_csv(index=False).encode("utf-8"),
            file_name="pressuretest_trials.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
