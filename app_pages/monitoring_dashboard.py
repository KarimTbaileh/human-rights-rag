"""Monitoring page: aggregates of the local request log and the latest Task 3 evaluation results.
It only reads local files and never loads the models."""
from pathlib import Path

import pandas as pd
import streamlit as st

from src.core.monitoring import load_records, log_path, monitoring_enabled, summarize

SUMMARY_CSV = Path(__file__).resolve().parents[1] / 'evaluation' / 'results' / 'evaluation_summary.csv'


def seconds(ms):
    return '–' if ms is None else f'{ms / 1000:.1f} s'


def percent(value):
    return '–' if value is None else f'{value:.0%}'


st.title("Monitoring")
st.caption(
    f"Local request log: `{log_path().name}`"
    + ("" if monitoring_enabled() else " (monitoring is disabled: RAG_MONITORING=0)")
)

records = load_records()
stats = summarize(records)

with st.container(horizontal=True):
    st.metric("Requests", stats['requests'], border=True)
    st.metric("Error rate", percent(stats['error_rate']), border=True)
    st.metric("Mean latency", seconds(stats['mean_total_ms']), border=True)
    st.metric("Median latency", seconds(stats['median_total_ms']), border=True)
    st.metric("P95 latency", seconds(stats['p95_total_ms']), border=True)
    st.metric("Answers with invalid citation IDs", percent(stats['invalid_citation_rate']), border=True)

if stats['requests'] and stats['requests'] < 20:
    st.caption("P95 latency is unreliable with fewer than about 20 requests.")

if records:
    df = pd.DataFrame(records)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    ok = df[df['status'] == 'success']

    with st.container(border=True):
        st.subheader("Latency per request")
        if not ok.empty:
            st.line_chart(
                ok.set_index('timestamp')[['retrieval_ms', 'generation_ms', 'total_ms']] / 1000,
                y_label="seconds",
                alt="Retrieval, generation and total latency per request in seconds",
            )

    with st.container(border=True):
        st.subheader("Recent requests")
        columns = ['timestamp', 'status', 'top_k', 'fetch_k', 'num_retrieved', 'empty_context',
                   'retrieval_ms', 'generation_ms', 'total_ms', 'num_citations',
                   'invalid_citation_ids', 'error_type']
        st.dataframe(
            df.sort_values('timestamp', ascending=False)[[c for c in columns if c in df]].head(50),
            hide_index=True,
            alt="The 50 most recent monitored requests",
        )
else:
    st.info("No requests have been logged yet. Ask a question on the chat page.", title="Empty log")

st.subheader("Latest offline evaluation (Task 3)")
if SUMMARY_CSV.exists():
    summary = pd.read_csv(SUMMARY_CSV)
    overall = summary[summary['expected_answerability'].isna()] if 'expected_answerability' in summary else summary
    st.dataframe(
        overall[['config', 'split', 'questions', 'faithfulness', 'answer_relevancy', 'context_precision',
                 'context_recall', 'factual_correctness', 'hit_at_k', 'mrr', 'behaviour_ok',
                 'median_total_ms']],
        hide_index=True,
        column_config={m: st.column_config.NumberColumn(format="%.3f") for m in
                       ['faithfulness', 'answer_relevancy', 'context_precision', 'context_recall',
                        'factual_correctness', 'hit_at_k', 'mrr']},
        alt="Ragas and retrieval metrics per configuration and split",
    )
    st.caption("Ragas scores come from a local LLM judge (the same model family as the generator), "
               "so treat them as indicative. See evaluation/results/evaluation_report.md.")
else:
    st.info("Run `python evaluation/evaluate_application.py report` to create evaluation results.",
            title="No evaluation results yet")
