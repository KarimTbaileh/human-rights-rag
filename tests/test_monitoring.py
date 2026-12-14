"""Monitoring event recording, privacy of logs, robustness and aggregation."""
from __future__ import annotations

import json
import warnings

import pytest

from src.core import monitoring
from src.core.rag_config import DEFAULT_SETTINGS

QUESTION = "What does my private case about Article 9 involve?"
RESULT = dict(answer="Answer text [S1] [S9]", sources=[{"id": "S1"}, {"id": "S2"}], retrieval_ms=12.34,
              generation_ms=5000.06, total_ms=5012.4, prompt_tokens=900, completion_tokens=50,
              cited_ids=["S1", "S9"], invalid_citation_ids=["S9"])


def test_success_record_fields():
    rec = monitoring.build_record(QUESTION, DEFAULT_SETTINGS, result=RESULT)
    assert rec["status"] == "success" and rec["error_type"] == "" and len(rec["request_id"]) == 32
    assert (rec["model"], rec["prompt_strategy"], rec["retrieval_method"]) == ("qwen2.5-coder:7b", "strict_json", "hybrid")
    assert (rec["top_k"], rec["fetch_k"], rec["num_retrieved"], rec["empty_context"]) == (10, 30, 2, False)
    assert (rec["retrieval_ms"], rec["generation_ms"], rec["total_ms"]) == (12.3, 5000.1, 5012.4)
    assert rec["num_citations"] == 2 and rec["invalid_citation_ids"] == ["S9"]
    assert rec["question_chars"] == len(QUESTION) and rec["answer_chars"] == len(RESULT["answer"])


def test_empty_context_is_flagged():
    rec = monitoring.build_record("q", DEFAULT_SETTINGS, result=dict(RESULT, sources=[]))
    assert rec["empty_context"] is True and rec["num_retrieved"] == 0


def test_error_record():
    rec = monitoring.build_record("q", DEFAULT_SETTINGS, error=ConnectionError("ollama down"))
    assert rec["status"] == "error" and rec["error_type"] == "ConnectionError"
    assert rec["error_message"] == "ollama down" and rec["empty_context"] is False and rec["total_ms"] == 0.0


def test_question_and_answer_text_are_not_stored_by_default():
    serialized = json.dumps(monitoring.build_record(QUESTION, DEFAULT_SETTINGS, result=RESULT))
    assert QUESTION not in serialized and RESULT["answer"] not in serialized
    assert "question" not in json.loads(serialized) and "answer" not in json.loads(serialized)


def test_text_is_stored_only_when_opted_in(monkeypatch):
    monkeypatch.setenv("RAG_MONITORING_STORE_TEXT", "1")
    rec = monitoring.build_record(QUESTION, DEFAULT_SETTINGS, result=RESULT)
    assert rec["question"] == QUESTION and rec["answer"] == RESULT["answer"]


def test_log_request_appends_jsonl(isolated_monitoring_log):
    assert monitoring.record_request("q1", DEFAULT_SETTINGS, result=RESULT) is True
    assert monitoring.record_request("q2", DEFAULT_SETTINGS, error=ValueError("x")) is True
    records = monitoring.load_records()
    assert [r["status"] for r in records] == ["success", "error"]
    assert monitoring.log_path() == isolated_monitoring_log


def test_monitoring_can_be_disabled(monkeypatch, isolated_monitoring_log):
    monkeypatch.setenv("RAG_MONITORING", "0")
    assert monitoring.record_request("q", DEFAULT_SETTINGS, result=RESULT) is False
    assert not isolated_monitoring_log.exists()


def test_logging_failure_never_raises(monkeypatch, tmp_path):
    monkeypatch.setenv("RAG_MONITORING_LOG", str(tmp_path))  # a directory: open() fails
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert monitoring.record_request("q", DEFAULT_SETTINGS, result=RESULT) is False
    assert any("monitoring" in str(w.message) for w in caught)


def test_load_records_skips_corrupt_lines(isolated_monitoring_log):
    isolated_monitoring_log.write_text('{"status": "success", "total_ms": 1}\nnot json\n\n', encoding="utf-8")
    assert monitoring.load_records() == [{"status": "success", "total_ms": 1}]


def test_load_records_missing_file(tmp_path):
    assert monitoring.load_records(tmp_path / "none.jsonl") == []


def test_percentile_nearest_rank():
    assert monitoring.percentile([], 95) is None
    assert monitoring.percentile([5], 95) == 5
    assert monitoring.percentile(list(range(1, 21)), 95) == 19
    assert monitoring.percentile(list(range(1, 101)), 50) == 50
    assert monitoring.percentile([3, 1, 2], 100) == 3


def test_summarize():
    records = [
        dict(status="success", retrieval_ms=10, generation_ms=90, total_ms=100, empty_context=False, invalid_citation_ids=[]),
        dict(status="success", retrieval_ms=30, generation_ms=270, total_ms=300, empty_context=True, invalid_citation_ids=["S9"]),
        dict(status="error"),
    ]
    s = monitoring.summarize(records)
    assert (s["requests"], s["errors"]) == (3, 1)
    assert s["error_rate"] == pytest.approx(1 / 3)
    assert (s["mean_retrieval_ms"], s["mean_generation_ms"], s["mean_total_ms"]) == (20, 180, 200)
    assert (s["median_total_ms"], s["p95_total_ms"]) == (200, 300)
    assert s["empty_context_rate"] == 0.5 and s["invalid_citation_rate"] == 0.5


def test_summarize_empty():
    s = monitoring.summarize([])
    assert s["requests"] == 0 and s["error_rate"] is None and s["p95_total_ms"] is None


# ------------------------------------------------------------------ regression tests for audit findings #3 and #4

def test_error_message_does_not_leak_question_text_by_default():
    rec = monitoring.build_record(QUESTION, DEFAULT_SETTINGS, error=ValueError(f"bad input: {QUESTION}"))
    assert QUESTION not in json.dumps(rec)
    assert rec["error_message"] == "bad input: [question redacted]" and rec["error_type"] == "ValueError"


def test_error_message_keeps_question_when_text_storage_is_opted_in(monkeypatch):
    monkeypatch.setenv("RAG_MONITORING_STORE_TEXT", "1")
    rec = monitoring.build_record(QUESTION, DEFAULT_SETTINGS, error=ValueError(f"bad: {QUESTION}"))
    assert rec["error_message"] == f"bad: {QUESTION}"


def test_load_records_skips_non_object_lines(isolated_monitoring_log):
    isolated_monitoring_log.write_text('42\n["x"]\n{"status": "error"}\n', encoding="utf-8")
    assert monitoring.load_records() == [{"status": "error"}]


def test_summarize_tolerates_records_with_missing_fields():
    s = monitoring.summarize([{"status": "success"}, {"status": "success", "total_ms": 100.0}, {}])
    assert s["requests"] == 3 and s["errors"] == 1
    assert s["mean_total_ms"] == 100.0 and s["mean_retrieval_ms"] is None
