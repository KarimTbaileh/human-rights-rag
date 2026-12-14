"""Lightweight local monitoring for the RAG pipeline (Task 3).

Each chatbot request is appended as one JSON line to a local file.
Nothing is sent over the network.

Configuration (environment variables):
    RAG_MONITORING=0                 disable monitoring completely (default: enabled)
    RAG_MONITORING_LOG=path.jsonl    log location (default: monitoring/rag_requests.jsonl)
    RAG_MONITORING_STORE_TEXT=1      also store the question and answer text
                                     (default: OFF - only lengths are stored, for privacy;
                                     the question is also redacted from error messages)

Logging failures never break the chatbot: they are caught and reported as a
warning, and the request continues normally.
"""
from __future__ import annotations

import json
import os
import uuid
import warnings
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from typing import Any

from src.core.rag_config import PROJECT_ROOT, RAGSettings

Record = dict[str, Any]

DEFAULT_LOG = PROJECT_ROOT / 'monitoring' / 'rag_requests.jsonl'  # unchanged location: <repo>/monitoring/


def monitoring_enabled() -> bool:
    return os.environ.get('RAG_MONITORING', '1') != '0'


def log_path() -> Path:
    return Path(os.environ.get('RAG_MONITORING_LOG', DEFAULT_LOG))


def store_text() -> bool:
    return os.environ.get('RAG_MONITORING_STORE_TEXT', '0') == '1'


def _error_message(error: BaseException, question: str | None) -> str:
    """Truncated exception text; the question is redacted unless text storage is enabled."""
    message = str(error)
    if question and not store_text():
        message = message.replace(question, '[question redacted]')
    return message[:300]


def build_record(question: str | None, settings: RAGSettings, result: dict[str, Any] | None = None,
                 error: BaseException | None = None) -> Record:
    """Create one monitoring record from a run_rag_query() result (or an error)."""
    result = result or {}
    record = dict(
        request_id=uuid.uuid4().hex,
        timestamp=datetime.now(timezone.utc).isoformat(timespec='seconds'),
        status='error' if error else 'success',
        error_type=type(error).__name__ if error else '',
        error_message=_error_message(error, question) if error else '',
        model=settings.model_name,
        prompt_strategy=settings.prompt_strategy,
        retrieval_method=settings.retrieval_method,
        top_k=settings.top_k,
        fetch_k=settings.fetch_k,
        num_retrieved=len(result.get('sources', [])),
        empty_context=bool(result) and not result.get('sources'),
        retrieval_ms=round(result.get('retrieval_ms', 0.0), 1),
        generation_ms=round(result.get('generation_ms', 0.0), 1),
        total_ms=round(result.get('total_ms', 0.0), 1),
        prompt_tokens=result.get('prompt_tokens'),
        completion_tokens=result.get('completion_tokens'),
        num_citations=len(result.get('cited_ids', [])),
        invalid_citation_ids=result.get('invalid_citation_ids', []),
        question_chars=len(question or ''),
        answer_chars=len(result.get('answer', '') or ''),
    )
    if store_text():
        record['question'] = question
        record['answer'] = result.get('answer', '')
    return record


def log_request(record: Record) -> bool:
    """Append a record to the JSONL log. Returns True on success, never raises."""
    if not monitoring_enabled():
        return False
    try:
        path = log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
        return True
    except Exception as exc:  # monitoring must never break the app
        warnings.warn(f'RAG monitoring log failed: {exc}', stacklevel=2)
        return False


def load_records(path: str | Path | None = None) -> list[Record]:
    """Read all valid records; corrupt or non-object lines are skipped."""
    path = Path(path or log_path())
    if not path.exists():
        return []
    records = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict):
                records.append(record)
    return records


def percentile(values: list[float], q: float) -> float | None:
    """Nearest-rank percentile (q between 0 and 100)."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, -(-q * len(ordered) // 100))  # ceiling
    return ordered[int(rank) - 1]


def _numbers(records: list[Record], field: str) -> list[float]:
    """Numeric values of a field, skipping records where it is missing (old or partial lines)."""
    return [r[field] for r in records if isinstance(r.get(field), (int, float))]


def _mean_or_none(values: list[float]) -> float | None:
    return mean(values) if values else None


def summarize(records: list[Record]) -> dict[str, Any]:
    """Aggregate request count, error rate and latency statistics."""
    ok = [r for r in records if r.get('status') == 'success']
    total = _numbers(ok, 'total_ms')
    return dict(
        requests=len(records),
        errors=len(records) - len(ok),
        error_rate=(len(records) - len(ok)) / len(records) if records else None,
        mean_retrieval_ms=_mean_or_none(_numbers(ok, 'retrieval_ms')),
        mean_generation_ms=_mean_or_none(_numbers(ok, 'generation_ms')),
        mean_total_ms=_mean_or_none(total),
        median_total_ms=median(total) if total else None,
        p95_total_ms=percentile(total, 95),
        empty_context_rate=mean(bool(r.get('empty_context')) for r in ok) if ok else None,
        invalid_citation_rate=mean(bool(r.get('invalid_citation_ids')) for r in ok) if ok else None,
    )


def record_request(question: str | None, settings: RAGSettings, result: dict[str, Any] | None = None,
                   error: BaseException | None = None) -> bool:
    """One-call helper for the app: build and write a record, never raising."""
    try:
        return log_request(build_record(question, settings, result, error))
    except Exception as exc:  # monitoring must never break the app
        warnings.warn(f'RAG monitoring failed: {exc}', stacklevel=2)
        return False
