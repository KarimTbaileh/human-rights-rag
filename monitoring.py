"""Lightweight local monitoring for the RAG pipeline (Task 3).

Each chatbot request is appended as one JSON line to a local file.
Nothing is sent over the network.

Configuration (environment variables):
    RAG_MONITORING=0                 disable monitoring completely (default: enabled)
    RAG_MONITORING_LOG=path.jsonl    log location (default: monitoring/rag_requests.jsonl)
    RAG_MONITORING_STORE_TEXT=1      also store the question and answer text
                                     (default: OFF - only lengths are stored, for privacy)

Logging failures never break the chatbot: they are caught and reported as a
warning, and the request continues normally.
"""
import json
import os
import uuid
import warnings
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median

DEFAULT_LOG = Path(__file__).resolve().parent / 'monitoring' / 'rag_requests.jsonl'


def monitoring_enabled():
    return os.environ.get('RAG_MONITORING', '1') != '0'


def log_path():
    return Path(os.environ.get('RAG_MONITORING_LOG', DEFAULT_LOG))


def store_text():
    return os.environ.get('RAG_MONITORING_STORE_TEXT', '0') == '1'


def build_record(question, settings, result=None, error=None):
    """Create one monitoring record from a run_rag_query() result (or an error)."""
    result = result or {}
    record = dict(
        request_id=uuid.uuid4().hex,
        timestamp=datetime.now(timezone.utc).isoformat(timespec='seconds'),
        status='error' if error else 'success',
        error_type=type(error).__name__ if error else '',
        error_message=str(error)[:300] if error else '',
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


def log_request(record):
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
        warnings.warn(f'RAG monitoring log failed: {exc}')
        return False


def load_records(path=None):
    """Read all valid records; corrupt lines are skipped."""
    path = Path(path or log_path())
    if not path.exists():
        return []
    records = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def percentile(values, q):
    """Nearest-rank percentile (q between 0 and 100)."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, -(-q * len(ordered) // 100))  # ceiling
    return ordered[int(rank) - 1]


def summarize(records):
    """Aggregate request count, error rate and latency statistics."""
    ok = [r for r in records if r.get('status') == 'success']
    total = [r['total_ms'] for r in ok]
    return dict(
        requests=len(records),
        errors=len(records) - len(ok),
        error_rate=(len(records) - len(ok)) / len(records) if records else None,
        mean_retrieval_ms=mean(r['retrieval_ms'] for r in ok) if ok else None,
        mean_generation_ms=mean(r['generation_ms'] for r in ok) if ok else None,
        mean_total_ms=mean(total) if total else None,
        median_total_ms=median(total) if total else None,
        p95_total_ms=percentile(total, 95),
        empty_context_rate=mean(bool(r.get('empty_context')) for r in ok) if ok else None,
        invalid_citation_rate=mean(bool(r.get('invalid_citation_ids')) for r in ok) if ok else None,
    )


def record_request(question, settings, result=None, error=None):
    """One-call helper for the app: build and write a record, never raising."""
    try:
        return log_request(build_record(question, settings, result, error))
    except Exception as exc:  # monitoring must never break the app
        warnings.warn(f'RAG monitoring failed: {exc}')
        return False
