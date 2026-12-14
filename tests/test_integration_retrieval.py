"""Integration: the real ChromaDB index + MiniLM + BM25 must reproduce the pre-refactor rankings
for all 18 evaluation questions under all five Task 3 configurations (read-only; no LLM).

Run with:  python -m pytest -m integration
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from src.core.rag_config import DEFAULT_SETTINGS

pytestmark = pytest.mark.integration

FIXTURES = Path(__file__).parent / "fixtures"
SNAPSHOT = json.loads((FIXTURES / "retrieval_snapshot.json").read_text(encoding="utf-8"))
CACHE = Path(__file__).resolve().parents[1] / "evaluation" / "cache" / "pipeline_runs.jsonl"


@pytest.fixture(scope="module")
def retriever():
    import os
    root = Path(__file__).resolve().parents[1]
    if not (root / "chroma_db" / "chroma.sqlite3").exists():
        pytest.skip("chroma_db not present")
    previous = os.getcwd()
    os.chdir(root)  # Chroma needs the relative './chroma_db' path (non-ASCII parent folder)
    try:
        from src.retrieval.hybrid_retriever import CustomHybridRetriever, setup_hybrid_retriever
        yield CustomHybridRetriever(*setup_hybrid_retriever())
    finally:
        os.chdir(previous)


def _retrieve(retriever, question, top_k, fetch_k):
    from src.generation.rag_chain import retrieve_passages
    docs, _ = retrieve_passages(question, retriever, replace(DEFAULT_SETTINGS, top_k=top_k, fetch_k=fetch_k))
    return docs


@pytest.mark.parametrize("key", sorted(SNAPSHOT["results"]))
def test_retrieval_matches_pre_refactor_snapshot(retriever, key):
    config, question_id = key.split("|")
    top_k, fetch_k = SNAPSHOT["configs"][config]
    docs = _retrieve(retriever, SNAPSHOT["questions"][question_id], top_k, fetch_k)
    assert [d.metadata.get("chunk_id") for d in docs] == SNAPSHOT["results"][key]


def test_retrieval_matches_cached_task3_evaluation_runs(retriever):
    """The evaluated application (Task 3 cache) and the current code retrieve the same passages."""
    if not CACHE.exists():
        pytest.skip("evaluation cache not present")
    checked = 0
    for line in CACHE.read_text(encoding="utf-8").splitlines():
        run = json.loads(line)
        if run.get("error"):
            continue
        s = run["settings"]
        docs = _retrieve(retriever, run["question"], s["top_k"], s["fetch_k"])
        assert [d.metadata.get("chunk_id") for d in docs] == [p["chunk_id"] for p in run["retrieved"]], run["run_key"]
        checked += 1
    assert checked >= 50


def test_retrieved_documents_carry_citation_metadata(retriever):
    from src.generation.prompt_strategies import source_records
    docs = _retrieve(retriever, "According to UDHR Article 26, what education must be free?", 10, 30)
    records = source_records(docs)
    assert [r["id"] for r in records] == [f"S{i}" for i in range(1, 11)]
    assert all(r["title"] and r["chunk_id"] and r["source"].startswith("http") for r in records)
