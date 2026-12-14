"""Shared fixtures. Unit tests use fakes only; integration tests open real resources read-only."""
from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

# Never reach the network from tests (embeddings must come from the local HF cache).
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")


@pytest.fixture(autouse=True)
def isolated_monitoring_log(tmp_path, monkeypatch):
    """No test may ever touch the user's private monitoring/rag_requests.jsonl."""
    monkeypatch.setenv("RAG_MONITORING_LOG", str(tmp_path / "requests.jsonl"))
    monkeypatch.delenv("RAG_MONITORING", raising=False)
    monkeypatch.delenv("RAG_MONITORING_STORE_TEXT", raising=False)
    return tmp_path / "requests.jsonl"


def make_doc(chunk_id: str, text: str = "", title: str = "Doc", url: str = "http://x") -> Document:
    return Document(page_content=text or f"text of {chunk_id}",
                    metadata={"chunk_id": chunk_id, "document_title": title, "source_url": url})


class FakeStore:
    """Stands in for langchain_chroma.Chroma: returns a fixed dense ranking."""

    def __init__(self, ranking: list[Document]):
        self.ranking = ranking
        self.calls: list[tuple[str, int]] = []

    def similarity_search(self, query: str, k: int):
        self.calls.append((query, k))
        return self.ranking[:k]


class FakeBM25Vectorizer:
    def __init__(self, ranking: list[Document]):
        self.ranking = ranking
        self.calls: list[tuple[list[str], int]] = []

    def get_top_n(self, tokens, docs, n):
        self.calls.append((tokens, n))
        return self.ranking[:n]


def fake_hybrid(dense: list[Document], keyword: list[Document]):
    """Build a CustomHybridRetriever around fake dense and BM25 rankings."""
    from src.retrieval.hybrid_retriever import CustomHybridRetriever

    store = FakeStore(dense)
    bm25 = SimpleNamespace(vectorizer=FakeBM25Vectorizer(keyword), docs=keyword)
    return CustomHybridRetriever(bm25, SimpleNamespace(vectorstore=store)), store, bm25


class FakeLLM:
    """Records the messages it receives and returns a canned Ollama-like response."""

    def __init__(self, content="Answer [S1].", metadata=None):
        self.content = content
        self.metadata = {"prompt_eval_count": 100, "eval_count": 20, "done_reason": "stop"} \
            if metadata is None else metadata
        self.calls: list = []

    def invoke(self, messages):
        self.calls.append(messages)
        return SimpleNamespace(content=self.content, response_metadata=self.metadata)
