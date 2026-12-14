"""Optional reranker (disabled in the app) and the shared pipeline builder, with fakes only."""
from __future__ import annotations

from types import SimpleNamespace

from conftest import fake_hybrid, make_doc
from src.generation import rag_chain
from src.retrieval.reranker import RAGPipelineWithRerank


class FakeCrossEncoder:
    def predict(self, pairs):
        return [len(text) for _, text in pairs]  # longer passage = more relevant


def test_rerank_orders_by_cross_encoder_score():
    docs = [make_doc("short", "a"), make_doc("long", "a much longer passage"), make_doc("mid", "medium")]
    retriever, _, _ = fake_hybrid(docs, docs)
    top, scored = RAGPipelineWithRerank(retriever, FakeCrossEncoder()).retrieve_and_rerank("q", initial_k=3, final_k=2)
    assert [d.metadata["chunk_id"] for d in top] == ["long", "mid"]
    assert len(scored) == 3


def test_rerank_with_no_candidates_returns_two_empty_lists():
    """Regression (audit #2): used to return [] and break `top, scored = ...` unpacking."""
    retriever, _, _ = fake_hybrid([], [])
    top, scored = RAGPipelineWithRerank(retriever, FakeCrossEncoder()).retrieve_and_rerank("q")
    assert top == [] and scored == []


def test_build_pipeline_wires_retriever_llm_and_prompt_from_settings(monkeypatch):
    calls = {}
    monkeypatch.setattr(rag_chain, "load_hybrid_retriever", lambda s: calls.setdefault("retriever", s) and "R")
    monkeypatch.setattr(rag_chain, "ChatOllama", lambda **kw: SimpleNamespace(**kw))
    retriever, llm, prompt = rag_chain.build_pipeline()
    assert retriever == "R" and calls["retriever"].top_k == 10
    assert llm.model == "qwen2.5-coder:7b" and llm.num_ctx == 8192
    assert [m.type for m in prompt.format_messages(context="c", question="q")] == ["system", "human"]


def test_load_hybrid_retriever_passes_configured_index_and_embedding(monkeypatch):
    from src.core.rag_config import DEFAULT_SETTINGS
    from src.retrieval import hybrid_retriever
    seen = {}

    def fake_setup(persist_directory, embedding_model, k):
        seen.update(persist_directory=persist_directory, embedding_model=embedding_model, k=k)
        return SimpleNamespace(), SimpleNamespace(vectorstore="store")

    monkeypatch.setattr(hybrid_retriever, "setup_hybrid_retriever", fake_setup)
    retriever = hybrid_retriever.load_hybrid_retriever(DEFAULT_SETTINGS)
    assert seen == dict(persist_directory="./chroma_db", embedding_model="all-MiniLM-L6-v2", k=10)
    assert retriever.store == "store"


def test_html_to_text_strips_boilerplate_tags():
    from src.ingestion.ingest_documents import html_to_text
    html = ("<html><head><style>p{}</style><script>x()</script></head><body><nav>Menu</nav>"
            "<header>Top</header><h1>Article 26</h1><p>Education shall be free.</p><footer>F</footer></body></html>")
    assert html_to_text(html) == "Article 26\nEducation shall be free."


def test_build_pipeline_rejects_rerank_instead_of_silently_ignoring_it():
    import dataclasses

    import pytest

    from src.core.rag_config import DEFAULT_SETTINGS
    with pytest.raises(ValueError, match="rerank=True"):
        rag_chain.build_pipeline(dataclasses.replace(DEFAULT_SETTINGS, rerank=True))


def test_describe_settings_labels_follow_the_settings():
    import dataclasses

    from src.core.rag_config import DEFAULT_SETTINGS
    assert rag_chain.describe_settings() == dict(
        retrieval="Hybrid (BM25 + Dense)", fusion="RRF", top_k="10 (candidate depth 30)", reranking="Disabled",
        prompt_strategy="Strict JSON", citations="Enabled", context_format="Structured JSON",
        llm="Ollama (qwen2.5-coder:7b)")
    other = rag_chain.describe_settings(dataclasses.replace(
        DEFAULT_SETTINGS, retrieval_method="bm25", top_k=5, prompt_strategy="baseline", model_name="m:1b"))
    assert other == dict(
        retrieval="BM25", fusion="None", top_k="5", reranking="Disabled", prompt_strategy="Baseline",
        citations="Not requested by the prompt", context_format="Plain text", llm="Ollama (m:1b)")


def test_every_strategy_and_method_has_a_label():
    from src.generation.prompt_strategies import CONTEXT_FORMAT_LABELS, STRATEGIES, STRATEGY_LABELS
    from src.retrieval.hybrid_retriever import RETRIEVAL_LABELS, RETRIEVAL_METHODS
    assert set(RETRIEVAL_LABELS) == set(RETRIEVAL_METHODS)
    assert set(STRATEGY_LABELS) == set(CONTEXT_FORMAT_LABELS) == set(STRATEGIES)
