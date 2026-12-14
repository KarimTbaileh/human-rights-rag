"""Citation extraction, empty-context handling, LLM invocation and the end-to-end pipeline (all mocked)."""
from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from conftest import FakeLLM, fake_hybrid, make_doc
from src.core.rag_config import ABSTENTION_MESSAGE, DEFAULT_SETTINGS
from src.generation import rag_chain
from src.generation.prompt_strategies import build_prompt

# ------------------------------------------------------------------ citations

@pytest.mark.parametrize("answer, expected", [
    ("Free [S1].", ["S1"]),
    ("A [S3] and B [S1, S3] and [S10]", ["S1", "S3", "S10"]),
    ("Grouped [S2; S1]", ["S1", "S2"]),
    ("No citations here", []),
    ("Not a source [Article 26] S4 outside brackets", []),
    ("", []),
    (None, []),
])
def test_extract_citations(answer, expected):
    assert rag_chain.extract_citations(answer) == expected


# ------------------------------------------------------------------ generation

def test_empty_retrieval_abstains_without_calling_the_llm():
    llm = FakeLLM()
    result = rag_chain.generate_answer("q", [], llm, build_prompt("strict_json"))
    assert llm.calls == []
    assert result["answer"] == ABSTENTION_MESSAGE
    assert result["sources"] == [] and result["cited_ids"] == [] and result["invalid_citation_ids"] == []
    assert result["generation_ms"] == 0.0 and result["context_chars"] == 0
    assert result["prompt_tokens"] is None and result["done_reason"] == ""


def test_generation_sends_system_and_human_messages_with_json_context():
    docs = [make_doc("c1", "Education shall be free."), make_doc("c2")]
    llm = FakeLLM("Education is free [S1].")
    result = rag_chain.generate_answer("What is free?", docs, llm, build_prompt("strict_json"))
    (messages,) = llm.calls
    assert [m.type for m in messages] == ["system", "human"]
    human = messages[1].content
    assert human.startswith("Context:\n") and human.endswith("\n\nQuestion: What is free?\n\nAnswer:")
    context = human[len("Context:\n"):human.index("\n\nQuestion:")]
    assert [r["id"] for r in json.loads(context)] == ["S1", "S2"]
    assert result["context_chars"] == len(context)
    assert result["answer"] == "Education is free [S1]."
    assert result["cited_ids"] == ["S1"] and result["invalid_citation_ids"] == []
    assert (result["prompt_tokens"], result["completion_tokens"], result["done_reason"]) == (100, 20, "stop")
    assert [s["id"] for s in result["sources"]] == ["S1", "S2"]


def test_citations_to_unsupplied_passages_are_flagged():
    result = rag_chain.generate_answer("q", [make_doc("c1")], FakeLLM("x [S1] y [S7]"), build_prompt("strict_json"))
    assert result["cited_ids"] == ["S1", "S7"] and result["invalid_citation_ids"] == ["S7"]


def test_non_string_content_and_missing_metadata_are_tolerated():
    llm = FakeLLM(content=["part"], metadata=None)
    llm.metadata = None
    result = rag_chain.generate_answer("q", [make_doc("c1")], llm, build_prompt("strict_json"))
    assert result["answer"] == "['part']"
    assert result["prompt_tokens"] is None and result["done_reason"] == ""


def test_llm_errors_propagate_to_the_caller():
    class Broken:
        def invoke(self, _):
            raise ConnectionError("ollama down")
    with pytest.raises(ConnectionError):
        rag_chain.generate_answer("q", [make_doc("c1")], Broken(), build_prompt("strict_json"))


# ------------------------------------------------------------------ retrieval + full pipeline

def test_retrieve_passages_uses_settings():
    docs = [make_doc(str(i)) for i in range(40)]
    retriever, store, _ = fake_hybrid(docs, docs)
    found, ms = rag_chain.retrieve_passages("q", retriever, replace(DEFAULT_SETTINGS, top_k=5, fetch_k=20))
    assert len(found) == 5 and store.calls == [("q", 20)] and ms >= 0


def test_run_rag_query_combines_retrieval_and_generation():
    docs = [make_doc(str(i)) for i in range(12)]
    retriever, _, _ = fake_hybrid(docs, docs)
    result = rag_chain.run_rag_query("q", retriever, FakeLLM("A [S2]."), build_prompt("strict_json"))
    assert len(result["docs"]) == DEFAULT_SETTINGS.top_k == len(result["sources"])
    assert result["total_ms"] == pytest.approx(result["retrieval_ms"] + result["generation_ms"])
    assert result["cited_ids"] == ["S2"]
    assert set(result) >= {"answer", "sources", "docs", "retrieval_ms", "generation_ms", "total_ms", "prompt_tokens",
                           "completion_tokens", "done_reason", "context_chars", "cited_ids", "invalid_citation_ids"}


def test_run_rag_query_with_empty_retrieval_abstains():
    retriever, _, _ = fake_hybrid([], [])
    llm = FakeLLM()
    result = rag_chain.run_rag_query("q", retriever, llm, build_prompt("strict_json"))
    assert result["answer"] == ABSTENTION_MESSAGE and llm.calls == [] and result["docs"] == []


# ------------------------------------------------------------------ LLM setup

def test_setup_rag_chain_configures_local_ollama_with_protected_settings(monkeypatch):
    captured = {}
    monkeypatch.setattr(rag_chain, "ChatOllama", lambda **kw: captured.update(kw) or SimpleNamespace(**kw))
    llm, prompt = rag_chain.setup_rag_chain()
    assert captured == dict(model="qwen2.5-coder:7b", temperature=0.0, seed=42, num_ctx=8192, num_predict=512)
    assert [m.type for m in prompt.format_messages(context="c", question="q")] == ["system", "human"]


def test_setup_rag_chain_model_override(monkeypatch):
    captured = {}
    monkeypatch.setattr(rag_chain, "ChatOllama", lambda **kw: captured.update(kw))
    rag_chain.setup_rag_chain(model_name="other:1b")
    assert captured["model"] == "other:1b"


def test_format_docs_is_still_reexported_for_legacy_scripts():
    from src.generation.prompt_strategies import format_docs
    assert rag_chain.format_docs is format_docs
