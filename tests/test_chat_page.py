"""Chat page through app.py with streamlit.testing; the pipeline is faked (no models, no Ollama)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from conftest import FakeLLM, fake_hybrid, make_doc
from src.core.rag_config import ABSTENTION_MESSAGE
from src.generation import rag_chain
from src.generation.prompt_strategies import build_prompt

APP = str(Path(__file__).resolve().parents[1] / "app.py")

# Sidebar text of the evaluated configuration as rendered before the label change (commit e736a0c).
EXPECTED_ARCHITECTURE = (
    "**Backend:** Local RAG Pipeline\n\n"
    "• **Vector Store:** ChromaDB\n\n"
    "• **Retrieval:** Hybrid (BM25 + Dense)\n\n"
    "• **Fusion Algorithm:** RRF\n\n"
    "• **Top-K:** 10 (candidate depth 30)\n\n"
    "• **Reranking:** Disabled\n\n"
    "• **Prompt Strategy:** Strict JSON\n\n"
    "• **Source Citations:** Enabled\n\n"
    "• **LLM:** Ollama (qwen2.5-coder:7b)"
)
EXPECTED_DOCUMENTS = (
    "• **Chunk Size:** 1500 characters\n\n"
    "• **Chunk Overlap:** 300 characters\n\n"
    "• **Context Format:** Structured JSON"
)


@pytest.fixture
def chat_app(monkeypatch):
    docs = [make_doc(f"doc_ch_{i}", f"Passage {i}", title=f"Title {i}", url=f"http://example.org/{i}")
            for i in range(12)]
    retriever, _, _ = fake_hybrid(docs, list(reversed(docs)))
    llm = FakeLLM("Education is free [S1].")
    monkeypatch.setattr(rag_chain, "build_pipeline", lambda settings: (retriever, llm, build_prompt("strict_json")))
    st.cache_resource.clear()
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    return app, llm


def test_sidebar_shows_the_active_configuration(chat_app):
    app, _ = chat_app
    assert [i.value for i in app.sidebar.info] == [EXPECTED_ARCHITECTURE, EXPECTED_DOCUMENTS]
    assert "without storing question or answer text" in app.sidebar.caption[0].value


def test_chat_turn_shows_answer_and_sources_and_logs_without_text(chat_app, isolated_monitoring_log):
    app, llm = chat_app
    app.chat_input[0].set_value("What education must be free?").run()
    assert not app.exception and not app.error
    assert len(llm.calls) == 1
    answer = app.session_state["messages"][-1]
    assert answer["content"] == "Education is free [S1]."
    assert [s["id"] for s in answer["sources"]] == [f"S{i}" for i in range(1, 11)]
    assert set(answer["sources"][0]) == {"id", "title", "chunk_id", "url", "text"}
    assert answer["sources"][0]["url"].startswith("http://example.org/")
    assert len(app.expander) == 1
    (record,) = [json.loads(line) for line in isolated_monitoring_log.read_text(encoding="utf-8").splitlines()]
    assert record["status"] == "success" and record["num_citations"] == 1
    assert "What education must be free?" not in json.dumps(record)


def test_chat_turn_with_empty_retrieval_abstains(monkeypatch):
    retriever, _, _ = fake_hybrid([], [])
    llm = FakeLLM()
    monkeypatch.setattr(rag_chain, "build_pipeline", lambda settings: (retriever, llm, build_prompt("strict_json")))
    st.cache_resource.clear()
    app = AppTest.from_file(APP, default_timeout=60).run()
    app.chat_input[0].set_value("Unknown topic?").run()
    assert not app.exception
    assert app.session_state["messages"][-1]["content"] == ABSTENTION_MESSAGE
    assert llm.calls == [] and len(app.expander) == 0


def test_monitoring_page_is_still_served_at_monitoring(chat_app):
    app, _ = chat_app
    app.switch_page("app_pages/monitoring_dashboard.py").run()
    assert not app.exception
    assert app.title[0].value == "Monitoring"
