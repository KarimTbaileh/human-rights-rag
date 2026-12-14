"""Prompt strategy selection, JSON context formatting, source identifiers, and byte-exact prompt snapshots."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from langchain_core.documents import Document

from src.core.rag_config import ABSTENTION_MESSAGE
from src.generation.prompt_strategies import STRATEGIES, build_prompt, format_context, format_docs, source_records

SNAPSHOT = json.loads((Path(__file__).parent / "fixtures" / "prompt_snapshot.json").read_text(encoding="utf-8"))
SNAPSHOT_DOCS = [Document(page_content=d["text"], metadata=d["metadata"]) for d in SNAPSHOT["docs"]]


def test_all_five_task2_strategies_are_available():
    assert STRATEGIES == ("baseline", "separated", "strict_plain", "strict_json", "few_shot")


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_rendered_prompt_is_byte_identical_to_pre_refactor_snapshot(strategy):
    """Golden test captured from commit e736a0c: any wording or format change fails here."""
    messages = build_prompt(strategy).format_messages(
        context=format_docs(SNAPSHOT_DOCS, strategy), question=SNAPSHOT["question"])
    assert [[m.type, m.content] for m in messages] == SNAPSHOT["prompts"][strategy]


def test_baseline_is_a_single_human_message_and_others_separate_system():
    roles = {s: [m.type for m in build_prompt(s).format_messages(context="c", question="q")] for s in STRATEGIES}
    assert roles["baseline"] == ["human"]
    assert all(roles[s] == ["system", "human"] for s in STRATEGIES if s != "baseline")


def test_strict_prompts_contain_the_shared_abstention_sentence():
    for s in ("strict_plain", "strict_json", "few_shot"):
        system = build_prompt(s).format_messages(context="c", question="q")[0].content
        assert ABSTENTION_MESSAGE in system


def test_few_shot_adds_examples_to_strict_prompt():
    strict = build_prompt("strict_json").format_messages(context="c", question="q")[0].content
    few = build_prompt("few_shot").format_messages(context="c", question="q")[0].content
    assert few.startswith(strict) and "Illustrative fictional examples" in few


@pytest.mark.parametrize("func", [build_prompt, lambda s: format_context([], s)])
def test_unknown_strategy_is_rejected(func):
    with pytest.raises(ValueError, match="Unknown strategy"):
        func("nope")


def test_source_records_assign_sequential_ids_and_fallbacks():
    records = source_records(SNAPSHOT_DOCS)
    assert [r["id"] for r in records] == ["S1", "S2", "S3"]
    assert list(records[0]) == ["id", "title", "chunk_id", "source", "text"]
    assert records[1]["title"] == "Unknown Document" and records[1]["source"] == ""
    assert records[2] == dict(id="S3", title="Unknown Document", chunk_id="", source="", text="No metadata at all.")


def test_source_records_empty():
    assert source_records([]) == []


def test_json_context_is_valid_json_with_unescaped_unicode():
    context = format_docs(SNAPSHOT_DOCS, "strict_json")
    assert json.loads(context) == source_records(SNAPSHOT_DOCS)
    assert "« guillemets »" in context and "\\u" not in context
    assert format_docs(SNAPSHOT_DOCS, "few_shot") == context


def test_json_context_for_empty_docs():
    assert format_docs([], "strict_json") == "[]"


def test_plain_context_contains_ids_and_sources():
    context = format_docs(SNAPSHOT_DOCS[:1], "strict_plain")
    assert context.startswith("[S1] Document: Universal Declaration of Human Rights (Chunk: doc_udhr_ch_7)\nSource: http")
