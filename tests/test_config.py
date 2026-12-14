"""Configuration loading and protection of the evaluated (Task 1-3) configuration."""
from __future__ import annotations

import dataclasses
import hashlib
import json

import pytest

from src.core.rag_config import ABSTENTION_MESSAGE, DEFAULT_SETTINGS, RAGSettings

PROTECTED = dict(retrieval_method="hybrid", top_k=10, fetch_k=30, rerank=False, persist_directory="./chroma_db",
                 embedding_model="all-MiniLM-L6-v2", chunk_size=1500, chunk_overlap=300,
                 model_name="qwen2.5-coder:7b", prompt_strategy="strict_json", temperature=0.0, seed=42,
                 num_ctx=8192, num_predict=512)

# sha256(json.dumps(as_dict(), sort_keys=True))[:20], exactly as evaluation/evaluate_application.py:run_key()
# computes it. It is embedded in every cached Task 3 baseline run key. If this changes, the
# `report` stage can no longer find the historical runs.
TASK3_BASELINE_HASH = "c8559bce8ad12d5f67fb"


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:20]


def test_default_settings_match_the_evaluated_configuration():
    assert DEFAULT_SETTINGS.as_dict() == PROTECTED


def test_settings_field_set_is_frozen_for_task3_cache_keys():
    assert [f.name for f in dataclasses.fields(RAGSettings)] == list(PROTECTED)
    assert _sha(DEFAULT_SETTINGS.as_dict()) == TASK3_BASELINE_HASH


@pytest.mark.parametrize("name, changes, expected_hash", [
    ("A_baseline_K10_depth30", {}, "c8559bce8ad12d5f67fb"),
    ("B_K5_depth30", {"top_k": 5}, "331f21153d3b676e1832"),
    ("C_K8_depth30", {"top_k": 8}, "981e9d9edbdf3ae68bce"),
    ("D_K10_depth20", {"fetch_k": 20}, "e78848e73c334c1c6430"),
    ("E_K10_depth50", {"fetch_k": 50}, "a20808956a65a33a5627"),
])
def test_all_five_task3_configurations_keep_their_cache_hashes(name, changes, expected_hash):
    """Hashes read from evaluation/cache/pipeline_runs.jsonl run keys (14 Dec 2026)."""
    assert _sha(dataclasses.replace(DEFAULT_SETTINGS, **changes).as_dict()) == expected_hash, name


def test_settings_are_immutable_and_copyable():
    with pytest.raises(dataclasses.FrozenInstanceError):
        DEFAULT_SETTINGS.top_k = 5  # type: ignore[misc]
    variant = dataclasses.replace(DEFAULT_SETTINGS, top_k=5)
    assert variant.top_k == 5 and DEFAULT_SETTINGS.top_k == 10


def test_abstention_message_is_unchanged():
    assert ABSTENTION_MESSAGE == "The provided documents do not contain enough information to answer this question."
