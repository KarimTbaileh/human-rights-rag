"""RRF scoring/ranking, duplicate handling, BM25 tokenization and dispatcher behaviour."""
from __future__ import annotations

import pytest

from conftest import fake_hybrid, make_doc
from src.retrieval.hybrid_retriever import chunk_key, tokenize

# ------------------------------------------------------------------ tokenization

def test_tokenize_lowercases_and_splits_on_non_word_characters():
    assert tokenize("UDHR Article 26: Education, free!") == ["udhr", "article", "26", "education", "free"]


def test_tokenize_keeps_unicode_words_and_underscores():
    assert tokenize("Droits de l'Homme ünïcödé snake_case") == ["droits", "de", "l", "homme", "ünïcödé", "snake_case"]


def test_tokenize_empty():
    assert tokenize("") == []


# ------------------------------------------------------------------ chunk identity

def test_chunk_key_uses_url_chunk_id_and_text():
    doc = make_doc("c1", text="abc", url="u")
    assert chunk_key(doc) == ("u", "c1", "abc")


def test_chunk_key_tolerates_missing_metadata():
    from langchain_core.documents import Document
    assert chunk_key(Document(page_content="t", metadata={})) == ("", "", "t")


# ------------------------------------------------------------------ RRF

def test_rrf_scores_documents_found_by_both_retrievers_higher():
    a, b, c, d = (make_doc(x) for x in "abcd")
    retriever, _, _ = fake_hybrid(dense=[a, b, c], keyword=[c, d, a])
    # a: 1/61 + 1/63, c: 1/63 + 1/61 (tie, a first by insertion), b: 1/62, d: 1/62
    ids = [doc.metadata["chunk_id"] for doc in retriever.invoke("q", k=4, method="hybrid", fetch_k=3)]
    assert ids == ["a", "c", "b", "d"]


def test_rrf_constant_is_60_and_changes_ranking():
    from src.core.rag_config import RRF_K
    from src.retrieval.hybrid_retriever import reciprocal_rank_fusion
    assert RRF_K == 60
    # A: rank 1 dense, rank 30 BM25 -> 1/61 + 1/90 = 0.0275 ; B: rank 5 in both -> 2/65 = 0.0308
    filler = [make_doc(f"f{i}") for i in range(40)]
    a, b = make_doc("A"), make_doc("B")
    dense = [a, *filler[:3], b]
    keyword = [*filler[3:7], b, *filler[7:31], a]
    assert len(keyword) == 30 and keyword.index(a) == 29 and keyword.index(b) == 4
    ids = [d.metadata["chunk_id"] for d in reciprocal_rank_fusion([dense, keyword], k=40)]
    assert ids.index("B") < ids.index("A")
    # with a much smaller constant the top-1 hit would dominate instead
    ids_small_k = [d.metadata["chunk_id"] for d in reciprocal_rank_fusion([dense, keyword], k=40, rrf_k=0)]
    assert ids_small_k[0] == "A"


def test_rrf_function_matches_retriever_and_handles_empty_input():
    from src.retrieval.hybrid_retriever import reciprocal_rank_fusion
    assert reciprocal_rank_fusion([], k=5) == []
    assert reciprocal_rank_fusion([[], []], k=5) == []


def test_rrf_ties_keep_first_seen_order():
    docs = [make_doc(x) for x in "abcd"]
    retriever, _, _ = fake_hybrid(dense=docs[:2], keyword=docs[2:])
    # a and c both 1/61, b and d both 1/62 -> stable sort keeps first-seen order within a tie
    ids = [d.metadata["chunk_id"] for d in retriever.invoke("q", k=4, method="hybrid", fetch_k=2)]
    assert ids == ["a", "c", "b", "d"]


def test_rrf_counts_a_duplicate_within_one_ranking_only_once():
    a, a_again, b = make_doc("a"), make_doc("a"), make_doc("b")
    retriever, _, _ = fake_hybrid(dense=[a, a_again, b], keyword=[b])
    # without de-duplication a would get 1/61 + 1/62 and outrank b (1/63 + 1/61)
    ids = [d.metadata["chunk_id"] for d in retriever.invoke("q", k=3, method="hybrid", fetch_k=3)]
    assert ids == ["b", "a"]


def test_rrf_returns_each_chunk_once_and_respects_k():
    docs = [make_doc(str(i)) for i in range(20)]
    retriever, _, _ = fake_hybrid(dense=docs, keyword=list(reversed(docs)))
    result = retriever.invoke("q", k=5, method="hybrid", fetch_k=20)
    assert len(result) == 5
    assert len({chunk_key(d) for d in result}) == 5


def test_hybrid_candidate_depth_is_max_of_k_and_fetch_k():
    docs = [make_doc(str(i)) for i in range(50)]
    retriever, store, bm25 = fake_hybrid(dense=docs, keyword=docs)
    retriever.invoke("Free Education", k=10, method="hybrid", fetch_k=30)
    assert store.calls == [("Free Education", 30)]
    assert bm25.vectorizer.calls == [(["free", "education"], 30)]
    retriever.invoke("q", k=40, method="hybrid", fetch_k=30)
    assert store.calls[-1] == ("q", 40)


def test_hybrid_with_empty_rankings_returns_empty_list():
    retriever, _, _ = fake_hybrid(dense=[], keyword=[])
    assert retriever.invoke("q", k=10, method="hybrid") == []


# ------------------------------------------------------------------ dispatcher

def test_invoke_rejects_non_positive_k():
    retriever, _, _ = fake_hybrid([], [])
    with pytest.raises(ValueError, match="k must be positive"):
        retriever.invoke("q", k=0)


def test_invoke_rejects_unknown_method():
    retriever, _, _ = fake_hybrid([], [])
    with pytest.raises(ValueError, match="Unknown retrieval method"):
        retriever.invoke("q", k=3, method="nope")


def test_bm25_method_uses_keyword_ranking_only():
    a, b = make_doc("a"), make_doc("b")
    retriever, store, _ = fake_hybrid(dense=[a], keyword=[b, a])
    assert [d.metadata["chunk_id"] for d in retriever.invoke("q", k=2, method="bm25")] == ["b", "a"]
    assert store.calls == []


def test_similarity_method_uses_dense_ranking_only():
    a, b = make_doc("a"), make_doc("b")
    retriever, _, bm25 = fake_hybrid(dense=[a, b], keyword=[b])
    assert [d.metadata["chunk_id"] for d in retriever.invoke("q", k=1, method="similarity")] == ["a"]
    assert bm25.vectorizer.calls == []
