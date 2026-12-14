"""Offline document cleaning, metadata enrichment and chunking (no network, no ChromaDB)."""
from __future__ import annotations

import pandas as pd
from langchain_core.documents import Document

from src.ingestion.chunk_documents import chunk_human_rights_documents
from src.ingestion.clean_and_enrich import clean_legal_text, enrich_document_metadata

URL = "http://hrlibrary.umn.edu/instree/b1udhr.htm"


def test_clean_legal_text_removes_archive_banner_and_extra_newlines():
    raw = ("University of Minnesota Human Rights Library\nThis site is no longer receiving updates.\r\n"
           "Universal Declaration\n\n\n\nArticle 1")
    assert clean_legal_text(raw) == "Universal Declaration\n\nArticle 1"


def test_clean_legal_text_empty():
    assert clean_legal_text("") == "" and clean_legal_text(None) == ""


def test_enrich_document_metadata_uses_csv_title_and_derives_ids():
    table = pd.DataFrame({"URL": [URL], "Title": ["Universal Declaration of Human Rights"]})
    doc = enrich_document_metadata(Document(page_content="text\n\n\n\nmore", metadata={"source_url": URL}), table)
    assert doc.metadata == {"source_url": URL, "doc_id": "doc_b1udhr_htm", "document_title":
                            "Universal Declaration of Human Rights", "document_type": "Declaration",
                            "jurisdiction": "International"}
    assert doc.page_content == "text\n\nmore"


def test_enrich_document_type_classification_and_unknown_url():
    table = pd.DataFrame({"URL": ["a.html", "b.html"], "Title": ["Optional Protocol to X", "Convention on Y"]})
    proto = enrich_document_metadata(Document(page_content="", metadata={"source_url": "a.html"}), table)
    assert proto.metadata["document_type"] == "Protocol" and proto.metadata["doc_id"] == "doc_a"
    unknown = enrich_document_metadata(Document(page_content="", metadata={"source_url": "z/q.v2.html"}), table)
    assert unknown.metadata["document_title"] == "Unknown Document"
    assert unknown.metadata["document_type"] == "Legal Instrument" and unknown.metadata["doc_id"] == "doc_q_v2"


def test_chunking_preserves_metadata_and_assigns_chunk_ids():
    doc = Document(page_content="Sentence one. " * 300, metadata={"doc_id": "doc_x", "document_title": "T"})
    chunks = chunk_human_rights_documents([doc], chunk_size=1500, chunk_overlap=300)
    assert len(chunks) > 1
    assert all(len(c.page_content) <= 1500 for c in chunks)
    assert [c.metadata["chunk_id"] for c in chunks[:2]] == ["doc_x_ch_0", "doc_x_ch_1"]
    assert all(c.metadata["document_title"] == "T" for c in chunks)
    assert "chunk_id" not in doc.metadata  # the source document's metadata is copied, not mutated
