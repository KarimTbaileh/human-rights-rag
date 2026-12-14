"""Stage 1 of the index build: fetch the legal documents listed in the CSV and convert HTML to text.

The helpers (load_link_table, fetch_html_documents, html_to_text) are reused by clean_and_enrich.py.
Requires internet access. Running this module does not touch ChromaDB.
"""
from __future__ import annotations

import os

import pandas as pd
from bs4 import BeautifulSoup
from langchain_community.document_loaders import AsyncHtmlLoader
from langchain_core.documents import Document

BOILERPLATE_TAGS = ["script", "style", "nav", "footer", "header"]


def load_link_table(csv_path: str) -> pd.DataFrame:
    """Read the CSV of document URLs and titles (columns 'URL' and 'Title')."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"The file {csv_path} was not found. Please place it in the project root.")
    return pd.read_csv(csv_path)


def fetch_html_documents(urls: list[str]) -> list[Document]:
    """Download the raw HTML of every URL asynchronously (metadata['source'] holds the URL)."""
    return AsyncHtmlLoader(urls).load()


def html_to_text(html: str) -> str:
    """Strip scripts, styles and navigation, and return the visible text, one block per line."""
    soup = BeautifulSoup(html, "html.parser")
    for element in soup(BOILERPLATE_TAGS):
        element.decompose()
    return soup.get_text(separator="\n", strip=True)


def load_human_rights_documents(csv_path: str) -> list[Document]:
    """
    Asynchronously ingests human rights legal documents from URLs listed in a CSV file
    using LangChain's AsyncHtmlLoader and cleans HTML content using BeautifulSoup.
    """
    df = load_link_table(csv_path)
    urls = df['URL'].tolist()
    print(f"Total URLs loaded from CSV: {len(urls)}")

    print("Fetching raw HTML content from UMN Human Rights Library (this may take a moment)...")
    raw_documents = fetch_html_documents(urls)
    print(f"Successfully fetched {len(raw_documents)} raw HTML documents.")

    print("Cleaning HTML content and extracting clean text...")
    processed_documents = []
    for raw_doc in raw_documents:
        source_url = raw_doc.metadata.get("source", "")
        matching_row = df[df['URL'] == source_url]
        doc_title = matching_row['Title'].values[0] if not matching_row.empty else "Unknown Title"
        processed_documents.append(Document(
            page_content=html_to_text(raw_doc.page_content),
            metadata={
                "source_url": source_url,
                "document_title": doc_title,
                "jurisdiction": "International",
                "document_type": "Human Rights Treaty/Instrument"
            }
        ))

    print(f"Ingestion and transformation complete. Total processed documents: {len(processed_documents)}")
    return processed_documents


if __name__ == "__main__":
    processed_docs = load_human_rights_documents("human_rights_links-2.csv")
    if processed_docs:
        print("\n--- Sample Processed Document Metadata ---")
        print(processed_docs[0].metadata)
        print("\n--- Sample Content Snippet (First 300 chars) ---")
        print(processed_docs[0].page_content[:300])
