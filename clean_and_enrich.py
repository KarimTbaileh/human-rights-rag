import os
import re
import pandas as pd
from bs4 import BeautifulSoup
from langchain_core.documents import Document
from langchain_community.document_loaders import AsyncHtmlLoader

def clean_legal_text(raw_text: str) -> str:
    """
    Cleans raw legal text by removing archive banners, excessive whitespaces, 
    and unwanted boilerplate headers while preserving legal structure.
    """
    if not raw_text:
        return ""

    # 1. Remove UMN archive banner or common boilerplate notices
    boilerplate_patterns = [
        r"University of Minnesota Human Rights Library.*?no longer receiving updates\.",
        r"This site was archived on.*?(?=Charter|International|Universal|Declaration|Convention|$)"
    ]
    
    cleaned_text = raw_text
    for pattern in boilerplate_patterns:
        cleaned_text = re.sub(pattern, "", cleaned_text, flags=re.IGNORECASE | re.DOTALL)

    # 2. Normalize multiple spaces and weird newlines
    cleaned_text = re.sub(r'\r\n', '\n', cleaned_text)
    cleaned_text = re.sub(r'\n{3,}', '\n\n', cleaned_text)
    
    return cleaned_text.strip()

def enrich_document_metadata(doc: Document, df_meta: pd.DataFrame) -> Document:
    """
    Enriches LangChain Document with advanced structured metadata 
    such as refined document types, categories, and unique doc IDs.
    """
    source_url = doc.metadata.get("source_url", "")
    
    # Match row from DataFrame
    row = df_meta[df_meta['URL'] == source_url]
    
    if not row.empty:
        title = row['Title'].values[0]
    else:
        title = doc.metadata.get("document_title", "Unknown Document")

    # Generate a clean, unique document ID based on title or URL filename
    url_slug = source_url.split("/")[-1].replace(".html", "").replace(".", "_")
    doc_id = f"doc_{url_slug}"

    # Classify document sub-type based on title keywords
    title_lower = title.lower()
    if "convention" in title_lower:
        doc_type = "Convention"
    elif "declaration" in title_lower:
        doc_type = "Declaration"
    elif "charter" in title_lower:
        doc_type = "Charter"
    elif "protocol" in title_lower:
        doc_type = "Protocol"
    else:
        doc_type = "Legal Instrument"

    # Update document metadata
    doc.metadata.update({
        "doc_id": doc_id,
        "document_title": title,
        "document_type": doc_type,
        "jurisdiction": "International"
    })
    
    # Clean the page content
    doc.page_content = clean_legal_text(doc.page_content)
    
    return doc

def process_cleaning_pipeline(csv_path: str):
    """
    Executes the ingestion, cleaning, and metadata enrichment pipeline.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"The file {csv_path} was not found.")
        
    df = pd.read_csv(csv_path)
    urls = df['URL'].tolist()

    print("Fetching documents for cleaning and metadata processing...")
    loader = AsyncHtmlLoader(urls)
    raw_documents = loader.load()

    cleaned_documents = []
    for raw_doc in raw_documents:
        html_content = raw_doc.page_content
        source_url = raw_doc.metadata.get("source", "")
        
        # BeautifulSoup parsing
        soup = BeautifulSoup(html_content, "html.parser")
        for element in soup(["script", "style", "nav", "footer", "header"]):
            element.decompose()
        text = soup.get_text(separator="\n", strip=True)

        # Base Document object
        doc = Document(
            page_content=text,
            metadata={"source_url": source_url}
        )

        # Apply cleaning and metadata enrichment
        enriched_doc = enrich_document_metadata(doc, df)
        cleaned_documents.append(enriched_doc)

    print(f"Cleaning and enrichment complete! Total processed documents: {len(cleaned_documents)}")
    return cleaned_documents

if __name__ == "__main__":
    csv_file = "human_rights_links-2.csv"
    processed_docs = process_cleaning_pipeline(csv_file)
    
    if processed_docs:
        print("\n--- Sample Enriched & Cleaned Document ---")
        print(f"Doc ID: {processed_docs[0].metadata.get('doc_id')}")
        print(f"Title: {processed_docs[0].metadata.get('document_title')}")
        print(f"Type: {processed_docs[0].metadata.get('document_type')}")
        print("\n--- Cleaned Content Snippet (First 300 chars) ---")
        print(processed_docs[0].page_content[:300])