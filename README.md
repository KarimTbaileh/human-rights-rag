# ⚖️ Offline Human Rights Legal Assistant (RAG Pipeline)

An end-to-end, fully offline **Retrieval-Augmented Generation (RAG)** architecture designed to query, process, and cite international human rights agreements and legal conventions. 

Built with **LangChain**, **ChromaDB**, **Sentence-Transformers**, and **Qwen2.5-Coder:7b** via **Ollama**, this system prioritizes **zero-hallucination legal accuracy**, data privacy, and source traceability.

---

## 🚀 Key Features

- **🔒 100% Offline & Private:** Operates entirely locally without relying on external APIs.
- **🌐 Asynchronous Web Ingestion:** Dynamically fetches and extracts structured clean text from web-based legal URLs using `AsyncHtmlLoader` and `BeautifulSoup`.
- **🔍 Hybrid Retrieval System:** Combines **Dense Semantic Search** (via ChromaDB) and **Sparse Keyword Search** (via BM25) for high-recall accuracy.
- **🎯 Neural Cross-Encoder Reranking:** Filters and re-ranks retrieve chunks to select only the top 3 most relevant legal passages.
- **📌 Source Traceability (Metadata):** Enriches every generated answer with direct links (`URLs`) and document titles (`Titles`) from the original dataset.
- **💬 Interactive UI:** Seamless chat interface built with **Streamlit**.

---

## 🏗️ System Architecture & 9-Stage Development Lifecycle

The system architecture follows a modular, 9-stage pipeline:

```
[CSV URLs & Titles]
       │
       ▼
[01/02. Async Ingestion (AsyncHtmlLoader + BeautifulSoup)]
       │
       ▼
[03. Cleaning & Metadata Enrichment]
       │
       ▼
[04. Text Chunking (RecursiveCharacterTextSplitter)]
       │
       ▼
[05. Embeddings & Vector Store (all-MiniLM-L6-v2 + ChromaDB)]
       │
       ▼
[06. Hybrid Retrieval (Dense ChromaDB + Sparse BM25)]
       │
       ▼
[07. Cross-Encoder Reranking (ms-marco-MiniLM)]
       │
       ▼
[08. Strict Prompting & LLM Generation (Qwen2.5-Coder:7b via Ollama)]
       │
       ▼
[09. Evaluation & Streamlit UI (app.py)]
```

---

## 📁 Repository Structure

```text
human-rights-rag/
├── chroma_db/                     # Vector store database directory (Git-ignored)
├── .venv/                         # Virtual environment (Git-ignored)
├── human_rights_links-2.csv       # Source dataset containing legal URLs and Titles
├── ingest_documents.py            # Stage 02: Asynchronous web document ingestion
├── clean_and_enrich.py            # Stage 03: HTML cleaning and metadata mapping
├── chunk_documents.py             # Stage 04: Legal text chunking
├── vector_store.py                # Stage 05: Embeddings & ChromaDB vector database integration
├── hybrid_retriever.py            # Stage 06: BM25 + Semantic Hybrid Retriever
├── reranker.py                    # Stage 07: Cross-encoder reranker model integration
├── rag_chain.py                   # Stage 08: LangChain setup with Ollama local LLM
├── evaluate_rag.py                # Stage 09: System evaluation & metric benchmarking
├── rag_chatbot.py                 # Chatbot execution engine
├── app.py                         # Stage 09: Streamlit Graphical User Interface
├── requirements.txt               # Dependency configuration file
└── README.md                      # Project documentation
```

---

## 🛠️ Models & Frameworks Used

| Component | Tool / Model | Description |
| :--- | :--- | :--- |
| **Orchestration** | `LangChain` | Framework for chaining loaders, splitters, retrievers, and LLMs. |
| **Ingestion** | `AsyncHtmlLoader` + `BeautifulSoup` | Asynchronous web scraping and HTML text extraction. |
| **Embedding Model** | `sentence-transformers/all-MiniLM-L6-v2` | Converts legal chunks into 384-dimensional dense vectors. |
| **Vector Store** | `ChromaDB` | Lightweight local vector database. |
| **Reranker** | `Cross-Encoder / ms-marco-MiniLM` | Neural re-ranking for maximum contextual precision. |
| **LLM (Generator)** | `qwen2.5-coder:7b` (via `Ollama`) | Local LLM tuned with strict system prompt to eliminate hallucination. |
| **User Interface** | `Streamlit` | Web interface displaying chats and metadata citation source links. |

---

## ⚙️ Installation & Local Setup

### 1. Prerequisites
- **Python 3.10+**
- **Ollama** installed and running on your local machine.

### 2. Pull the LLM Model
Ensure the Ollama server is active, then pull the target model:
```bash
ollama pull qwen2.5-coder:7b
```

### 3. Clone Repository & Setup Virtual Environment
```bash
git clone https://github.com/your-username/human-rights-rag.git
cd human-rights-rag

# Create and activate virtual environment
python -m venv .venv

# On Windows (PowerShell):
.venv\Scripts\Activate

# Install dependencies
pip install -r requirements.txt
```

---

## 🏃 Running the Application

1. **Ingest and Process Data (If running for the first time):**
   ```bash
   python ingest_documents.py
   python clean_and_enrich.py
   python chunk_documents.py
   python vector_store.py
   ```

2. **Launch the Streamlit UI:**
   ```bash
   streamlit run app.py
   ```

3. Open your browser at `http://localhost:8501`.

---

