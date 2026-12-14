# ⚖️ Human Rights Legal Assistant — Local RAG Pipeline

An end-to-end Retrieval-Augmented Generation (RAG) application for querying international human rights declarations, agreements and legal conventions. The system combines hybrid retrieval with evidence-grounded prompting and traceable source citations.

Built with LangChain, ChromaDB, Sentence-Transformers, Ollama and Streamlit. Retrieval and answer generation run locally after the documents and models have been prepared. Initial web ingestion and model downloads require internet access.

## Key Features

- Asynchronous web ingestion and legal text cleaning with metadata enrichment.
- Hybrid retrieval combining dense semantic search and BM25 keyword search through Reciprocal Rank Fusion (RRF).
- Optimized document chunking: 1,500 characters with 300 characters of overlap.
- Top-10 passage retrieval, with neural reranking disabled by default following experimental evaluation.
- Strict JSON prompting with separate system and human messages, explicit grounding rules and source identifiers.
- Missing-information handling, including partial answers and abstention when evidence is insufficient.
- Streamlit chat interface displaying retrieved passage IDs, titles, chunk IDs, text and original source links.
- Reproducible retrieval and prompting evaluation scripts.

## System Architecture

```text
CSV of legal document URLs and titles
    |
    v
Asynchronous ingestion -> Cleaning and metadata enrichment
    |
    v
Recursive text splitting (1500 characters / 300 overlap)
    |
    v
all-MiniLM-L6-v2 embeddings + ChromaDB
    |
User question
    |
    +--> Dense semantic search
    +--> BM25 keyword search (same indexed passages)
    |
    v
Reciprocal Rank Fusion (RRF) -> Top 10 passages
    |
    v
Structured JSON context (source IDs, titles, metadata, text)
    |
    v
Separate system and human messages (Strict JSON)
    |
    v
Qwen2.5-Coder:7b via local Ollama
    |
    v
Evidence-grounded answer + retrieved sources (Streamlit)
```

The Cross-Encoder reranker remains available for experiments but is not used in the default application pipeline.

## Recommended Configuration

| Component | Selected configuration |
|---|---|
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions) |
| Vector store | ChromaDB |
| Retrieval | Hybrid: dense + BM25 |
| Fusion | Reciprocal Rank Fusion (constant = 60) |
| Chunk size | 1500 characters |
| Chunk overlap | 300 characters |
| Top-K | 10 (candidate depth 30; re-checked in Task 3) |
| Additional similarity cutoff | Disabled |
| Neural reranking | Disabled by default |
| Prompt strategy | `strict_json` |
| Generator | `qwen2.5-coder:7b` via Ollama |
| Application generation settings (current, `src/core/rag_config.py`) | Temperature 0, seed 42, **context window 8192**, output limit 512 tokens |
| Historical Task 2 prompt-experiment settings | Temperature 0, seed 42, context window 16384 (`scripts/evaluate_prompts.py` default), output limit 512 tokens |
| Interface | Streamlit |

## Task 1 — Retrieval Optimization

The initial evaluation compared five retrieval methods: Similarity Search, BM25, MMR, Similarity Threshold Search and Hybrid RRF. A total of 27 configurations were tested on eight questions (216 query-level experiments). Advanced experiments compared five chunking configurations over a common corpus of 161 legal documents and evaluated neural reranking.

### Chunking results (Hybrid RRF, K=10, before reranking)

| Chunk size / overlap | Precision@10 | MRR | Hit Rate | Mean retrieval latency |
|---|---:|---:|---:|---:|
| 500 / 100 | 7.5% | 0.4063 | 50% | 39.47 ms |
| 1000 / 100 | 10% | 0.4479 | 75% | 24.57 ms |
| 1000 / 200 | 10% | 0.4345 | 75% | 27.17 ms |
| 1000 / 300 | 10% | 0.4031 | 87.5% | 31.33 ms |
| **1500 / 300** | **12.5%** | **0.5094** | **87.5%** | **21.81 ms** |

The selected configuration improves Hit Rate by 12.5 percentage points over the rebuilt 1000/200 baseline. Reranking did not improve Hit Rate@3 across the tested chunk configurations and increased latency, so it is disabled by default.

The initial retrieval results are in `retrieval_summary.csv`, `retrieval_results.csv` and `retrieval_passages.csv`. The chunking and reranking runs are written to `advanced_retrieval_runs/`, which is kept locally and not tracked in Git. A separate Task 1 report is not included in this repository.

## Task 2 — Prompt Engineering

Five strategies were evaluated using the same model and fixed retrieved context: Baseline, Separated Messages, Strict Plain, Strict JSON and Few-Shot. Twelve cases (eight legal questions and four controlled stress cases) produced 60 generated answers. Stress cases covered empty context, wrong legal source, partial evidence and prompt injection.

| Strategy | Observed unsupported-claim rate | Groundedness /2 | Correctness /2 | Completeness /2 |
|---|---:|---:|---:|---:|
| Baseline | 16.67% | 1.67 | 1.50 | 1.25 |
| Separated | 16.67% | 1.67 | 1.50 | 1.17 |
| Strict Plain | 16.67% | 1.67 | 1.50 | 1.33 |
| **Strict JSON** | **0%** | **2.00** | **1.92** | **1.75** |
| Few-Shot | 8.33% | 1.83 | 1.67 | 1.67 |

Strict JSON was selected because the review found no unsupported substantive legal claims among its 12 answers, with the highest grounding and correctness scores. Citation quality improved from 0.50 to 1.83 out of 2, while mean generation latency increased from 8.04 to 9.09 seconds. One incorrect citation was identified despite the relevant information being present elsewhere in the supplied context. Few-Shot performed better on missing-information handling, but Strict JSON was preferred under the conservative evaluation priorities.

See the [Experiment Protocol](PROMPT_EXPERIMENT.md) and the test cases in `prompt_cases.json`. Generated answers and review scores are written to `prompt_runs/`, which is kept locally and not tracked in Git. A separate Task 2 report is not included in this repository.

## Task 3 — Evaluation, Monitoring and Configuration Experiments

The full application pipeline was evaluated end-to-end with **Ragas 0.4.4** using a **local**
Ollama judge (no cloud API) plus deterministic retrieval and behaviour metrics, on 18 verified
questions (9 dev / 9 held-out, split fixed in advance). Five configurations were compared on dev:
K=10/depth 30 (baseline), K=5, K=8, depth 20 and depth 50.

| Config (dev) | Faithfulness | Factual correctness | Context recall | Hit@K | Behaviour OK | Median latency |
|---|---:|---:|---:|---:|---:|---:|
| **K=10, depth 30 (kept)** | **0.750** | **0.529** | 0.792 | 0.750 | **8/9** | 11.4 s |
| K=5 | 0.708 | 0.440 | 0.833 | 0.625 | 7/9 | 5.8 s |
| K=8 | 0.637 | 0.476 | 0.833 | 0.750 | 8/9 | 8.1 s |
| depth 20 | 0.750 | 0.459 | 0.792 | 0.750 | 8/9 | 8.2 s |
| depth 50 | 0.722 | 0.512 | 0.792 | 0.750 | 5/9 | 11.4 s |

Hit@K uses the 8 questions with gold evidence; Behaviour OK uses all 9 and is a deterministic proxy (citation, key points, abstention), not proof of legal correctness.

No alternative met the pre-declared selection rule, so the Task 1/2 configuration is kept; a
retrieval-only held-out check agreed. Main weaknesses: UDHR article lookups and paraphrases that
retrieval misses (chunks carry no title/article boundaries), one confident wrong answer (T3-13),
missing `[S#]` citations and excessive abstention on a partial question. Ragas scores come from
the same model family as the generator and are indicative only.

See [Evaluation Report](evaluation/results/evaluation_report.md) and [evaluation/README.md](evaluation/README.md).

**Monitoring.** Every chat request is logged locally to `monitoring/rag_requests.jsonl`
(latency, tokens, citation counts, errors; **no question/answer text** unless
`RAG_MONITORING_STORE_TEXT=1`). Disable it with `RAG_MONITORING=0`. The app has a
**Monitoring** page (request count, error rate, mean/median/P95 latency, recent requests and the
latest evaluation summary).

## Repository Structure

```text
human-rights-rag/
├── app.py                         # Streamlit entry point (Chat + Monitoring pages)
├── app_pages/
│   ├── chat.py                    # chat UI, source display, monitoring call
│   └── monitoring_dashboard.py    # Monitoring page (served at /monitoring)
├── src/                           # application package
│   ├── core/                      # rag_config.py (settings, RRF_K), monitoring.py (local log)
│   ├── retrieval/                 # hybrid_retriever.py (dense + BM25 + RRF), reranker.py (optional, off)
│   ├── generation/                # prompt_strategies.py (5 strategies), rag_chain.py (pipeline)
│   └── ingestion/                 # ingest_documents, clean_and_enrich, chunk_documents, vector_store
├── scripts/                       # frozen Task 1/2 experiments and legacy utilities (python -m scripts.<name>)
├── evaluation/                    # Task 3 dataset, Ragas evaluation scripts, cache, results and report
├── tests/                         # pytest: unit, regression snapshots, structure, integration (-m integration)
├── docs/                          # project structure guide, refactoring audit and report
├── human_rights_links-2.csv       # legal document URLs and titles (corpus source)
├── prompt_cases.json              # Task 2 fixed contexts and test questions
├── retrieval_results.csv          # Task 1 query-level results
├── retrieval_summary.csv          # Task 1 configuration summary
├── retrieval_passages.csv         # Task 1 retrieved evidence
├── rag_evaluation_report.csv      # output of the legacy scripts/evaluate_rag.py
├── PROMPT_EXPERIMENT.md           # Task 2 prompt evaluation protocol
├── CLAUDE.md, .claude/            # Claude Code project guide, rules and /refactor, /rag-review skills
├── requirements.txt               # pinned runtime dependencies (requirements-dev.txt: pytest, ruff)
├── pyproject.toml                 # pytest and ruff configuration only
├── .gitignore
└── README.md
```

The data and result files stay at the root because the experiment scripts read and write them relative to the project root and historical runs record those paths. See [docs/project_structure.md](docs/project_structure.md) for each folder's responsibility, module dependencies and the old-to-new file mapping.

Local databases, virtual environments, secrets, backup databases and raw experiment-run directories (`advanced_retrieval_runs/`, `prompt_runs/`) are excluded from Git. Original project utilities are retained. The separate Task 1 and Task 2 write-ups are not part of this repository; the tables in this README summarize their results.

## Installation and Local Setup

### 1. Prerequisites

- Python 3.10 or newer (use a version compatible with the installed dependencies).
- Ollama installed and running.
- Internet access for initial dependency/model downloads and document ingestion.

### 2. Prepare the environment

From the cloned repository directory, run in Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install the pinned direct dependencies (the versions the evaluated application ran with on Python 3.14.3):

```powershell
python -m pip install -r requirements.txt        # application + index build
python -m pip install -r requirements-dev.txt    # optional: pytest + ruff
```

The Task 3 evaluation needs extra packages; see `evaluation/requirements-evaluation.txt`.

### 3. Download the local language model

```powershell
ollama pull qwen2.5-coder:7b
ollama list
```

### 4. Prepare the vector database

On a fresh installation, build the index using the updated chunking configuration (1500/300):

```powershell
python -m src.ingestion.vector_store
```

This requires access to the legal document URLs during ingestion and may download the embedding model on its first use. An existing compatible index can be reused. Do not append a new chunk configuration to an older index; back up the old index before rebuilding.

### 5. Run the application

```powershell
python -m src.generation.rag_chain   # one end-to-end CLI query
streamlit run app.py
```

Open http://localhost:8501 in your browser.

If Ollama fails to initialize CUDA, test the model independently using `ollama run qwen2.5-coder:7b`. A smaller context window or CPU execution may help diagnose the issue. Verify that the full input fits before changing the context window; such changes differ from the benchmark settings. The application and the Task 3 evaluation use `num_ctx=8192` (`src/core/rag_config.py`); the Task 2 prompt experiments used 16384.

## Tests and Linting

```powershell
python -m pytest                    # unit, regression and structure tests (no models, ~20 s)
python -m pytest -m integration     # real ChromaDB + MiniLM, read-only (~15 s)
python -m ruff check .
```

The unit tests use fake retrievers and LLMs; Ollama is never called. Regression snapshots in
`tests/fixtures/` (captured before the refactoring) check that all five prompt strategies render
byte-for-byte as before and that retrieval returns the same chunks for the 18 evaluation questions
under all five Task 3 configurations. The integration suite also checks equality with the cached
Task 3 runs. See [docs/refactoring_report.md](docs/refactoring_report.md).

## Reproduce the Experiments

```powershell
# Initial retrieval configurations (requires a prepared index)
python -m scripts.evaluate_retrieval

# Advanced chunking and reranking experiments
python -m scripts.evaluate_advanced_retrieval --mode all

# Prompt experiments using fixed contexts (requires Ollama, not ChromaDB)
python -m scripts.evaluate_prompts

# Task 3: end-to-end Ragas evaluation (see evaluation/README.md for one-time setup)
python evaluation/evaluate_application.py generate --configs A --split all
python evaluation/evaluate_application.py ragas --configs A --split all
python evaluation/evaluate_application.py report
```

Advanced retrieval runs are saved under `advanced_retrieval_runs/`; prompt runs are saved under `prompt_runs/`. After reviewing the generated answers against their supplied passages and completing `prompt_review.csv`, aggregate the scores:

```powershell
python -m scripts.summarize_prompt_review "prompt_runs/<run-folder>"
```

Replace `<run-folder>` with the actual folder name. Preserve the historical index/corpus for exact comparisons; rerunning retrieval on a rebuilt index or changing model settings can produce different results.

## Limitations and Responsible Use

- The retrieval evaluation used eight questions and provisional title/keyword relevance labels. An 87.5% Hit Rate means seven of eight questions retrieved at least one provisionally relevant passage; it is not answer accuracy.
- Prompt results are based on 12 cases per strategy and assistant-assisted review, not independent legal-expert validation. The observed 0% unsupported-claim rate for Strict JSON does not guarantee hallucination-free answers.
- Source IDs help users inspect evidence but do not guarantee citation correctness. The application displays retrieved passages, not independently verified citations.
- The selected configuration is recommended for the tested application, not proven optimal across all datasets and models.
- This application is an educational legal information assistant, not a substitute for professional legal advice. Verify important claims against original legal documents.

## References

- [Prompt Engineering Patterns for Successful RAG Implementations](https://shittuolumide.medium.com/prompt-engineering-patterns-for-successful-rag-implementations-b2707103ab56)
- [StackAI — Prompt Engineering for RAG Pipelines](https://www.stackai.com/blog/prompt-engineering-for-rag-pipelines-the-complete-guide-to-prompt-engineering-for-retrieval-augmented-generation)
