# Project Structure

How the Human Rights Legal RAG repository is organized, how the pieces depend on each other, and how to run them. Always run commands from the repository root with the `.venv` active.

## 1. Folders and their responsibilities

```text
human-rights-rag/
├── app.py                  Streamlit entry point: page config + navigation (Chat, Monitoring)
├── app_pages/              Streamlit pages (UI only)
│   ├── chat.py             chat UI, sidebar configuration, source display, monitoring call
│   └── monitoring_dashboard.py   request statistics + latest Task 3 summary (URL /monitoring)
├── src/                    the application package (no Streamlit imports)
│   ├── core/               rag_config.py: RAGSettings, DEFAULT_SETTINGS, RRF_K, PROJECT_ROOT, ABSTENTION_MESSAGE
│   │                       monitoring.py: local JSONL request log, text-free by default
│   ├── retrieval/          hybrid_retriever.py: Chroma + MiniLM + BM25, reciprocal_rank_fusion, CustomHybridRetriever
│   │                       reranker.py: optional cross-encoder (Task 1 experiment; disabled in the app)
│   ├── generation/         prompt_strategies.py: the 5 Task 2 strategies, source records, JSON context
│   │                       rag_chain.py: build_pipeline, retrieve_passages, generate_answer, run_rag_query
│   └── ingestion/          offline index build: ingest_documents -> clean_and_enrich -> chunk_documents -> vector_store
├── scripts/                frozen Task 1/2 experiment scripts and legacy utilities
├── evaluation/             Task 3: dataset, Ragas evaluation, deterministic metrics, cache, results, report
├── tests/                  pytest suite and golden fixtures
├── docs/                   this guide, refactoring audit and refactoring report
├── .claude/                Claude Code rules and the /refactor and /rag-review skills
└── root data files         human_rights_links-2.csv, prompt_cases.json, retrieval_*.csv,
                            rag_evaluation_report.csv, PROMPT_EXPERIMENT.md
```

Git-ignored local folders: `chroma_db/` (the evaluated index), `chroma_db_backup/`, `monitoring/` (private request log), `prompt_runs/`, `advanced_retrieval_runs/`, `evaluation/cache/`, `.venv/`.

**Why some files stay at the root.** The Task 1/2 scripts read `human_rights_links-2.csv` and write their CSVs and run folders relative to the working directory. `prompt_runs/*/settings.json` records the absolute path of the root `prompt_cases.json`. The index must be opened through the relative path `./chroma_db`, because Chroma's loader fails on absolute paths containing the non-ASCII (Arabic) parent folder name. Moving these files would break reproducibility and historical references.

## 2. Entry point and module dependencies

`streamlit run app.py` is the application entry point. Streamlit puts the repository root on `sys.path`, so the pages import `src.*` directly.

```text
app.py ──> app_pages/chat.py ─────────────┬──> src.generation.rag_chain ──┬──> src.retrieval.hybrid_retriever ──> src.core.rag_config
       └─> app_pages/monitoring_dashboard.py│                              └──> src.generation.prompt_strategies ──> src.core.rag_config
                    │                       └──> src.core.monitoring ─────────> src.core.rag_config
                    └──> src.core.monitoring
src.retrieval.reranker ──> src.retrieval.hybrid_retriever
src.ingestion.vector_store ──> chunk_documents ──> clean_and_enrich ──> ingest_documents ;  vector_store ──> src.core.rag_config
scripts/*, evaluation/* ──> src.* (never the other way round)
```

The rules:
- Dependencies point one way: `core` ← `retrieval` ← `generation` ← `app_pages`.
- `ingestion` depends only on `core`.
- `src` never imports from `scripts`, `evaluation` or `tests`.
- All imports are absolute (`from src.core.rag_config import DEFAULT_SETTINGS`).
- The `__init__.py` files hold only a docstring, so importing a subpackage never loads models.

## 3. How a question is answered

1. `app_pages/chat.py` calls `build_pipeline(DEFAULT_SETTINGS)` once, cached with `st.cache_resource`. This loads MiniLM, opens `./chroma_db` read-only, builds BM25 over the same chunks and creates the `ChatOllama` client (`qwen2.5-coder:7b`, num_ctx 8192, temperature 0, seed 42).
2. `run_rag_query()` → `retrieve_passages()`. Dense and BM25 each return 30 candidates (`fetch_k`), which `reciprocal_rank_fusion()` fuses (score Σ 1/(60 + rank), one count per ranking) into the top 10.
3. `generate_answer()`:
   - With no passages, it returns `ABSTENTION_MESSAGE` without calling the LLM.
   - Otherwise it numbers the passages `S1..S10` (`source_records`), serializes them as JSON (`strict_json`), sends the system and human messages to local Ollama, and checks the cited `[S#]` IDs against the supplied ones.
4. The page shows the answer and the retrieved sources (ID, title, chunk ID, link, text). `src.core.monitoring.record_request()` appends a text-free record to `<repo>/monitoring/rag_requests.jsonl`.

## 4. Commands

```powershell
streamlit run app.py                              # application (Ollama must be running)
python -m src.generation.rag_chain                # one end-to-end CLI query
python -m pytest                                  # unit, regression and structure tests (no models)
python -m pytest -m integration                   # real ChromaDB + MiniLM, read-only
python -m ruff check .

# Offline index build. WARNING: rebuilds ./chroma_db, the evaluated index. Back it up first.
python -m src.ingestion.vector_store

# Task 1/2 experiments (write new run folders or root CSVs; they do not need re-running)
python -m scripts.evaluate_retrieval
python -m scripts.evaluate_advanced_retrieval --mode all
python -m scripts.evaluate_prompts
python -m scripts.summarize_prompt_review "prompt_runs/<run-folder>"

# Task 3 evaluation (unchanged commands; see evaluation/README.md)
python evaluation/evaluate_application.py generate --configs A --split all
python evaluation/evaluate_application.py ragas --configs A --split all
python evaluation/evaluate_application.py report
```

Use `python -m package.module` rather than `python src/.../module.py`. With `-m`, the root is on `sys.path`, so `src` and `scripts` resolve without any `sys.path` code. The `evaluation/` scripts keep their original command form, because they add the root to `sys.path` themselves (pre-existing, frozen code).

## 5. Old → new file locations

| Before (root) | After |
|---|---|
| `rag_config.py` | `src/core/rag_config.py` |
| `monitoring.py` | `src/core/monitoring.py` |
| `hybrid_retriever.py` | `src/retrieval/hybrid_retriever.py` |
| `reranker.py` | `src/retrieval/reranker.py` |
| `rag_chain.py` | `src/generation/rag_chain.py` |
| `prompt_strategies.py` | `src/generation/prompt_strategies.py` |
| `ingest_documents.py`, `clean_and_enrich.py`, `chunk_documents.py`, `vector_store.py` | `src/ingestion/` (same file names) |
| `evaluate_retrieval.py`, `evaluate_advanced_retrieval.py` (Task 1) | `scripts/` |
| `evaluate_prompts.py`, `summarize_prompt_review.py` (Task 2) | `scripts/` |
| `evaluate_rag.py`, `rag_chatbot.py`, `audit_data.py` (legacy utilities) | `scripts/` |
| `app_pages/monitoring.py` | `app_pages/monitoring_dashboard.py` (earlier cleanup; URL still `/monitoring`) |
| `app.py`, `app_pages/chat.py`, `evaluation/`, all data and result files | unchanged |

| Old command | New command |
|---|---|
| `python rag_chain.py` | `python -m src.generation.rag_chain` |
| `python vector_store.py` (and the other ingestion stages) | `python -m src.ingestion.vector_store` (and so on) |
| `python reranker.py` | `python -m src.retrieval.reranker` |
| `python evaluate_retrieval.py` etc. | `python -m scripts.evaluate_retrieval` etc. |
| `streamlit run app.py`, `python evaluation/<script>.py ...` | unchanged |

The historical Task 3 reports in `evaluation/results/` (read-only evidence) still mention `rag_config.py` and `monitoring.py` by their old root names. This table is the translation.

## 6. Compatibility decisions

- **No root shim modules.** Shims would bring back 11 files at the root and keep two import styles alive. All callers were updated instead, so each module is implemented exactly once (checked by `tests/test_project_structure.py`).
- **Frozen scripts (`scripts/`, `evaluation/`) received import-line changes only.** For example, `from rag_config import RAGSettings` became `from src.core.rag_config import RAGSettings`. The one exception is the `--cases` default in `scripts/evaluate_prompts.py`, which is now computed from the project root and still resolves to the same root `prompt_cases.json`. No experimental logic changed.
- **Task 3 cache keys are unaffected.** They hash `RAGSettings.as_dict()` values and the `JUDGE` dict, not module paths. `tests/test_config.py` checks all 5 configuration hashes.
- **Fixed locations preserved.** `./chroma_db` stays relative. The monitoring log is built from `PROJECT_ROOT`, not the module's own folder, so it stays at `<repo>/monitoring/rag_requests.jsonl` after the move.
