# Refactoring Audit — Human Rights Legal RAG

Date: 2026-12-14 · Commit audited: `e736a0c` · Working tree: clean · Claude Code 2.1.337
Python 3.14.3 (`.venv`, uv-managed) · Ollama models present: `qwen2.5-coder:7b`, `qwen2.5-coder-7b-judge8k`

This audit only lists problems that were found in the code. Each finding names its file and lines in commit `e736a0c`.

## 1. Architecture as found

```text
app.py ── st.navigation ──> app_pages/chat.py ──> rag_chain.run_rag_query
                         └> app_pages/monitoring.py ──> monitoring.load_records/summarize

rag_chain.py      retrieve_passages() -> generate_answer() -> run_rag_query(); setup_rag_chain() (ChatOllama + prompt)
hybrid_retriever  setup_hybrid_retriever() (Chroma + MiniLM + BM25), CustomHybridRetriever.invoke() (5 methods, RRF inline)
prompt_strategies 5 strategies, source_records(), format_context(), build_prompt(), format_docs()
rag_config.py     RAGSettings (frozen dataclass), DEFAULT_SETTINGS, ABSTENTION_MESSAGE
monitoring.py     JSONL request log (text-free by default), summarize(), percentile()

Index build (offline): ingest_documents.py / clean_and_enrich.py -> chunk_documents.py -> vector_store.py
Experiments: evaluate_retrieval.py, evaluate_advanced_retrieval.py (Task 1), evaluate_prompts.py,
             summarize_prompt_review.py (Task 2), evaluation/*.py (Task 3), evaluate_rag.py, rag_chatbot.py (legacy)
```

The layering is already reasonable. `rag_config` is the single source of truth for most settings, and the app and the Task 3 evaluation share `retrieve_passages()`/`generate_answer()`. Most problems are local.

## 2. Protected configuration: verified against the code

| Setting | Required | Found | Where |
|---|---|---|---|
| Retrieval | hybrid dense + BM25 | `retrieval_method='hybrid'` | `rag_config.py:14` |
| Fusion / RRF constant | RRF, 60 | `1 / (60 + rank)` (hard-coded literal) | `hybrid_retriever.py:65` |
| Top-K / candidate depth | 10 / 30 | `top_k=10`, `fetch_k=30` | `rag_config.py:15-16` |
| Chunk size / overlap | 1500 / 300 | 1500 / 300 | `rag_config.py:22-23`, `vector_store.py:33` |
| Embeddings | all-MiniLM-L6-v2 | in settings, **but also hard-coded** | `rag_config.py:21`, `hybrid_retriever.py:14`, `vector_store.py:13`, `rag_chatbot.py:10` |
| Generator | qwen2.5-coder:7b | yes | `rag_config.py:26` |
| Prompt strategy | strict_json | yes | `rag_config.py:27` |
| Reranking | disabled | `rerank=False` | `rag_config.py:17` |
| Context window | 8192 | `num_ctx=8192` | `rag_config.py:30` |
| Local Ollama | yes | `ChatOllama` (default localhost) | `rag_chain.py:31` |

**No discrepancies.** One structural note: `sha256(RAGSettings.as_dict())` is part of every Task 3 cache key (`evaluation/evaluate_application.py:161-163`). The current hash `c8559bce8ad12d5f67fb` matches the 18 cached baseline runs in `evaluation/cache/pipeline_runs.jsonl`. **Adding, removing or renaming a `RAGSettings` field would orphan the cache**, and `report` would then stop finding the historical runs. The same applies to the `JUDGE` dict, which is hashed into Ragas score keys. Both must stay frozen.

## 3. Findings

Priority: **P1** = correctness, privacy or regression risk. **P2** = maintainability that is worth fixing now. **P3** = minor, or accepted as is.

### P1

| # | Finding | Location |
|---|---|---|
| 1 | **No automated tests at all**, and `pytest` is not installed. Behaviour is protected only by the experiment scripts, which need ChromaDB and Ollama. | repository |
| 2 | **Bug: inconsistent return type.** `retrieve_and_rerank` returns `[]` when there are no candidates and a `(top_docs, scored_docs)` tuple otherwise. Both callers unpack two values, so an empty retrieval raises `ValueError`. Not reached by the app, because reranking is disabled. | `reranker.py:26-27, 43`; callers `reranker.py:60`, `evaluate_rag.py:37` |
| 3 | **Privacy edge case in monitoring.** With text storage OFF, `error_message=str(error)[:300]` is still logged. An exception whose message echoes the user's question would put question text into the log. | `monitoring.py:46` |
| 4 | **Monitoring page can crash on a malformed log.** `load_records` accepts any JSON value (for example a bare number), and `summarize` indexes `r['total_ms']`/`r['retrieval_ms']` directly, so one bad line raises `AttributeError`/`KeyError` on the page. | `monitoring.py:85-97, 112, 117-118` |
| 5 | **No dependency manifest.** There is no `requirements.txt`; the README tells users to install an unpinned list "if the repository includes a verified requirements.txt". Only the evaluation extras are pinned. | `README.md` "Installation" |

### P2

| # | Finding | Location |
|---|---|---|
| 6 | **RRF fusion is inlined inside a 27-line `invoke` dispatcher.** The constant 60 is a magic number, and the fusion logic cannot be tested without a vector store. | `hybrid_retriever.py:40-66` |
| 7 | **Hard-coded configuration that duplicates `rag_config`:** the embedding model, the `./chroma_db` path and a retriever `k=10` in `setup_hybrid_retriever`. Changing `RAGSettings.embedding_model` would silently not affect the app. | `hybrid_retriever.py:13-23` |
| 8 | **Dead parameter:** `setup_hybrid_retriever(csv_file=...)` is never used. No caller passes it. | `hybrid_retriever.py:13` |
| 9 | **Duplicated pipeline wiring:** `CustomHybridRetriever(*setup_hybrid_retriever())` plus `setup_rag_chain()` is repeated in the app and in `rag_chain.__main__`. | `app_pages/chat.py:16-27`, `rag_chain.py:135-144` |
| 10 | **Duplicated ingestion logic:** CSV loading, `AsyncHtmlLoader` fetching and BeautifulSoup tag stripping appear twice, almost verbatim. | `ingest_documents.py:13-47`, `clean_and_enrich.py:81-100` |
| 11 | **Duplicated literals:** the abstention sentence appears both in `ABSTENTION_MESSAGE` and inside the `STRICT` prompt text. The strategy validation `if strategy not in STRATEGIES` is repeated. `DEFAULT_STRATEGY` duplicates `DEFAULT_SETTINGS.prompt_strategy`, and its comment ("Provisional until manual evaluation is complete") is stale. | `rag_config.py:45-47`, `prompt_strategies.py:19, 36, 46-47, 56-57` |
| 12 | **Missing type hints and docstrings** on most public functions of the application modules (`hybrid_retriever`, `prompt_strategies`, `rag_chain`, `monitoring`, `reranker`). | as listed |
| 13 | **Unused imports:** `os` (`vector_store.py:1`, `reranker.py:1`, `chunk_documents.py:1`, `rag_chatbot.py:1`), `pandas` (`chunk_documents.py:2`). | as listed |
| 14 | **Library code prints to stdout** (`setup_rag_chain`, the reranker and the ingestion functions) instead of using `logging`. | `rag_chain.py:29`, `reranker.py:9,22,29` |

### P3: recorded, intentionally not changed

| # | Finding | Decision |
|---|---|---|
| 15 | `write_csv` is defined three times, `relevant`/RR logic is repeated in the Task 1 scripts, and `explore_title_bm25.py` re-implements RRF. | **Left unchanged.** These are frozen experiment scripts that produced the historical results. Note that the re-implementation deliberately omits within-ranking de-duplication and asserts equality with the project retriever. |
| 16 | `monitoring.percentile` and `evaluation_metrics.latency_stats` both implement a nearest-rank P95. | Left as is: the app must not depend on the evaluation package. |
| 17 | The sidebar hard-codes the labels "Hybrid", "RRF", "Strict JSON" and "Structured JSON" instead of deriving them from settings. | Left as is. Deriving them would change visible UI text, and the values are protected anyway. |
| 18 | The chat page shows `str(exception)` to the user. | Acceptable for a local, single-user app. |
| 19 | `rag_chatbot.py` and `evaluate_rag.py` are superseded legacy utilities. `evaluate_rag.py` uses the reranker and writes the historical `rag_evaluation_report.csv`. | Kept: the README says that original utilities are retained. They were not run. |
| 20 | `evaluation/verify_dataset.py` **rewrites** `evaluation_dataset.json`. | Documented as protected; it was not run. |
| 21 | The README lists `retrieval_report.md`, `prompt_report.md` and `results/`, but these are not in the repository (the README says they are "to be copied"). | Documentation inconsistency, flagged for the author. |
| 22 | `.env` holds `OPENAI_API_KEY` and `COHERE_API_KEY`, but no code reads `.env`. It is git-ignored. | Not committed. It is not needed by the local-only app. Recommendation: the owner can delete or rotate these keys if they are unused. |

### Security and privacy review: no issues beyond #3 and #22

- All inference is local: Ollama on localhost and cached HF embeddings. The evaluation scripts already force `HF_HUB_OFFLINE`, disable Ragas and Chroma telemetry, and pop `OPENAI_API_KEY`.
- The monitoring log, the caches, `.env` and the Chroma databases are git-ignored.
- In Streamlit, `st.markdown` renders model output as markdown with HTML disabled by default, so there is no HTML injection.

## 4. Refactoring plan (behaviour-preserving)

1. **Baseline first.** Install `pytest` and `ruff` (dev only). Write deterministic unit tests with fakes, plus golden snapshots taken *before* any change: rendered prompts for all 5 strategies, and real-index retrieval chunk IDs for the 18 evaluation questions.
2. **`hybrid_retriever.py`:** extract a pure `reciprocal_rank_fusion()` and an `RRF_K = 60` constant. Read the embedding model and path from settings. Drop the dead `csv_file` parameter. Add `load_hybrid_retriever(settings)`. Add type hints. Keep every existing name that other modules import (`tokenize`, `chunk_key`, `CustomHybridRetriever`, `keyword_search`, `.store`, `setup_hybrid_retriever`).
3. **`prompt_strategies.py`:** single validation helper; build the abstention line from `ABSTENTION_MESSAGE`, with byte-identical output enforced by the snapshot; type hints.
4. **`rag_chain.py`:** add `build_pipeline(settings)` and use it in the app and in `__main__`; use `logging`; type hints. Keep the `format_docs` re-export (used by `evaluate_rag.py`).
5. **`monitoring.py`:** redact the question from error messages when text storage is off; skip non-object log lines; make `summarize` tolerant of missing fields; type hints.
6. **Ingestion:** extract `html_to_text()` / `load_link_table()` / `fetch_documents()` once and reuse them in `clean_and_enrich.py`. Remove unused imports.
7. **`reranker.py`:** return `([], [])` consistently.
8. **Dependencies:** add a pinned `requirements.txt` built from the verified environment, plus `requirements-dev.txt` and a minimal `pyproject.toml` (pytest and ruff config only).
9. **Not touched:** `RAGSettings` fields, `JUDGE`, all of `evaluation/` (scripts, dataset, results, cache), the Task 1/2 experiment scripts, `chroma_db*`, `prompt_runs/`, `advanced_retrieval_runs/`, and the root result CSVs.
