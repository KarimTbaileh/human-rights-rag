# Human Rights Legal RAG — project guide for Claude Code

A local, educational RAG assistant over international human-rights instruments: hybrid retrieval (dense + BM25, fused with RRF) → strict JSON prompt → `qwen2.5-coder:7b` via local Ollama → an answer with `[S#]` source citations, in a Streamlit UI. Task 1 tuned retrieval, Task 2 tuned prompting, Task 3 evaluated with Ragas and added local monitoring. The current goal is maintainability **without changing behaviour or invalidating those results**.

## Architecture (important files)

Full guide: `docs/project_structure.md`. Package imports only (`from src.core.rag_config import ...`); dependencies point one way: `core` ← `retrieval` ← `generation` ← `app_pages`; `ingestion` depends only on `core`.

- `src/core/rag_config.py`: `RAGSettings` / `DEFAULT_SETTINGS`, `RRF_K`, `PROJECT_ROOT`. This is the single source of truth for the evaluated configuration.
- `src/core/monitoring.py`: local JSONL request log at `<repo>/monitoring/rag_requests.jsonl`. It is text-free by default.
- `src/retrieval/hybrid_retriever.py`: Chroma + MiniLM + BM25, `reciprocal_rank_fusion()`, `CustomHybridRetriever.invoke()`. `src/retrieval/reranker.py` is optional and off.
- `src/generation/prompt_strategies.py`: the 5 Task 2 strategies (`baseline`, `separated`, `strict_plain`, `strict_json`, `few_shot`), the JSON context and source IDs.
- `src/generation/rag_chain.py`: `build_pipeline()`, `retrieve_passages()`, `generate_answer()`, `run_rag_query()`, `extract_citations()`, `describe_settings()`.
- `src/ingestion/`: offline index build: `ingest_documents` → `clean_and_enrich` → `chunk_documents` → `vector_store`.
- `app.py` (entry point) → `app_pages/chat.py`, `app_pages/monitoring_dashboard.py` (Streamlit; URL `/monitoring`).
- `scripts/`: frozen Task 1/2 experiment scripts and legacy utilities. Run them as `python -m scripts.<name>`.
- `evaluation/`: Task 3 Ragas evaluation (5 configs A–E), dataset, cache and results. Stays in place; run as `python evaluation/<script>.py`.
- `tests/`: pytest suite (unit, regression, structure, integration).
- Data and evidence stay at the root (fixed historical paths): `human_rights_links-2.csv`, `prompt_cases.json`, `retrieval_*.csv`, `rag_evaluation_report.csv`.

## Commands (PowerShell or Git Bash, from the repo root, `.venv` active)

```powershell
streamlit run app.py                      # the app (needs Ollama running)
python -m src.generation.rag_chain       # one end-to-end CLI query
python -m pytest                          # unit + regression tests (fast, no models)
python -m pytest -m integration           # also loads ChromaDB + MiniLM (read-only, ~1 min)
python -m ruff check .                    # lint
```

ChromaDB cannot open absolute paths that contain the Arabic folder name. Always run from the repo root, so that `./chroma_db` stays relative. Use `python -m src...` / `python -m scripts...` (not `python src/.../x.py`), so that the `src` package is importable without `sys.path` changes.

## Coding standards

Follow `.claude/rules/python-quality.md`, `rag-integrity.md` and `testing.md`. In short: small typed functions, no new abstractions or dependencies without need, `logging` instead of `print` in library code, and explicit errors.

## Protected experimental configuration (do not change silently)

Hybrid dense+BM25 · RRF k=60 · top_k 10 · fetch_k 30 · chunks 1500/300 · `all-MiniLM-L6-v2` · `qwen2.5-coder:7b` · `strict_json` · rerank off · num_ctx 8192 · temperature 0 · seed 42 · num_predict 512 · local Ollama only.

`RAGSettings` fields and the `JUDGE` dict in `evaluation/evaluate_application.py` are hashed into the Task 3 cache keys. **Never add, remove or rename a `RAGSettings` field.** `tests/test_config.py` guards the hash.

## Protected artifacts (read-only)

`chroma_db/`, `chroma_db_backup/`, `evaluation/evaluation_dataset.json`, `evaluation/results/`, `evaluation/cache/`, `prompt_runs/`, `advanced_retrieval_runs/`, `prompt_cases.json`, the root `*_results.csv`/`*_summary.csv`/`*_passages.csv`/`rag_evaluation_report.csv`, and `human_rights_links-2.csv`. Do not run scripts that write them (`src/ingestion/vector_store.py`, `evaluation/verify_dataset.py`, any `scripts/evaluate_*.py`, `evaluation/*.py` except `evaluation_metrics.py`) without explicit approval. The frozen scripts in `scripts/` and `evaluation/` may only receive import or path fixes, never logic changes.

## Privacy

Everything runs locally. Never send corpus text, questions, monitoring logs or `.env` contents to external services. `monitoring/rag_requests.jsonl` is private user data: do not print its contents. Use a temporary `RAG_MONITORING_LOG` for smoke tests.

## Definition of done

The change is minimal and in scope. `python -m pytest` passes, and so does `-m integration` if retrieval, the config or the prompts were touched. `ruff check` is clean for the touched files. Protected values and artifacts are unchanged (`git status` shows no protected paths). Docs are updated where behaviour or commands changed. Results are reported honestly, including anything not run.

## Git

Do not commit, push, merge, rebase or tag without explicit user approval. Use no destructive commands (`reset --hard`, `clean`, `checkout --`, force push). Preserve uncommitted user changes.

## Project skills

`/refactor <scope>`: incremental, test-guarded refactor. `/rag-review [range]`: read-only review of the current diff (named to avoid the built-in `/review` alias of `/code-review`).
