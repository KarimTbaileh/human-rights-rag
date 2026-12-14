# Refactoring Report: Human Rights Legal RAG

Date: 2026-12-14 · Base commit: `e736a0c` · Nothing has been committed. All changes are in the working tree for review.
Detailed findings with line references: [refactoring_audit.md](refactoring_audit.md).

> Sections 1–9 describe the code refactoring using the original root-level file names (for example `rag_chain.py`). Section 10 describes the later move into the `src/` and `scripts/` packages; the old-to-new mapping is in [project_structure.md](project_structure.md#5-old--new-file-locations).

## 1. Initial architecture

A Streamlit app (`app.py` → `app_pages/chat.py`, `app_pages/monitoring.py`) calls `rag_chain.run_rag_query()`. That function runs `CustomHybridRetriever` (dense Chroma + BM25, fused with RRF), formats the passages as a strict JSON prompt (`prompt_strategies`), sends it to `qwen2.5-coder:7b` via local Ollama, and checks the `[S#]` citations. `rag_config.RAGSettings` holds the evaluated configuration, and `monitoring.py` writes a text-free JSONL log. The index is built offline (ingest → clean → chunk → `vector_store.py`). The experiment scripts for Tasks 1–3 sit alongside. The layering was already sound, so this was a targeted clean-up rather than a restructure.

## 2. Code smells actually found (summary)

| Priority | Smell | Where |
|---|---|---|
| P1 | No tests and no pytest installed | repository |
| P1 | `retrieve_and_rerank` returned `[]` or a tuple, so callers unpacking two values crashed on empty retrieval | `reranker.py` |
| P1 | With text storage off, exception text could still echo the question into the log | `monitoring.py` |
| P1 | One malformed log line (a non-object, or missing fields) crashed the Monitoring page | `monitoring.py` |
| P1 | No dependency manifest | root |
| P2 | RRF inlined in a long dispatcher, with the magic constant `60` | `hybrid_retriever.py` |
| P2 | Embedding model, index path and `k` hard-coded, duplicating `rag_config`; dead `csv_file` parameter | `hybrid_retriever.py`, `vector_store.py` |
| P2 | Retriever + LLM wiring duplicated | `app_pages/chat.py`, `rag_chain.py` |
| P2 | CSV loading, async fetch and HTML-to-text duplicated almost verbatim | `ingest_documents.py`, `clean_and_enrich.py` |
| P2 | Abstention sentence duplicated; strategy validation repeated; stale "provisional" comment | `prompt_strategies.py` |
| P2 | Missing type hints and docstrings; unused imports; `print` in library code | several |

## 3. Refactoring changes

| File | Change |
|---|---|
| `rag_config.py` | Added the module-level `RRF_K = 60`. Added a class docstring warning that the fields are hashed into the Task 3 cache keys. Type hints. **No field changed.** |
| `hybrid_retriever.py` | Extracted the pure `reciprocal_rank_fusion(rankings, k, rrf_k=RRF_K)`. The embedding model, path and `k` now default from settings. Added `load_hybrid_retriever(settings)`. Removed the unused `csv_file` parameter (no caller passed it). Clearer unknown-method error. Types and docstrings. |
| `prompt_strategies.py` | `_check_strategy()` helper. The `STRICT` prompt now interpolates `ABSTENTION_MESSAGE`, and the result is byte-identical (snapshot-tested). `DEFAULT_STRATEGY` is taken from settings. Types and docstrings. |
| `rag_chain.py` | New `build_pipeline(settings)` → `(retriever, llm, prompt)`. `logging` replaces `print` in `setup_rag_chain`. The CLI demo moved into `main()`. Types and docstrings. The `format_docs` re-export is kept for `evaluate_rag.py`. |
| `app_pages/chat.py` | `init_rag_system()` is now `return build_pipeline(SETTINGS)`. Sidebar labels come from `describe_settings(SETTINGS)` instead of fixed text; the rendered text for the evaluated configuration is unchanged (pinned by `tests/test_chat_page.py`). |
| `app_pages/monitoring.py` → `app_pages/monitoring_dashboard.py` | Renamed to remove the module-name collision with the root `monitoring.py`. `app.py` sets `url_path="monitoring"`, so **the page URL is unchanged (`/monitoring`)**. Content is unchanged. |
| `app.py` | Points to the renamed page and keeps `url_path="monitoring"`. |
| `rag_chain.py` (final cleanup) | `describe_settings()` builds the sidebar labels. `build_pipeline()` raises `ValueError` for `rerank=True`, because the app pipeline never reranks; previously the sidebar would have said "Reranking: Enabled" while nothing was reranked. |
| `hybrid_retriever.py`, `prompt_strategies.py` (final cleanup) | `RETRIEVAL_LABELS`, `STRATEGY_LABELS`, `CONTEXT_FORMAT_LABELS` and `CITING_STRATEGIES` are display metadata only. `load_hybrid_retriever()` also forwards `settings.top_k`. |
| `README.md` | Pinned install instructions, a Tests section and an updated tree. The broken links to `retrieval_report.md` / `prompt_report.md` and the non-existent `results/` folder were replaced with pointers to the evidence that does exist. |
| `monitoring.py` | The question is redacted from `error_message` unless `RAG_MONITORING_STORE_TEXT=1`. `load_records` skips non-object lines. `summarize` skips missing fields. `stacklevel` on warnings. Types. |
| `ingest_documents.py` | Extracted `load_link_table()`, `fetch_html_documents()` and `html_to_text()`. |
| `clean_and_enrich.py` | Reuses those helpers instead of the duplicated code. |
| `reranker.py` | Returns `([], [])` consistently. Uses `logging` and `load_hybrid_retriever()`. Types. |
| `vector_store.py` | Reads the embedding model, path and chunk sizes from settings (same values). Added a warning docstring that running it rebuilds the index. |
| `chunk_documents.py`, `rag_chatbot.py`, `audit_data.py` | Removed unused imports and fixed whitespace only. |
| New | `requirements.txt` (pinned to the verified environment), `requirements-dev.txt`, `pyproject.toml` (pytest and ruff config only), `tests/`, `docs/`, `CLAUDE.md`, `.claude/`. |

**Behaviour changes (intentional, only in edge or error paths):**
- The reranker no longer crashes on empty retrieval.
- Monitoring redacts the question from error messages.
- The Monitoring page tolerates malformed log lines.
- `build_pipeline()` rejects `rerank=True`, which the default settings never use.

**Nothing changed on the normal query path, in the UI text or in the page URLs.**

## 4. Before and after examples

RRF, from an inline loop inside `invoke()` to a testable function with a named constant:

```python
# before (inside CustomHybridRetriever.invoke)
scores = defaultdict(float); documents = {}
for ranking in rankings:
    seen = set()
    for rank, doc in enumerate(ranking, 1):
        ...
        scores[key] += 1 / (60 + rank)
return [documents[key] for key in sorted(scores, key=scores.get, reverse=True)[:k]]

# after
depth = max(k, fetch_k)
return reciprocal_rank_fusion(
    [self.store.similarity_search(query, k=depth), self.keyword_search(query, depth)], k)
```

Pipeline wiring in the app:

```python
# before                                          # after
bm25, vector_retriever = setup_hybrid_retriever()  @st.cache_resource
hybrid_retriever = CustomHybridRetriever(          def init_rag_system():
    bm25, vector_retriever)                            return build_pipeline(SETTINGS)
llm, prompt = setup_rag_chain(settings=SETTINGS)
return hybrid_retriever, llm, prompt
```

Monitoring privacy:

```python
# before: error_message=str(error)[:300]          -> could contain the user's question
# after:  error_message=_error_message(error, question)  # question -> '[question redacted]'
```

## 5. Principles applied

- **SRP / separation of concerns:** fusion is separate from dispatching; HTML-to-text is separate from enrichment; the UI only calls `build_pipeline` and `run_rag_query`.
- **DRY:** ingestion helpers, pipeline wiring, the abstention sentence, strategy validation, and settings reused in place of hard-coded literals.
- **KISS / YAGNI:** no new classes, interfaces or frameworks; plain functions only. The frozen experiment scripts were deliberately not "cleaned".
- **Explicit errors:** clearer messages; only boundary code (app and monitoring) catches broadly, with comments.
- **Testability:** pure functions plus injected retriever and LLM, so everything is tested with fakes.

## 6. Protected configuration and artifacts

Verified unchanged: hybrid dense + BM25, RRF 60, top_k 10, fetch_k 30, chunks 1500/300, `all-MiniLM-L6-v2`, `qwen2.5-coder:7b`, `strict_json`, rerank off, num_ctx 8192, temperature 0, seed 42, num_predict 512, local Ollama. There were no discrepancies with the requested values.

The 5 prompt strategies and 5 Task 3 configurations are preserved. `git status` shows no change under `evaluation/`, `chroma_db*/`, `prompt_runs/`, `advanced_retrieval_runs/`, the root result CSVs or `prompt_cases.json`. No experiment was rerun and no index was rebuilt.

## 7. Tests

| Suite | Content | Baseline (before refactor) | Final |
|---|---|---|---|
| Unit (`python -m pytest`) | RRF scoring, ties, de-duplication, depth; tokenization; dispatcher; prompt selection; byte-exact prompt snapshots; JSON context; source IDs; citations; empty context; LLM invocation (fake); `setup_rag_chain` and `build_pipeline` (including the rerank guard); sidebar labels; monitoring records, privacy, robustness, summary; config protection and the 5 Task 3 cache hashes; ingestion cleaning and chunking; reranker; Streamlit via AppTest: the Chat page through `app.py` (sidebar text, a full chat turn with a fake pipeline, empty-retrieval abstention, a text-free monitoring record), navigation to the Monitoring page, and the Monitoring page itself | **71 passed** | **96 passed** (118 after the reorganization; see section 10) |
| Integration (`-m integration`) | Real Chroma + MiniLM: 90 retrieval snapshots (18 questions × 5 configs) plus equality with all 54 cached Task 3 runs plus citation metadata | **92 passed** | **92 passed** |
| Ruff | E, F, W, I, B, UP (frozen scripts: F only) | 53 findings, 0 pyflakes errors | **All checks passed** |

The final results above come from the last run, after all cleanup changes. Also verified: `python -m compileall` passes, and the import checks pass.

The 25 tests added after the baseline are regression tests for the new functions, the fixed bugs and the UI. The 3 monitoring tests and the reranker test were confirmed to **fail on the original code** before the fixes. The sidebar test was written against the original chat page and passed there before the labels were derived from settings. The snapshot fixtures were generated from the unmodified code, and the retrieval snapshot agreed with the evaluation cache on 54 of 54 runs.

**Smoke tests (manual, real Ollama), run after the main refactor:**
- `python rag_chain.py` before and after: identical 10 sources (same IDs, titles and chunk IDs in the same order), the same answer text with `[S1]`, and no invalid citations. Generation took ~18 s. Identical LLM output is not guaranteed in general, but it matched here.
- `app.py` was driven through `streamlit.testing.AppTest` with a temporary monitoring log:
  - The answerable question (UDHR Art. 26) was answered with a citation and an expander showing 10 sources (`id, title, chunk_id, url, text`).
  - The unanswerable question (German tax-evasion sentence) returned exactly `ABSTENTION_MESSAGE`.
  - 2 success records were logged, with no question text.

**After the final cleanup:** `streamlit run app.py --server.headless true` reported `/_stcore/health` = `ok` with no errors in the server log. Streamlit returns HTTP 200 for any path, so navigation to `/monitoring` is verified by the AppTest navigation test instead. The real-Ollama smoke tests were not repeated, because the cleanup touched only labels, the page file name, the rerank guard and docs. The pipeline functions those tests exercise are unchanged, and they are covered by the unit and integration suites.

**Not run:** the `generate` / `ragas --dry-run` stages of `evaluation/evaluate_application.py`. The auto-mode permission classifier blocked executing that script, and it was not worked around. Cache-key compatibility was verified instead by recomputing the run-key hashes of all 5 configurations in `tests/test_config.py`, and by checking retrieval equality with the cache. Ragas score keys depend only on the `JUDGE` dict and the cached inputs, and neither changed.

## 8. Claude Code configuration (version 2.1.337)

- `CLAUDE.md`: overview, architecture, commands, standards, protected configuration and artifacts, privacy, definition of done, git restrictions.
- `.claude/rules/python-quality.md` (loads for `**/*.py`), `rag-integrity.md` (always), `testing.md` (always).
- `.claude/skills/refactor/SKILL.md` (`/refactor`) and `.claude/skills/rag-review/SKILL.md` (`/rag-review`):
  - Both have `disable-model-invocation: true`, so they run only when you type the command.
  - `/rag-review` is limited by `allowed-tools` to read-only tools: Read/Grep/Glob, git diff/status/log/show, pytest and ruff.
  - The review skill is named `rag-review` rather than `review`. The Claude Code docs list `/review` as an alias of the bundled `/code-review`, and a project skill does not replace a built-in command's aliases.
- User-level `~/.claude` configuration was not modified.

### Using the skills

```text
/refactor monitoring.py          # inspect -> smells -> baseline tests -> plan -> small steps -> tests -> diff -> report
/refactor hybrid_retriever.py:CustomHybridRetriever.invoke
/rag-review                      # read-only review of uncommitted changes, findings by severity with file:line
/rag-review HEAD~1..HEAD         # review a commit range
```

Skills are discovered when a session starts, so start a new Claude Code session (or check `/skills`) to see `/rag-review`.

## 9. Remaining limitations

- The Task 1/2 experiment scripts keep their duplicated helpers (`write_csv`, the RRF re-implementation in `explore_title_bm25.py`) on purpose, as frozen evidence.
- `.env` contains two API keys that no code uses. It is git-ignored, and no tracked or new file contains a key. The owner may want to delete or rotate the keys; they were not touched.
- The separate Task 1 and Task 2 reports are not in the repository. The README now says so instead of linking to them.
- The `rerank` field stays in `RAGSettings` (it is part of the Task 3 cache hash), but the application rejects `rerank=True`. Reranking is only available through `reranker.py`.
- `requirements.txt` pins only direct dependencies and was verified on Windows / Python 3.14 only. Transitive versions are not locked.
- Integration tests need the local `chroma_db/` and a cached MiniLM model, and skip otherwise. The cache-equality test needs the git-ignored `evaluation/cache/`.
- Git sees the page rename as a deleted `app_pages/monitoring.py` plus a new untracked `app_pages/monitoring_dashboard.py`. Staging both together will record it as a rename.

## 10. Repository reorganization (src/ and scripts/ packages)

**Goal:** a clean, modular layout without changing behaviour. The full guide, dependency diagram and old-to-new mapping are in [project_structure.md](project_structure.md).

### Moves

| From (root) | To |
|---|---|
| `rag_config.py`, `monitoring.py` | `src/core/` |
| `hybrid_retriever.py`, `reranker.py` | `src/retrieval/` |
| `rag_chain.py`, `prompt_strategies.py` | `src/generation/` |
| `ingest_documents.py`, `clean_and_enrich.py`, `chunk_documents.py`, `vector_store.py` | `src/ingestion/` |
| `evaluate_retrieval.py`, `evaluate_advanced_retrieval.py`, `evaluate_prompts.py`, `summarize_prompt_review.py`, `evaluate_rag.py`, `rag_chatbot.py`, `audit_data.py` | `scripts/` |

Files were moved with plain `mv`, so the Git index was not touched; the earlier uncommitted edits moved with them. New files: `src/__init__.py`, `src/{core,retrieval,generation,ingestion}/__init__.py` and `scripts/__init__.py` (docstrings only), `tests/test_project_structure.py` and `docs/project_structure.md`.

**Kept in place, with reasons:**
- `app.py` and `app_pages/` (the entry point).
- `evaluation/`: its commands, caches and results are historical evidence.
- The root data and evidence files: `human_rights_links-2.csv`, `prompt_cases.json`, `retrieval_*.csv`, `rag_evaluation_report.csv` and `PROMPT_EXPERIMENT.md`. Scripts use them relative to the working directory, and `prompt_runs/*/settings.json` records the absolute path of `prompt_cases.json`.

### Import and path changes

- **Imports:** 66 import statements were rewritten mechanically, and only import statements were touched. `from X import ...` became `from src.<pkg>.X import ...`, and `import X` became `from src.<pkg> import X`, which keeps the bound name for the tests' monkeypatching. This covered `app_pages/`, `src/`, `scripts/`, `evaluation/` and `tests/`. Ruff then re-sorted the import blocks of the non-frozen files.
- **`src/core/rag_config.py`:** added `PROJECT_ROOT = Path(__file__).resolve().parents[2]`. This is a module constant, not a `RAGSettings` field, so the settings hashes are unchanged.
- **`src/core/monitoring.py`:** `DEFAULT_LOG` is now built from `PROJECT_ROOT` instead of the module's own folder. Without this, moving the module would have silently moved the private log to `src/core/monitoring/`. It stays at `<repo>/monitoring/rag_requests.jsonl`.
- **`scripts/evaluate_prompts.py`:** the `--cases` default changed from `Path(__file__).with_name(...)` to `Path(__file__).resolve().parents[1] / 'prompt_cases.json'`. It is the same root file and the same recorded path.
- **`tests/conftest.py`:** the `sys.path.insert` was removed. `pyproject.toml` now sets `pythonpath = ["."]`. Ruff's isort setting is now `known-first-party = ["src", "scripts", "conftest"]`, and the frozen-script per-file-ignores point to `scripts/`.
- **Unchanged:** `./chroma_db` (relative), the Streamlit navigation paths in `app.py`, the `__file__`-based paths in `app_pages/` and `evaluation/` (those files did not move), and the test fixture paths.

### Backward compatibility decisions

- **No root shim modules,** and no implementation is duplicated (a test checks this). The frozen scripts in `scripts/` and `evaluation/` received **import-line changes only**, plus the one `--cases` default path described above. No experimental logic changed.
- **The `evaluation/` command lines are unchanged** (`python evaluation/evaluate_application.py ...`). Those scripts already put the root on `sys.path`, which is pre-existing, frozen code.
- **Changed commands** (documented in the README, `PROMPT_EXPERIMENT.md`, `CLAUDE.md` and `project_structure.md`):
  - `python rag_chain.py` → `python -m src.generation.rag_chain`
  - `python vector_store.py` → `python -m src.ingestion.vector_store`
  - `python evaluate_*.py` / `summarize_prompt_review.py` → `python -m scripts.<name>`
- **Task 3 cache keys** depend on `RAGSettings.as_dict()` values and the `JUDGE` dict, not on module paths, so they are unaffected. All 5 hashes are re-verified.
- **The historical reports in `evaluation/results/`** still name `rag_config.py` and `monitoring.py`. They are read-only evidence, and `project_structure.md` provides the mapping.

### Documentation and configuration updated

- **`README.md`:** tree, commands and config references.
- **`CLAUDE.md`:** architecture, layering, commands and protected scripts.
- **`.claude/rules/`:**
  - `python-quality.md`: path scopes, package layout and layering, no `sys.path` changes, `PROJECT_ROOT`, frozen scripts.
  - `rag-integrity.md`: correct test file names, fixed locations.
  - `testing.md`: package imports, monkeypatch targets, the structure test.
- **Skills:** `/refactor` and `/rag-review` now include layering and structure checks.
- **Other docs:** `evaluation/README.md` (the path of `rag_chain.py`), a pointer note at the top of `PROMPT_EXPERIMENT.md` with the protocol text unchanged, and the new `docs/project_structure.md`.

### Verification after the reorganization

| Check | Before the move | After |
|---|---|---|
| Unit tests (`python -m pytest`) | 96 passed | **118 passed** (96 existing, unchanged assertions + 22 new structure tests) |
| Integration (`-m integration`) | 92 passed | **92 passed** |
| Ruff | clean | **clean** |

- **Targeted re-runs:**
  - The 5 byte-exact prompt snapshots: 5 passed.
  - The 5 Task 3 configuration hashes: 5 passed.
  - The 90 retrieval snapshots plus equality with all 54 cached Task 3 runs: 91 passed.
- **`compileall`:** OK. All 14 `src` modules and 6 scripts import. `scripts/audit_data.py` was left out of the import check because it runs on import.
- **New structure tests** (`tests/test_project_structure.py`):
  - Every import in `app.py`, `app_pages/`, `scripts/` and `evaluation/` resolves to an existing name. This is checked statically, without running the scripts.
  - No flat modules remain at the root, and no module is implemented twice.
  - The monitoring log location and `./chroma_db` are unchanged.
  - The Task 2 `--cases` default still points to the root `prompt_cases.json`.
  - The Streamlit navigation targets exist.
- **Streamlit:**
  - A headless `streamlit run app.py` returned `/_stcore/health` = `ok`, with no errors in the server log.
  - Navigation from Chat to Monitoring is verified by the AppTest tests, and in a real-model UI run.
- **Real-model smoke tests (local Ollama `qwen2.5-coder:7b`):**
  - `python -m src.generation.rag_chain` returned the same 10 sources in the same order, the same answer text and the same `[S1]` citation as the pre-refactor baseline.
  - The UI run through `app.py` answered the UDHR Art. 26 question with a citation and 10 sources, and gave the exact abstention message for the out-of-scope question.
  - It logged 2 text-free records to a temporary log, and the Monitoring page showed them.
- **Protected artifacts:**
  - `git status` shows no tracked protected path changed. No file in `evaluation/cache/`, `prompt_runs/`, `advanced_retrieval_runs/`, `chroma_db_backup/` or `monitoring/` was modified, and the private log still has its original 4 lines.
  - `chroma_db/chroma.sqlite3` has a newer modification time. Chroma touches the SQLite file whenever a store is opened, which the app and the read-only tests both do. A read-only inspection shows the index content is intact: 3,182 embeddings, newest created 2026-11-24, and the HNSW segment folder is unchanged since 2026-11-25. The retrieval snapshot and cache-equality tests also pass.
- **Private files:** `.env`, the monitoring log, the caches, the databases, `.venv` and all `__pycache__` folders remain git-ignored.
- **Not run:** the `evaluation/` scripts themselves, because executing them was blocked earlier by the permission classifier. Their imports are verified statically, and cache compatibility through the hash and retrieval-equality tests.

### Remaining limitations of the layout

- Modules must be run with `python -m` from the repository root. `python src/generation/rag_chain.py` fails because `src` is not importable that way. This is intentional, to avoid `sys.path` hacks.
- The top-level package is literally named `src` (as requested), so imports read `src.core...`. A distribution name such as `human_rights_rag` would be more conventional if the project is ever packaged.
- The `evaluation/` scripts still change `sys.path` and the working directory themselves. This is frozen, pre-existing code.
- `scripts/audit_data.py` runs at import time. It is a legacy utility and was left unchanged apart from the move.
