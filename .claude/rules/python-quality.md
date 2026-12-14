---
paths:
  - "src/**/*.py"
  - "app.py"
  - "app_pages/**/*.py"
  - "tests/**/*.py"
  - "scripts/**/*.py"
  - "evaluation/**/*.py"
---

# Python quality rules

- **Clean code:** keep functions short and single-purpose, use early returns and avoid deep nesting. A function name says what it returns or does.
- **SOLID, applied only where it pays off:** single responsibility per module (UI, retrieval, generation, config, monitoring stay separate), and dependencies passed in as parameters (retriever, llm, settings) so tests can substitute fakes. Do not add interfaces or base classes for a single implementation.
- **DRY:** extract genuinely repeated logic (three or more copies, or two non-trivial copies). Do not merge code that only looks similar but changes for different reasons. Frozen experiment scripts are exempt.
- **KISS / YAGNI:** prefer functions and plain dicts or dataclasses over classes, and the standard library over new packages. Write no speculative options, plugin systems or design patterns "for later".
- **Separation of concerns:** Streamlit code lives only in `app.py`/`app_pages/`. Modules in `src/` never import `streamlit`.
- **Package layout:** application code lives in `src/` (`core`, `retrieval`, `generation`, `ingestion`). Use absolute package imports (`from src.core.rag_config import ...`). Dependencies point one way: `core` ← `retrieval` ← `generation` ← `app_pages`, and `ingestion` → `core`. Never import from `scripts/`, `evaluation/` or `tests/` in `src/`. Do not add `sys.path` manipulation; run modules with `python -m` from the repo root. Paths to project-level files are built from `src.core.rag_config.PROJECT_ROOT`, never from a module's own folder.
- **Frozen scripts** (`scripts/evaluate_*.py`, `scripts/summarize_prompt_review.py`, `evaluation/*.py`): only import or path fixes, with no logic or style changes.
- **Type hints** on all new or changed public functions. Use `from __future__ import annotations`, and `X | None` rather than `Optional`.
- **Naming:** descriptive snake_case. Keep the existing public names that other modules or scripts import.
- **Docstrings:** one-line summary for public functions. Add an explanation of *why* only when it is not obvious. Do not restate the code.
- **Error handling:** raise specific exceptions with actionable messages (`ValueError`, `FileNotFoundError`, `RuntimeError`). Catch broadly only at a boundary (UI request handler, monitoring) and say why in a comment. Never swallow errors silently in library code.
- **Logging:** use `logging.getLogger(__name__)` in library code. `print` is allowed only in `if __name__ == "__main__":` blocks and CLI scripts.
- **Resources:** use `with` for files. Do not load models at import time (the app caches them via `st.cache_resource`).
- Remove unused imports and dead code you touched. `python -m ruff check` must pass.
