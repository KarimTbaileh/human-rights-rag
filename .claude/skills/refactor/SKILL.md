---
name: refactor
description: Behaviour-preserving, test-guarded refactoring of a named scope (file, module or function) in the Human Rights RAG project. Use only when the user runs /refactor.
argument-hint: "<file, module or function to refactor>"
disable-model-invocation: true
---

# /refactor: incremental, behaviour-preserving refactor

Scope requested: **$ARGUMENTS** (if empty, ask the user for a scope before doing anything).

Follow `CLAUDE.md` and `.claude/rules/` (python-quality, rag-integrity, testing). Do not commit.

1. **Inspect the scope.** Read the target code and its callers (`Grep` for every imported name). List the public names that other modules, the app, `scripts/` or `evaluation/` depend on. Those names must survive. Application code lives in `src/` (`core`, `retrieval`, `generation`, `ingestion`; see `docs/project_structure.md`). The scripts in `scripts/` and `evaluation/` are frozen: they get import or path fixes only.
2. **Identify concrete code smells.** Name each one with its `file:line` (duplication, long function, hard-coded config, missing types, weak error handling, dead code). Do not invent issues. If there is nothing worth changing, say so and stop.
3. **Establish the baseline.** Run `python -m pytest -q` (add `-m integration` if anything in `src/retrieval`, `src/generation` or `src/core/rag_config.py` is in scope) and record the result. If the behaviour you will touch is untested, first write a characterization test against the current code and see it pass.
4. **Propose minimal improvements.** Give a short plan: each change, why it helps, and the risk. Reject changes that alter protected behaviour (`rag-integrity.md`), add dependencies, add abstractions with a single use, break the one-way package layering (`core` ← `retrieval` ← `generation` ← `app_pages`), or add `sys.path` manipulation. If a protected value would change, stop and ask.
5. **Refactor incrementally.** Make one logical change at a time. Keep signatures, or keep a compatible alias.
6. **Run regression tests after each step:** `python -m pytest -q`, and `python -m ruff check <files>`. On a failure, check against the baseline before assuming the cause.
7. **Review the diff** with `git diff --stat` and `git diff`. Confirm that no protected path changed (`git status --short`) and that no `RAGSettings` field was touched.
8. **Report:** the changes made (file by file), the tests run with their actual pass/fail/skip counts, the behaviour preserved, and the remaining risks or follow-ups. Never claim a test passed unless it ran in this session.
