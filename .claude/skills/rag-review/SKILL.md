---
name: rag-review
description: Read-only review of the current Git diff of the Human Rights RAG project for correctness, maintainability, security, performance, project-rule compliance and preservation of RAG behaviour. Use only when the user runs /rag-review.
argument-hint: "[optional: path or commit range, default = working tree vs HEAD]"
disable-model-invocation: true
allowed-tools: Read, Grep, Glob, Bash(git diff:*), Bash(git status:*), Bash(git log:*), Bash(git show:*), Bash(python -m pytest:*), Bash(python -m ruff check:*)
---

# /rag-review: read-only diff review

Target: **$ARGUMENTS** (default: the uncommitted changes, `git diff HEAD`, plus untracked files from `git status --short`).

**Do not modify, create or delete any file** unless the user explicitly asks after reading the report.

1. **Inspect the diff:** run `git status --short`, `git diff --stat HEAD` and `git diff HEAD` (or the given range). Read the surrounding code of every changed hunk and any new file.
2. **Review each change** for:
   - *Correctness:* logic, edge cases (empty retrieval, missing metadata, `k < 1`), exceptions, changed return types.
   - *Maintainability:* clarity, duplication, size, naming, type hints, and needless abstraction.
   - *Security and privacy:* no secrets, no network or cloud calls, and question or answer text kept out of monitoring logs by default.
   - *Performance:* no model loaded per request, no extra Chroma or Ollama calls.
3. **Check rule compliance** against `CLAUDE.md`, `.claude/rules/python-quality.md`, `rag-integrity.md` and `testing.md`.
4. **Verify that RAG behaviour is preserved:**
   - The protected values are unchanged.
   - `RAGSettings` fields and the `JUDGE` dict are untouched.
   - The prompt texts and all 5 strategies are unchanged.
   - RRF (k=60, per-ranking de-duplication, ordering) is unchanged.
   - Source IDs, JSON key order, metadata keys and `ABSTENTION_MESSAGE` are unchanged.
   - No protected artifact appears in `git status`.
   - The structure is respected: application code in `src/` with absolute `src.` imports; no import from `scripts/`, `evaluation/` or `tests/` inside `src/`; no new `sys.path` hacks; project-level paths built from `PROJECT_ROOT`; the monitoring log and `./chroma_db` locations unchanged; frozen scripts changed only in imports or paths. `tests/test_project_structure.py` covers part of this.
   - If useful, run `python -m pytest -q` and `python -m ruff check`. These are read-only.
5. **Identify missing tests** for changed behaviour or fixed bugs.
6. **Report the findings grouped by severity** (Critical / High / Medium / Low / Nit). Give each one a `file:line`, the problem, a concrete failure scenario and a suggested fix. End with the tests run and their real results, plus an overall verdict. If nothing was found, say so plainly.
