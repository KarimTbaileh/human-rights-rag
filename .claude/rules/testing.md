# Testing rules

- **Baseline first:** before refactoring, run the existing tests and record the result. If behaviour is not covered, add a characterization test against the *current* code, and see it pass before changing anything.
- **Regression tests** for every modified behaviour or fixed bug. Add a test that would have failed before the fix.
- Tests import the packages directly (`from src.generation import rag_chain`); `pyproject.toml` sets `pythonpath = ["."]`. `tests/test_project_structure.py` checks the layout and the imports of the frozen scripts.
- **Test types** (pytest markers in `pyproject.toml`):
  - *unit*: pure logic, fakes only, no model or DB. This is the default, and it must run in seconds.
  - *integration* (`@pytest.mark.integration`): reads the real ChromaDB / MiniLM / cache files read-only. It is skipped when the resources are missing.
  - *smoke*: a manual end-to-end run (`python -m src.generation.rag_chain`, `streamlit run app.py`) with Ollama. Record its outcome in the report rather than in pytest.
- **Mock expensive dependencies:** fake the retriever, the LLM (an object with `.invoke()` returning `.content` and `.response_metadata`) and the vector store. Monkeypatch the attribute on the module that uses it (for example `src.generation.rag_chain.ChatOllama` or `src.generation.rag_chain.build_pipeline`). Never call Ollama from pytest.
- Tests never write to protected paths. Use `tmp_path` and `monkeypatch.setenv('RAG_MONITORING_LOG', ...)`.
- Do not assert exact LLM output. Assert structure, citations, abstention and deterministic components.
- **Never claim tests passed unless they were executed in this session and the output was seen.** Report counts, failures, skips, and anything not run.
- When a test fails, determine whether it also fails on the pre-change code (`git stash` is not allowed; compare with the baseline log instead) before attributing it.
