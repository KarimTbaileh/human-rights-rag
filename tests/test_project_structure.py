"""Structural regression tests for the src/ + scripts/ layout.

The experiment and evaluation scripts are checked statically (AST) instead of being imported or run,
because several of them execute work or change the working directory at import time.
"""
from __future__ import annotations

import ast
import importlib
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LEGACY_MODULES = {"rag_config", "monitoring", "hybrid_retriever", "reranker", "rag_chain", "prompt_strategies",
                  "ingest_documents", "clean_and_enrich", "chunk_documents", "vector_store", "evaluate_retrieval"}
SCRIPT_FILES = sorted([*ROOT.glob("scripts/*.py"), *ROOT.glob("evaluation/*.py"), *ROOT.glob("app_pages/*.py"),
                       ROOT / "app.py"])


def _imports(path: Path):
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            yield node.module, [a.name for a in node.names]
        elif isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name, []


@pytest.mark.parametrize("path", SCRIPT_FILES, ids=lambda p: str(p.relative_to(ROOT)))
def test_project_imports_resolve_to_existing_names(path):
    for module, names in _imports(path):
        top = module.split(".")[0]
        assert top not in LEGACY_MODULES, f"{path.name} still imports the pre-reorganization module {module}"
        if top in ("src", "scripts"):
            imported = importlib.import_module(module)
            for name in names:
                assert hasattr(imported, name) or importlib.util.find_spec(f"{module}.{name}"), (path.name, module, name)
        elif (path.parent / f"{top}.py").exists():  # evaluation/ sibling modules (evaluation_metrics, ...)
            sibling_source = (path.parent / f"{top}.py").read_text(encoding="utf-8")
            for name in names:
                assert f"{name}" in sibling_source, (path.name, top, name)


def test_no_flat_modules_left_at_the_root():
    assert sorted(p.name for p in ROOT.glob("*.py")) == ["app.py"]


def test_each_module_is_implemented_once():
    names = [p.name for p in ROOT.rglob("*.py")
             if not {".venv", "tests", "__pycache__"} & set(p.relative_to(ROOT).parts) and p.name != "__init__.py"]
    assert len(names) == len(set(names)), sorted(n for n in names if names.count(n) > 1)


def test_monitoring_log_location_is_unchanged():
    from src.core.monitoring import DEFAULT_LOG
    assert DEFAULT_LOG == ROOT / "monitoring" / "rag_requests.jsonl"


def test_index_path_stays_relative_to_the_project_root():
    from src.core.rag_config import DEFAULT_SETTINGS, PROJECT_ROOT
    assert PROJECT_ROOT == ROOT
    assert DEFAULT_SETTINGS.persist_directory == "./chroma_db"  # Chroma fails on absolute non-ASCII paths
    assert (ROOT / "chroma_db").is_dir()


def test_task2_prompt_script_still_defaults_to_the_root_prompt_cases():
    """scripts/evaluate_prompts.py moved; its --cases default must still be the historical root file."""
    script = ROOT / "scripts" / "evaluate_prompts.py"
    for node in ast.walk(ast.parse(script.read_text(encoding="utf-8"))):
        if (isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument"
                and node.args and getattr(node.args[0], "value", None) == "--cases"):
            default = next(k.value for k in node.keywords if k.arg == "default")
            value = eval(compile(ast.Expression(default), str(script), "eval"),  # noqa: S307 - trusted repo file
                         {"Path": Path, "str": str, "__file__": str(script)})
            assert Path(value) == ROOT / "prompt_cases.json" and Path(value).exists()
            return
    pytest.fail("--cases argument not found")


def test_streamlit_navigation_points_to_existing_pages():
    source = (ROOT / "app.py").read_text(encoding="utf-8")
    for page in ("app_pages/chat.py", "app_pages/monitoring_dashboard.py"):
        assert f'"{page}"' in source and (ROOT / page).exists()
    assert 'url_path="monitoring"' in source
