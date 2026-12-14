"""Smoke tests of the Streamlit pages with streamlit.testing (no browser, no models, temp monitoring log)."""
from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.core import monitoring
from src.core.rag_config import DEFAULT_SETTINGS

PAGE = str(Path(__file__).resolve().parents[1] / "app_pages" / "monitoring_dashboard.py")
RESULT = dict(answer="A [S1]", sources=[{"id": "S1"}], retrieval_ms=20.0, generation_ms=9000.0, total_ms=9020.0,
              prompt_tokens=1, completion_tokens=1, cited_ids=["S1"], invalid_citation_ids=[])


def test_monitoring_page_with_empty_log_renders_without_errors():
    app = AppTest.from_file(PAGE, default_timeout=60).run()
    assert not app.exception
    assert app.metric[0].value == "0"
    assert any("No requests have been logged yet" in i.value for i in app.info)


def test_monitoring_page_shows_logged_requests(isolated_monitoring_log):
    monitoring.record_request("private question", DEFAULT_SETTINGS, result=RESULT)
    monitoring.record_request("private question", DEFAULT_SETTINGS, error=RuntimeError("boom"))
    isolated_monitoring_log.open("a", encoding="utf-8").write("corrupt line\n7\n")
    app = AppTest.from_file(PAGE, default_timeout=60).run()
    assert not app.exception
    assert [m.value for m in app.metric[:2]] == ["2", "50%"]
    assert app.metric[2].value == "9.0 s"
