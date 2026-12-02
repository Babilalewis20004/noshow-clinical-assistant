"""UI tests: HTTP client with a mocked transport, display helpers, and an AppTest smoke run."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from noshow.ui import client
from noshow.ui.view import DECREASES, INCREASES, drivers_frame, risk_text, validate_history

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
SRC = Path(__file__).resolve().parents[1] / "src" / "noshow" / "ui"

EXPLAIN_OUT = {
    "probability": 0.31,
    "flagged": True,
    "model_version": "test-1",
    "threshold_note": "workload choice, not clinical",
    "notice": "Decision support only, not diagnosis.",
    "drivers": [
        {"feature": "lead_time_days", "value": 21, "contribution": 0.9, "direction": INCREASES},
        {"feature": "age", "value": 71, "contribution": -0.2, "direction": DECREASES},
    ],
    "unit_note": "SHAP values, not causal.",
}


def _button(at, label):
    return next(b for b in at.button if b.label == label)


def _ask(monkeypatch, answer, question="How to involve patients?"):
    from noshow.rag import service

    monkeypatch.setattr(service, "answer_question", lambda q: answer)
    at = AppTest.from_file(str(APP), default_timeout=30).run()
    at.text_area(key="rag_question").set_value(question)
    _button(at, "Search guidance").click().run()
    return at


def _mock(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_explain_posts_payload_with_n():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=EXPLAIN_OUT)

    out = client.explain({"age": 5}, n=3, base_url="http://api:8000", client=_mock(handler))
    assert out["probability"] == 0.31
    assert seen["url"] == "http://api:8000/explain"
    assert seen["body"] == {"age": 5, "n": 3}


def test_explain_reports_validation_error():
    body = {"detail": [{"loc": ["body", "age"], "msg": "bad age"}]}
    c = _mock(lambda r: httpx.Response(422, json=body))
    with pytest.raises(client.ApiError, match="age: bad age"):
        client.explain({}, base_url="http://x", client=c)


def test_explain_reports_server_error_and_unreachable():
    with pytest.raises(client.ApiError, match="HTTP 500"):
        client.explain({}, base_url="http://x", client=_mock(lambda r: httpx.Response(500)))

    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    with pytest.raises(client.ApiError, match="Cannot reach"):
        client.explain({}, base_url="http://x", client=_mock(boom))


def test_api_url_env(monkeypatch):
    monkeypatch.setenv("NOSHOW_API_URL", "http://api:8000/")
    assert client.api_url() == "http://api:8000"
    monkeypatch.delenv("NOSHOW_API_URL")
    assert client.api_url() == client.DEFAULT_API_URL


def test_validate_history():
    assert validate_history(3, 2) is None
    assert validate_history(2, 3) is not None


def test_drivers_frame_splits_by_direction():
    df = drivers_frame(EXPLAIN_OUT["drivers"])
    assert list(df.index) == ["lead_time_days = 21", "age = 71"]
    assert df.loc["lead_time_days = 21", INCREASES] == 0.9
    assert df.loc["lead_time_days = 21", DECREASES] == 0.0
    assert df.loc["age = 71", DECREASES] == -0.2


def test_risk_text():
    assert "31%" in risk_text(0.31, True)
    assert "not flagged" in risk_text(0.1, False)


def test_ui_package_does_not_load_the_model():
    banned = {"lightgbm", "joblib", "shap", "sklearn"}
    files = [*SRC.glob("*.py"), APP]
    for path in files:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            for name in names:
                assert name.split(".")[0] not in banned, (path, name)
                assert not name.startswith(("noshow.models", "noshow.api", "noshow.explain")), (
                    path,
                    name,
                )


def test_app_shows_banner_and_scores(monkeypatch):
    monkeypatch.setattr(client, "explain", lambda payload, n=5, **kw: EXPLAIN_OUT)
    at = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not at.exception
    assert "Decision support only, not diagnosis" in at.warning[0].value
    _button(at, "Score appointment").click().run()
    assert not at.exception
    assert any("31%" in str(p.text) for p in at.get("progress"))
    assert "Decision support only, not diagnosis" in at.warning[0].value


def test_app_shows_error_when_api_down(monkeypatch):
    def down(payload, n=5, **kw):
        raise client.ApiError("Cannot reach the API")

    monkeypatch.setattr(client, "explain", down)
    at = AppTest.from_file(str(APP), default_timeout=30).run()
    _button(at, "Score appointment").click().run()
    assert any("Cannot reach" in e.value for e in at.error)
    assert "Decision support only, not diagnosis" in at.warning[0].value


def test_guidance_answer_shows_citation_links(monkeypatch):
    from noshow.rag.answer import Answer, Citation

    ans = Answer(
        "answered", "[1] involve patients", (Citation("Src title", "https://x.org/a"),), "ok"
    )
    at = _ask(monkeypatch, ans)
    assert not at.exception
    assert any("[Src title](https://x.org/a)" in m.value for m in at.markdown)
    assert "Decision support only, not diagnosis" in at.warning[0].value


def test_guidance_refusal_and_not_found_have_no_sources(monkeypatch):
    from noshow.rag.answer import Answer

    at = _ask(monkeypatch, Answer("refused", "I can't help with diagnosis.", reason="diagnosis"))
    assert any("can't help with diagnosis" in w.value for w in at.warning)
    assert not any("Sources" in m.value for m in at.markdown)
    at = _ask(monkeypatch, Answer("not_found", "Not found in the indexed guidance."))
    assert any("Not found in the indexed guidance" in i.value for i in at.info)


def test_guidance_errors_do_not_crash_page(monkeypatch):
    from noshow.rag import service

    def boom(q):
        raise RuntimeError("index missing")

    monkeypatch.setattr(service, "answer_question", boom)
    at = AppTest.from_file(str(APP), default_timeout=30).run()
    at.text_area(key="rag_question").set_value("q")
    _button(at, "Search guidance").click().run()
    assert not at.exception
    assert any("unavailable" in e.value for e in at.error)
