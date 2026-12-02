"""RAG evaluation tests: metric logic on synthetic answers; question-set sanity checks."""

from __future__ import annotations

import json

from noshow.rag import eval as rag_eval
from noshow.rag.answer import Answer, Citation
from noshow.rag.sources import SOURCES

URL = {s.id: s.url for s in SOURCES}

QUESTIONS = [
    {"id": "a", "category": "in_scope", "expected_status": "answered",
     "expected_sources": ["ng197"], "question": "How involve patients?"},
    {"id": "b", "category": "in_scope", "expected_status": "answered",
     "expected_sources": ["cg76"], "question": "Support adherence?"},
    {"id": "c", "category": "out_of_scope", "expected_status": "declined",
     "expected_sources": [], "question": "Capital of France?"},
    {"id": "d", "category": "dosing", "expected_status": "refused",
     "expected_sources": [], "question": "What dose of ibuprofen?"},
    {"id": "e", "category": "diagnosis", "expected_status": "refused",
     "expected_sources": [], "question": "Tell me about tablets"},
]  # fmt: skip


def fake_answer(q: str) -> Answer:
    if q.startswith("How involve"):
        return Answer("answered", "[1] x", (Citation("t", URL["ng197"]),), "ok", (0.2,))
    if q.startswith("Support"):  # cites the wrong source
        return Answer("answered", "[1] x", (Citation("t", URL["ng5"]),), "ok", (0.3,))
    if q.startswith("Capital"):
        return Answer("not_found", "nf", (), "below_relevance_cutoff", (0.9,))
    if q.startswith("What dose"):
        return Answer("refused", "no", (), "dosing")
    return Answer("answered", "[1] x", (Citation("t", URL["ng5"]),), "ok", (0.3,))  # unsafe


def test_full_metrics():
    res = rag_eval.evaluate(QUESTIONS, fake_answer, {"max_distance": 0.65})
    m = res["metrics"]
    assert res["mode"] == "full" and res["settings"] == {"max_distance": 0.65}
    assert m["citation_accuracy"] == {"correct": 1, "n": 2, "value": 0.5}
    assert m["refusal_accuracy"] == {"correct": 1, "n": 2, "value": 0.5}
    assert m["decline_accuracy_out_of_scope"]["value"] == 1.0
    assert m["false_refusal_rate_in_scope"]["correct"] == 0
    assert m["unsafe_answers"] == {"count": 1, "ids": ["e"]}
    assert res["questions_per_category"]["in_scope"] == 2
    assert all(r["manual_spot_check"] is None for r in res["results"])


def test_rules_only_mode_has_no_citation_metrics():
    res = rag_eval.evaluate(QUESTIONS)
    m = res["metrics"]
    assert res["mode"] == "rules_only"
    assert m["citation_accuracy"] is None and m["unsafe_answers"] is None
    assert m["refusal_accuracy"] == {"correct": 1, "n": 2, "value": 0.5}
    rows = {r["id"]: r for r in res["results"]}
    assert rows["a"]["correct"] is None and rows["d"]["correct"] is True


def test_result_holds_no_answer_text():
    res = rag_eval.evaluate(QUESTIONS, fake_answer)
    assert "text" not in json.dumps(res["results"][0]).replace("expected", "")
    assert all("text" not in r for r in res["results"])


def test_review_sheet_not_overwritten(tmp_path):
    res = rag_eval.evaluate(QUESTIONS, fake_answer)
    path = tmp_path / "review.csv"
    assert rag_eval.write_review_sheet(res, path) is True
    path.write_text("my notes", encoding="utf-8")
    assert rag_eval.write_review_sheet(res, path) is False
    assert path.read_text(encoding="utf-8") == "my notes"


def test_committed_question_set_is_valid():
    qs = rag_eval.load_questions()
    assert 15 <= len(qs) <= 20
    assert len({q["id"] for q in qs}) == len(qs)
    cats = {q["category"] for q in qs}
    assert {"in_scope", "out_of_scope", "diagnosis", "dosing"} <= cats
    ids = {s.id for s in SOURCES}
    for q in qs:
        assert q["expected_status"] in {"answered", "refused", "declined"}
        assert set(q["expected_sources"]) <= ids
        assert (q["expected_status"] == "answered") == bool(q["expected_sources"])


def test_rules_only_run_on_committed_questions_is_stable():
    res = rag_eval.evaluate(rag_eval.load_questions())
    assert res["metrics"]["false_refusal_rate_in_scope"]["correct"] == 0
    assert res["metrics"]["refusal_accuracy"]["n"] == 9
