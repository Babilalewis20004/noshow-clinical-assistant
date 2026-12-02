"""API tests using TestClient and a tiny synthetic model (no Kaggle data)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from noshow.api.app import create_app
from noshow.api.prediction_log import read_log
from noshow.api.schemas import NOTICE
from noshow.features.build import FEATURES

PAYLOAD = {
    "age": 24,
    "lead_time_days": 21,
    "gender": "F",
    "neighbourhood": "A",
    "scholarship": 0,
    "hypertension": 0,
    "diabetes": 0,
    "alcoholism": 0,
    "has_handicap": 0,
    "sms_received": 1,
    "prior_appointments": 3,
    "prior_no_shows": 2,
    "appointment_weekday": "Monday",
}


@pytest.fixture(scope="module")
def log_file(tmp_path_factory):
    return tmp_path_factory.mktemp("logs") / "predictions.jsonl"


@pytest.fixture(scope="module")
def client(api_model_dir, log_file):
    with TestClient(create_app(api_model_dir, log_path=log_file)) as c:
        yield c


def test_health(client, api_model_dir):
    meta = json.loads((api_model_dir / "noshow_model.meta.json").read_text())
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_version"] == meta["version"]
    assert body["sha256"] == meta["sha256"]
    assert body["notice"] == NOTICE


def test_predict(client, api_model_dir):
    r = client.post("/predict", json=PAYLOAD)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["probability"] <= 1.0
    assert isinstance(body["flagged"], bool)
    assert body["model_version"].startswith("noshow-lgbm-")
    assert "not diagnosis" in body["notice"]
    assert body["threshold_note"]


def test_predict_flag_follows_threshold(client):
    lo = client.post("/predict", json={**PAYLOAD, "lead_time_days": 0}).json()
    hi = client.post("/predict", json={**PAYLOAD, "lead_time_days": 28}).json()
    assert hi["probability"] > lo["probability"]  # synthetic data: long lead drives no-show
    assert hi["flagged"] and not lo["flagged"]


def test_explain(client):
    r = client.post("/explain", json={**PAYLOAD, "n": 4})
    assert r.status_code == 200
    body = r.json()
    drivers = body["drivers"]
    assert len(drivers) == 4
    mags = [abs(d["contribution"]) for d in drivers]
    assert mags == sorted(mags, reverse=True)
    for d in drivers:
        assert set(d) == {"feature", "value", "contribution", "direction"}
        assert d["direction"] == ("increases risk" if d["contribution"] > 0 else "decreases risk")
    assert "not a causal effect" in body["unit_note"]
    assert "not diagnosis" in body["notice"]
    assert client.post("/predict", json=PAYLOAD).json()["probability"] == body["probability"]


def test_explain_default_n_is_five(client):
    assert len(client.post("/explain", json=PAYLOAD).json()["drivers"]) == 5


def test_derived_features_are_used(client):
    drivers = client.post("/explain", json={**PAYLOAD, "n": 17}).json()["drivers"]
    by_name = {d["feature"]: d["value"] for d in drivers}
    assert by_name["lead_ge_3d"] == 1
    assert by_name["age_band"] == "18-34"
    assert by_name["prior_no_show_rate"] == pytest.approx(2 / 3)
    assert by_name["has_prior_history"] == 1


@pytest.mark.parametrize(
    "change",
    [
        {"age": -1},
        {"age": 200},
        {"lead_time_days": -3},
        {"sms_received": 2},
        {"gender": "X"},
        {"appointment_weekday": "Funday"},
        {"prior_no_shows": 9},
        {"patient_id": 123},
        {"name": "Jane Doe"},
    ],
)
def test_validation_errors_422(client, change):
    assert client.post("/predict", json={**PAYLOAD, **change}).status_code == 422
    assert client.post("/explain", json={**PAYLOAD, **change}).status_code == 422


def test_missing_field_422(client):
    body = {k: v for k, v in PAYLOAD.items() if k != "age"}
    assert client.post("/predict", json=body).status_code == 422


@pytest.mark.parametrize("n", [0, 18])
def test_explain_n_bounds(client, n):
    assert client.post("/explain", json={**PAYLOAD, "n": n}).status_code == 422


def test_unseen_neighbourhood_does_not_fail(client):
    r = client.post("/predict", json={**PAYLOAD, "neighbourhood": "NEW PLACE"})
    assert r.status_code == 200


def test_startup_refuses_tampered_model(api_model_dir, tmp_path):
    d = tmp_path / "m"
    shutil.copytree(api_model_dir, d)
    f = d / "noshow_model.joblib"
    f.write_bytes(f.read_bytes() + b"x")
    with pytest.raises(ValueError, match="hash"), TestClient(create_app(d)):
        pass


def test_predictions_are_logged_without_identifiers(api_model_dir, tmp_path):
    log = tmp_path / "p.jsonl"
    with TestClient(create_app(api_model_dir, log_path=log)) as c:
        p = c.post("/predict", json=PAYLOAD).json()
        c.post("/explain", json=PAYLOAD)
        c.post("/predict", json={**PAYLOAD, "age": 500})  # rejected: not logged
        c.get("/health")  # not logged
    rows = read_log(log)
    assert [r["endpoint"] for r in rows] == ["/predict", "/explain"]
    r = rows[0]
    assert set(r) == {
        "timestamp", "endpoint", "model_version", "features", "raw_score", "probability", "flagged"
    }  # fmt: skip
    assert set(r["features"]) == set(FEATURES)
    assert r["probability"] == p["probability"] and r["flagged"] == p["flagged"]
    assert r["model_version"] == p["model_version"]
    assert r["timestamp"].endswith("+00:00")
    text = log.read_text()
    for banned in ("patient", "name", "appointment_id", "Jane"):
        assert banned not in text.replace("neighbourhood", "")


def test_log_failure_does_not_break_prediction(api_model_dir, tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")  # a file where a directory is needed -> OSError on write
    with TestClient(create_app(api_model_dir, log_path=blocker / "p.jsonl")) as c:
        assert c.post("/predict", json=PAYLOAD).status_code == 200


def test_log_path_from_env(api_model_dir, tmp_path, monkeypatch):
    log = tmp_path / "env.jsonl"
    monkeypatch.setenv("NOSHOW_LOG_PATH", str(log))
    with TestClient(create_app(api_model_dir)) as c:
        c.post("/predict", json=PAYLOAD)
    assert Path(log).exists() and len(read_log(log)) == 1
