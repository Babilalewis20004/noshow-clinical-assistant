"""Tests for saving, loading and verifying the model artifact."""

from __future__ import annotations

import numpy as np
import pytest

from noshow.config import TARGET
from noshow.features.build import FEATURES
from noshow.models import artifact, calibrate, gbm


@pytest.fixture
def bundle(synth, fast_params):
    train = synth(seed=0)
    model, levels = gbm.fit_model(train, fast_params)
    raw = gbm.score(model, train, levels)
    cal = calibrate.make_calibrator("platt").fit(raw, train[TARGET].to_numpy())
    return {
        "model": model,
        "levels": levels,
        "calibrator": cal,
        "calibrator_name": "platt",
        "threshold": float(np.quantile(raw, 0.7)),
        "features": list(FEATURES),
    }, train


def test_roundtrip_predictions_identical_and_meta(bundle, tmp_path):
    b, df = bundle
    _, _, meta = artifact.save_artifact(b, {"x": 1}, tmp_path)
    loaded, meta2 = artifact.load_artifact(tmp_path)
    assert meta == meta2
    assert meta["features"] == FEATURES
    assert meta["version"].startswith("noshow-lgbm-") and len(meta["sha256"]) == 64
    a, c = artifact.predict(b, df), artifact.predict(loaded, df)
    assert np.allclose(a["raw_score"], c["raw_score"])
    assert np.allclose(a["calibrated_probability"], c["calibrated_probability"])
    assert 0.2 < c["flagged"].mean() < 0.4


def test_load_refuses_tampered_file(bundle, tmp_path):
    b, _ = bundle
    model_path, _, _ = artifact.save_artifact(b, {}, tmp_path)
    model_path.write_bytes(model_path.read_bytes() + b"x")
    with pytest.raises(ValueError, match="hash"):
        artifact.load_artifact(tmp_path)
