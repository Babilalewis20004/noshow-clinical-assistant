"""FastAPI application: ``/predict``, ``/explain`` and ``/health``.

The model is loaded once at startup through :func:`noshow.models.artifact.load_artifact`,
which refuses a binary whose SHA-256 does not match its metadata. Run with::

    uvicorn noshow.api.app:create_app --factory
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, Request

from noshow.api.prediction_log import PredictionLogger
from noshow.api.schemas import (
    AppointmentIn,
    ExplainOut,
    ExplainRequest,
    HealthOut,
    PredictOut,
)
from noshow.explain import make_explainer, top_drivers
from noshow.models import artifact

THRESHOLD_NOTE = (
    "flagged = raw score at or above the cut chosen on a validation slice for recall >= 0.60; "
    "on held-out test data recall was lower (see model card). It is a workload choice, not a "
    "clinical threshold."
)


def _score(state: Any, endpoint: str, features: dict[str, Any]) -> PredictOut:
    """Score one appointment and append it to the prediction log."""
    res = artifact.predict(state.bundle, pd.DataFrame([features]))
    out = PredictOut(
        probability=float(res["calibrated_probability"].iloc[0]),
        flagged=bool(res["flagged"].iloc[0]),
        model_version=state.meta["version"],
        threshold_note=THRESHOLD_NOTE,
    )
    state.pred_log.log(
        endpoint,
        out.model_version,
        {k: features[k] for k in state.bundle["features"]},
        float(res["raw_score"].iloc[0]),
        out.probability,
        out.flagged,
    )
    return out


def create_app(model_dir: str | Path | None = None, log_path: str | Path | None = None) -> FastAPI:
    """Build the application.

    Args:
        model_dir: Directory holding the model binary and metadata. Defaults to the
            ``NOSHOW_MODEL_DIR`` environment variable, else the repo's ``models/``.
        log_path: Prediction log file. Defaults to ``NOSHOW_LOG_PATH``, else
            ``logs/predictions.jsonl``.

    Returns:
        A FastAPI app. The model loads (and is hash-checked) when the app starts; a
        mismatch makes startup fail.
    """
    directory = model_dir or os.environ.get("NOSHOW_MODEL_DIR") or artifact.MODEL_DIR

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.bundle, app.state.meta = artifact.load_artifact(directory)
        app.state.explainer = make_explainer(app.state.bundle)
        app.state.pred_log = PredictionLogger(log_path)
        yield

    app = FastAPI(
        title="No-show risk API",
        version="1.0.0",
        description="Decision support only, not diagnosis.",
        lifespan=lifespan,
    )

    @app.get("/health", response_model=HealthOut)
    def health(request: Request) -> HealthOut:
        """Liveness, model version and artifact hash."""
        meta = request.app.state.meta
        return HealthOut(status="ok", model_version=meta["version"], sha256=meta["sha256"])

    @app.post("/predict", response_model=PredictOut)
    def predict(body: AppointmentIn, request: Request) -> PredictOut:
        """Calibrated no-show probability and flag at the validated threshold."""
        return _score(request.app.state, "/predict", body.to_features())

    @app.post("/explain", response_model=ExplainOut)
    def explain(body: ExplainRequest, request: Request) -> ExplainOut:
        """Score plus the top SHAP drivers for this appointment."""
        state = request.app.state
        features = body.to_features()
        features.pop("n", None)
        drivers = top_drivers(state.bundle, features, n=body.n, explainer=state.explainer)
        return ExplainOut(**_score(state, "/explain", features).model_dump(), drivers=drivers)

    return app
