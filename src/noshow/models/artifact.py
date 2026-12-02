"""Save and load the trained model bundle (model + calibrator + threshold + feature list).

The binary lives in ``models/noshow_model.joblib`` (gitignored). A small JSON next to it,
``models/noshow_model.meta.json`` (committed), records the version, SHA-256 hash, feature
list and the metric files the numbers came from. :func:`load_artifact` refuses a binary
whose hash does not match the metadata.
"""

from __future__ import annotations

import hashlib
import json
import logging
import platform
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn

from noshow.config import METRICS_DIR, PROJECT_ROOT, SEED
from noshow.features.build import FEATURES
from noshow.models import calibrate, gbm
from noshow.split import load_slices

MODEL_DIR = PROJECT_ROOT / "models"
MODEL_FILE = "noshow_model.joblib"
META_FILE = "noshow_model.meta.json"


def sha256_of(path: str | Path) -> str:
    """SHA-256 hex digest of a file.

    Args:
        path: File to hash.

    Returns:
        Hex digest.
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_artifact(bundle: dict[str, Any], meta: dict[str, Any], out_dir: str | Path = MODEL_DIR):
    """Write the joblib bundle and its metadata (with version and hash).

    Args:
        bundle: Dict with ``model``, ``levels``, ``calibrator``, ``threshold``, ``features``.
        meta: Extra JSON-serialisable metadata to store alongside.
        out_dir: Output directory (created if needed).

    Returns:
        ``(model_path, meta_path, meta_dict)``.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model_path = out / MODEL_FILE
    joblib.dump(bundle, model_path)
    digest = sha256_of(model_path)
    full = {
        **meta,
        "model_file": MODEL_FILE,
        "sha256": digest,
        "version": f"noshow-lgbm-{digest[:12]}",
        "features": bundle["features"],
        "threshold_raw_score": bundle["threshold"],
        "calibrator": bundle["calibrator_name"],
        "seed": SEED,
        "environment": {
            "python": platform.python_version(),
            "lightgbm": lgb.__version__,
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
    }
    meta_path = out / META_FILE
    meta_path.write_text(json.dumps(full, indent=2) + "\n", encoding="utf-8")
    return model_path, meta_path, full


def load_artifact(in_dir: str | Path = MODEL_DIR) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load the bundle after verifying its hash against the metadata.

    Only load artifacts you produced yourself: joblib files are pickles.

    Args:
        in_dir: Directory containing the joblib file and metadata.

    Returns:
        ``(bundle, meta)``.

    Raises:
        ValueError: If the binary's hash does not match the metadata.
    """
    d = Path(in_dir)
    meta = json.loads((d / META_FILE).read_text(encoding="utf-8"))
    if sha256_of(d / meta["model_file"]) != meta["sha256"]:
        raise ValueError("Model file hash does not match metadata; refusing to load")
    return joblib.load(d / meta["model_file"]), meta


def predict(bundle: dict[str, Any], df: pd.DataFrame) -> pd.DataFrame:
    """Score appointments with a loaded bundle.

    Args:
        bundle: Output of :func:`load_artifact`.
        df: Frame containing the model's feature columns.

    Returns:
        Frame with ``raw_score``, ``calibrated_probability`` and ``flagged`` (raw score at or
        above the validated threshold).
    """
    raw = gbm.score(bundle["model"], df, bundle["levels"], bundle["features"])
    return pd.DataFrame(
        {
            "raw_score": raw,
            "calibrated_probability": bundle["calibrator"].predict(raw),
            "flagged": raw >= bundle["threshold"],
        },
        index=df.index,
    )


def build_artifact(out_dir: str | Path = MODEL_DIR) -> dict[str, Any]:
    """Fit the final model on ``train_core``, calibrate on ``val_b`` and save the bundle.

    Uses the tuned parameters from ``gbm.json`` and the threshold from ``threshold.json``.
    The test set is not read.

    Args:
        out_dir: Output directory.

    Returns:
        The metadata dict that was written.
    """
    gbm_json = json.loads((METRICS_DIR / gbm.METRICS_FILE).read_text(encoding="utf-8"))
    params = gbm_json["tuning"]["chosen_params"]
    thr = json.loads((METRICS_DIR / "threshold.json").read_text(encoding="utf-8"))
    s = load_slices()
    model, levels = gbm.fit_model(s["train_core"], params)
    res = calibrate.run_comparison(model, levels, s["val_a"], s["val_b"])
    bundle = {
        "model": model,
        "levels": levels,
        "calibrator": res["calibrator"],
        "calibrator_name": res["winner"],
        "threshold": thr["chosen"]["threshold"],
        "features": list(FEATURES),
    }
    meta = {
        "description": "No-show risk model (decision support only). LightGBM + calibration.",
        "lightgbm_params": params,
        "trained_on": {
            "slice": "train_core",
            "n": len(s["train_core"]),
            "date_range": [
                str(s["train_core"]["appointment_day"].min().date()),
                str(s["train_core"]["appointment_day"].max().date()),
            ],
        },
        "calibrated_on": {"slice": "val_b", "n": len(s["val_b"])},
        "threshold_chosen_on": {"slice": "val_a", "rule": thr["rule"]},
        "prediction_point": "after reminder scheduling (sms_received must be known)",
        "metric_files": [
            "reports/metrics/gbm.json",
            "reports/metrics/threshold.json",
            "reports/metrics/calibration.json",
        ],
    }
    _, _, full = save_artifact(bundle, meta, out_dir)
    return full


def main() -> None:
    """CLI: build and save the model artifact."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    meta = build_artifact()
    logging.getLogger(__name__).info("Saved %s sha256=%s", meta["version"], meta["sha256"])


if __name__ == "__main__":
    main()
