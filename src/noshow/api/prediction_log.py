"""Append-only JSONL prediction log.

Each line holds a UTC timestamp, endpoint, model version, the model's input features, the
raw and calibrated scores and the flag. The API schema rejects unknown fields, so names,
patient IDs and appointment IDs cannot reach the log. Exact age, neighbourhood and weekday
can still be quasi-identifiers in small populations, so treat the file as sensitive.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from noshow.config import PROJECT_ROOT

DEFAULT_LOG_PATH = PROJECT_ROOT / "logs" / "predictions.jsonl"
logger = logging.getLogger(__name__)


def resolve_log_path(path: str | Path | None = None) -> Path:
    """Log path: argument, else ``NOSHOW_LOG_PATH``, else ``logs/predictions.jsonl``.

    Args:
        path: Explicit path, if any.

    Returns:
        The path to write to.
    """
    return Path(path or os.environ.get("NOSHOW_LOG_PATH") or DEFAULT_LOG_PATH)


class PredictionLogger:
    """Thread-safe JSONL writer that never raises into the request path."""

    def __init__(self, path: str | Path | None = None) -> None:
        """Create a logger.

        Args:
            path: Log file (see :func:`resolve_log_path`).
        """
        self.path = resolve_log_path(path)
        self._lock = threading.Lock()

    def log(
        self,
        endpoint: str,
        model_version: str,
        features: dict[str, Any],
        raw_score: float,
        probability: float,
        flagged: bool,
    ) -> None:
        """Append one record. Failures are logged to stderr, not raised.

        Args:
            endpoint: ``"/predict"`` or ``"/explain"``.
            model_version: Version string of the scoring model.
            features: The model's input features for this appointment.
            raw_score: Uncalibrated model score.
            probability: Calibrated probability.
            flagged: Whether the raw score reached the threshold.
        """
        record = {
            "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
            "endpoint": endpoint,
            "model_version": model_version,
            "features": features,
            "raw_score": raw_score,
            "probability": probability,
            "flagged": flagged,
        }
        try:
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record) + "\n")
        except OSError:
            logger.exception("Could not write prediction log to %s", self.path)


def read_log(path: str | Path) -> list[dict[str, Any]]:
    """Read all records from a JSONL log (blank lines skipped).

    Args:
        path: Log file.

    Returns:
        List of record dicts.
    """
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
