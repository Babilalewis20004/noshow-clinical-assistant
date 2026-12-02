"""HTTP client for the no-show API. The UI uses this instead of importing the model."""

from __future__ import annotations

import os
from typing import Any

import httpx

DEFAULT_API_URL = "http://localhost:8000"
TIMEOUT_SECONDS = 15.0


class ApiError(RuntimeError):
    """The API was unreachable or returned an error."""


def api_url() -> str:
    """Base URL of the API.

    Returns:
        ``NOSHOW_API_URL`` if set, else ``http://localhost:8000``, without a trailing slash.
    """
    return os.environ.get("NOSHOW_API_URL", DEFAULT_API_URL).rstrip("/")


def _request(
    method: str,
    path: str,
    *,
    json: dict[str, Any] | None = None,
    base_url: str | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    url = (base_url or api_url()) + path
    try:
        if client is not None:
            resp = client.request(method, url, json=json)
        else:
            resp = httpx.request(method, url, json=json, timeout=TIMEOUT_SECONDS)
    except httpx.HTTPError as exc:
        raise ApiError(f"Cannot reach the API at {url}: {exc.__class__.__name__}") from exc
    if resp.status_code == 422:
        detail = resp.json().get("detail", [])
        msgs = [f"{'.'.join(str(p) for p in d.get('loc', [])[1:])}: {d.get('msg')}" for d in detail]
        raise ApiError("The API rejected the input: " + "; ".join(msgs))
    if resp.status_code != 200:
        raise ApiError(f"API returned HTTP {resp.status_code}")
    return resp.json()


def explain(
    payload: dict[str, Any],
    n: int = 5,
    *,
    base_url: str | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Score one appointment and fetch its top drivers via ``POST /explain``.

    Args:
        payload: Raw appointment facts (the API's ``AppointmentIn`` fields).
        n: Number of drivers to request.
        base_url: Override for the API URL.
        client: Optional ``httpx.Client`` (used by tests).

    Returns:
        The decoded ``ExplainOut`` JSON.

    Raises:
        ApiError: If the API is unreachable or rejects the request.
    """
    return _request("POST", "/explain", json={**payload, "n": n}, base_url=base_url, client=client)


def health(*, base_url: str | None = None, client: httpx.Client | None = None) -> dict[str, Any]:
    """Fetch ``GET /health``.

    Args:
        base_url: Override for the API URL.
        client: Optional ``httpx.Client`` (used by tests).

    Returns:
        The decoded ``HealthOut`` JSON.

    Raises:
        ApiError: If the API is unreachable or unhealthy.
    """
    return _request("GET", "/health", base_url=base_url, client=client)
