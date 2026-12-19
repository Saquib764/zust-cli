"""Shared httpx client for runner → API callbacks."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from typing import TypeVar

import httpx

_T = TypeVar("_T")

_DEFAULT_TIMEOUT = httpx.Timeout(60.0, connect=45.0)
# 404 is what a dead ngrok tunnel returns when the local API is off.
_RETRIABLE_STATUS = frozenset({404, 408, 429, 500, 502, 503, 504})


def is_retriable_api_error(exc: BaseException) -> bool:
    if isinstance(exc, (httpx.TransportError, httpx.TimeoutException)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in _RETRIABLE_STATUS
    return False


def api_base() -> str:
    return os.environ.get("ZUST_API_BASE", "").rstrip("/")


def merge_runner_headers(extra: dict[str, str] | None = None) -> dict[str, str]:
    headers = dict(extra or {})
    if "ngrok" in api_base().lower():
        headers.setdefault("ngrok-skip-browser-warning", "69420")
    return headers


def create_runner_client() -> httpx.Client:
    return httpx.Client(
        timeout=_DEFAULT_TIMEOUT,
        follow_redirects=True,
        headers=merge_runner_headers(),
    )


def with_transport_retries(action: Callable[[], _T], *, attempts: int = 6) -> _T:
    delay = 1.0
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            return action()
        except (httpx.TransportError, httpx.TimeoutException) as exc:
            last_error = exc
            if attempt >= attempts - 1:
                raise
            time.sleep(delay)
            delay = min(delay * 1.5, 10.0)
    if last_error is not None:
        raise last_error
    raise RuntimeError("retry loop exited unexpectedly")
