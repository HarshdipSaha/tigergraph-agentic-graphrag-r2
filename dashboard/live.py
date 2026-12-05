"""Retry the Savanna startup boundary used by the public dashboard."""
from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Callable
from typing import TypeVar

import httpx
import requests

T = TypeVar("T")
TRANSIENT_STATUS = {408, 429, 500, 502, 503, 504}
LOGGER = logging.getLogger(__name__)


class SavannaConfigurationError(RuntimeError):
    pass


def _status(exc: Exception) -> int | None:
    if isinstance(exc, (httpx.HTTPStatusError, requests.HTTPError)) and exc.response is not None:
        return exc.response.status_code
    code = getattr(exc, "code", None)
    if str(code).isdigit() and 400 <= int(code) < 600:
        return int(code)
    match = re.search(r"\bHTTP\s+(\d{3})\b", str(exc))
    return int(match[1]) if match else None


def _starting_up(exc: Exception) -> bool:
    status = _status(exc)
    if status is not None:
        return status in TRANSIENT_STATUS
    return (
        isinstance(exc, (json.JSONDecodeError, httpx.TransportError, requests.ConnectionError, requests.Timeout))
        or "cannot parse json" in str(exc).lower()
    )


def wait_for_savanna(operation: Callable[[], T], max_wait_s: float = 60, *, phase: str = "startup") -> T:
    """Retry transient failures while opening Savanna and reading its first catalogs."""
    deadline = time.monotonic() + max_wait_s
    attempts = 0
    while True:
        attempts += 1
        try:
            return operation()
        except Exception as exc:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not _starting_up(exc):
                LOGGER.warning("Savanna %s failed: type=%s status=%s attempts=%d",
                               phase, type(exc).__name__, _status(exc), attempts)
                raise
            time.sleep(min(5, remaining))


def savanna_message(exc: Exception) -> str:
    """Keep internal service details and credentials out of the public UI."""
    if isinstance(exc, SavannaConfigurationError):
        return "The live Savanna connection is not configured for this deployment."
    if _status(exc) in {401, 403}:
        return "Savanna rejected the live credentials. This deployment needs an administrator to check them."
    if _status(exc) == 404:
        return "Savanna could not find the graph or a required endpoint. The recorded investigations remain available in Trace explorer."
    if _starting_up(exc):
        return "Savanna is still unavailable after retrying. The recorded investigations remain available in Trace explorer."
    return "The live Savanna check failed. The recorded investigations remain available in Trace explorer."
