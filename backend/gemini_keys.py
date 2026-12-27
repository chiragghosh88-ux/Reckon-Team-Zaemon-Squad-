"""Ordered Gemini credentials and request-level failover. Never log provider payloads."""
import logging
from functools import cached_property
import re

import httpx
from google import genai

if __package__:
    from .config import ordered_keys
else:
    from config import ordered_keys

LOG = logging.getLogger("reckon.gemini")


class _LazyClient:
    """Do not open SDK clients for unused backup slots or shared embeddings."""
    def __init__(self, key):
        self._key = key

    @cached_property
    def models(self):
        self._client = genai.Client(api_key=self._key)
        return self._client.models


def clients(mode="optimized"):
    keys = ordered_keys(mode)
    if not keys:
        raise RuntimeError("GEMINI_API_KEY is not configured.")
    return tuple(_LazyClient(key) for key in keys)


def status_code(exc):
    code = (getattr(exc, "code", None) or getattr(exc, "status_code", None)
            or getattr(getattr(exc, "response", None), "status_code", None))
    if str(code).isdigit():
        return int(code)
    match = re.search(r"\b(429|5\d\d)\b", str(exc))
    return int(match[1]) if match else None


def quota_error(exc):
    detail = f"{getattr(exc, 'status', '')} {exc}".upper()
    return status_code(exc) == 429 or any(
        word in detail for word in ("RESOURCE_EXHAUSTED", "RATE LIMIT", "RATE_LIMIT", "QUOTA"))


def retryable(exc):
    code = status_code(exc)
    if isinstance(exc, (TimeoutError, httpx.TimeoutException)) or quota_error(exc):
        return True
    if code is not None:
        return 500 <= code < 600 or code == 408
    detail = f"{getattr(exc, 'status', '')} {exc}".upper()
    return any(word in detail for word in
               ("UNAVAILABLE", "HIGH DEMAND", "DEADLINE_EXCEEDED", "TIMED OUT", "TIMEOUT"))


def success(index, operation, events=None):
    slot = ("primary", "backup")[index] if index < 2 else f"backup_{index}"
    LOG.info("gemini_success operation=%s key_slot=%s", operation, slot,
             extra={"key_slot": slot, "operation": operation})
    # Preserve the existing primary-success telemetry contract.
    if index > 0 and events is not None:
        events[f"{operation}_key_slot_{slot}"] += 1


def run(pool, operation, call, events=None, on_error=None):
    """Retry the same operation on the next credential without SDK sleeps."""
    for index, client in enumerate(pool):
        try:
            result = call(client)
        except Exception as exc:
            if on_error:
                on_error(events, exc)
            if index + 1 == len(pool) or not retryable(exc):
                raise
            if events is not None:
                events["secondary_switches"] += 1
        else:
            success(index, operation, events)
            return result
