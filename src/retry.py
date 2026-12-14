"""Retry with exponential backoff and jitter for transient API errors (429, 5xx, timeouts).

Without this, a burst of 429 Too Many Requests on a shared CI runner turns into a red build
that has nothing to do with the pull request.
"""
from __future__ import annotations

import asyncio
import random
from typing import Awaitable, Callable, TypeVar

T = TypeVar("T")


def is_transient(exc: BaseException) -> bool:
    try:
        import openai
    except ImportError:  # pragma: no cover
        return False
    if isinstance(exc, (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError)):
        return True
    return isinstance(exc, openai.APIStatusError) and exc.status_code >= 500


async def with_backoff(fn: Callable[[], Awaitable[T]], *, attempts: int = 5,
                       base: float = 1.0, cap: float = 20.0) -> T:
    for attempt in range(attempts):
        try:
            return await fn()
        except Exception as exc:  # noqa: BLE001
            if attempt == attempts - 1 or not is_transient(exc):
                raise
            delay = min(cap, base * 2 ** attempt) * (0.5 + random.random() / 2)
            await asyncio.sleep(delay)
    raise RuntimeError("unreachable")  # pragma: no cover
