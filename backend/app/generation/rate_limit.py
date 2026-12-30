"""Provider-wide concurrency, pacing and retry policy for synchronous LLM calls."""

from __future__ import annotations

import math
import random
import re
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from email.utils import parsedate_to_datetime
from typing import Callable, TypeVar

from app.core.exceptions import LLMError, ProviderError
from app.core.logging import get_logger

T = TypeVar("T")

logger = get_logger(__name__)
_evaluation_wait: ContextVar[float | None] = ContextVar("evaluation_wait", default=None)


class EvaluationCooldown(ProviderError):
    """A long 429 wait left some of this completion's attempts unused."""

    def __init__(self, retry_after: float, remaining_retries: int) -> None:
        super().__init__(
            "HTTP 429: provider cooldown exceeds the evaluation timeout.",
            transient=True, retry_after=retry_after,
        )
        self.remaining_retries = max(0, remaining_retries)


@contextmanager
def evaluation_wait_budget(seconds: float) -> Iterator[None]:
    """Bound provider cooldown waits only in this evaluation and its worker threads."""
    token = _evaluation_wait.set(seconds)
    try:
        yield
    finally:
        _evaluation_wait.reset(token)


_RETRY_AFTER_TEXT_RE = re.compile(
    r"(?:please\s+retry\s+in|retry\s+after|retry\s+in)\s+(\d+(?:\.\d+)?)\s*s",
    re.I,
)


def is_rate_limit_error(error: object) -> bool:
    """Return True when an exception or error string represents HTTP 429."""
    text = str(error or "").lower()
    return "429" in text or "resource_exhausted" in text or "rate limit" in text


def parse_retry_delay_seconds(
    message: str | None,
    *,
    retry_after_header: str | None = None,
) -> float | None:
    """Extract a provider-supplied retry delay in seconds, if present."""
    if retry_after_header:
        try:
            val = float(retry_after_header.strip())
            if math.isfinite(val) and val >= 0:
                return val
        except ValueError:
            try:
                moment = parsedate_to_datetime(retry_after_header)
                return max(0.0, moment.timestamp() - time.time())
            except (ValueError, TypeError, OverflowError, OSError):
                pass
    if message:
        match = _RETRY_AFTER_TEXT_RE.search(message)
        if match:
            try:
                val = float(match.group(1))
                if math.isfinite(val) and val >= 0:
                    return val
            except ValueError:
                pass
    return None


def compute_backoff_delay(
    attempt: int,
    *,
    base_delay: float,
    max_delay: float,
    retry_hint: float | None = None,
    jitter_fn: Callable[[float], float] | None = None,
) -> float:
    """Compute a bounded retry delay, preferring provider retry hints.

    ``attempt`` is 0-indexed (0 = first retry after the initial 429).
    """
    jitter = jitter_fn if jitter_fn is not None else (lambda span: random.uniform(0.0, span))
    if retry_hint is not None and retry_hint >= 0:
        # Respect the provider delay plus a tiny safety margin and cap cleanly.
        return min(max_delay, retry_hint + 0.5)
    raw = base_delay * (2 ** max(0, attempt))
    extra = jitter(min(1.0, raw * 0.25)) if raw > 0 else 0.0
    return min(max_delay, raw + extra)


class ProviderLimiter:
    """Limit concurrent calls and space request starts on a shared monotonic clock."""

    def __init__(
        self,
        *,
        max_concurrency: int = 1,
        min_interval_seconds: float = 5.0,
        max_retries: int = 5,
        base_delay_seconds: float = 5.0,
        max_delay_seconds: float = 60.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
        jitter_fn: Callable[[float], float] | None = None,
    ) -> None:
        self._slots = threading.BoundedSemaphore(max_concurrency)
        self._lock = threading.Lock()
        self._next_start = 0.0
        self._deferred_until = 0.0
        self._min_interval = min_interval_seconds
        self._max_retries = min(5, max_retries)
        self._base_delay = base_delay_seconds
        self._max_delay = max_delay_seconds
        self._sleep = sleep_fn
        self._clock = clock_fn
        self._jitter = jitter_fn
        self.total_calls = 0
        self.rate_limit_retries = 0
        self.rate_limit_errors = 0

    def _pace(self, prior_attempts: int) -> None:
        # A concurrent 429 can extend the cooldown while another caller sleeps.
        while True:
            with self._lock:
                now = self._clock()
                if _evaluation_wait.get() is not None and now < self._deferred_until:
                    raise EvaluationCooldown(
                        self._deferred_until - now, self._max_retries - prior_attempts,
                    )
                wait = self._next_start - now
                if wait <= 0:
                    self._next_start = now + self._min_interval
                    self.total_calls += 1
                    return
            self._sleep(wait)

    def run(self, operation: Callable[[], T], *, retry_cap: int = 5) -> T:
        retries = min(self._max_retries, retry_cap)
        for attempt in range(retries + 1):
            with self._slots:
                self._pace(attempt)
                try:
                    return operation()
                except LLMError as exc:
                    limited = is_rate_limit_error(exc)
                    if not limited and not (isinstance(exc, ProviderError) and exc.transient):
                        raise
                    hint = exc.retry_after if isinstance(exc, ProviderError) else None
                    delay = compute_backoff_delay(
                        attempt,
                        base_delay=self._base_delay,
                        max_delay=self._max_delay,
                        retry_hint=parse_retry_delay_seconds(str(exc)) if hint is None else None,
                        jitter_fn=self._jitter,
                    )
                    # A Retry-After header is a minimum, even beyond our local cap.
                    delay = max(delay, hint or 0.0)
                    # A cancelled asyncio.to_thread task still waits for its
                    # synchronous worker at shutdown. Keep the provider cooldown
                    # intact and surface the 429 to normal failover or resume.
                    budget = _evaluation_wait.get()
                    defer = limited and budget is not None and delay >= budget
                    with self._lock:
                        self._next_start = max(self._next_start, self._clock() + delay)
                        if defer:
                            self._deferred_until = self._next_start
                        if limited:
                            self.rate_limit_errors += 1
                            self.rate_limit_retries += int(attempt < retries and not defer)
                    if defer:
                        raise EvaluationCooldown(delay, self._max_retries - attempt - 1) from exc
                    if attempt == retries:
                        raise
                    logger.warning("llm transient failure retry=%d/%d delay_s=%.2f",
                                   attempt + 1, retries, delay)
        raise RuntimeError("unreachable")
