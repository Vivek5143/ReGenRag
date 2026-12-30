"""Compatibility imports for evaluation callers using the shared provider limiter."""

from __future__ import annotations

from typing import Any

from app.generation.llm import LLMClient
from app.generation.rate_limit import (
    ProviderLimiter,
    compute_backoff_delay,
    is_rate_limit_error,
    parse_retry_delay_seconds,
)

__all__ = [
    "RateLimitedLLMClient", "compute_backoff_delay", "is_rate_limit_error",
    "parse_retry_delay_seconds",
]


class RateLimitedLLMClient(ProviderLimiter):
    """Wrap a custom evaluation client using the same retry policy."""

    def __init__(self, inner: LLMClient, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._inner = inner

    def complete(self, prompt: str, *, max_tokens: int = 512) -> str:
        return self.run(lambda: self._inner.complete(prompt, max_tokens=max_tokens))
