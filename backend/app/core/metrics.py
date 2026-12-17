"""Lightweight metrics collection for observability."""

import time
import threading
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, Optional
from contextlib import contextmanager


@dataclass
class Counter:
    """Thread-safe counter metric."""
    value: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    def increment(self, amount: int = 1) -> None:
        with self._lock:
            self.value += amount

    def get(self) -> int:
        with self._lock:
            return self.value


@dataclass
class Histogram:
    """Thread-safe histogram metric for latency measurements."""
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)
    _count: int = 0
    _total: float = 0.0
    _min: float = 0.0
    _max: float = 0.0

    def observe(self, value: float) -> None:
        with self._lock:
            self._min = min(self._min, value) if self._count else value
            self._max = max(self._max, value) if self._count else value
            self._count += 1
            self._total += value

    def summary(self) -> dict[str, float]:
        """Keep lifetime statistics without retaining individual requests."""
        with self._lock:
            return {
                "count": self._count,
                "sum": self._total,
                "avg": self._total / self._count if self._count else 0.0,
                "min": self._min,
                "max": self._max,
            }

    def clear(self) -> None:
        with self._lock:
            self._count = 0
            self._total = self._min = self._max = 0.0


@dataclass
class Metrics:
    """Collection of application metrics."""

    # HTTP metrics
    http_requests_total: Counter = field(default_factory=Counter)
    http_request_duration_seconds: Histogram = field(default_factory=Histogram)
    http_requests_by_status: Dict[int, Counter] = field(default_factory=lambda: defaultdict(Counter))

    # RAG metrics
    rag_requests_total: Counter = field(default_factory=Counter)
    rag_request_duration_seconds: Histogram = field(default_factory=Histogram)
    rag_retrieval_latency_seconds: Histogram = field(default_factory=Histogram)
    rag_grading_latency_seconds: Histogram = field(default_factory=Histogram)
    rag_generation_latency_seconds: Histogram = field(default_factory=Histogram)
    rag_grounding_latency_seconds: Histogram = field(default_factory=Histogram)
    rag_retry_count_total: Counter = field(default_factory=Counter)
    rag_healing_count_total: Counter = field(default_factory=Counter)
    rag_failure_by_category: Dict[str, Counter] = field(default_factory=lambda: defaultdict(Counter))

    def record_failure(self, category: str) -> None:
        self.rag_failure_by_category[category].increment()


# Global metrics instance
_metrics: Optional[Metrics] = None
_metrics_lock = threading.Lock()


def get_metrics() -> Metrics:
    """Get the global metrics instance (thread-safe singleton)."""
    global _metrics
    if _metrics is None:
        with _metrics_lock:
            if _metrics is None:
                _metrics = Metrics()
    return _metrics


@contextmanager
def timer(histogram: Histogram):
    """Context manager to time operations and record to histogram."""
    start = time.perf_counter()
    try:
        yield
    finally:
        duration = time.perf_counter() - start
        histogram.observe(duration)


def increment_counter(counter: Counter, amount: int = 1) -> None:
    """Increment a counter by amount."""
    counter.increment(amount)


def observe_histogram(histogram: Histogram, value: float) -> None:
    """Observe a value in a histogram."""
    histogram.observe(value)
