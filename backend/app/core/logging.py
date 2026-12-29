"""Minimal structured logging setup.

Logs go to stdout as key=value-style lines. Never log uploaded document
contents, API keys, or database passwords.
"""

import logging

_FORMAT = "%(asctime)s %(levelname)s [%(name)s] %(message)s"
_EXTRA_FIELDS = (
    "request_id",
    "method",
    "path",
    "status_code",
    "duration_ms",
    "user_agent",
    "client_ip",
    "exception_type",
)


class _StructuredFormatter(logging.Formatter):
    """Formats log records and appends selected extra fields as key=value."""

    def format(self, record: logging.LogRecord) -> str:
        base = super().format(record)
        extras = [
            f"{key}={getattr(record, key)}"
            for key in _EXTRA_FIELDS
            if getattr(record, key, None) is not None
        ]
        return f"{base} {' '.join(extras)}" if extras else base


def get_logger(name: str) -> logging.Logger:
    """Return a configured logger with a single stdout handler."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(_StructuredFormatter(_FORMAT))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger