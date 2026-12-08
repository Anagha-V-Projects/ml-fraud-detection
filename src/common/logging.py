"""Structured logging with correlation IDs.

Why JSON logs?
- Each log line is a single JSON object, which makes it easy for log collectors
  (e.g. ELK, Datadog, CloudWatch) to ingest and search.
- We include a correlation ID on every line so we can trace one request/event
  through the whole system (API -> inference -> storage).

What we log (and what we don't):
- We log metadata only: event id, transaction id, probability, decision, etc.
- We never log full transaction payloads, card numbers, or customer data.
"""

from __future__ import annotations

import json
import logging
import sys
import uuid
from contextvars import ContextVar
from typing import Any

# ContextVar holds the correlation ID for the current async context.
# This lets every log line in a single request carry the same ID.
_correlation_id: ContextVar[str | None] = ContextVar("correlation_id", default=None)


class CorrelationId:
    """Context manager that binds a correlation ID to the current logging context.

    Use it like this:

        with CorrelationId("evt-123"):
            logger.info("processing started")   # correlation_id=evt-123
    """

    def __init__(self, value: str | None = None) -> None:
        self.value = value or str(uuid.uuid4())
        self._token = None

    def __enter__(self) -> "CorrelationId":
        self._token = _correlation_id.set(self.value)
        return self

    def __exit__(self, *exc_info: Any) -> None:
        if self._token is not None:
            _correlation_id.reset(self._token)


def get_correlation_id() -> str | None:
    """Return the correlation ID for the current context, or None if not set."""
    return _correlation_id.get()


class JsonFormatter(logging.Formatter):
    """Minimal JSON log formatter.

    Each log record is serialized as a single-line JSON object with:
    level, logger, message, correlation_id (if set), exception info (if any),
    plus any extra structured fields passed via the `extra` kwarg.
    """

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        cid = get_correlation_id()
        if cid:
            payload["correlation_id"] = cid
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        # Attach arbitrary structured fields passed via `extra`.
        for key in ("event_id", "transaction_id", "model_version", "decision",
                    "probability", "topic", "latency_ms"):
            if hasattr(record, key):
                payload[key] = getattr(record, key)
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(level: str = "INFO") -> None:
    """Set up root logging with JSON output to stdout."""
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(getattr(logging, level.upper(), logging.INFO))


def get_logger(name: str) -> logging.Logger:
    """Get a logger for the given module name."""
    return logging.getLogger(name)