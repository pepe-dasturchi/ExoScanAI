"""Structured JSON logging with request correlation IDs for EXO-SCAN backend."""

from __future__ import annotations

import contextvars
import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any

_REQUEST_ID_VAR: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")

_SENSITIVE_KEYS = frozenset({"password", "token", "secret", "api_key", "authorization", "cookie"})


def set_request_id(request_id: str) -> contextvars.Token[str]:
    return _REQUEST_ID_VAR.set(request_id)


def reset_request_id(token: contextvars.Token[str]) -> None:
    _REQUEST_ID_VAR.reset(token)


def get_request_id() -> str:
    return _REQUEST_ID_VAR.get()


class StructuredJsonFormatter(logging.Formatter):
    """Emit single-line JSON log records suitable for log aggregation."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "request_id": get_request_id(),
            "message": record.getMessage(),
        }
        extra_fields = getattr(record, "structured", None)
        if isinstance(extra_fields, dict):
            for k, v in extra_fields.items():
                if str(k).lower() in _SENSITIVE_KEYS:
                    payload[k] = "[REDACTED]"
                else:
                    payload[k] = v
        if record.exc_info and record.exc_info[1] is not None:
            payload["exception_type"] = type(record.exc_info[1]).__name__
            payload["exception_detail"] = str(record.exc_info[1])
        return json.dumps(payload, default=str)


def setup_logging(level: str = "INFO") -> None:
    root = logging.getLogger("exo_scan")
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    root.setLevel(numeric_level)
    if not root.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(StructuredJsonFormatter())
        root.addHandler(handler)
    root.propagate = False


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"exo_scan.{name}")
