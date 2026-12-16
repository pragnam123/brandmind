"""Structured JSON logging with run_id and workspace_id context propagation."""

from __future__ import annotations

import contextvars
import json
import logging
from datetime import UTC, datetime
from typing import Any

run_id_ctx: contextvars.ContextVar[str] = contextvars.ContextVar("run_id", default="")
workspace_id_ctx: contextvars.ContextVar[str] = contextvars.ContextVar("workspace_id", default="")


class JsonLogFormatter(logging.Formatter):
    """Formats log records as single-line JSON with run_id and workspace_id."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "run_id": getattr(record, "run_id", "") or run_id_ctx.get(),
            "workspace_id": getattr(record, "workspace_id", "") or workspace_id_ctx.get(),
        }
        if hasattr(record, "extra_fields") and isinstance(record.extra_fields, dict):
            payload.update(record.extra_fields)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure root/brandmind logger with JSON formatting."""
    logger = logging.getLogger("brandmind")
    logger.setLevel(level)
    logger.propagate = False
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonLogFormatter())
        logger.addHandler(handler)
    return logger


def log_event(logger: logging.Logger, message: str, *, run_id: str = "", workspace_id: str = "", **fields: Any) -> None:
    logger.info(
        message,
        extra={
            "run_id": run_id or run_id_ctx.get(),
            "workspace_id": workspace_id or workspace_id_ctx.get(),
            "extra_fields": fields,
        },
    )
