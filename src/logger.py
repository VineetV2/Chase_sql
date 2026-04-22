"""Centralized logging for CHASE-SQL. No print() allowed anywhere in the project."""

import json
import logging
import os
import sys
from datetime import datetime, timezone


class JsonFormatter(logging.Formatter):
    """Formats log records as JSON lines for structured logging."""

    def format(self, record):
        log_entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if hasattr(record, "data") and isinstance(record.data, dict):
            log_entry["data"] = record.data
        if record.exc_info and record.exc_info[0] is not None:
            log_entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_entry)


class ReadableFormatter(logging.Formatter):
    """Human-readable format for stderr output."""

    def __init__(self):
        super().__init__(
            fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%H:%M:%S",
        )

    def format(self, record):
        base = super().format(record)
        if hasattr(record, "data") and isinstance(record.data, dict):
            data_str = " | ".join(f"{k}={v}" for k, v in record.data.items())
            return f"{base} | {data_str}"
        return base


_loggers = {}


def get_logger(name: str, log_dir: str = "logs/") -> logging.Logger:
    """Get or create a named logger with JSON file + readable stderr handlers."""
    if name in _loggers:
        return _loggers[name]

    logger = logging.getLogger(name)

    debug_mode = os.environ.get("CHASE_SQL_DEBUG", "0") == "1"
    logger.setLevel(logging.DEBUG if debug_mode else logging.INFO)

    if not logger.handlers:
        os.makedirs(log_dir, exist_ok=True)

        # JSON file handler
        fh = logging.FileHandler(os.path.join(log_dir, "chase_sql.log"))
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(JsonFormatter())
        logger.addHandler(fh)

        # Stderr handler
        sh = logging.StreamHandler(sys.stderr)
        sh.setLevel(logging.DEBUG if debug_mode else logging.INFO)
        sh.setFormatter(ReadableFormatter())
        logger.addHandler(sh)

    logger.propagate = False
    _loggers[name] = logger
    return logger


def log_stage(logger: logging.Logger, stage_name: str, data: dict):
    """Convenience wrapper for structured stage logging."""
    logger.info(stage_name, extra={"data": data})
