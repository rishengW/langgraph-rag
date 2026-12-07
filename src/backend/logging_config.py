"""Optional bounded application logging alongside the existing console output.

The request-timing file is intentionally separate: this module records the
ordinary operational ``logging`` stream (tool calls, fetching, retries, errors)
without duplicating it into the timing file. Secrets and URL credentials are
redacted before records reach the file; console handlers are left unchanged.
"""

from __future__ import annotations

import logging
import os
import threading
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

from src.utils.redaction import redact_sensitive_text

_LOGGER_NAME = "src.backend"
_HANDLER_MARKER = "_application_log_handler"
_MAX_MESSAGE_CHARS = 2000
_STARTUP_MARKER = "APPLICATION_RUN_START"
_run_lock = threading.Lock()
_run_started = False


class RedactingFormatter(logging.Formatter):
    """Format one bounded, credential-safe single-line operational record."""

    def format(self, record: logging.LogRecord) -> str:
        rendered = super().format(record)
        try:
            redacted = redact_sensitive_text(rendered)
        except Exception:  # noqa: BLE001 - never emit raw text on redactor failure
            redacted = "[REDACTED]"
        redacted = " ".join(redacted.splitlines())
        if len(redacted) > _MAX_MESSAGE_CHARS:
            redacted = redacted[:_MAX_MESSAGE_CHARS] + " ... [truncated]"
        return redacted


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _bounded_int(name: str, default: int, maximum: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    value = int(raw)
    if not 1 <= value <= maximum:
        raise ValueError(f"{name} must be between 1 and {maximum}")
    return value


def configure_application_logging(*, force: bool = False) -> Path | None:
    """Attach one rotating application log handler, returning its path if enabled.

    Initialization is idempotent so tests and repeated app factories do not add
    duplicate handlers. ``force=True`` is reserved for tests that change file
    settings in one process; it closes only this module's previous handler.
    """

    logger = logging.getLogger(_LOGGER_NAME)
    logger = logging.getLogger(_LOGGER_NAME)
    if force:
        global _run_started
        _run_started = False
    previous = getattr(logger, _HANDLER_MARKER, None)
    if previous is not None and not force:
        return Path(previous.baseFilename) if _env_bool("APP_LOG_ENABLED", True) else None
    if previous is not None:
        logger.removeHandler(previous)
        previous.close()
        setattr(logger, _HANDLER_MARKER, None)

    if not _env_bool("APP_LOG_ENABLED", True):
        return None

    path = Path(os.getenv("APP_LOG_PATH", "logs/application.log")).expanduser()
    max_bytes = _bounded_int("APP_LOG_MAX_BYTES", 10 * 1024 * 1024, 1024**3)
    backups = _bounded_int("APP_LOG_BACKUP_COUNT", 5, 100)
    level_name = os.getenv("APP_LOG_LEVEL", "INFO").strip().upper() or "INFO"
    level = getattr(logging, level_name, None)
    if not isinstance(level, int):
        raise ValueError("APP_LOG_LEVEL must be a valid logging level")

    path.parent.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(
        path,
        maxBytes=max_bytes,
        backupCount=backups,
        encoding="utf-8",
        delay=True,
    )
    handler.setLevel(level)
    handler.setFormatter(
        RedactingFormatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    )
    logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = True  # retain normal console/uvicorn logging
    setattr(logger, _HANDLER_MARKER, handler)
    with _run_lock:
        if not _run_started:
            timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
            logger.info("%s timestamp=%s", "=" * 24 + " " + _STARTUP_MARKER, timestamp)
            _run_started = True
    return path


def application_log_records(message: str, *args: object, level: int = logging.INFO) -> None:
    """Record project logs through the existing standard logging pipeline."""

    logging.getLogger(_LOGGER_NAME).log(level, message, *args)


__all__ = ["RedactingFormatter", "application_log_records", "configure_application_logging"]
