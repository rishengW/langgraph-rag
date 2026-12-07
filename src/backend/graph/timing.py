"""Per-turn request timing log: total latency, TTFT, and per-node durations.

Every completed chat turn appends one operational line to a dedicated,
size-rotated text log (``logs/request_timing.log`` by default). The line carries
identifiers, durations, token counts, and the answer-node name. Normal records
contain counts rather than prompt/answer bodies; failures include bounded
exception text after credential redaction.

The same line is also emitted through the standard ``logging`` pipeline, so it
shows up in the server console/uvicorn log as well as in the file.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from src.backend.security import charge_usage, estimate_tokens_from_chars
from src.utils.redaction import redact_sensitive_text

from .events import (
    ErrorEvent,
    NodeEndEvent,
    NodeStartEvent,
    TokenEvent,
)

logger = logging.getLogger(__name__)

DEFAULT_LOG_PATH = Path("logs") / "request_timing.log"
LOG_PATH_ENV = "REQUEST_TIMING_LOG_PATH"
LOG_ENABLED_ENV = "REQUEST_TIMING_LOG_ENABLED"
LOG_MAX_BYTES_ENV = "REQUEST_TIMING_LOG_MAX_BYTES"
LOG_BACKUP_COUNT_ENV = "REQUEST_TIMING_LOG_BACKUP_COUNT"
DEFAULT_LOG_MAX_BYTES = 10 * 1024 * 1024
DEFAULT_LOG_BACKUP_COUNT = 5
MAX_LOG_BYTES = 1024 * 1024 * 1024
MAX_LOG_BACKUP_COUNT = 100
MAX_ERROR_CHARS = 200

#: Nodes whose completion means the user-visible answer is ready. Kept here so
#: the turn timer can report ``answer_ready_ms`` even when the provider does not
#: emit token chunks (TTFT then stays ``n/a``).
DEFAULT_ANSWER_NODES = frozenset({"generate", "web_answer", "agent", "fallback_answer"})

_write_lock = threading.Lock()


@dataclass
class TurnTiming:
    """Mutable stopwatch fed by graph events for one chat turn.

    ``observe`` must be called from the same thread that owns the turn. Node
    start/end pairing is FIFO per node, which is exact for one turn because the
    graph runs sequentially except for planning fan-out; concurrent branches
    fall back to per-node aggregate time, matching ``MetricsCollector``.
    """

    request_id: str
    thread_id: str
    transport: str
    input_chars: int = 0
    stream_tokens: bool = False
    answer_nodes: frozenset[str] = DEFAULT_ANSWER_NODES
    started_at: float = field(default_factory=time.perf_counter)
    first_token_at: float | None = None
    answer_ready_at: float | None = None
    finished_at: float | None = None
    token_count: int = 0
    answer_node: str = ""
    outcome: str = "ok"
    error_message: str = ""
    node_durations_ms: dict[str, float] = field(default_factory=dict)
    _node_starts: dict[str, list[float]] = field(default_factory=dict, repr=False)

    def start(self) -> TurnTiming:
        """Reset the wall-clock origin; call once when the turn is accepted."""

        self.started_at = time.perf_counter()
        return self

    def observe(self, event: Any) -> None:
        """Fold one graph event into the timing state."""

        if isinstance(event, NodeStartEvent):
            self._node_starts.setdefault(event.node, []).append(time.perf_counter())
        elif isinstance(event, NodeEndEvent):
            starts = self._node_starts.get(event.node)
            if starts:
                elapsed_ms = (time.perf_counter() - starts.pop(0)) * 1000.0
                self.node_durations_ms[event.node] = (
                    self.node_durations_ms.get(event.node, 0.0) + elapsed_ms
                )
            if event.node in self.answer_nodes:
                # Sequential graphs: the last answer-node end is the moment the
                # final answer exists, even without token-level streaming.
                self.answer_ready_at = time.perf_counter()
                self.answer_node = event.node
        elif isinstance(event, TokenEvent):
            if self.first_token_at is None:
                self.first_token_at = time.perf_counter()
                if event.node:
                    self.answer_node = event.node
            self.token_count += 1
        elif isinstance(event, ErrorEvent):
            self.outcome = "error"
            if not self.error_message:
                self.error_message = _bounded(event.message, MAX_ERROR_CHARS)

    def finish(self, outcome: str | None = None) -> TurnTiming:
        """Stop the clock and optionally override the recorded outcome."""

        self.finished_at = time.perf_counter()
        if outcome is not None:
            self.outcome = outcome
        return self

    @property
    def total_ms(self) -> float:
        end = self.finished_at if self.finished_at is not None else time.perf_counter()
        return max(0.0, (end - self.started_at) * 1000.0)

    @property
    def ttft_ms(self) -> float | None:
        if self.first_token_at is None:
            return None
        return max(0.0, (self.first_token_at - self.started_at) * 1000.0)

    @property
    def answer_ready_ms(self) -> float | None:
        if self.answer_ready_at is None:
            return None
        return max(0.0, (self.answer_ready_at - self.started_at) * 1000.0)

    def owned_ms(self) -> float:
        """Return the sum of accounted node time (detects gaps outside nodes)."""

        return sum(self.node_durations_ms.values())

    def format_line(self) -> str:
        """Render one greppable operational ``turn_timing`` log line."""

        ttft = self.ttft_ms
        ready = self.answer_ready_ms
        parts = [
            "turn_timing",
            f"request_id={self.request_id}",
            f"thread_id={self.thread_id}",
            f"transport={self.transport}",
            f"stream_tokens={str(self.stream_tokens).lower()}",
            f"outcome={self.outcome}",
            f"total_ms={self.total_ms:.0f}",
            f"answer_ready_ms={'n/a' if ready is None else f'{ready:.0f}'}",
            f"ttft_ms={'n/a' if ttft is None else f'{ttft:.0f}'}",
            f"tokens={self.token_count}",
            f"input_chars={self.input_chars}",
            f"accounted_ms={self.owned_ms():.0f}",
        ]
        if self.answer_node:
            parts.append(f"answer_node={self.answer_node}")
        if self.node_durations_ms:
            nodes = ";".join(
                f"{name}={duration:.0f}"
                for name, duration in self.node_durations_ms.items()
            )
            parts.append(f"nodes={nodes}")
        if self.error_message:
            parts.append(f"error={_bounded(self.error_message, MAX_ERROR_CHARS)}")
        return " ".join(parts)


def log_turn_timing(timing: TurnTiming) -> None:
    """Emit one turn-level timing line; never raises."""

    try:
        line = timing.format_line()
    except Exception:  # noqa: BLE001 - timing must never break a turn
        logger.debug("Could not format turn timing", exc_info=True)
        return
    _emit(line)


def log_llm_call(
    *,
    node: str,
    model: str = "",
    elapsed_ms: float = 0.0,
    prompt_chars: int = 0,
    answer_chars: int = 0,
    outcome: str = "ok",
    error: str = "",
) -> None:
    """Emit one per-LLM-call timing line; never raises."""

    try:
        parts = [
            "llm_timing",
            f"node={node}",
            f"model={model or 'n/a'}",
            f"outcome={outcome}",
            f"llm_ms={max(0.0, elapsed_ms):.0f}",
            f"prompt_chars={max(0, prompt_chars)}",
            f"answer_chars={max(0, answer_chars)}",
        ]
        if error:
            parts.append(f"error={_bounded(error, MAX_ERROR_CHARS)}")
        line = " ".join(parts)
    except Exception:  # noqa: BLE001 - timing must never break a turn
        logger.debug("Could not format LLM call timing", exc_info=True)
        return
    _emit(line)


def timed_llm_call(
    node: str,
    settings: Any,
    call: Callable[[], Any],
    *,
    prompt_chars: int = 0,
) -> Any:
    """Run one LLM call, log its wall time, and re-raise failures unchanged.

    Retries inside ``call`` are included, so this number is the full time the
    turn waited on that model call, not just one HTTP attempt.
    """

    started_at = time.perf_counter()
    model = active_model_name(settings)
    # Preflight reserves no usage: a successful call settles provider usage where
    # available, avoiding double count. A failed call still consumed its prompt.
    charge_usage(tokens=estimate_tokens_from_chars(prompt_chars), commit=False)
    try:
        result = call()
    except BaseException as exc:
        charge_usage(tokens=estimate_tokens_from_chars(prompt_chars), settle=True)
        log_llm_call(
            node=node,
            model=model,
            elapsed_ms=(time.perf_counter() - started_at) * 1000.0,
            prompt_chars=prompt_chars,
            outcome="error",
            error=str(exc),
        )
        raise
    answer = getattr(result, "content", result)
    answer_chars = len(answer) if isinstance(answer, str) else len(str(answer or ""))
    charge_usage(tokens=llm_usage_tokens(result, prompt_chars, answer_chars), settle=True)
    log_llm_call(
        node=node,
        model=model,
        elapsed_ms=(time.perf_counter() - started_at) * 1000.0,
        prompt_chars=prompt_chars,
        answer_chars=len(answer) if isinstance(answer, str) else len(str(answer or "")),
    )
    return result


def llm_usage_tokens(result: Any, prompt_chars: int, answer_chars: int) -> int:
    """Return provider-reported input+output tokens, or a bounded estimate."""

    usage = getattr(result, "usage_metadata", None)
    if not isinstance(usage, Mapping):
        metadata = getattr(result, "response_metadata", None)
        usage = metadata.get("token_usage") if isinstance(metadata, Mapping) else None
    if isinstance(usage, Mapping):
        input_tokens = _usage_int(usage, "input_tokens", "prompt_tokens")
        output_tokens = _usage_int(usage, "output_tokens", "completion_tokens")
        total_tokens = _usage_int(usage, "total_tokens")
        if total_tokens is not None:
            return total_tokens
        if input_tokens is not None or output_tokens is not None:
            return (input_tokens or 0) + (output_tokens or 0)
    return estimate_tokens_from_chars(prompt_chars + answer_chars)


def _usage_int(usage: Mapping[str, Any], *names: str) -> int | None:
    for name in names:
        value = usage.get(name)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
    return None


def active_model_name(settings: Any) -> str:
    """Return the configured chat model name for the active provider."""

    provider = str(getattr(settings, "llm_provider", "dashscope") or "dashscope").strip().lower()
    if provider == "deepseek":
        return str(getattr(settings, "deepseek_model", "") or "deepseek")
    return str(getattr(settings, "qwen_model", "") or "qwen")


def message_chars(messages: Any) -> int:
    """Return the total character count of a message list or prompt text."""

    if isinstance(messages, str):
        return len(messages)
    total = 0
    try:
        for message in messages or []:
            content = getattr(message, "content", None)
            if content is None and isinstance(message, (tuple, list)) and len(message) >= 2:
                content = message[1]
            total += len(content) if isinstance(content, str) else len(str(content or ""))
    except TypeError:
        return len(str(messages))
    return total


def _emit(line: str) -> None:
    """Write one line to the logger and the bounded text log."""

    try:
        logger.info("%s", line)
    except Exception:  # noqa: BLE001 - logging must never break a turn
        pass

    if not _file_logging_enabled():
        return
    try:
        path = _log_path()
        max_bytes = _log_positive_int(
            LOG_MAX_BYTES_ENV, DEFAULT_LOG_MAX_BYTES, MAX_LOG_BYTES
        )
        backup_count = _log_positive_int(
            LOG_BACKUP_COUNT_ENV, DEFAULT_LOG_BACKUP_COUNT, MAX_LOG_BACKUP_COUNT
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().astimezone().isoformat(timespec="milliseconds")
        with _write_lock:
            # delay=True avoids creating a file until a record exists. Opening
            # per record keeps no persistent descriptor on Windows, so rotation
            # and external log cleanup cannot be blocked by this process.
            handler = RotatingFileHandler(
                path,
                mode="a",
                maxBytes=max_bytes,
                backupCount=backup_count,
                encoding="utf-8",
                delay=True,
            )
            try:
                handler.emit(
                    logging.LogRecord(
                        name=__name__,
                        level=logging.INFO,
                        pathname=__file__,
                        lineno=0,
                        msg=f"{timestamp} {line}",
                        args=(),
                        exc_info=None,
                    )
                )
            finally:
                handler.close()
    except ValueError as exc:
        # A malformed bound must never disable the size guard by falling back
        # to plain append. Console logging above remains available.
        logger.warning("Request timing file logging is disabled: %s", exc)
    except Exception:  # noqa: BLE001 - a log-write failure must not surface
        logger.debug("Could not write request timing log", exc_info=True)


def _log_positive_int(name: str, default: int, maximum: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        raise ValueError(f"{name} must be an integer") from None
    if not 1 <= value <= maximum:
        raise ValueError(f"{name} must be between 1 and {maximum}")
    return value


def _file_logging_enabled() -> bool:
    raw = os.getenv(LOG_ENABLED_ENV)
    if raw is None or not raw.strip():
        return True
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _log_path() -> Path:
    configured = (os.getenv(LOG_PATH_ENV) or "").strip()
    return Path(configured) if configured else DEFAULT_LOG_PATH


def _bounded(text: Any, limit: int) -> str:
    # Redact before truncation so a secret cannot be exposed by cutting a match
    # in half. Every error path passes here, including direct error_message writes.
    value = " ".join(redact_sensitive_text(text).split())
    return value[:limit] if value else ""


__all__ = [
    "DEFAULT_ANSWER_NODES",
    "DEFAULT_LOG_PATH",
    "LOG_BACKUP_COUNT_ENV",
    "LOG_ENABLED_ENV",
    "LOG_MAX_BYTES_ENV",
    "LOG_PATH_ENV",
    "TurnTiming",
    "active_model_name",
    "log_llm_call",
    "log_turn_timing",
    "message_chars",
    "timed_llm_call",
]
