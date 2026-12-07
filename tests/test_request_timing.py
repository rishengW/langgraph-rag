"""Tests for the per-turn request timing log."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from src.backend.graph.events import (
    ErrorEvent,
    NodeEndEvent,
    NodeStartEvent,
    TokenEvent,
)
from src.backend.graph.executor import ANSWER_NODES, GraphExecutor
from src.backend.graph.timing import (
    LOG_BACKUP_COUNT_ENV,
    LOG_MAX_BYTES_ENV,
    LOG_PATH_ENV,
    TurnTiming,
    log_llm_call,
    log_turn_timing,
    timed_llm_call,
)


def test_turn_timing_records_node_durations_and_first_token() -> None:
    timing = TurnTiming(
        request_id="req-1",
        thread_id="t-1",
        transport="stream",
        answer_nodes=ANSWER_NODES,
    )
    timing.start()

    timing.observe(NodeStartEvent(node="agent"))
    timing.observe(TokenEvent(token="Hel", node="agent"))
    timing.observe(TokenEvent(token="lo", node="agent"))
    timing.observe(NodeEndEvent(node="agent", output={"messages": []}))

    assert timing.token_count == 2
    assert timing.first_token_at is not None
    assert timing.answer_node == "agent"
    assert timing.node_durations_ms["agent"] >= 0.0


def test_turn_timing_answer_ready_marks_last_answer_node_end() -> None:
    timing = TurnTiming(
        request_id="req-2",
        thread_id="t-2",
        transport="stream",
        answer_nodes=ANSWER_NODES,
    )
    timing.start()

    timing.observe(NodeStartEvent(node="agent"))
    timing.observe(NodeEndEvent(node="agent", output={}))
    assert timing.answer_ready_at is not None
    first_ready = timing.answer_ready_at

    timing.observe(NodeStartEvent(node="web_answer"))
    timing.observe(NodeEndEvent(node="web_answer", output={}))
    # The web_answer end is later; answer-ready must move forward to it.
    assert timing.answer_ready_at is not None
    assert timing.answer_ready_at >= first_ready
    assert timing.answer_node == "web_answer"


def test_turn_timing_format_line_carries_required_fields() -> None:
    timing = TurnTiming(
        request_id="req-3",
        thread_id="t-3",
        transport="stream",
        input_chars=42,
        stream_tokens=True,
        answer_nodes=ANSWER_NODES,
    )
    timing.start()
    timing.observe(NodeStartEvent(node="web_answer"))
    timing.observe(TokenEvent(token="hi", node="web_answer"))
    timing.observe(NodeEndEvent(node="web_answer", output={}))
    timing.finish("ok")

    line = timing.format_line()
    for field in (
        "turn_timing",
        "request_id=req-3",
        "thread_id=t-3",
        "transport=stream",
        "outcome=ok",
        "total_ms=",
        "answer_ready_ms=",
        "ttft_ms=",
        "tokens=1",
        "input_chars=42",
        "answer_node=web_answer",
        "nodes=web_answer=",
    ):
        assert field in line, f"missing {field!r} in {line!r}"


def test_turn_timing_error_outcome_from_error_event() -> None:
    timing = TurnTiming(
        request_id="req-4",
        thread_id="t-4",
        transport="stream",
        answer_nodes=ANSWER_NODES,
    )
    timing.start()
    timing.observe(ErrorEvent(message="boom", recoverable=False))
    timing.finish()
    assert timing.outcome == "error"
    assert "boom" in timing.error_message
    assert "error=boom" in timing.format_line()


def test_log_turn_timing_appends_one_line_to_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log_path = tmp_path / "timing.log"
    monkeypatch.setenv(LOG_PATH_ENV, str(log_path))

    timing = TurnTiming(
        request_id="req-5",
        thread_id="t-5",
        transport="stream",
        answer_nodes=ANSWER_NODES,
    )
    timing.start()
    timing.observe(NodeStartEvent(node="agent"))
    timing.observe(NodeEndEvent(node="agent", output={}))
    timing.finish("ok")
    log_turn_timing(timing)

    contents = log_path.read_text(encoding="utf-8").splitlines()
    assert len(contents) == 1
    assert "turn_timing" in contents[0]
    assert "request_id=req-5" in contents[0]


def test_log_turn_timing_disabled_when_env_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log_path = tmp_path / "off.log"
    monkeypatch.setenv(LOG_PATH_ENV, str(log_path))
    monkeypatch.setenv("REQUEST_TIMING_LOG_ENABLED", "false")

    timing = TurnTiming(
        request_id="req-6",
        thread_id="t-6",
        transport="stream",
        answer_nodes=ANSWER_NODES,
    )
    timing.finish("ok")
    log_turn_timing(timing)

    assert not log_path.exists()


def test_timing_file_rotates_at_size_limit_and_prunes_old_backups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log_path = tmp_path / "rotating.log"
    monkeypatch.setenv(LOG_PATH_ENV, str(log_path))
    monkeypatch.setenv(LOG_MAX_BYTES_ENV, "220")
    monkeypatch.setenv(LOG_BACKUP_COUNT_ENV, "2")

    for index in range(9):
        log_llm_call(node="agent", prompt_chars=index, answer_chars=0)

    assert log_path.exists()
    assert log_path.stat().st_size <= 220
    rotated = sorted(log_path.parent.glob("rotating.log.*"))
    assert [path.name for path in rotated] == ["rotating.log.1", "rotating.log.2"]
    assert all(path.stat().st_size <= 220 for path in rotated)
    # The oldest backup was discarded rather than accumulating indefinitely.
    combined = "\n".join(
        path.read_text(encoding="utf-8") for path in [*rotated, log_path]
    )
    assert "prompt_chars=0" not in combined
    assert "prompt_chars=8" in combined


@pytest.mark.parametrize(
    ("name", "value"),
    [
        (LOG_MAX_BYTES_ENV, "not-an-integer"),
        (LOG_MAX_BYTES_ENV, "0"),
        (LOG_MAX_BYTES_ENV, "-1"),
        (LOG_BACKUP_COUNT_ENV, "0"),
        (LOG_BACKUP_COUNT_ENV, "101"),
    ],
)
def test_invalid_rotation_settings_fail_closed_without_affecting_console_logging(
    name: str,
    value: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    log_path = tmp_path / "invalid.log"
    monkeypatch.setenv(LOG_PATH_ENV, str(log_path))
    monkeypatch.setenv(name, value)
    caplog.set_level(logging.INFO, logger="src.backend.graph.timing")

    log_llm_call(node="agent", answer_chars=4)

    assert not log_path.exists()
    assert "llm_timing" in caplog.text
    assert "Request timing file logging is disabled" in caplog.text


def test_rotation_write_failure_does_not_escape_to_the_caller(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log_path = tmp_path / "failure.log"
    monkeypatch.setenv(LOG_PATH_ENV, str(log_path))
    monkeypatch.setenv(LOG_MAX_BYTES_ENV, "1")

    def fail_to_rotate(self, record):  # noqa: ANN001, ARG001
        raise OSError("disk unavailable")

    monkeypatch.setattr(
        "src.backend.graph.timing.RotatingFileHandler.emit", fail_to_rotate
    )
    log_llm_call(node="agent", answer_chars=4)


def test_timed_llm_call_logs_success_and_returns_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    log_path = tmp_path / "llm.log"
    monkeypatch.setenv(LOG_PATH_ENV, str(log_path))

    class _FakeSettings:
        llm_provider = "dashscope"
        qwen_model = "qwen-plus"

    class _Result:
        content = "the answer"

    caplog.set_level(logging.INFO, logger="src.backend.graph.timing")
    expected = _Result()
    result = timed_llm_call(
        "agent",
        _FakeSettings(),
        lambda: expected,
        prompt_chars=128,
    )
    assert result is expected

    file_line = log_path.read_text(encoding="utf-8").strip()
    assert "llm_timing" in file_line
    assert "node=agent" in file_line
    assert "model=qwen-plus" in file_line
    assert "outcome=ok" in file_line
    assert "prompt_chars=128" in file_line
    assert "answer_chars=10" in file_line


def test_timed_llm_call_logs_error_and_reraises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log_path = tmp_path / "llm-err.log"
    monkeypatch.setenv(LOG_PATH_ENV, str(log_path))

    class _FakeSettings:
        llm_provider = "deepseek"
        deepseek_model = "deepseek-v4-pro"

    def _boom() -> None:
        raise RuntimeError("provider down DASHSCOPE_API_KEY=timing-secret-123")

    with pytest.raises(RuntimeError, match="provider down"):
        timed_llm_call("generate", _FakeSettings(), _boom, prompt_chars=10)

    file_line = log_path.read_text(encoding="utf-8").strip()
    assert "llm_timing" in file_line
    assert "node=generate" in file_line
    assert "outcome=error" in file_line
    assert "provider down" in file_line
    assert "timing-secret-123" not in file_line


@pytest.mark.parametrize(
    ("message", "secret"),
    [
        ("provider rejected DASHSCOPE_API_KEY=timing-secret-123", "timing-secret-123"),
        (
            'provider returned {"DASHSCOPE_API_KEY": "timing-secret-123"}',
            "timing-secret-123",
        ),
        ("Authorization: Bearer timing-secret-123", "timing-secret-123"),
        (
            "GET https://user:timing-secret-123@example.com/v1?api_key=timing-secret-123",
            "timing-secret-123",
        ),
        ("provider exposed sk-abcdefghijklmnopqrstuv", "sk-abcdefghijklmnopqrstuv"),
    ],
)
def test_llm_error_logs_redact_secret_shapes(
    message: str,
    secret: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    log_path = tmp_path / "secret.log"
    monkeypatch.setenv(LOG_PATH_ENV, str(log_path))
    caplog.set_level(logging.INFO, logger="src.backend.graph.timing")

    log_llm_call(node="generate", outcome="error", error=message)

    combined = log_path.read_text(encoding="utf-8") + caplog.text
    assert secret not in combined
    assert "[REDACTED]" in combined


def test_turn_timing_redacts_raw_error_event_and_direct_assignment() -> None:
    secret = "timing-secret-123"
    timing = TurnTiming(request_id="req-secret", thread_id="t-secret", transport="stream")
    timing.observe(
        ErrorEvent(
            message=f'{{"DASHSCOPE_API_KEY": "{secret}"}}',
            recoverable=False,
        )
    )
    assert secret not in timing.format_line()

    direct = TurnTiming(request_id="req-direct", thread_id="t-direct", transport="invoke")
    direct.error_message = f"Authorization: Bearer {secret}"
    assert secret not in direct.format_line()


class _TokenGraph:
    """Minimal graph mimicking LangGraph combined ``["updates","messages"]``."""

    def invoke(self, inputs, config=None):  # noqa: ARG002
        return {"messages": ["final"]}

    def stream(self, inputs, config=None, *, stream_mode=None):  # noqa: ARG002
        from langchain_core.messages import AIMessage, AIMessageChunk

        yield ("messages", (AIMessageChunk(content="Hel"), {"langgraph_node": "web_answer"}))
        yield ("messages", (AIMessageChunk(content="lo"), {"langgraph_node": "web_answer"}))
        yield ("messages", (AIMessage(content="Hello"), {"langgraph_node": "web_answer"}))
        yield ("updates", {"web_answer": {"messages": [AIMessage(content="Hello")]}})


def test_graph_executor_stream_feeds_turn_timing() -> None:
    timing = TurnTiming(
        request_id="req-7",
        thread_id="t-7",
        transport="stream",
        stream_tokens=True,
        answer_nodes=ANSWER_NODES,
    )
    timing.start()

    list(GraphExecutor(_TokenGraph()).stream({"question": "hi"}, stream_tokens=True, timing=timing))

    assert timing.token_count == 2
    assert timing.first_token_at is not None
    assert "web_answer" in timing.node_durations_ms
    assert isinstance(timing.format_line(), str)
    assert "ttft_ms=" in timing.format_line()
