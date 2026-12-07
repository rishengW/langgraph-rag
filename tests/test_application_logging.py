from __future__ import annotations

import logging

from src.backend.logging_config import configure_application_logging


def test_application_log_records_backend_logs_and_redacts_secrets(tmp_path, monkeypatch):
    log_path = tmp_path / "application.log"
    monkeypatch.setenv("APP_LOG_PATH", str(log_path))
    monkeypatch.setenv("APP_LOG_ENABLED", "true")
    monkeypatch.setenv("APP_LOG_LEVEL", "INFO")
    monkeypatch.setenv("APP_LOG_MAX_BYTES", "1000000")
    monkeypatch.setenv("APP_LOG_BACKUP_COUNT", "1")

    configure_application_logging(force=True)
    logger = logging.getLogger("src.backend.web_search.test")
    logger.info(
        "request proxy=http://user:proxy-secret@127.0.0.1:7897 key=sk-example-secret-value"
    )

    for handler in logging.getLogger("src.backend").handlers:
        handler.flush()
    text = log_path.read_text(encoding="utf-8")

    assert "src.backend.web_search.test" in text
    assert "proxy-secret" not in text
    assert "sk-example-secret-value" not in text
    assert "INFO" in text


def test_application_logging_is_idempotent(tmp_path, monkeypatch):
    monkeypatch.setenv("APP_LOG_PATH", str(tmp_path / "application.log"))
    monkeypatch.setenv("APP_LOG_ENABLED", "true")

    configure_application_logging(force=True)
    configure_application_logging()

    assert len(logging.getLogger("src.backend").handlers) == 1


def test_application_log_marks_start_of_each_run(tmp_path, monkeypatch):
    monkeypatch.setenv("APP_LOG_PATH", str(tmp_path / "application.log"))
    monkeypatch.setenv("APP_LOG_ENABLED", "true")

    configure_application_logging(force=True)
    logging.getLogger("src.backend.web_search.test").info("first-run-message")
    configure_application_logging(force=True)
    logging.getLogger("src.backend.web_search.test").info("second-run-message")

    text = (tmp_path / "application.log").read_text(encoding="utf-8")
    assert text.count("APPLICATION_RUN_START") == 2
    assert text.index("APPLICATION_RUN_START") < text.index("first-run-message")
    assert text.rindex("APPLICATION_RUN_START") < text.index("second-run-message")


def test_application_logging_can_be_disabled(tmp_path, monkeypatch):
    monkeypatch.setenv("APP_LOG_PATH", str(tmp_path / "disabled.log"))
    monkeypatch.setenv("APP_LOG_ENABLED", "false")

    assert configure_application_logging(force=True) is None
    assert not (tmp_path / "disabled.log").exists()
    assert logging.getLogger("src.backend").handlers == []
