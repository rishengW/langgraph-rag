"""Regression tests for .env-style file suffix and protected-name handling."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.backend.tools.env_file import read_env_file


@pytest.mark.parametrize("filename", [".env.example", "nested/config.ENV.EXAMPLE", "notes.env"])
def test_env_style_suffixes_are_readable(tmp_path: Path, filename: str) -> None:
    target = tmp_path / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("PUBLIC_FLAG=true\n", encoding="utf-8")

    result = read_env_file(filename, root=tmp_path, max_bytes=1_000)

    assert "PUBLIC_FLAG=true" in result
    assert "Could not read" not in result


@pytest.mark.parametrize("filename", [".env", ".env.local"])
def test_exact_sensitive_dotenv_names_remain_protected(tmp_path: Path, filename: str) -> None:
    (tmp_path / filename).write_text("SYNTHETIC_SECRET=do-not-read\n", encoding="utf-8")

    result = read_env_file(filename, root=tmp_path, max_bytes=1_000)

    assert "protected file" in result
    assert "do-not-read" not in result


def test_non_env_suffix_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("PUBLIC_FLAG=true\n", encoding="utf-8")

    result = read_env_file("notes.txt", root=tmp_path, max_bytes=1_000)

    assert "unsupported file type" in result
