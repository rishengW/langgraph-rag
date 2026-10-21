"""Linear algebra tool: string matrix entries are strict numeric literals now."""

from __future__ import annotations

import pytest

from src.config import Settings
from src.backend.tools.linalg_tool import build_linalg_tool


def _tool():
    return build_linalg_tool(Settings(dashscope_api_key="test-key"))


@pytest.mark.parametrize(
    "entry",
    ["3", "-2", "2.5", "-1.5", "1/2", "-3/4", "1e3", "2.5e-2"],
)
def test_numeric_string_entries_accepted(entry: str) -> None:
    result = _tool().invoke({"operation": "determinant", "matrix": f"[[{entry!r}]]"})
    assert "Linear algebra failed" not in result


@pytest.mark.parametrize(
    "entry",
    [
        "__import__('os').system('echo pwned')",
        "x + 1",
        "sqrt(2)",
        "pi",
        "1; import os",
        "[1]",
        "sympy.Symbol('x')",
        "",
    ],
)
def test_non_literal_string_entries_rejected(entry: str) -> None:
    result = _tool().invoke({"operation": "determinant", "matrix": f"[[{entry!r}]]"})
    assert "Linear algebra failed" in result


def test_payload_has_no_side_effects(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    sentinel = tmp_path / "pwned.txt"
    payload = f"__import__('pathlib').Path(r'{sentinel}').write_text('x')"

    result = _tool().invoke(
        {"operation": "determinant", "matrix": f"[['{payload}']]"}
    )

    assert "Linear algebra failed" in result
    assert not sentinel.exists()


def test_plain_matrices_still_work() -> None:
    result = _tool().invoke({"operation": "determinant", "matrix": "[[1, 2], [3, 4]]"})
    assert "-2" in result
