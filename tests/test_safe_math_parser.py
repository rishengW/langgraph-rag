"""Whitelist math parser: normal expressions work, code execution payloads die."""

from __future__ import annotations

import pytest

from src.backend.tools._safe_math_parser import (
    MAX_EXPRESSION_CHARS,
    MathExpressionError,
    parse_math_expression,
)
from src.backend.tools.math_tool import solve_math


def test_parses_numbers_and_operators() -> None:
    import sympy

    assert parse_math_expression("2 + 3 * 4") == sympy.Integer(14)
    assert parse_math_expression("2**10") == sympy.Integer(1024)
    assert parse_math_expression("7 // 2") == sympy.Rational(3, 1)
    assert parse_math_expression("7 % 2") == sympy.Integer(1)
    assert parse_math_expression("-5 + +3") == sympy.Integer(-2)
    assert parse_math_expression("1/2") == sympy.Rational(1, 2)


def test_parses_variable_constants_and_free_symbols() -> None:
    import sympy

    x = sympy.Symbol("x")
    assert parse_math_expression("x", variable="x") == x
    assert parse_math_expression("y", variable="x") == sympy.Symbol("y")
    assert parse_math_expression("pi") == sympy.pi
    assert parse_math_expression("E") == sympy.E
    assert parse_math_expression("e") == sympy.E
    assert parse_math_expression("oo") == sympy.oo
    # 'e' as the declared variable wins over Euler's number.
    assert parse_math_expression("e", variable="e") == sympy.Symbol("e")


def test_parses_whitelisted_functions() -> None:
    import sympy

    x = sympy.Symbol("x")
    assert parse_math_expression("sin(x) + cos(x)", variable="x") == sympy.sin(x) + sympy.cos(x)
    assert parse_math_expression("sqrt(4)") == sympy.Integer(2)
    assert parse_math_expression("ln(E)") == sympy.Integer(1)
    assert parse_math_expression("log(8, 2)") == sympy.Integer(3)
    assert parse_math_expression("Abs(-3)") == sympy.Integer(3)
    assert parse_math_expression("factorial(5)") == sympy.Integer(120)


@pytest.mark.parametrize(
    "payload",
    [
        "__import__('os').system('echo pwned')",
        "__import__('builtins').print('pwned')",
        "().__class__.__mro__",
        "x.__class__",
        "x.__class__.__mro__[1].__subclasses__()",
        "(lambda: 1)()",
        "[x for x in [1]]",
        "{'a': 1}",
        "'string'",
        "f'{x}'",
        "x[0]",
        "x.real",
        "sin.__globals__",
        "open('/etc/passwd')",
        "True",
        "None",
        "_x",
        "_private(1)",
        "sin(x=1)",
        "divmod(7, 2)",
        "sum([1, 2])",
    ],
)
def test_rejects_code_execution_payloads(payload: str) -> None:
    with pytest.raises(MathExpressionError):
        parse_math_expression(payload, variable="x")


def test_rejects_overlong_expression() -> None:
    with pytest.raises(MathExpressionError, match="too long"):
        parse_math_expression("1" + "+1" * MAX_EXPRESSION_CHARS)


def test_solve_math_payload_has_no_side_effects(tmp_path, monkeypatch) -> None:
    """End-to-end: an RCE payload through the tool returns an error, not a shell."""

    monkeypatch.chdir(tmp_path)
    sentinel = tmp_path / "pwned.txt"
    payload = f"__import__('pathlib').Path({str(sentinel)!r}).write_text('x')"

    result = solve_math(operation="evaluate", expression=payload)

    assert result.startswith("Math evaluation failed")
    assert not sentinel.exists()


def test_solve_math_still_computes() -> None:
    assert "2*x + 3" in solve_math(
        operation="derivative", expression="x**2 + 3*x", variable="x"
    )
    assert "x = -2, 2" in solve_math(operation="solve", expression="x**2 - 4", variable="x")
    assert "x = -2, 2" in solve_math(operation="solve", expression="x**2 = 4", variable="x")
