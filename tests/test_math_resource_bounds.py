from __future__ import annotations

import pytest

from src.backend.tools._safe_math_parser import MathExpressionError, parse_math_expression
from src.backend.tools.linalg_tool import linear_algebra
from src.backend.tools.number_theory_tool import number_theory


@pytest.mark.parametrize(
    "expression",
    [
        "9**9**9",
        "2**(1000*1000)",
        "factorial(1000000)",
        "gamma(1000000)",
        "binomial(1000000, 1)",
        "root(2, 1000000)",
    ],
)
def test_expensive_math_is_rejected_before_evaluation(expression: str) -> None:
    with pytest.raises(MathExpressionError):
        parse_math_expression(expression)


def test_integer_literals_and_expression_depth_are_bounded() -> None:
    with pytest.raises(MathExpressionError, match="digits"):
        parse_math_expression("1" * 257)
    with pytest.raises(MathExpressionError, match="nesting"):
        parse_math_expression("1" + "+1" * 40)


def test_matrix_shape_and_numeric_exponent_are_bounded() -> None:
    oversized = "[[" + ",".join("1" for _ in range(21)) + "]]"
    result = linear_algebra(operation="transpose", matrix=oversized)
    assert "more than 20 columns" in result

    result = linear_algebra(operation="determinant", matrix="[['1e999999']]")
    assert "numeric exponents are limited" in result


def test_expensive_matrix_operations_have_a_stricter_cap() -> None:
    row = "[" + ",".join("1" for _ in range(9)) + "]"
    matrix = "[" + ",".join(row for _ in range(9)) + "]"
    result = linear_algebra(operation="eigenvalues", matrix=matrix)
    assert "limited to matrices of at most 8x8" in result


def test_number_theory_integer_bits_are_bounded() -> None:
    huge = 1 << 600
    assert "512 bits" in number_theory(operation="is_prime", number=huge)
    assert "512 bits" in number_theory(operation="gcd", number=2, second_number=huge)
    assert "256-bit" in number_theory(operation="factorize", number=1 << 300)
