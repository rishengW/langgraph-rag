"""Whitelist-based safe parser for the symbolic math tool.

The previous implementation used ``sympy.parsing.sympy_parser.parse_expr``,
which tokenizes and *evaluates* Python — hostile input escapes into arbitrary
code execution even with the "safe" transformation presets. This module
instead walks the Python AST by hand and only constructs SymPy objects from a
closed set of node types, so no user-controlled code path ever reaches eval.

Allowed syntax:

* numbers: ``3``, ``2.5``, ``1e-3``
* the declared variable, plus other bare names as free symbols
* constants: ``pi``, ``E``, ``e``, ``I``, ``oo``, ``inf``
* binary ``+ - * / ** // %`` and unary ``+ -``
* whitelisted function calls with positional arguments only

Everything else (attribute access, subscripts, lambdas, comprehensions,
strings, comparisons, keyword arguments, dunder names, ...) is rejected.
"""

from __future__ import annotations

import ast
import operator
from math import isfinite
from typing import Any

MAX_EXPRESSION_CHARS = 500
MAX_AST_NODES = 128
MAX_AST_DEPTH = 32
MAX_INTEGER_DIGITS = 256
MAX_POWER_EXPONENT = 1024
MAX_FACTORIAL_ARGUMENT = 1000
MAX_BINOMIAL_ARGUMENT = 10_000

# name -> sympy attribute; "ln"/"ceil" are aliases kept for user convenience.
_FUNCTION_NAMES = {
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "cot": "cot",
    "sec": "sec",
    "csc": "csc",
    "asin": "asin",
    "acos": "acos",
    "atan": "atan",
    "atan2": "atan2",
    "acot": "acot",
    "asec": "asec",
    "acsc": "acsc",
    "sinh": "sinh",
    "cosh": "cosh",
    "tanh": "tanh",
    "coth": "coth",
    "sech": "sech",
    "csch": "csch",
    "asinh": "asinh",
    "acosh": "acosh",
    "atanh": "atanh",
    "exp": "exp",
    "log": "log",
    "ln": "log",
    "sqrt": "sqrt",
    "root": "root",
    "Abs": "Abs",
    "sign": "sign",
    "floor": "floor",
    "ceil": "ceiling",
    "ceiling": "ceiling",
    "factorial": "factorial",
    "binomial": "binomial",
    "gamma": "gamma",
    "Min": "Min",
    "Max": "Max",
}

_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}

_UNARYOPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


class MathExpressionError(ValueError):
    """The expression uses syntax outside the safe whitelist."""


def parse_math_expression(text: str, *, variable: str = "x") -> Any:
    """Parse *text* into a SymPy expression without evaluating Python code.

    Raises MathExpressionError for anything outside the whitelist and
    ImportError if SymPy is unavailable (handled by the caller).
    """

    stripped = (text or "").strip()
    if not stripped:
        raise MathExpressionError("empty expression")
    if len(stripped) > MAX_EXPRESSION_CHARS:
        raise MathExpressionError(
            f"expression too long ({len(stripped)} chars, max {MAX_EXPRESSION_CHARS})"
        )

    import sympy  # lazy: callers surface a friendly message when missing

    try:
        tree = ast.parse(stripped, mode="eval")
    except SyntaxError as exc:
        raise MathExpressionError(f"could not parse expression: {exc}") from exc

    constants = {
        "pi": sympy.pi,
        "E": sympy.E,
        "I": sympy.I,
        "oo": sympy.oo,
        "inf": sympy.oo,
        "e": sympy.E,
    }
    functions = {name: getattr(sympy, attr) for name, attr in _FUNCTION_NAMES.items()}
    var_name = variable.strip() or "x"
    if len(var_name) > 64:
        raise MathExpressionError("variable name is too long")
    node_count = 0

    def _walk(node: ast.AST, depth: int = 0) -> Any:
        nonlocal node_count
        node_count += 1
        if node_count > MAX_AST_NODES:
            raise MathExpressionError(f"expression has more than {MAX_AST_NODES} nodes")
        if depth > MAX_AST_DEPTH:
            raise MathExpressionError(f"expression nesting exceeds {MAX_AST_DEPTH} levels")

        if isinstance(node, ast.Constant):
            value = node.value
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise MathExpressionError(
                    f"unsupported literal {value!r}; only numbers are allowed"
                )
            if isinstance(value, int) and len(str(abs(value))) > MAX_INTEGER_DIGITS:
                raise MathExpressionError(
                    f"integer literals are limited to {MAX_INTEGER_DIGITS} digits"
                )
            if isinstance(value, float) and not isfinite(value):
                raise MathExpressionError("non-finite float literals are not allowed")
            return sympy.Integer(value) if isinstance(value, int) else sympy.Float(value)

        if isinstance(node, ast.Name):
            name = node.id
            if name.startswith("_"):
                raise MathExpressionError(f"name {name!r} is not allowed")
            if name == var_name:
                return sympy.Symbol(var_name)
            constant = constants.get(name)
            if constant is not None:
                return constant
            # Bare names cannot execute anything; keep them as free symbols
            # (e.g. "a*x + b" for simplify).
            return sympy.Symbol(name)

        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            left = _walk(node.left, depth + 1)
            right = _walk(node.right, depth + 1)
            if isinstance(node.op, ast.Pow) and getattr(right, "is_Integer", False):
                if abs(int(right)) > MAX_POWER_EXPONENT:
                    raise MathExpressionError(
                        f"integer exponents are limited to +/-{MAX_POWER_EXPONENT}"
                    )
            return _BINOPS[type(node.op)](left, right)

        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARYOPS:
            return _UNARYOPS[type(node.op)](_walk(node.operand, depth + 1))

        if isinstance(node, ast.Call):
            if node.keywords:
                raise MathExpressionError("keyword arguments are not allowed")
            if not isinstance(node.func, ast.Name):
                raise MathExpressionError("only direct function calls are allowed")
            fname = node.func.id
            if fname.startswith("_"):
                raise MathExpressionError(f"function {fname!r} is not allowed")
            fn = functions.get(fname)
            if fn is None:
                raise MathExpressionError(
                    f"function {fname!r} is not allowed; supported: {sorted(_FUNCTION_NAMES)}"
                )
            args = [_walk(arg, depth + 1) for arg in node.args]
            _validate_function_arguments(fname, args)
            return fn(*args)

        raise MathExpressionError(
            f"syntax element {type(node).__name__} is not allowed in math expressions"
        )

    return _walk(tree.body)


def _validate_function_arguments(name: str, args: list[Any]) -> None:
    """Bound eager special-function evaluation before calling into SymPy."""

    if name in {"factorial", "gamma"} and args:
        value = args[0]
        if getattr(value, "is_Integer", False) and abs(int(value)) > MAX_FACTORIAL_ARGUMENT:
            raise MathExpressionError(
                f"{name} integer arguments are limited to +/-{MAX_FACTORIAL_ARGUMENT}"
            )
    if name == "binomial":
        for value in args:
            if getattr(value, "is_Integer", False) and abs(int(value)) > MAX_BINOMIAL_ARGUMENT:
                raise MathExpressionError(
                    f"binomial integer arguments are limited to +/-{MAX_BINOMIAL_ARGUMENT}"
                )
    if name == "root" and len(args) > 1:
        degree = args[1]
        if getattr(degree, "is_Integer", False) and abs(int(degree)) > MAX_POWER_EXPONENT:
            raise MathExpressionError(f"root degree is limited to +/-{MAX_POWER_EXPONENT}")


__all__ = [
    "MAX_AST_DEPTH",
    "MAX_AST_NODES",
    "MAX_BINOMIAL_ARGUMENT",
    "MAX_EXPRESSION_CHARS",
    "MAX_FACTORIAL_ARGUMENT",
    "MAX_INTEGER_DIGITS",
    "MAX_POWER_EXPONENT",
    "MathExpressionError",
    "parse_math_expression",
]
