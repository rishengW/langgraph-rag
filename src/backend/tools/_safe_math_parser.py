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
from typing import Any

MAX_EXPRESSION_CHARS = 500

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

    def _walk(node: ast.AST) -> Any:
        if isinstance(node, ast.Constant):
            value = node.value
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise MathExpressionError(
                    f"unsupported literal {value!r}; only numbers are allowed"
                )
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
            left = _walk(node.left)
            right = _walk(node.right)
            return _BINOPS[type(node.op)](left, right)

        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARYOPS:
            return _UNARYOPS[type(node.op)](_walk(node.operand))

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
            return fn(*[_walk(arg) for arg in node.args])

        raise MathExpressionError(
            f"syntax element {type(node).__name__} is not allowed in math expressions"
        )

    return _walk(tree.body)


__all__ = [
    "MAX_EXPRESSION_CHARS",
    "MathExpressionError",
    "parse_math_expression",
]
