"""Safe AST-based arithmetic evaluator (never uses eval or exec)."""

from __future__ import annotations

import ast
import operator
from typing import Any

_BIN_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        if isinstance(node.value, bool):
            raise ValueError("Booleans are not allowed in calculator expressions.")
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent magnitude capped at 100 for safety.")
        return float(_BIN_OPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return float(_UNARY_OPS[type(node.op)](_eval_node(node.operand)))
    raise ValueError(f"Unsupported expression element: {type(node).__name__}")


def run_calculator(expression: str) -> dict[str, Any]:
    """Safely evaluate an arithmetic expression and return structured output."""
    cleaned = expression.strip()
    if not cleaned or len(cleaned) > 160:
        return {"tool": "calculator", "ok": False, "error": "Empty or overly long expression."}
    try:
        tree = ast.parse(cleaned, mode="eval")
        value = _eval_node(tree)
        formatted = int(value) if value.is_integer() else round(value, 6)
        return {
            "tool": "calculator",
            "ok": True,
            "expression": cleaned,
            "result": formatted,
        }
    except Exception as exc:
        return {"tool": "calculator", "ok": False, "expression": cleaned, "error": str(exc)}
