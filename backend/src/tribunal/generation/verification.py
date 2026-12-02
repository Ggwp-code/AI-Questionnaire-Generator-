"""Check an independent solver's arithmetic against the writer's answer."""

from __future__ import annotations

import ast
import json
import math
import operator
import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

from tribunal.generation.draft import (
    NUMERICAL_ANSWER_TYPES,
    Draft,
    DraftInvalid,
    parse_json_object,
    parse_number,
)
from tribunal.verifier.runner import RunResult

COMPUTATIONAL_TYPES = NUMERICAL_ANSWER_TYPES | {"trace", "computational_mcq"}

_OPERATIONS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}


def _calculate(expression: str) -> Fraction:
    if not isinstance(expression, str) or len(expression) > 256:
        raise ValueError
    expression = expression.strip()
    if not re.fullmatch(r"[0-9eE.+*/%() \t-]+", expression):
        raise ValueError
    tree = ast.parse(expression, mode="eval")
    nodes = list(ast.walk(tree))
    if len(nodes) > 64 or not any(isinstance(node, ast.BinOp) for node in nodes):
        raise ValueError

    def calculate(node: ast.expr) -> Fraction:
        if isinstance(node, ast.Constant):
            return parse_number(ast.get_source_segment(expression, node) or "")
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            operand = calculate(node.operand)
            return -operand if isinstance(node.op, ast.USub) else operand
        if not isinstance(node, ast.BinOp):
            raise ValueError
        left, right = calculate(node.left), calculate(node.right)
        if isinstance(node.op, ast.Pow):
            if right.denominator != 1 or abs(right) > 64:
                raise ValueError
            value = left ** int(right)
        else:
            operation = _OPERATIONS.get(type(node.op))
            if operation is None:
                raise ValueError
            value = operation(left, right)
        if max(value.numerator.bit_length(), value.denominator.bit_length()) > 1024:
            raise ValueError
        return Fraction(value)

    return calculate(tree.body)


def verify_solution(reply_text: str, draft: Draft, question_type: str, tolerance: float) -> tuple[str, str]:
    """Compare plain numeric values with relative tolerance against the solver's result."""
    if len(reply_text) > 8192:
        return "invalid", "Verifier reply exceeds the size limit."
    try:
        reply = parse_json_object(reply_text)
        if reply.keys() == {"unsupported"} and reply["unsupported"] is True:
            return "unsupported", "Verifier could not express the solution as bounded arithmetic."
        if "expression" not in reply or reply.keys() - {"expression", "option_index"}:
            raise ValueError
        is_mcq = question_type == "computational_mcq"
        if "option_index" in reply and (not is_mcq or type(reply["option_index"]) is not int):
            raise ValueError
        result = _calculate(reply["expression"])
        relative_tolerance = parse_number(str(tolerance))
        if relative_tolerance < 0:
            raise ValueError
        margin = abs(result) * relative_tolerance
    except (DraftInvalid, ValueError, SyntaxError, ArithmeticError, RecursionError):
        return "invalid", "Invalid verifier reply or arithmetic calculation."

    if question_type not in COMPUTATIONAL_TYPES:
        return "unsupported", "Question type does not support arithmetic verification."
    try:
        answer = parse_number(draft.answer)
    except ValueError:
        if question_type == "trace":
            return "unsupported", "Only a trace with a single numeric output can be verified."
        return "mismatch", "Expected a plain numeric answer."

    if is_mcq:
        try:
            options = [parse_number(option) for option in draft.options or []]
        except ValueError:
            return "mismatch", "Computational options must be plain numbers."
        matching = [i for i, option in enumerate(options) if abs(result - option) <= margin]
        if len(matching) != 1:
            return "mismatch", "The calculation must match exactly one option."
        index = matching[0]
        if answer != options[index]:
            return "mismatch", "The numeric answer differs from the correct option."
        if reply.get("option_index", index) != index:
            return "invalid", "Verifier option_index disagrees with its own calculation."
        if draft.correct_option != index:
            return "mismatch", "The selected option disagrees with the calculation."
    if abs(result - answer) > margin:
        return "mismatch", "The answer disagrees with the calculation."
    return "pass", "The independent calculation agrees with the answer."


class VerifierOutputInvalid(Exception):
    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(reason)


@dataclass(frozen=True)
class Verdict:
    status: Literal["pass", "mismatch", "unsupported"]
    detail: str
    per_part: list[str] | None = None


def _is_value(v: object) -> bool:
    return isinstance(v, (str, int, float)) and not isinstance(v, bool) and (not isinstance(v, float) or math.isfinite(v))


def _is_choice(v: object) -> bool:
    return (isinstance(v, dict) and set(v) == {"option_index", "answer"} and _is_value(v["answer"])
            and isinstance(v["option_index"], int) and not isinstance(v["option_index"], bool)
            and v["option_index"] >= 0)


def parse_verifier_output(result: RunResult) -> dict:
    if result.status != "ok":
        raise VerifierOutputInvalid(f"verifier run ended with status {result.status}")
    try:
        data = json.loads(result.last_line or "")
    except ValueError:
        raise VerifierOutputInvalid("last line is not JSON") from None
    if not isinstance(data, dict):
        raise VerifierOutputInvalid("last line is not a JSON object")
    keys = set(data)
    if keys == {"unsupported"} and data["unsupported"] is True:
        return data
    if keys == {"answer"} and _is_value(data["answer"]):
        return data
    if keys == {"option_index", "answer"} and _is_choice(data):
        return data
    parts = data.get("parts")
    if keys == {"parts"} and isinstance(parts, list) and all(_is_value(p) or _is_choice(p) for p in parts):
        return data
    raise VerifierOutputInvalid("last line does not match an accepted output shape")


def _text(value: object) -> str:
    return " ".join(str(value).split())


def _same(computed: object, proposed: str, tolerance: float) -> bool:
    a, b = _text(computed), _text(proposed)
    try:
        x, y = parse_number(a), parse_number(b)
    except ValueError:
        return a == b
    return abs(x - y) <= Fraction(tolerance) * max(abs(x), abs(y))


def _check(computed: object, answer: str, options: list[str] | None, correct: int | None,
           choice: bool, numerical: bool, tolerance: float) -> str | None:
    """Return a mismatch description, or None when the computed value agrees."""
    if choice:
        if not isinstance(computed, dict):
            return "verifier did not report an option"
        value = computed["answer"]
        hits = [i for i, o in enumerate(options or []) if _same(value, o, tolerance)]
        if len(hits) != 1:
            return f"computed value {_text(value)} matches {len(hits)} options, expected exactly 1"
        if hits[0] != correct:
            return f"computed value matches option {hits[0]} but the key is option {correct}"
        return None
    if isinstance(computed, dict):
        computed = computed["answer"]
    if numerical:
        try:
            parse_number(answer)
        except ValueError:
            return "proposed answer is not a plain number"
    if not _same(computed, answer, tolerance):
        return f"computed {_text(computed)} but the proposed answer is {_text(answer)}"
    return None


def compare(output: dict, draft: Draft, question_type: str, tolerance: float) -> Verdict:
    if output.get("unsupported"):
        return Verdict("unsupported", "verifier reported the question cannot be solved by a program")
    choice = question_type == "computational_mcq"
    numerical = question_type in NUMERICAL_ANSWER_TYPES
    if draft.parts:
        computed = output.get("parts")
        if not isinstance(computed, list) or len(computed) != len(draft.parts):
            return Verdict("mismatch", f"expected {len(draft.parts)} part results")
        problems = [
            _check(c, p.answer, p.options, p.correct_option, choice, numerical, tolerance)
            for c, p in zip(computed, draft.parts, strict=True)
        ]
        per_part = ["pass" if m is None else m for m in problems]
        bad = [f"part {p.label}: {m}" for p, m in zip(draft.parts, problems, strict=True) if m]
        return Verdict("mismatch" if bad else "pass", "; ".join(bad) or "all parts agree", per_part)
    if "answer" not in output:
        return Verdict("mismatch", "verifier output has no answer")
    m = _check(output, draft.answer, draft.options, draft.correct_option, choice, numerical, tolerance)
    return Verdict("mismatch", m) if m else Verdict("pass", "verifier agrees")
