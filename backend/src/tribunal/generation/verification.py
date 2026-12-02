"""Check a verifier program's output against the writer's proposed answer."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

from tribunal.generation.draft import NUMERICAL_ANSWER_TYPES, Draft, parse_number
from tribunal.verifier.runner import RunResult

COMPUTATIONAL_TYPES = NUMERICAL_ANSWER_TYPES | {"trace", "computational_mcq"}
CLIP_CHARS = 500


def clip(text: str) -> str:
    """Bound program output (up to the verifier's output limit) wherever it reaches a prompt or a record."""
    return text if len(text) <= CLIP_CHARS else f"{text[:CLIP_CHARS]}... ({len(text) - CLIP_CHARS} more characters)"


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
    except (ValueError, RecursionError):  # deep nesting that fits the output limit still overflows the decoder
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
            return f"computed value {clip(_text(value))} matches {len(hits)} options, expected exactly 1"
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
        return f"computed {clip(_text(computed))} but the proposed answer is {clip(_text(answer))}"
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
