"""Parse model replies into drafts and reviews, and check drafts against a slot."""

from __future__ import annotations

import json
import re
from fractions import Fraction
from typing import Literal

from pydantic import BaseModel, ValidationError, model_validator

from tribunal.errors import ValidationFailed
from tribunal.textpolicy import TextPolicy


class RubricItem(BaseModel):
    criterion: str
    marks: float


class DraftPart(BaseModel, extra="ignore"):
    label: str
    question: str
    answer: str
    rubric: list[RubricItem] = []
    citations: list[str] = []
    options: list[str] | None = None
    correct_option: int | None = None


class Draft(BaseModel, extra="ignore"):
    question: str
    answer: str
    parts: list[DraftPart] | None = None
    rubric: list[RubricItem] = []
    citations: list[str] = []
    options: list[str] | None = None
    correct_option: int | None = None


# What review may tell code gen about a faulty verifier: a category, never free text (it has seen the answer).
CODEGEN_FAULTS = {
    "crashed": "the program crashed before printing its result",
    "timed_out": "the program did not finish within the time limit",
    "output_too_large": "the program printed more output than allowed",
    "output_wrong_shape": "the last line the program printed was not the required JSON object",
    "solved_a_different_question": "the program solved a different question from the one asked",
    "misread_a_given_value": "the program misread a value given in the question",
    "wrong_method": "the program used a method that does not answer this question",
    "precision_or_rounding": "the program's precision or rounding does not suit the question",
    "unsuitable_checks": "the chosen checks do not suit this question",
    "other": "the reply is at fault in another way",
}


class Review(BaseModel, extra="ignore"):
    verdict: Literal["pass", "revise_question", "fix_verifier", "faculty_review"]
    reasons: list[str] = []
    codegen_fault: str | None = None  # required with fix_verifier; the only thing code gen hears of the review

    @model_validator(mode="after")
    def _fault_category(self) -> Review:
        if self.verdict == "fix_verifier":
            if self.codegen_fault is None:
                raise ValueError("codegen_fault is required when verdict is fix_verifier")
            if self.codegen_fault not in CODEGEN_FAULTS:
                self.codegen_fault = "other"
        return self


class DraftInvalid(ValidationFailed):
    code = "draft_invalid"

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("Draft is invalid: " + "; ".join(problems), details=problems)


_FENCE = re.compile(r"^```[\w-]*[ \t]*\n?(.*?)\n?```$", re.DOTALL)
_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE]([+-]?[0-9]+))?")
NUMERICAL_ANSWER_TYPES = frozenset({"numerical", "numeric", "calculation"})


def parse_number(text: str) -> Fraction:
    """Parse a plain decimal or scientific notation within the verification limits."""
    if len(text) > 80:
        raise ValueError
    text = text.strip()
    match = _NUMBER.fullmatch(text)
    if not match or abs(int(match.group(1) or 0)) > 100:
        raise ValueError
    return Fraction(text)


def parse_json_object(text: str) -> dict:
    text = text.strip()
    m = _FENCE.match(text)
    if m:
        text = m.group(1).strip()
    try:
        data = json.loads(text)
    except (ValueError, RecursionError):
        raise DraftInvalid(["model output is not valid JSON"]) from None
    if not isinstance(data, dict):
        raise DraftInvalid(["model output is not a JSON object"])
    return data


def clean_reply(text: str, policy: TextPolicy) -> dict:
    """A model reply as a cleaned JSON object; nesting too deep to walk counts as invalid JSON."""
    try:
        data, _ = policy.clean_value(parse_json_object(text))
    except RecursionError:
        raise DraftInvalid(["model output is not valid JSON"]) from None
    return data


def _parse[T: BaseModel](text: str, policy: TextPolicy, model: type[T]) -> T:
    data = clean_reply(text, policy)
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        raise DraftInvalid(
            [f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()]
        ) from None


def parse_draft(text: str, policy: TextPolicy) -> Draft:
    return _parse(text, policy, Draft)


def parse_review(text: str, policy: TextPolicy) -> Review:
    return _parse(text, policy, Review)


def check_draft(
    draft: Draft,
    *,
    marks: int,
    question_type: str,
    passage_ids: set[str],
    placeholder_patterns: list[str],
    mcq_option_count: int,
    parts: list[int] | None = None,
) -> list[str]:
    from tribunal.generation.checks import SlotContext, mandatory_problems  # checks imports this module

    ctx = SlotContext(marks=marks, question_type=question_type, passage_ids=passage_ids, parts=parts,
                      mcq_option_count=mcq_option_count, placeholder_patterns=placeholder_patterns)
    return mandatory_problems(draft, ctx)
