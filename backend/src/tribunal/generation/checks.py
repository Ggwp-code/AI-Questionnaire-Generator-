"""Named structural checks on a draft: mandatory ones always run, selectable ones are chosen by code gen."""

from __future__ import annotations

import re
import statistics
from collections.abc import Callable
from dataclasses import dataclass, field

from tribunal.generation.draft import NUMERICAL_ANSWER_TYPES, Draft, parse_number

CHOICE_TYPES = frozenset({"mcq", "computational_mcq"})
MAX_LABEL_CHARS = 10


@dataclass
class SlotContext:
    marks: int
    question_type: str
    passage_ids: set[str]
    mcq_option_count: int
    placeholder_patterns: list[str]
    parts: list[int] | None = None
    min_words_per_mark: float = 0
    max_words_per_mark: float = float("inf")


@dataclass
class CheckReport:
    passed: bool
    problems: list[str]
    ran: list[str] = field(default_factory=list)
    ignored: list[str] = field(default_factory=list)


Check = Callable[[Draft, SlotContext], list[str]]


@dataclass
class _Unit:
    """The draft itself, or one part of it."""

    prefix: str  # "" or "part a "
    marks: float
    question: str
    answer: str
    rubric: list
    citations: list[str]
    options: list[str] | None
    correct_option: int | None

    @property
    def tag(self) -> str:
        return self.prefix.strip() + ": " if self.prefix else ""


def _units(d: Draft, ctx: SlotContext) -> list[_Unit]:
    if ctx.parts:
        return [_Unit(f"part {p.label} ", m, p.question, p.answer, p.rubric, p.citations, p.options, p.correct_option)
                for p, m in zip(d.parts or [], ctx.parts, strict=False)]
    return [_Unit("", ctx.marks, d.question, d.answer, d.rubric, d.citations, d.options, d.correct_option)]


def _norm(text: str) -> str:
    return " ".join(text.split()).casefold()


# Each mandatory check yields (position, message): -1 for the shared stem, then the unit index, then _TAIL.
# check_draft sorts on the position so messages keep their historical order (unit by unit).
_TAIL = 10**6
_Found = list[tuple[int, str]]


def _marks_match(d: Draft, ctx: SlotContext) -> _Found:
    found = []
    for i, u in enumerate(_units(d, ctx)):
        total = sum(r.marks for r in u.rubric)
        if ctx.parts:
            if abs(total - u.marks) > 1e-6:
                found.append((i, f"{u.prefix}rubric totals {total:g}, expected {u.marks}"))
        elif not u.rubric:
            found.append((i, "rubric is empty"))
        elif abs(total - u.marks) > 1e-6:
            found.append((i, f"rubric marks total {total:g} but the slot is worth {u.marks}"))
    return found


def _parts_complete(d: Draft, ctx: SlotContext) -> _Found:
    found = []
    if not d.question.strip():
        found.append((-1, "question is blank"))
    got = d.parts or []
    if len(got) != len(ctx.parts or []):  # a slot without parts takes none: _units would not check them
        found.append((-1, f"expected {len(ctx.parts or [])} parts, got {len(got)}"))
    seen: set[str] = set()
    for i, p in enumerate(got, 1):
        label = p.label.strip()
        if not label:
            found.append((-1, f"part {i} label is blank"))
        elif len(label) > MAX_LABEL_CHARS:
            found.append((-1, f"part {i} label is longer than {MAX_LABEL_CHARS} characters"))
        elif label.casefold() in seen:
            found.append((-1, f"part label {label} is repeated"))
        seen.add(label.casefold())
    for i, u in enumerate(_units(d, ctx)):
        if not u.answer.strip():
            found.append((i, f"{u.prefix}answer is blank"))
        elif ctx.question_type in NUMERICAL_ANSWER_TYPES:
            try:
                parse_number(u.answer)
            except ValueError:
                found.append((i, f"{u.prefix}answer must be a plain number"))
    return found


def _citations_in_evidence(d: Draft, ctx: SlotContext) -> _Found:
    # with parts the stem's own citations are optional but must be evidence too
    found = [(-1, f"citation '{c}' is not one of the supplied passages")
             for c in (d.citations if ctx.parts else []) if c not in ctx.passage_ids]
    for i, u in enumerate(_units(d, ctx)):
        if not u.citations:
            found.append((i, u.tag + "no citations"))
        found += [(i, f"{u.tag}citation '{c}' is not one of the supplied passages")
                  for c in u.citations if c not in ctx.passage_ids]
    return found


def _no_placeholders(d: Draft, ctx: SlotContext) -> _Found:
    found = []
    for i, u in enumerate(_units(d, ctx)):
        for p in ctx.placeholder_patterns:
            # without parts the unit's question is the draft's question
            if re.search(p, u.question):
                found.append((i, f"{u.prefix}question matches placeholder pattern '{p}'"))
            if re.search(p, u.answer):
                found.append((i, f"{u.prefix}answer matches placeholder pattern '{p}'"))
    if ctx.parts:
        found += [(_TAIL, f"question matches placeholder pattern '{p}'")
                  for p in ctx.placeholder_patterns if re.search(p, d.question)]
    return found


def _options(u: _Unit) -> list[str]:
    return [" ".join(o.split()) for o in u.options or []]


def _mcq_option_count(d: Draft, ctx: SlotContext) -> _Found:
    if ctx.question_type not in CHOICE_TYPES:
        return []
    found = []
    for i, u in enumerate(_units(d, ctx)):
        options, k = _options(u), len(_options(u))
        msgs = []
        if k != ctx.mcq_option_count:
            msgs.append(f"expected {ctx.mcq_option_count} options, got {k}")
        computed = ctx.question_type == "computational_mcq"
        nonblank = all(options)
        # computed options are verifier values, compared case sensitively (printed output, regex results)
        distinct = len({o if computed else o.casefold() for o in options}) == k
        if not nonblank:
            msgs.append("options must be nonblank")
        if not distinct:
            msgs.append("options must be distinct")
        if computed and nonblank and distinct:
            try:
                values = {parse_number(o) for o in options}
            except ValueError:
                values = None  # string results: the text distinctness above is the rule
            if values is not None and len(values) != k:
                msgs.append("computational option values must be distinct")
        found += [(i, u.tag + m) for m in msgs]
    return found


def _mcq_single_key(d: Draft, ctx: SlotContext) -> _Found:
    if ctx.question_type not in CHOICE_TYPES:
        return []
    found = []
    for i, u in enumerate(_units(d, ctx)):
        options, c = _options(u), u.correct_option
        if c is None or not 0 <= c < len(options):
            found.append((i, u.tag + "correct_option is missing or out of range"))
        elif " ".join(u.answer.split()) != options[c]:
            found.append((i, u.tag + "answer must match the selected option text"))
    return found


_ORDERED: dict[str, Callable[[Draft, SlotContext], _Found]] = {
    "marks_match": _marks_match,
    "parts_complete": _parts_complete,
    "citations_in_evidence": _citations_in_evidence,
    "no_placeholders": _no_placeholders,
    "mcq_option_count": _mcq_option_count,
    "mcq_single_key": _mcq_single_key,
}
# unit-by-unit order the original check_draft produced
_LEGACY_ORDER = ["parts_complete", "marks_match", "citations_in_evidence", "no_placeholders", "mcq_option_count",
                 "mcq_single_key"]


def mandatory_problems(draft: Draft, ctx: SlotContext) -> list[str]:
    found = [f for n in _LEGACY_ORDER for f in _ORDERED[n](draft, ctx)]
    return [m for _, m in sorted(found, key=lambda f: f[0])]


def _plain(fn: Callable[[Draft, SlotContext], _Found]) -> Check:
    return lambda d, ctx: [m for _, m in fn(d, ctx)]


def answer_not_in_question(d: Draft, ctx: SlotContext) -> list[str]:
    """No answer may appear, as whole tokens, anywhere a student reads: the stem, every part question and the
    options (except for choice types, whose keyed option is an option by design)."""
    shown = [d.question, *(t for p in d.parts or [] for t in (p.label, p.question))]
    if ctx.question_type not in CHOICE_TYPES:
        shown += [o for u in [d, *(d.parts or [])] for o in u.options or []]
    text = _norm(" ".join(shown))
    # shortcut: answers under 4 characters are skipped, they cannot be told apart from given values ("median of
    # 1, 3, 5" is 3); the reviewer prompt asks review to reject a question that states its own answer
    return [f"{u.prefix}answer is contained in the question" for u in _units(d, ctx)
            if len(_norm(u.answer)) >= 4 and re.search(rf"(?<!\w){re.escape(_norm(u.answer))}(?!\w)", text)]


def answer_length_fits_marks(d: Draft, ctx: SlotContext) -> list[str]:
    problems = []
    for u in _units(d, ctx):
        words = len(u.answer.split())
        per = words / u.marks if u.marks else 0
        if per < ctx.min_words_per_mark:
            problems.append(f"{u.prefix}answer has {words} words for {u.marks} marks, "
                            f"below the minimum of {ctx.min_words_per_mark:g} per mark")
        elif per > ctx.max_words_per_mark:
            problems.append(f"{u.prefix}answer has {words} words for {u.marks} marks, "
                            f"above the maximum of {ctx.max_words_per_mark:g} per mark")
    return problems


def rubric_items_distinct(d: Draft, ctx: SlotContext) -> list[str]:
    problems = []
    for u in _units(d, ctx):
        items = [_norm(r.criterion) for r in u.rubric]
        if len(set(items)) != len(items):
            problems.append(f"{u.prefix}rubric items are not distinct")
    return problems


def options_plausible_length(d: Draft, ctx: SlotContext) -> list[str]:
    # shortcut: a fixed 3x spread of option length stands in for plausibility; tune if it flags good items
    problems = []
    for u in _units(d, ctx):
        lengths = [len(o) for o in _options(u) if o]
        if lengths and max(lengths) > 3 * max(statistics.median(lengths), 1):
            problems.append(f"{u.tag}option lengths differ too much to be plausible alternatives")
    return problems


MANDATORY: dict[str, Check] = {n: _plain(f) for n, f in _ORDERED.items()}
SELECTABLE: dict[str, Check] = {
    "answer_not_in_question": answer_not_in_question,
    "answer_length_fits_marks": answer_length_fits_marks,
    "rubric_items_distinct": rubric_items_distinct,
    "options_plausible_length": options_plausible_length,
}
CHECKS: dict[str, Check] = {**MANDATORY, **SELECTABLE}


def run_checks(draft: Draft, ctx: SlotContext, selected: list[str]) -> CheckReport:
    names = list(MANDATORY) + [n for n in dict.fromkeys(selected) if n in SELECTABLE]
    problems = [p for n in names for p in CHECKS[n](draft, ctx)]
    ignored = [n for n in dict.fromkeys(selected) if n not in CHECKS]
    return CheckReport(not problems, problems, names, ignored)
