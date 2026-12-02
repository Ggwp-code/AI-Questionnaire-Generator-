import pytest

from tribunal.generation.draft import (
    Draft,
    DraftInvalid,
    DraftPart,
    Review,
    RubricItem,
    check_draft,
    parse_draft,
    parse_json_object,
    parse_review,
)


def _check(d, **kw):
    args = dict(marks=2, question_type="short_answer", passage_ids={"p1"}, placeholder_patterns=[], mcq_option_count=4)
    return check_draft(d, **{**args, **kw})


def test_fenced_json_parsed(policy):
    assert parse_draft('```json\n{"question": "Q?", "answer": "A"}\n```', policy).question == "Q?"
    assert parse_json_object('```\n{"a": 1}\n```') == {"a": 1}


def test_not_json(policy):
    with pytest.raises(DraftInvalid) as e:
        parse_draft("nope", policy)
    assert e.value.problems == ["model output is not valid JSON"]
    with pytest.raises(DraftInvalid) as e:
        parse_json_object("[1]")
    assert e.value.problems == ["model output is not a JSON object"]
    with pytest.raises(DraftInvalid) as e:
        parse_json_object("[" * 65000)  # nesting past the recursion limit is not JSON either
    assert e.value.problems == ["model output is not valid JSON"]


def test_wrong_types(policy):
    with pytest.raises(DraftInvalid) as e:
        parse_draft('{"question": 5, "answer": "a", "rubric": "x"}', policy)
    assert any(p.startswith("rubric") for p in e.value.problems)


def test_emoji_removed_before_validation(policy):
    d = parse_draft('{"question": "Why \U0001F333 E = −Σ p?", "answer": "a"}', policy)
    assert d.question == "Why E = −Σ p?"


def test_good_draft_has_no_problems():
    d = Draft(question="Q", answer="A", rubric=[RubricItem(criterion="x", marks=2)], citations=["p1"])
    assert _check(d) == []


def test_problem_strings():
    d = Draft(question=" ", answer="", citations=["zz"])
    assert _check(d) == [
        "question is blank",
        "answer is blank",
        "rubric is empty",
        "citation 'zz' is not one of the supplied passages",
    ]
    assert "no citations" in _check(Draft(question="Q", answer="A"))


def test_rubric_total():
    d = Draft(question="Q", answer="A", rubric=[RubricItem(criterion="x", marks=1.5)], citations=["p1"])
    assert _check(d) == ["rubric marks total 1.5 but the slot is worth 2"]


def test_placeholder_and_mcq():
    d = Draft(question="TODO", answer="TODO", rubric=[RubricItem(criterion="x", marks=2)], citations=["p1"],
              options=["a", "b"], correct_option=2)
    assert _check(d, placeholder_patterns=["TODO"], question_type="mcq") == [
        "question matches placeholder pattern 'TODO'",
        "answer matches placeholder pattern 'TODO'",
        "expected 4 options, got 2",
        "correct_option is missing or out of range",
    ]


def test_review_parse(policy):
    for verdict in ("pass", "revise_question", "faculty_review"):
        assert parse_review(f'{{"verdict": "{verdict}", "reasons": ["cite page"]}}', policy) == Review(
            verdict=verdict, reasons=["cite page"]
        )
    fix = parse_review('{"verdict": "fix_verifier", "reasons": ["r"], "codegen_fault": "crashed"}', policy)
    assert fix.model_dump() == {"verdict": "fix_verifier", "reasons": ["r"], "codegen_fault": "crashed"}


def test_fix_verifier_needs_a_known_fault_category(policy):
    with pytest.raises(DraftInvalid):
        parse_review('{"verdict": "fix_verifier", "reasons": ["the program is wrong"]}', policy)
    odd = parse_review('{"verdict": "fix_verifier", "codegen_fault": "made up"}', policy)
    assert odd.model_dump().get("codegen_fault") == "other"


def test_review_bad_verdict(policy):
    with pytest.raises(DraftInvalid):
        parse_review('{"verdict": "ok"}', policy)
    with pytest.raises(DraftInvalid):
        parse_review('{"verdict": "revise"}', policy)  # replaced by revise_question and fix_verifier


@pytest.mark.parametrize("question_type", ["mcq", "computational_mcq"])
def test_choice_structure(question_type):
    draft = Draft(question="Q?", answer="3", citations=["p1"], rubric=[RubricItem(criterion="x", marks=2)],
                  options=["1", "2", "3", "4"], correct_option=2)
    assert _check(draft, question_type=question_type) == []
    draft.options = ["1", " 1 ", "  ", "4"]
    assert _check(draft, question_type=question_type) == [
        "options must be nonblank",
        "options must be distinct",
        "answer must match the selected option text",
    ]


@pytest.mark.parametrize(("options", "problems"), [
    (["1", "two", "3", "4"], []),  # string results are allowed; mixed options compare as text
    (["1", "1.0", "3", "4"], ["computational option values must be distinct"]),
    (["ab", "AB", "3", "a b"], []),  # printed output is case sensitive
    (["ab", "a  b", "3", "a b"], ["options must be distinct"]),
])
def test_computational_choices_are_distinct(options, problems):
    draft = Draft(question="Q?", answer="3", citations=["p1"], rubric=[RubricItem(criterion="x", marks=2)],
                  options=options, correct_option=2)
    assert _check(draft, question_type="computational_mcq") == problems


@pytest.mark.parametrize("question_type", ["numerical", "numeric", "calculation"])
def test_computational_answer_is_one_plain_number(question_type):
    draft = Draft(question="Q?", answer="3 cm", citations=["p1"], rubric=[RubricItem(criterion="x", marks=2)])
    assert _check(draft, question_type=question_type) == ["answer must be a plain number"]
    assert _check(draft, question_type="trace") == []
    draft.answer = "3e1"
    assert _check(draft, question_type=question_type) == []


def _part(label, marks, **kw):
    return DraftPart(label=label, question=f"Q{label}", answer="A", rubric=[RubricItem(criterion="x", marks=marks)],
                     citations=["p1"], **kw)


def test_draft_parts_checked():
    d = Draft(question="Stem", answer="", parts=[_part("a", 1), _part("b", 1)])
    assert _check(d, parts=[1, 1]) == []
    assert _check(d, parts=[1, 1, 0]) == ["expected 3 parts, got 2"]
    d.parts[1].rubric = [RubricItem(criterion="x", marks=2)]
    d.parts[0].answer = " "
    d.parts[0].citations = ["zz"]
    assert _check(d, parts=[1, 1]) == [
        "part a answer is blank",
        "part a: citation 'zz' is not one of the supplied passages",
        "part b rubric totals 2, expected 1",
    ]


def test_draft_mcq_parts_checked():
    good = _part("a", 1, options=["1", "2", "3", "4"], correct_option=1)
    good.answer = "2"
    bad = _part("b", 1, options=["1", "1", "3", "4"], correct_option=7)
    d = Draft(question="Stem", answer="", parts=[good, bad])
    assert _check(d, parts=[1, 1], question_type="mcq") == [
        "part b: options must be distinct",
        "part b: correct_option is missing or out of range",
    ]


def test_draft_without_parts_unchanged():
    d = Draft(question="Q", answer="A", rubric=[RubricItem(criterion="x", marks=2)], citations=["p1"])
    assert _check(d) == _check(d, parts=None) == []
    assert _check(Draft(question="Q", answer="", parts=[_part("a", 2)])) == [
        "expected 0 parts, got 1", "answer is blank", "rubric is empty", "no citations"]


def test_part_labels_blank_or_repeated():
    d = Draft(question="Stem", answer="", parts=[_part("a", 1), _part(" ", 1), _part(" A ", 1)])
    assert _check(d, parts=[1, 1, 1]) == ["part 2 label is blank", "part label A is repeated"]
