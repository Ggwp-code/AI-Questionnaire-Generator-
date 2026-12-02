import pytest

from tribunal.generation.checks import CHECKS, MANDATORY, SELECTABLE, SlotContext, run_checks
from tribunal.generation.draft import Draft, DraftPart, RubricItem, check_draft


def ctx(**kw):
    base = dict(marks=2, parts=None, question_type="short_answer", passage_ids={"p1"}, mcq_option_count=4,
                placeholder_patterns=[], min_words_per_mark=5, max_words_per_mark=120)
    return SlotContext(**{**base, **kw})


def good(**kw):
    base = dict(question="Explain caching.", answer=" ".join(["word"] * 12), rubric=[RubricItem(criterion="a", marks=2)],
                citations=["p1"])
    return Draft(**{**base, **kw})


def part(label="a", **kw):
    base = dict(label=label, question="Q?", answer=" ".join(["word"] * 6), rubric=[RubricItem(criterion="x", marks=1)],
                citations=["p1"])
    return DraftPart(**{**base, **kw})


def parted(**kw):
    return Draft(question="Stem", answer="", parts=[part("a"), part("b", rubric=[RubricItem(criterion="y", marks=1)])],
                 **kw)


def mcq(**kw):
    base = dict(question="Pick.", answer="B", options=["A", "B", "C", "D"], correct_option=1,
                rubric=[RubricItem(criterion="a", marks=2)], citations=["p1"])
    return Draft(**{**base, **kw})


def test_names():
    assert set(MANDATORY) | set(SELECTABLE) == set(CHECKS)
    assert set(SELECTABLE) == {"answer_not_in_question", "answer_length_fits_marks", "rubric_items_distinct",
                               "options_plausible_length"}
    assert set(MANDATORY) == {"marks_match", "parts_complete", "citations_in_evidence", "no_placeholders",
                              "mcq_option_count", "mcq_single_key"}


def test_marks_match():
    c = CHECKS["marks_match"]
    assert c(good(), ctx()) == []
    assert c(good(rubric=[RubricItem(criterion="a", marks=1)]), ctx()) == ["rubric marks total 1 but the slot is worth 2"]
    assert c(parted(), ctx(parts=[1, 1])) == []
    assert c(parted(), ctx(parts=[1, 2])) == ["part b rubric totals 1, expected 2"]


def test_parts_complete():
    c = CHECKS["parts_complete"]
    assert c(good(), ctx()) == []
    assert c(good(answer=" "), ctx()) == ["answer is blank"]
    assert c(parted(), ctx(parts=[1, 1])) == []
    assert c(parted(), ctx(parts=[1])) == ["expected 1 parts, got 2"]
    assert c(Draft(question="S", answer=""), ctx(parts=[1, 1])) == ["expected 2 parts, got 0"]
    d = parted()
    d.parts[1].label = "A"
    assert "part label A is repeated" in c(d, ctx(parts=[1, 1]))
    assert "expected 0 parts, got 2" in c(parted(), ctx())  # a slot without parts takes no parts
    d = parted()
    d.parts[0].label = "x" * 11
    assert c(d, ctx(parts=[1, 1])) == ["part 1 label is longer than 10 characters"]


def test_numerical_answers_are_plain_numbers():
    c = CHECKS["parts_complete"]
    n = ctx(question_type="numerical")
    assert c(good(answer="4.5"), n) == []
    assert c(good(answer="about 4"), n) == ["answer must be a plain number"]
    d = parted()
    d.parts[0].answer, d.parts[1].answer = "3", "three"
    assert c(d, ctx(question_type="numerical", parts=[1, 1])) == ["part b answer must be a plain number"]


def test_citations_in_evidence():
    c = CHECKS["citations_in_evidence"]
    assert c(good(), ctx()) == []
    assert c(good(citations=[]), ctx()) == ["no citations"]
    assert c(good(citations=["zz"]), ctx()) == ["citation 'zz' is not one of the supplied passages"]
    d = parted()
    d.parts[0].citations = ["zz"]
    assert c(d, ctx(parts=[1, 1])) == ["part a: citation 'zz' is not one of the supplied passages"]
    assert c(parted(), ctx(parts=[1, 1])) == []
    assert c(parted(citations=["zz"]), ctx(parts=[1, 1])) == ["citation 'zz' is not one of the supplied passages"]
    d = parted()
    d.parts[1].citations = []
    assert c(d, ctx(parts=[1, 1])) == ["part b: no citations"]


def test_no_placeholders():
    c = CHECKS["no_placeholders"]
    p = ctx(placeholder_patterns=["TODO"])
    assert c(good(), p) == []
    assert c(good(question="TODO"), p) == ["question matches placeholder pattern 'TODO'"]
    d = parted()
    d.parts[0].answer = "TODO"
    assert c(d, ctx(parts=[1, 1], placeholder_patterns=["TODO"])) == [
        "part a answer matches placeholder pattern 'TODO'"]


def test_mcq_checks():
    m = ctx(question_type="mcq")
    assert CHECKS["mcq_option_count"](mcq(), m) == []
    assert CHECKS["mcq_single_key"](mcq(), m) == []
    assert CHECKS["mcq_option_count"](mcq(options=["A", "B", "C"]), m) == ["expected 4 options, got 3"]
    assert CHECKS["mcq_single_key"](mcq(correct_option=None), m) == ["correct_option is missing or out of range"]
    assert CHECKS["mcq_single_key"](mcq(answer="C"), m) == ["answer must match the selected option text"]
    # not a choice type: no-op
    assert CHECKS["mcq_option_count"](good(), ctx()) == []
    d = Draft(question="S", answer="", parts=[part("a", options=["A", "B"], correct_option=0, answer="A"),
                                              part("b", options=["A", "B", "C", "D"], correct_option=None)])
    got = CHECKS["mcq_option_count"](d, ctx(question_type="mcq", parts=[1, 1])) + CHECKS["mcq_single_key"](
        d, ctx(question_type="mcq", parts=[1, 1]))
    assert got == ["part a: expected 4 options, got 2", "part b: correct_option is missing or out of range"]


def test_answer_not_in_question():
    c = CHECKS["answer_not_in_question"]
    assert c(good(), ctx()) == []
    assert c(good(question="Why does Paging  help? ", answer="paging help"), ctx()) == [
        "answer is contained in the question"]
    d = parted()
    d.parts[0].question, d.parts[0].answer = "Define a mutex lock", "mutex lock"
    assert c(d, ctx(parts=[1, 1])) == ["part a answer is contained in the question"]


def test_answer_not_in_question_searches_every_question_text():
    c = CHECKS["answer_not_in_question"]
    numeric = ctx(parts=[1, 1], question_type="numerical")
    stem = parted()
    stem.question = "Each crate holds 4217 apples."
    stem.parts[0].answer, stem.parts[1].answer = "4217", "9133"
    assert c(stem, numeric) == ["part a answer is contained in the question"]  # answer in the shared stem
    sibling = parted()
    sibling.parts[0].answer, sibling.parts[1].answer = "4217", "9133"
    sibling.parts[1].question = "Using 4217 from part a, add 4916."
    assert c(sibling, numeric) == ["part a answer is contained in the question"]
    inside = parted()
    inside.question = "Crate 14217 holds 42170 apples."
    inside.parts[0].answer, inside.parts[1].answer = "4217", "9133"
    assert c(inside, numeric) == []  # whole tokens only
    label = parted()
    label.parts[0].answer, label.parts[1].answer = "4217", "9133"
    label.parts[1].label = "9133"  # labels reach code gen too
    assert c(label, numeric) == ["part 9133 answer is contained in the question"]


def test_answer_not_in_question_allows_answers_that_equal_given_values():
    c = CHECKS["answer_not_in_question"]
    median = good(question="What is the median of 1, 3, 5?", answer="3")
    assert c(median, ctx(question_type="numerical")) == []
    trace = good(question="What does this print?\nx = 3\nfor i in range(2):\n    x = x * 2 - 3\nprint(x)", answer="3")
    assert c(trace, ctx(question_type="trace")) == []  # the output equals a literal in the code


def test_answer_not_in_question_ignores_the_keyed_option():
    c = CHECKS["answer_not_in_question"]
    options = ["Gamma delta", "Alpha beta", "Kappa iota", "Sigma tau"]
    assert c(mcq(answer="Alpha beta", options=options), ctx(question_type="mcq")) == []
    choice = Draft(question="Pick both.", answer="", parts=[
        part("a", options=["4217", "4117", "4317", "4417"], correct_option=0, answer="4217"),
        part("b", options=["9033", "9133", "9233", "9333"], correct_option=1, answer="9133")])
    assert c(choice, ctx(parts=[1, 1], question_type="computational_mcq")) == []
    choice.parts[1].question = "Add 4217 to the result."
    assert c(choice, ctx(parts=[1, 1], question_type="computational_mcq")) == [
        "part a answer is contained in the question"]


def test_answer_length_fits_marks():
    c = CHECKS["answer_length_fits_marks"]
    assert c(good(), ctx()) == []
    assert c(good(answer="short"), ctx()) == ["answer has 1 words for 2 marks, below the minimum of 5 per mark"]
    assert c(good(answer="w " * 300), ctx()) == ["answer has 300 words for 2 marks, above the maximum of 120 per mark"]
    assert c(parted(), ctx(parts=[1, 1])) == []
    d = parted()
    d.parts[1].answer = "no"
    assert c(d, ctx(parts=[1, 1])) == ["part b answer has 1 words for 1 marks, below the minimum of 5 per mark"]


def test_rubric_items_distinct():
    c = CHECKS["rubric_items_distinct"]
    assert c(good(), ctx()) == []
    r = [RubricItem(criterion="Names the cache", marks=1), RubricItem(criterion="  names THE cache", marks=1)]
    assert c(good(rubric=r), ctx()) == ["rubric items are not distinct"]
    d = parted()
    d.parts[0].rubric = r[:1] + r[1:]
    assert c(d, ctx(parts=[1, 1])) == ["part a rubric items are not distinct"]


def test_options_plausible_length():
    c = CHECKS["options_plausible_length"]
    assert c(mcq(options=["alpha", "bravo", "charlie", "delta"]), ctx(question_type="mcq")) == []
    assert c(good(), ctx()) == []
    bad = mcq(options=["a", "bb", "cc", "a very much longer option than any other one"])
    assert c(bad, ctx(question_type="mcq")) == ["option lengths differ too much to be plausible alternatives"]
    d = Draft(question="S", answer="", parts=[part("a", options=["a", "bb", "cc", "x" * 60], correct_option=0)])
    assert c(d, ctx(question_type="mcq", parts=[1])) == [
        "part a: option lengths differ too much to be plausible alternatives"]


def test_run_checks_report():
    r = run_checks(good(), ctx(), ["rubric_items_distinct", "nonsense", "marks_match"])
    assert r.passed and r.problems == []
    assert r.ignored == ["nonsense"]
    assert r.ran == [*MANDATORY, "rubric_items_distinct"]
    r = run_checks(good(citations=[]), ctx(), [])
    assert not r.passed and r.problems == ["no citations"] and r.ran == list(MANDATORY) and r.ignored == []


@pytest.mark.parametrize("d,kw", [
    (good(), {}),
    (good(citations=[]), {}),
    (parted(), {"parts": [1, 2]}),
    (mcq(correct_option=3), {"question_type": "mcq"}),
])
def test_check_draft_equals_mandatory(d, kw):
    c = ctx(**kw)
    expected = run_checks(d, c, []).problems
    got = check_draft(d, marks=c.marks, question_type=c.question_type, passage_ids=c.passage_ids,
                      placeholder_patterns=[], mcq_option_count=4, parts=c.parts)
    assert got == expected
