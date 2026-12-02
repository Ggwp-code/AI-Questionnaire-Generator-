import pytest

from tribunal.generation.draft import Draft, DraftPart, RubricItem, check_draft
from tribunal.generation.verification import (
    VerifierOutputInvalid,
    compare,
    parse_verifier_output,
)
from tribunal.verifier.runner import RunResult


def run(line, status="ok"):
    return RunResult(status=status, last_line=line, stderr_tail="")


def verdict(output, kind="numerical", tolerance=0.01, **draft):
    draft.setdefault("answer", "4")
    return compare(output, Draft(question="Q", **draft), kind, tolerance)


def test_numeric_tolerance():
    assert verdict({"answer": 4.02}).status == "pass"
    assert verdict({"answer": 4.5}).status == "mismatch"
    assert verdict({"answer": 4}, answer="four").status == "mismatch"


def test_string_results_ignore_whitespace():
    assert verdict({"answer": "a  b\n c"}, "trace", answer="a b c").status == "pass"
    assert verdict({"answer": "a b"}, "regex", answer="a c").status == "mismatch"


OPTIONS = ["1", "2", "3", "4"]


@pytest.mark.parametrize(("computed", "options", "key", "status"), [
    ("2", OPTIONS, 1, "pass"),
    ("9", OPTIONS, 1, "mismatch"),
    ("2", ["2", "2.0", "3", "4"], 0, "mismatch"),
    ("2", OPTIONS, 2, "mismatch"),
])
def test_computational_mcq(computed, options, key, status):
    out = {"option_index": 1, "answer": computed}
    d = verdict(out, "computational_mcq", answer=options[key], options=options, correct_option=key)
    assert d.status == status


def test_parts_name_the_mismatch():
    parts = [DraftPart(label="a", question="q", answer="1"), DraftPart(label="b", question="q", answer="2")]
    d = verdict({"parts": [1, 3]}, parts=parts)
    assert d.status == "mismatch" and "part b" in d.detail and d.per_part == ["pass", "computed 3 but the proposed answer is 2"]
    assert verdict({"parts": [1, 2]}, parts=parts).status == "pass"


def test_computational_mcq_parts():
    part = DraftPart(label="a", question="q", answer="2", options=OPTIONS, correct_option=1)
    out = {"parts": [{"option_index": 1, "answer": 2}]}
    assert verdict(out, "computational_mcq", parts=[part]).status == "pass"


def test_unsupported():
    assert verdict({"unsupported": True}).status == "unsupported"


def test_parse_accepts_shapes():
    for line in ['{"answer": 1}', '{"parts": [1, "x", {"option_index": 0, "answer": 2}]}',
                 '{"option_index": 0, "answer": "1"}', '{"unsupported": true}']:
        assert parse_verifier_output(run(line))


@pytest.mark.parametrize("line", [
    "nope", "[1]", '{"answer": 1, "x": 2}', '{"answer": [1]}', '{"answer": true}', '{"parts": 1}',
    '{"parts": [[1]]}', '{"unsupported": false}', '{"option_index": "0", "answer": 1}', None,
    '{"option_index": -1, "answer": 1}', '{"option_index": true, "answer": 1}',
    '{"answer": NaN}', '{"answer": Infinity}', '{"answer": -Infinity}', '{"answer": 1e999}',
    '{"option_index": 0, "answer": NaN}', '{"parts": [1, NaN]}', '{"parts": [{"option_index": 0, "answer": 1e999}]}',
    '{"parts": [{"option_index": -2, "answer": 1}]}', "[" * 65000,
])
def test_parse_rejects(line):
    with pytest.raises(VerifierOutputInvalid):
        parse_verifier_output(run(line))


def test_parse_rejects_failed_run():
    with pytest.raises(VerifierOutputInvalid):
        parse_verifier_output(run('{"answer": 1}', status="timeout"))


def test_parts_length_mismatch():
    parts = [DraftPart(label="a", question="q", answer="1"), DraftPart(label="b", question="q", answer="2")]
    for out in ({"parts": [1]}, {"parts": []}, {"parts": [1, 2, 3]}, {"answer": 1}):
        assert verdict(out, parts=parts).status == "mismatch"
    assert parse_verifier_output(run('{"parts": []}'))  # shape is valid; compare reports the count


def test_string_results_pass_structure_and_compare():
    """Settled: trace answers and computational MCQ options may be strings (regular expression results, output)."""
    def structure(d, kind):
        return check_draft(d, marks=2, question_type=kind, passage_ids={"p1"}, placeholder_patterns=[],
                           mcq_option_count=4)

    common = dict(rubric=[RubricItem(criterion="x", marks=2)], citations=["p1"])
    regex = Draft(question="What does re.search(r'c.t', 'a cot').group() return?", answer="cot",
                  options=["cat", "cot", "cut", "c.t"], correct_option=1, **common)
    assert structure(regex, "computational_mcq") == []
    assert compare({"option_index": 1, "answer": "cot"}, regex, "computational_mcq", 0.01).status == "pass"
    assert compare({"option_index": 2, "answer": "cut"}, regex, "computational_mcq", 0.01).status == "mismatch"
    trace = Draft(question="What does the loop print?", answer="x = 3\nDONE", **common)
    assert structure(trace, "trace") == []
    assert compare({"answer": "x = 3 DONE"}, trace, "trace", 0.01).status == "pass"
    assert compare({"answer": "x = 4 DONE"}, trace, "trace", 0.01).status == "mismatch"
