import json

import pytest

from tribunal.generation.draft import Draft, DraftPart
from tribunal.generation.verification import (
    VerifierOutputInvalid,
    compare,
    parse_verifier_output,
    verify_solution,
)
from tribunal.verifier.runner import RunResult


def check(expression, answer="4", *, kind="numerical", tolerance=0.01, **kwargs):
    draft = Draft(question="Calculate.", answer=answer, **kwargs)
    return verify_solution(json.dumps({"expression": expression}), draft, kind, tolerance)[0]


@pytest.mark.parametrize(("expression", "answer"), [
    ("3 * (2 + -1) + 1", "4"),
    ("0.1 + .2", "3E-1"),
    ("2**-2", ".25"),
    ("-(2 + 2)", "-4"),
    ("13 // 4 + 13 % 4", "4"),
    ("9007199254740993 - 9007199254740992", "1"),
])
def test_calculation(expression, answer):
    assert check(expression, answer, tolerance=0) == "pass"


@pytest.mark.parametrize("expression", [
    "__import__('os')", "range(1)", "[4]", "(1, 4)", "True", "2**0.5", "2**10000000",
    "1e1000000000", "(1e100**64)**64", "1/0", "++", "4 # hi", "1+" * 40 + "1",
    "0" * 257, None, 4,
])
def test_invalid_arithmetic(expression):
    assert check(expression) == "invalid"


@pytest.mark.parametrize(("expression", "answer"), [
    ("4", "4"), ("(4)", "4"), ("+4", "4"), ("-4", "-4"), ("--4", "4"), ("4e0", "4"),
])
def test_calculation_requires_a_binary_operation(expression, answer):
    assert check(expression, answer) == "invalid"


def test_relative_tolerance_includes_boundary():
    assert check("0-100", "-99") == "pass"
    assert check("0-100", "-98.999") == "mismatch"
    assert check("1-1", "1e-12") == "mismatch"


def test_bad_writer_answer_requires_a_rewrite():
    assert check("2+2", "four") == "mismatch"
    assert check("2+2", kind="computational_mcq", options=["three", "4"], correct_option=1) == "mismatch"


def test_trace_numeric_output():
    assert check("2+2", kind="trace") == "pass"
    assert check("2+2", "4\n4", kind="trace") == "unsupported"


def test_mcq_agreement():
    draft = Draft(question="Sum?", answer="4", options=["3", "4", "5"], correct_option=1)
    for fields, status in [
        ({}, "pass"), ({"option_index": 1}, "pass"), ({"option_index": True}, "invalid"),
        ({"option_index": 2}, "invalid"),
    ]:
        assert verify_solution(json.dumps({"expression": "2+2", **fields}), draft, "computational_mcq", 0.01)[0] == status
    for changes in [{"correct_option": 0}, {"answer": "5"}, {"answer": "4.01"}, {"options": ["4", "4.01"]}]:
        assert verify_solution('{"expression":"2+2"}', draft.model_copy(update=changes), "computational_mcq", 0.01)[0] == "mismatch"


@pytest.mark.parametrize(("reply", "status"), [
    ("nonsense", "invalid"), ('{"unsupported":true}', "unsupported"),
    ('{"unsupported":1}', "invalid"), ('{"unsupported":true,"expression":"1"}', "invalid"),
    ('{"expression":"4","option_index":1}', "invalid"), ("[" * 8000, "invalid"),
    (" " * 8193, "invalid"),
])
def test_verifier_response(reply, status):
    assert verify_solution(reply, Draft(question="Q", answer="4"), "numeric", 0.01)[0] == status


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
    '{"parts": [{"option_index": -2, "answer": 1}]}',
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
