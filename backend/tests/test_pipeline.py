"""The staged pipeline: reader, writer, structure, code gen, verification, review, reasoner, output."""

from __future__ import annotations

import json
import re

import pytest
import yaml
from test_generation import make_ctx, make_paper, revs, slots

from tribunal.db.models import Job, Revision, Slot
from tribunal.db.types import utcnow
from tribunal.generation.papers import regenerate, run_paper
from tribunal.jobs.queue import claim_next, enqueue
from tribunal.jobs.worker import run_once
from tribunal.verifier.runner import RunResult

CHOICE = {"mcq", "computational_mcq"}
COMPUTATIONAL = {"numerical", "trace", "computational_mcq"}
ALL_KINDS = ["short_answer", "long_answer", "mcq", "numerical", "trace", "computational_mcq"]
# (question, answer, options) per part label; answers and rubric criteria are distinctive so leaks are visible
NUMBERS = {"a": ("What is 4000 plus 217?", "4217", ["4217", "4117", "4317", "4417"]),
           "b": ("What is 9000 plus 133?", "9133", ["9033", "9133", "9233", "9333"])}
WORDS = {"a": ("Why does a tree split the data?", "Each ALPHASECRET split lowers impurity so the branches hold purer groups of labels",
               ["Each ALPHASECRET split lowers impurity so the branches hold purer groups of labels", "Splits add more rows to the data",
                "Splits remove every feature at once", "Splits sort the labels alphabetically"]),
         "b": ("What does a leaf hold?", "A BETASECRET leaf holds the predicted class for its region",
               ["Each leaf stores the raw training file", "A BETASECRET leaf holds the predicted class for its region",
                "Each leaf keeps a copy of the root", "Each leaf lists every split above it"])}
RIGHT, WRONG = 4217, 5000


def steps(ctx, slot_id):
    from tribunal.db.models import PipelineStep

    with ctx.session_factory() as s:
        return s.query(PipelineStep).filter_by(slot_id=slot_id).order_by(PipelineStep.created_at).all()


def stages(ctx, slot_id):
    return [(st.stage, st.outcome) for st in steps(ctx, slot_id)]


def unit(kind, key, marks, cite, answer=None):
    question, right, options = (NUMBERS if kind in COMPUTATIONAL else WORDS)[key]
    u = {"question": question, "answer": answer or right, "citations": [cite],
         "rubric": [{"criterion": f"RUBRICSECRET {key}", "marks": marks}]}
    if kind in CHOICE:
        u.update(options=options, correct_option=options.index(right))
    return u


def writer(kind, parts=False, answers=(None,), cite=None):
    """One draft per call; `answers` gives the answer of a single question call by call (the last repeats)."""
    calls = []

    def write(user):
        calls.append(user)
        pid = cite or re.search(r"\[P:([^\]]+)\]", user)[1]
        if parts:
            return json.dumps({"question": "Answer both parts.", "answer": "See the parts.", "rubric": [],
                               "citations": [], "parts": [dict(unit(kind, k, 1, pid), label=k) for k in "ab"]})
        return json.dumps(unit(kind, "a", 2, pid, answers[min(len(calls), len(answers)) - 1]))

    write.calls = calls
    return write


def solved(kind, parts=False, value=RIGHT):
    def one(index, v):
        return {"option_index": index, "answer": v} if kind == "computational_mcq" else v

    if parts:
        return {"parts": [one(0, value), one(1, 9133)]}
    out = one(0, value)
    return out if isinstance(out, dict) else {"answer": out}


def program(output: dict) -> dict:
    return {"program": f"import json\nprint(json.dumps({output!r}))"}


def script(*replies):
    """A role that answers call by call (the last reply repeats) and records every prompt."""
    calls = []

    def answer(user):
        calls.append(user)
        reply = replies[min(len(calls), len(replies)) - 1]
        return reply if isinstance(reply, str) else json.dumps(reply)

    answer.calls = calls
    return answer


def review(verdict, *reasons):
    return {"verdict": verdict, "reasons": list(reasons)}


@pytest.fixture
def pipeline(settings, test_env, fake_ocr):
    def setup(kind="numerical", parts=None, **generation):
        src = test_env["runtime"]
        runtime = yaml.safe_load(src.read_text())
        prompt_dir = src.parents[2] / "config" / "prompts"
        runtime["roles"]["codegen"] = dict(provider="stub", model="stub-codegen", prompt="codegen",
                                            max_output_tokens=500)
        runtime["prompts"]["codegen"] = {}
        for name in runtime["prompts"]:
            runtime["prompts"][name]["file"] = str(prompt_dir / f"{name}.yaml")
        runtime["generation"]["question_types"][kind] = dict(label=kind, enabled=True)
        runtime["generation"].update(generation)
        path = test_env["tmp"] / "pipeline.yaml"
        path.write_text(yaml.safe_dump(runtime))
        holder = {}
        ctx = make_ctx(settings.model_copy(update={"runtime_config": path}), fake_ocr, holder)
        pid, _ = make_paper(ctx, topics=("Decision trees",), n=1, question_type=kind, parts=parts)
        fake = holder["fake"]
        fake.writer = writer(kind, bool(parts))
        return ctx, pid, fake

    return setup


def go(ctx, pid):
    run_paper(ctx, ctx.snapshot, pid)
    (slot,) = slots(ctx, pid)
    return slot


def test_computational_pass_path_releases_the_verified_revision(pipeline):
    ctx, pid, fake = pipeline()
    fake.codegen, fake.reviewer = script(program(solved("numerical"))), script(review("pass"))
    slot = go(ctx, pid)
    assert (slot.status, slot.status_detail) == ("drafted", None)
    assert stages(ctx, slot.id) == [("reader", "ok"), ("writer", "drafted"), ("structure", "pass"),
                                    ("codegen", "ok"), ("verification", "pass"), ("review", "pass"),
                                    ("output", "released")]
    (rev,) = revs(ctx, slot.id)
    recorded = steps(ctx, slot.id)
    assert {st.revision_id for st in recorded[1:]} == {rev.id} == {slot.current_revision_id}
    assert recorded[0].revision_id is None
    assert rev.review["verification"]["status"] == "pass"
    assert rev.review["verification"]["program"] == program(solved("numerical"))["program"]
    assert rev.review["verification"]["run"]["status"] == "ok"
    assert rev.review["checks"]["passed"] is True and rev.review["verdict"] == "pass"
    assert "program" not in rev.content and "verification" not in rev.content
    writer_step, codegen_step = recorded[1], recorded[3]
    assert (writer_step.model, codegen_step.model) == ("stub-writer", "stub-codegen")
    assert codegen_step.prompt_version.startswith("codegen@") and codegen_step.input_tokens == 10
    assert {st.job_id for st in recorded} == {None}


def test_mismatch_then_fix_verifier_then_pass(pipeline):
    ctx, pid, fake = pipeline()
    fake.codegen = script(program(solved("numerical", value=WRONG)), program(solved("numerical")))
    fake.reviewer = script(review("fix_verifier", "The program adds the wrong numbers; the answer 4217 is right."),
                           review("pass"))
    slot = go(ctx, pid)
    assert slot.status == "drafted"
    assert [o for st, o in stages(ctx, slot.id) if st == "verification"] == ["mismatch", "pass"]
    assert len(revs(ctx, slot.id)) == 1 and len(fake.writer.calls) == 1
    retry = fake.codegen.calls[1]
    assert "The program adds the wrong numbers" in retry and "4217" not in retry


def test_mismatch_then_revise_question_then_pass(pipeline):
    ctx, pid, fake = pipeline()
    fake.writer = writer("numerical", answers=(str(WRONG), None))
    fake.codegen = script(program(solved("numerical")))
    fake.reviewer = script(review("revise_question", "The proposed answer is wrong; recompute it."), review("pass"))
    slot = go(ctx, pid)
    assert slot.status == "drafted"
    first, second = revs(ctx, slot.id)
    assert first.review["verification"]["status"] == "mismatch"
    assert first.review["verdict"] == "revise_question"
    assert second.review["verification"]["status"] == "pass" and slot.current_revision_id == second.id
    assert "The proposed answer is wrong; recompute it." in fake.writer.calls[1]
    assert [s for s, _ in stages(ctx, slot.id)].count("writer") == 2


def test_code_gen_limit_reached_needs_review_with_the_reason(pipeline):
    ctx, pid, fake = pipeline(max_codegen_rounds=2)
    crash = {"program": "raise SystemExit(3)"}
    fake.codegen = script(crash, program(solved("numerical", value=WRONG)))
    fake.reviewer = script(review("fix_verifier", "The program crashes."), review("fix_verifier", "Still wrong."))
    slot = go(ctx, pid)
    assert slot.status == "needs_review"
    assert slot.status_detail.startswith("code gen limit reached") and "Still wrong." in slot.status_detail
    verification = [st for st in steps(ctx, slot.id) if st.stage == "verification"]
    assert [st.outcome for st in verification] == ["invalid", "mismatch"]
    assert "error" in verification[0].feedback
    assert "reasoner" not in [s for s, _ in stages(ctx, slot.id)] and len(fake.writer.calls) == 1
    (rev,) = revs(ctx, slot.id)
    assert rev.review["verification"]["status"] == "mismatch" and slot.current_revision_id == rev.id


class _DownClient:
    def __init__(self, raises):
        self.raises = raises

    def run(self, program):
        if self.raises:
            raise ConnectionError("refused")
        return RunResult("error", None, "verifier service unavailable: 503")


@pytest.mark.parametrize("raises", [False, True])
def test_verifier_service_error_needs_review_and_the_job_succeeds(pipeline, raises):
    ctx, pid, fake = pipeline()
    ctx.verifier = _DownClient(raises)
    fake.codegen, fake.reviewer = script(program(solved("numerical"))), script(review("pass"))
    with ctx.session_factory.begin() as s:
        jid = enqueue(s, "generate_paper", pid, ctx.snapshot.snapshot_id).id
    assert run_once(ctx)
    with ctx.session_factory() as s:
        assert s.get(Job, jid).status == "done"
    (slot,) = slots(ctx, pid)
    assert slot.status == "needs_review" and "unavailable" in slot.status_detail
    (rev,) = revs(ctx, slot.id)
    assert rev.review["verification"]["status"] == "unavailable"
    assert ("review", "pass") in stages(ctx, slot.id) and ("output", "released") not in stages(ctx, slot.id)
    assert {st.job_id for st in steps(ctx, slot.id)} == {jid}


@pytest.mark.parametrize("verdict, status, writer_calls, codegen_calls", [
    ("fix_verifier", "drafted", 1, 2), ("revise_question", "drafted", 2, 2), ("faculty_review", "needs_review", 1, 1),
])
def test_unsupported_is_routed_by_review(pipeline, verdict, status, writer_calls, codegen_calls):
    ctx, pid, fake = pipeline()
    fake.codegen = script({"unsupported": True}, program(solved("numerical")))
    fake.reviewer = script(review(verdict, "Routed."), review("pass"))
    slot = go(ctx, pid)
    assert slot.status == status
    assert '"status": "unsupported"' in fake.reviewer.calls[0]
    assert (len(fake.writer.calls), len(fake.codegen.calls)) == (writer_calls, codegen_calls)
    assert [o for st, o in stages(ctx, slot.id) if st == "verification"][0] == "unsupported"


def test_structural_failure_goes_straight_back_to_the_writer(pipeline):
    ctx, pid, fake = pipeline()
    good = fake.writer

    def write(user):
        out = json.loads(good(user))
        if len(good.calls) == 1:
            out["citations"] = []
        return json.dumps(out)

    fake.writer = write
    fake.codegen, fake.reviewer = script(program(solved("numerical"))), script(review("pass"))
    slot = go(ctx, pid)
    assert slot.status == "drafted"
    assert [s for s, _ in stages(ctx, slot.id)] == ["reader", "writer", "structure", "writer", "structure", "codegen",
                                                   "verification", "review", "output"]
    assert stages(ctx, slot.id)[2] == ("structure", "fail")
    assert "- no citations" in good.calls[1] and len(fake.codegen.calls) == 1
    assert revs(ctx, slot.id)[0].review["checks"]["problems"] == ["no citations"]


def test_conceptual_runs_mandatory_and_selected_checks_and_always_reviews(pipeline):
    ctx, pid, fake = pipeline("short_answer")
    fake.codegen = script({"checks": ["rubric_items_distinct", "answer_length_fits_marks", "made_up"]})
    fake.reviewer = script(review("pass"))
    slot = go(ctx, pid)
    assert slot.status == "drafted"
    assert [s for s, _ in stages(ctx, slot.id)] == ["reader", "writer", "structure", "codegen", "verification",
                                                   "review", "output"]
    (rev,) = revs(ctx, slot.id)
    checks = rev.review["checks"]
    assert checks["ran"] == ["marks_match", "parts_complete", "citations_in_evidence", "no_placeholders",
                             "mcq_option_count", "mcq_single_key", "rubric_items_distinct", "answer_length_fits_marks"]
    assert checks["ignored"] == ["made_up"] and checks["passed"] is True
    assert "verification" not in rev.review
    assert "answer_length_fits_marks" in fake.reviewer.calls[0]
    for name in ("answer_not_in_question", "answer_length_fits_marks", "rubric_items_distinct",
                 "options_plausible_length"):
        assert name in fake.codegen.calls[0]


def test_selected_check_uses_the_configured_words_per_mark(pipeline):
    ctx, pid, fake = pipeline("short_answer")
    fake.writer = writer("short_answer", answers=("Impurity drops.", None))  # 2 words for 2 marks, minimum 5 a mark
    fake.codegen = script({"checks": ["answer_length_fits_marks"]})
    fake.reviewer = script(review("revise_question", "Give a fuller answer."), review("pass"))
    slot = go(ctx, pid)
    assert slot.status == "drafted"
    first, second = revs(ctx, slot.id)
    assert first.review["checks"]["problems"] == ["answer has 2 words for 2 marks, below the minimum of 5 per mark"]
    assert "below the minimum of 5 per mark" in fake.reviewer.calls[0]
    assert second.review["checks"]["passed"] is True


def test_reviewer_pass_never_releases_a_failing_check(pipeline):
    ctx, pid, fake = pipeline("short_answer")
    fake.writer = writer("short_answer", answers=("Impurity drops.",))
    fake.codegen, fake.reviewer = script({"checks": ["answer_length_fits_marks"]}), script(review("pass"))
    slot = go(ctx, pid)
    assert slot.status == "needs_review" and "below the minimum" in slot.status_detail


def test_slot_context_takes_words_per_mark_and_none_means_no_bound(snapshot):
    from tribunal.generation.pipeline import slot_context

    slot = Slot(marks=2, question_type="short_answer", parts=None)
    g = snapshot.config.generation
    bounded = slot_context(slot, g, set())
    assert (bounded.min_words_per_mark, bounded.max_words_per_mark) == (5, 120)
    unbounded = slot_context(slot, g.model_copy(update={"words_per_mark": None}), set())
    assert (unbounded.min_words_per_mark, unbounded.max_words_per_mark) == (0, float("inf"))


def test_computational_mcq_with_parts_is_verified_per_part(pipeline):
    ctx, pid, fake = pipeline("computational_mcq", parts=[1, 1])
    wrong_b = {"parts": [{"option_index": 0, "answer": 4217}, {"option_index": 2, "answer": 9233}]}
    fake.codegen = script(program(wrong_b), program(solved("computational_mcq", parts=True)))
    fake.reviewer = script(review("fix_verifier", "Part b uses the wrong input."), review("pass"))
    slot = go(ctx, pid)
    assert slot.status == "drafted"
    (rev,) = revs(ctx, slot.id)
    assert rev.review["verification"]["per_part"] == ["pass", "pass"]
    first = [st for st in steps(ctx, slot.id) if st.stage == "verification"][0]
    assert first.outcome == "mismatch" and "part b" in first.feedback


@pytest.mark.parametrize("kind", ALL_KINDS)
def test_code_gen_input_never_holds_the_answer_rubric_or_key(pipeline, kind):
    ctx, pid, fake = pipeline(kind, parts=[1, 1])
    reply = program(solved(kind, parts=True)) if kind in COMPUTATIONAL else {"checks": []}
    fake.codegen = script(reply)
    answers = [unit(kind, k, 1, "x")["answer"] for k in "ab"]
    fake.reviewer = script(review("fix_verifier", f"The proposed answer is {answers[0]}; check the program."),
                           review("pass"))
    slot = go(ctx, pid)
    assert slot.status == "drafted"
    (rev,) = revs(ctx, slot.id)
    expected = {"question": "Answer both parts.",
                "parts": [{k: v for k, v in p.items() if k in ("label", "question", "options") and v is not None}
                          for p in rev.content["parts"]]}
    assert len(fake.codegen.calls) == 2
    for user in fake.codegen.calls:
        assert json.dumps(expected, indent=2, ensure_ascii=False) in user
        assert "correct_option" not in user and "RUBRICSECRET" not in user and "See the parts." not in user
        assert rev.content["parts"][0]["citations"][0] not in user and "[P:" not in user
        if kind not in CHOICE:
            assert not [a for a in answers if a in user]
    assert "[withheld]" in fake.codegen.calls[1]


def test_writer_limit_dispute_escalates_to_the_reasoner_which_sees_the_program(pipeline):
    ctx, pid, fake = pipeline(max_writer_rounds=2)
    fake.codegen = script(program(solved("numerical")))
    fake.reviewer = script(review("revise_question", "Too easy."))
    fake.reasoner = script(review("pass"))
    slot = go(ctx, pid)
    assert (slot.status, slot.status_detail) == ("drafted", "the reasoner overruled the reviewer: Too easy.")
    assert len(fake.writer.calls) == 2
    (prompt,) = fake.reasoner.calls
    assert json.dumps(program(solved("numerical"))["program"]) in prompt
    last = revs(ctx, slot.id)[-1]
    assert last.review["verdict"] == "pass" and last.review["disputed"]["verdict"] == "revise_question"
    assert [s for s, _ in stages(ctx, slot.id)][-3:] == ["review", "reasoner", "output"]


def test_reasoner_pass_never_releases_a_failed_verification(pipeline):
    ctx, pid, fake = pipeline(max_writer_rounds=1)
    fake.codegen = script(program(solved("numerical", value=WRONG)))
    fake.reviewer, fake.reasoner = script(review("revise_question", "Wrong.")), script(review("pass"))
    slot = go(ctx, pid)
    assert slot.status == "needs_review" and "mismatch" in slot.status_detail
    assert ("output", "released") not in stages(ctx, slot.id)


def test_replay_of_a_finished_job_leaves_an_approved_slot_alone(pipeline):
    ctx, pid, fake = pipeline()
    fake.codegen, fake.reviewer = script(program(solved("numerical"))), script(review("pass"))
    slot = go(ctx, pid)
    with ctx.session_factory.begin() as s:
        jid = enqueue(s, "regenerate_slot", slot.id, ctx.snapshot.snapshot_id).id
    job = claim_next(ctx.session_factory, 60)
    assert job.id == jid
    regenerate(ctx, ctx.snapshot, slot.id, owner=job)
    saved = slots(ctx, pid)[0]
    assert saved.status == "drafted"
    with ctx.session_factory.begin() as s:
        rev = s.get(Revision, saved.current_revision_id)
        rev.approved_by, rev.approved_at = None, utcnow()
        s.get(Slot, slot.id).status = "approved"
    before = (len(revs(ctx, slot.id)), len(steps(ctx, slot.id)), len(fake.codegen.calls))
    regenerate(ctx, ctx.snapshot, slot.id, owner=job)
    after = slots(ctx, pid)[0]
    assert (after.status, after.current_revision_id) == ("approved", saved.current_revision_id)
    assert (len(revs(ctx, slot.id)), len(steps(ctx, slot.id)), len(fake.codegen.calls)) == before
    assert {st.job_id for st in steps(ctx, slot.id) if st.job_id} == {jid}

