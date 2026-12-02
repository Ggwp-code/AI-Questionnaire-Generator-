"""The staged question pipeline for one slot.

Reader -> writer -> structure -> code gen -> verification -> review (-> reasoner) -> output. Structure failures go
straight back to the writer; review sends a flawed question back to the writer and a faulty verifier back to code
gen, each loop within its own limit. Only a draft whose verification and review both passed is released. Every
stage outcome is recorded as a PipelineStep and every write is fenced by owned_transaction.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict
from datetime import datetime

from sqlalchemy import func, select

from tribunal.context import AppContext
from tribunal.db.models import Job, Paper, PipelineStep, Revision, Slot, Topic
from tribunal.db.types import utcnow
from tribunal.generation.calls import call_with_retries, reserve_tokens, settle_tokens
from tribunal.generation.checks import CheckReport, SlotContext, run_checks
from tribunal.generation.draft import (
    CODEGEN_FAULTS,
    Draft,
    DraftInvalid,
    Review,
    parse_draft,
    parse_json_object,
    parse_review,
)
from tribunal.generation.prompts import draft_block, passages_block, render, slot_block
from tribunal.generation.providers.base import ProviderError, ProviderResult
from tribunal.generation.verification import (
    COMPUTATIONAL_TYPES,
    VerifierOutputInvalid,
    clip,
    compare,
    parse_verifier_output,
)
from tribunal.jobs.queue import ClaimedJob, owned_transaction
from tribunal.retrieval.search import rank_passages, searchable_passages
from tribunal.runtime_config import ConfigSnapshot, GenerationConfig, PromptTemplate
from tribunal.textpolicy import TextPolicy
from tribunal.verifier.client import VerifierUnavailable

# A computational draft must not hand its answer to code gen through the question text.
_LEAK_GUARD = ["answer_not_in_question"]
_FAULTS_BLOCK = ", ".join(CODEGEN_FAULTS)


class _Stop(Exception):
    """End the slot as failed with this message."""


def slot_context(slot: Slot, g: GenerationConfig, passage_ids: set[str]) -> SlotContext:
    # words_per_mark is None in snapshots stored before it existed: no length bound (the SlotContext defaults)
    bounds = ({"min_words_per_mark": g.words_per_mark.min, "max_words_per_mark": g.words_per_mark.max}
              if g.words_per_mark else {})
    return SlotContext(marks=slot.marks, question_type=slot.question_type, passage_ids=passage_ids,
                       mcq_option_count=g.mcq_option_count, placeholder_patterns=g.placeholder_patterns,
                       parts=slot.parts, **bounds)


def question_only(draft: Draft) -> dict:
    """What a student sees: stem, part questions and options; never answers, rubrics, citations or keys."""
    return draft.model_dump(include={"question": True, "options": True,
                                     "parts": {"__all__": {"label", "question", "options"}}}, exclude_none=True)


def _previous(reply: dict | None, why: str, verification: dict | None) -> dict:
    """All code gen may see of its last attempt: its own reply, its program's own run and the fixed parse texts.
    Never review text or the comparison detail: those were written with the proposed answer in view."""
    if reply is None:
        return {"reply_problem": why}  # fixed texts from _codegen_reply and parse_json_object
    seen = {"reply": reply}
    if verification and "run" in verification:
        seen["run"] = verification["run"]
        seen["output"] = verification["detail"] if verification["status"] == "invalid" else "parsed"
    return seen


def _join(*parts: str) -> str:
    return "; ".join(p for p in parts if p)


def _codegen_reply(text: str, computational: bool, policy: TextPolicy) -> dict:
    data, _ = policy.clean_value(parse_json_object(text))
    if computational:
        program = data.get("program")
        if (set(data) == {"unsupported"} and data["unsupported"] is True) or (
                set(data) == {"program"} and isinstance(program, str) and program.strip()):
            return data
        raise DraftInvalid(['reply must be {"program": "<python>"} or {"unsupported": true}'])
    checks = data.get("checks")
    if set(data) == {"checks"} and isinstance(checks, list) and all(isinstance(c, str) for c in checks):
        return data
    raise DraftInvalid(['reply must be {"checks": ["<name>", ...]}'])


def _verify(ctx: AppContext, program: str, draft: Draft, question_type: str, tolerance: float) -> dict:
    """Run the program in the verifier and compare; the record keeps the frontend's {status, detail} contract."""
    try:
        run = ctx.verifier.run(program)
    except VerifierUnavailable as exc:
        return {"status": "unavailable", "detail": str(exc), "program": program}
    except Exception as exc:  # any other client failure is the service's too: the slot needs a person, the job goes on
        return {"status": "unavailable", "detail": f"verifier service failed: {type(exc).__name__}", "program": program}
    # whatever the program printed is its result, never an outage; prompts and records keep a bounded line
    record = {"program": program, "run": {**asdict(run), "last_line": run.last_line and clip(run.last_line)}}
    try:
        verdict = compare(parse_verifier_output(run), draft, question_type, tolerance)
    except VerifierOutputInvalid as exc:
        return {"status": "invalid", "detail": exc.reason, **record}
    if verdict.per_part is not None:
        record["per_part"] = verdict.per_part
    return {"status": verdict.status, "detail": verdict.detail, **record}


def run_pipeline(ctx: AppContext, snapshot: ConfigSnapshot, slot_id: str,
                 deadline: datetime, owner: ClaimedJob | None) -> tuple[str, str | None]:
    cfg = snapshot.config
    g, budgets = cfg.generation, cfg.budgets
    policy = ctx.policy(snapshot)
    job_id = owner.id if owner else None
    with owned_transaction(ctx.session_factory, owner) as s:
        slot = s.get(Slot, slot_id)
        slot.status = "running"
        paper = s.get(Paper, slot.paper_id)
        topic = s.get(Topic, slot.topic_id) if slot.topic_id else None
        paper_id, subject_id, doc_ids = paper.id, paper.subject_id, list(paper.document_ids)
    attempts: Counter[str] = Counter()

    def record(s, stage: str, outcome: str, *, rev_id: str | None = None, feedback: str | None = None,
               res: ProviderResult | None = None, model: str | None = None, prompt: PromptTemplate | None = None,
               review: dict | None = None) -> None:
        """Add one stage outcome in transaction `s`, merging `review` into the revision's review record
        (a None value removes its key)."""
        if review:
            revision = s.get(Revision, rev_id)
            merged = {**(revision.review or {}), **review}
            revision.review = {k: v for k, v in merged.items() if v is not None}
        attempts[stage] += 1
        s.add(PipelineStep(slot_id=slot_id, revision_id=rev_id, job_id=job_id, stage=stage, attempt=attempts[stage],
                           outcome=outcome, feedback=feedback, model=model,
                           prompt_version=f"{prompt.id}@{prompt.version}" if prompt else None,
                           input_tokens=res.input_tokens if res else 0, output_tokens=res.output_tokens if res else 0))

    def step(stage: str, outcome: str, **kw) -> None:
        with owned_transaction(ctx.session_factory, owner) as s:
            record(s, stage, outcome, **kw)

    def call(role_name: str, system: str, user: str) -> tuple[ProviderResult, str]:
        if utcnow() > deadline:
            raise _Stop("paper deadline exceeded")
        provider, role = ctx.provider(snapshot, role_name)
        # shortcut: the bound assumes at least one byte per token, true of byte-level tokenizers
        reserve = len((system + user).encode("utf-8")) + role.max_output_tokens
        with owned_transaction(ctx.session_factory, owner) as s:
            reserve_tokens(s, paper_id, reserve, budgets.paper_tokens)
            if owner:
                s.get(Job, owner.id).reserved_tokens += reserve
        try:
            res = call_with_retries(lambda: provider.complete(role, system, user), cfg.retries)
        except BaseException:
            with owned_transaction(ctx.session_factory, owner) as s:
                settle_tokens(s, paper_id, -reserve)
                if owner:
                    s.get(Job, owner.id).reserved_tokens -= reserve
            raise
        with owned_transaction(ctx.session_factory, owner) as s:
            settle_tokens(s, paper_id, res.input_tokens + res.output_tokens - reserve)
            if owner:
                s.get(Job, owner.id).reserved_tokens -= reserve
        return res, role.model

    # Reader
    if utcnow() > deadline:
        raise _Stop("paper deadline exceeded")
    with ctx.session_factory() as s:
        embedder = ctx.embedder(snapshot)
        rows, stale = searchable_passages(s, subject_id, doc_ids, embedder.model_id)
    found = rank_passages(rows, embedder, cfg.retrieval, slot.topic_title, topic, stale)
    if found.gap:
        step("reader", "evidence_gap", feedback=found.gap)
        return "evidence_gap", found.gap
    step("reader", "ok", feedback=f"{len(found.passages)} passages")

    computational = slot.question_type in COMPUTATIONAL_TYPES
    writer = g.question_types[slot.question_type].writer_role
    wt = cfg.prompts[cfg.roles[writer].prompt]
    codegen_role = cfg.roles.get("codegen")
    sblock, pblock = slot_block(slot, cfg), passages_block(found.passages)
    sctx = slot_context(slot, g, {p.passage_id for p in found.passages})

    def code_gen(draft: Draft, rev_id: str, previous: dict | None) -> tuple[dict | None, str, str]:
        """(reply, outcome, why): outcome is ok, unsupported, invalid, unavailable or skipped (no codegen role)."""
        if codegen_role is None:
            why = "codegen role is missing from this configuration"
            step("codegen", "skipped", rev_id=rev_id, feedback=why)
            return None, "skipped", why
        template = cfg.prompts[codegen_role.prompt]
        system, user = render(template, computational=computational,
                              previous=draft_block(previous) if previous else "",
                              question_block=draft_block(question_only(draft)))
        try:
            res, model = call("codegen", system, user)
        except ProviderError as exc:
            step("codegen", "unavailable", rev_id=rev_id, feedback=str(exc), model=codegen_role.model, prompt=template)
            return None, "unavailable", f"code gen provider unavailable: {exc}"
        try:
            reply = _codegen_reply(res.text, computational, policy)
        except DraftInvalid as exc:
            why = "; ".join(exc.problems)
            step("codegen", "invalid", rev_id=rev_id, feedback=why, res=res, model=model, prompt=template)
            return None, "invalid", f"code gen reply is invalid: {why}"
        outcome = "unsupported" if reply.get("unsupported") else "ok"
        chosen = f"checks chosen: {', '.join(reply['checks']) or 'none'}" if "checks" in reply else None
        step("codegen", outcome, rev_id=rev_id, feedback=chosen, res=res, model=model, prompt=template)
        return reply, outcome, ""

    def review(role_name: str, rev_id: str, draft: Draft, report: CheckReport, verification: dict | None,
               disputed: dict | None = None) -> Review:
        """A failing or unparseable reviewer never passes: it asks for a person."""
        role = cfg.roles[role_name]
        template = cfg.prompts[role.prompt]
        system, user = render(template, slot_block=sblock, passages_block=pblock,
                              draft_block=draft_block(draft.model_dump()), checks_block=json.dumps(asdict(report)),
                              verification_block=draft_block(verification) if verification else "",
                              codegen_faults=_FAULTS_BLOCK)
        res = None
        try:
            res, _ = call(role_name, system, user)
            result = parse_review(res.text, policy)
        except (ProviderError, DraftInvalid) as exc:
            result = Review(verdict="faculty_review", reasons=[f"{role_name} unavailable: {exc}"])
        fault = result.codegen_fault if result.verdict == "fix_verifier" else None
        saved = {"verdict": result.verdict, "reasons": result.reasons, "model": role.model, "codegen_fault": fault,
                 **({"disputed": disputed} if disputed else {})}
        step("reasoner" if disputed else "review", result.verdict, rev_id=rev_id,
             feedback=_join(fault and f"codegen fault: {fault}", *result.reasons) or None, res=res, model=role.model,
             prompt=template, review=saved)
        return result

    def release(rev_id: str, detail: str | None) -> tuple[str, str | None]:
        with owned_transaction(ctx.session_factory, owner) as s:
            s.get(Slot, slot_id).current_revision_id = rev_id
            record(s, "output", "released", rev_id=rev_id)
        return "drafted", detail

    notes: list[str] = []
    for writer_round in range(1, g.max_writer_rounds + 1):
        system, user = render(
            wt, slot_block=sblock, passages_block=pblock,
            type_instructions=wt.type_instructions.get(slot.question_type, ""),
            revision_notes="\n".join(f"- {p}" for p in notes), mcq_option_count=g.mcq_option_count)
        res, model = call(writer, system, user)
        try:
            draft = parse_draft(res.text, policy)
        except DraftInvalid as exc:
            notes = exc.problems
            step("writer", "invalid", feedback="; ".join(notes), res=res, model=model, prompt=wt)
            continue
        with owned_transaction(ctx.session_factory, owner) as s:
            nxt = (s.scalar(select(func.max(Revision.number)).where(Revision.slot_id == slot_id)) or 0) + 1
            rev = Revision(slot_id=slot_id, number=nxt, author="model", content=draft.model_dump(), model=model,
                           prompt_version=f"{wt.id}@{wt.version}", retrieval_version=found.version, job_id=job_id,
                           input_tokens=res.input_tokens, output_tokens=res.output_tokens)
            s.add(rev)
            s.flush()
            rev_id = rev.id
            # a slot that ends without a release points at its latest draft so a person can see and fix it
            s.get(Slot, slot_id).current_revision_id = rev_id
            record(s, "writer", "drafted", rev_id=rev_id, res=res, model=model, prompt=wt)

        report = run_checks(draft, sctx, _LEAK_GUARD if computational else [])
        step("structure", "pass" if report.passed else "fail", rev_id=rev_id,
             feedback="; ".join(report.problems) or None, review={"checks": asdict(report)})
        if not report.passed:
            notes = report.problems
            continue

        previous = None
        for codegen_round in range(1, g.max_codegen_rounds + 1):
            reply, outcome, why = code_gen(draft, rev_id, previous)
            if outcome == "invalid" and codegen_round < g.max_codegen_rounds:
                previous = _previous(None, why, None)
                continue
            verification = None
            if computational:
                if outcome == "ok":
                    verification = _verify(ctx, reply["program"], draft, slot.question_type,
                                           g.numeric_relative_tolerance)
                elif outcome == "unsupported":
                    verification = {"status": "unsupported",
                                    "detail": "code gen reported the question cannot be solved by a program"}
                else:
                    verification = {"status": "invalid" if outcome == "invalid" else "unavailable", "detail": why}
                passed = verification["status"] == "pass"
                why_not = f"verification {verification['status']}: {verification['detail']}"
                step("verification", verification["status"], rev_id=rev_id, feedback=verification["detail"],
                     review={"verification": verification})
            else:
                report = run_checks(draft, sctx, reply["checks"] if reply else [])
                # without a codegen role a conceptual draft gets only the mandatory checks; a failing code gen caps it
                passed = report.passed and outcome in ("ok", "skipped")
                why_not = _join(*report.problems, why)
                step("verification", "pass" if report.passed else "fail", rev_id=rev_id,
                     feedback="; ".join(report.problems) or None, review={"checks": asdict(report)})
            if not g.reviewer_enabled:
                step("review", "skipped", rev_id=rev_id, feedback="review is disabled in this configuration")
                return "needs_review", "review is disabled in this configuration" if passed else why_not
            verdict = review("reviewer", rev_id, draft, report, verification)
            if verification and verification["status"] == "unavailable":
                # the verifier or code gen is down: another program would not run either, so a person decides
                return "needs_review", _join(why_not, *verdict.reasons)
            if verdict.verdict != "fix_verifier":
                break
            if outcome in ("unavailable", "skipped"):
                return "needs_review", _join(why_not, *verdict.reasons)
            if codegen_round == g.max_codegen_rounds:
                return "needs_review", "code gen limit reached: " + _join(why_not, *verdict.reasons)
            previous = {"fault": CODEGEN_FAULTS[verdict.codegen_fault], **_previous(reply, why, verification)}

        reasons = "; ".join(verdict.reasons) or None
        if verdict.verdict == "pass":
            return release(rev_id, None) if passed else ("needs_review", why_not)
        if verdict.verdict == "faculty_review":
            return "needs_review", reasons
        if writer_round < g.max_writer_rounds:  # revise_question
            notes = verdict.reasons
            continue
        if not g.escalate_disputed_reviews:
            return "needs_review", reasons
        final = review("reasoner", rev_id, draft, report, verification,
                       disputed={"verdict": verdict.verdict, "reasons": verdict.reasons,
                                 "model": cfg.roles["reviewer"].model})
        if final.verdict != "pass":
            return "needs_review", "; ".join(final.reasons) or None
        if not passed:
            return "needs_review", why_not
        return release(rev_id, "the reasoner overruled the reviewer: " + "; ".join(verdict.reasons))
    return "failed", "; ".join(notes)
