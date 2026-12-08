from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from conftest import make_subject, make_user
from pdf_fixtures import digital_pdf

from tribunal.context import build_context
from tribunal.db.models import Document, Paper, PaperTemplate, Passage, Revision, Slot, Topic, User
from tribunal.errors import ValidationFailed
from tribunal.export.checks import ExportBlocked
from tribunal.export.render import _resolve, build_export, render_pdf
from tribunal.generation.blueprint import expand_blueprint, parse_template_spec
from tribunal.generation.papers import run_paper
from tribunal.generation.providers.stub import StubProvider
from tribunal.ingestion.pipeline import ingest_document

PAGES = ["Decision trees split data into branches. " * 5,
         "Linear regression fits lines to data. " * 5,
         "Neural networks learn weights from data. " * 5]
SPEC = {"sections": [{"title": "A", "question_type": "short_answer", "count": 3, "marks_each": 2,
                      "bloom": "understand", "difficulty": "easy"}], "total_marks": 6}


class Fake:
    """Dispatches on role; unset behaviours fall through to the real stub."""

    def __init__(self, cfg):
        self.stub = StubProvider(cfg)
        self.writer = self.reviewer = self.reasoner = None
        self.prompts: list[str] = []

    def complete(self, role, system, user):
        beh = self.reasoner if role.model == "stub-reasoner" else (
            self.writer if role.prompt == "writer" else self.reviewer)
        if role.prompt == "writer":
            self.prompts.append(user)
        if beh is None:
            return self.stub.complete(role, system, user)
        out = beh(user)
        from tribunal.generation.providers.base import ProviderResult
        return ProviderResult(out, role.model, 10, 10)


def make_ctx(settings, fake_ocr, holder):
    def factory(name, cfg):
        holder["fake"] = Fake(cfg)
        return holder["fake"]
    ctx = build_context(settings, ocr_override=fake_ocr, provider_factory=factory, migrate=True)
    ctx.provider(ctx.snapshot, "writer")  # creates the shared fake so tests can configure it
    return ctx


def make_paper(ctx, topics=("Decision trees", "Linear regression", "Neural networks"), n=3):
    spec = dict(SPEC, sections=[dict(SPEC["sections"][0], count=n)], total_marks=2 * n)
    with ctx.session_factory.begin() as s:
        user = make_user(s, "g@example.com")
        subj = make_subject(s, user, "Digital")
        data = digital_pdf(PAGES, [])
        ctx.store.put("d.pdf", data)
        doc = Document(subject_id=subj.id, uploaded_by=user.id, filename="d.pdf", content_hash="h",
                       storage_key="d.pdf", size_bytes=len(data), ocr_languages=["eng"])
        s.add(doc)
        tpl = PaperTemplate(owner_id=user.id, name="t", version=1, spec=spec)
        s.add(tpl)
        s.flush()
        tops = [Topic(subject_id=subj.id, title=t, source="manual") for t in topics]
        s.add_all(tops)
        s.flush()
        paper = Paper(subject_id=subj.id, created_by=user.id, template_id=tpl.id, title="P",
                      config_snapshot_id=ctx.snapshot.snapshot_id, document_ids=[doc.id],
                      topic_ids=[t.id for t in tops])
        s.add(paper)
        s.flush()
        titles = {t.id: t.title for t in tops}
        for sp in expand_blueprint(parse_template_spec(spec), paper.topic_ids, ctx.snapshot.config):
            s.add(Slot(paper_id=paper.id, number=sp.number, section=sp.section, question_type=sp.question_type,
                       marks=sp.marks, bloom=sp.bloom, difficulty=sp.difficulty, topic_id=sp.topic_id,
                       topic_title=titles[sp.topic_id]))
        ids = (paper.id, doc.id)
    ingest_document(ctx, ctx.snapshot, ids[1])
    return ids






@pytest.fixture
def ex(settings, fake_ocr):
    ctx = make_ctx(settings, fake_ocr, {})
    pid, doc = make_paper(ctx)
    run_paper(ctx, ctx.snapshot, pid)
    return ctx, pid, doc


def approve(ctx, pid, numbers=(1, 2, 3)):
    with ctx.session_factory.begin() as s:
        uid = s.query(User).one().id
        for slot in s.query(Slot).filter_by(paper_id=pid):
            if slot.number in numbers:
                rev = s.get(Revision, slot.current_revision_id)
                rev.approved_by, rev.approved_at = uid, datetime.now(UTC)
                slot.status = "approved"


def export(ctx, pid, part):
    with ctx.session_factory() as s:
        return build_export(s, s.get(Paper, pid), part, ctx.snapshot, ctx.policy(ctx.snapshot))


def set_content(ctx, pid, number, **kw):
    with ctx.session_factory.begin() as s:
        slot = s.query(Slot).filter_by(paper_id=pid, number=number).one()
        rev = s.get(Revision, slot.current_revision_id)
        rev.content = {**rev.content, **kw}


def test_unapproved_blocked(ex):
    ctx, pid, _ = ex
    with pytest.raises(ExportBlocked) as e:
        export(ctx, pid, "paper")
    assert "question 1 is not approved" in e.value.details and e.value.code == "export_blocked"


def test_key_has_answers_and_citations(ex):
    ctx, pid, doc = ex
    approve(ctx, pid)
    key = export(ctx, pid, "key")
    q = key["sections"][0]["questions"][0]
    assert q["answer"] and q["rubric"]
    with ctx.session_factory() as s:
        p = s.get(Passage, q["citations"][0]["passage_id"])
        assert q["citations"][0]["url"] == f"/api/documents/{doc}/file#page={p.page_number}"
    assert len(key["approvals"]) == 3 and key["approvals"][0]["approved_by"] == "g@example.com"
    assert all("answer" not in x for x in export(ctx, pid, "paper")["sections"][0]["questions"])


def test_key_survives_reingest_of_same_pdf(ex):
    ctx, pid, doc = ex
    approve(ctx, pid)
    cited = [c["passage_id"] for q in export(ctx, pid, "key")["sections"][0]["questions"] for c in q["citations"]]
    ingest_document(ctx, ctx.snapshot, doc)
    again = [c["passage_id"] for q in export(ctx, pid, "key")["sections"][0]["questions"] for c in q["citations"]]
    assert cited and again == cited


def test_duplicate_detected(ex):
    ctx, pid, _ = ex
    set_content(ctx, pid, 2, question="Explain how decision trees split data into branches.")
    set_content(ctx, pid, 1, question="Explain how decision trees split data into branches.")
    approve(ctx, pid)
    with pytest.raises(ExportBlocked) as e:
        export(ctx, pid, "key")
    assert "questions 1 and 2 are near duplicates" in e.value.details


def test_rubric_and_foreign_citation_blocked(ex):
    ctx, pid, _ = ex
    set_content(ctx, pid, 1, rubric=[{"criterion": "x", "marks": 1}], citations=["nope"])
    approve(ctx, pid)
    with pytest.raises(ExportBlocked) as e:
        export(ctx, pid, "key")
    assert "question 1 rubric totals 1, expected 2" in e.value.details
    assert "question 1 cites a passage outside this paper's sources" in e.value.details


def test_export_cleans_emoji(ex):
    ctx, pid, _ = ex
    set_content(ctx, pid, 1, question="Tree \U0001F333: \u2212\u03a3 log\u2082 caf\u00e9 \u65e5\u672c\u8a9e")
    approve(ctx, pid)
    text = json.dumps(export(ctx, pid, "key"), ensure_ascii=False)
    assert "\U0001F333" not in text
    assert "\u2212\u03a3 log\u2082 caf\u00e9 \u65e5\u672c\u8a9e" in text


def doc_with(text):
    return {"title": "T", "subject": "S", "total_marks": 2, "instructions": ["Be brief"],
            "sections": [{"title": "A", "answer_any": None,
                          "questions": [{"number": 1, "marks": 2, "question": text, "options": None}]}]}


def render(doc, cfg, font=None):
    return render_pdf(doc, font_regular=font, font_bold=None, fallbacks=[], cfg=cfg.export)


def test_pdf_core_font(cfg):
    assert render(doc_with("caf\u00e9"), cfg).startswith(b"%PDF")


def test_pdf_needs_font_for_unicode(cfg):
    with pytest.raises(ValidationFailed):
        render(doc_with("\u65e5\u672c\u8a9e"), cfg)


def test_pdf_with_font(cfg):
    font = Path("/usr/share/fonts/TTF/DejaVuSans.ttf")
    if not font.exists():
        pytest.skip("font not installed")
    assert render(doc_with("\u2212\u03a3 log\u2082"), cfg, font).startswith(b"%PDF")


def test_failed_refresh_preserves_approved_key(ex, monkeypatch):
    ctx, pid, doc = ex
    approve(ctx, pid)
    expected = export(ctx, pid, "key")

    def failed_refresh(*_args):
        assert export(ctx, pid, "key")["sections"] == expected["sections"]
        raise ValidationFailed("could not refresh index")

    monkeypatch.setattr("tribunal.ingestion.pipeline.extraction_version", lambda *_args: "changed")
    monkeypatch.setattr("tribunal.ingestion.pipeline.read_pdf", failed_refresh)
    ingest_document(ctx, ctx.snapshot, doc)
    key = export(ctx, pid, "key")
    assert key["sections"] == expected["sections"]
    assert key["approvals"] == expected["approvals"]


def test_build_export_reads_revisions_once(ex, monkeypatch):
    from tribunal.export import checks, render

    ctx, pid, _ = ex
    approve(ctx, pid)
    for n, q in ((1, "Why do decision trees overfit noisy data"), (2, "Describe how pruning limits tree depth"),
                 (3, "Explain least squares fitting of a regression line")):
        set_content(ctx, pid, n, question=q)
    calls = []
    real = checks.current_revisions

    def counting(session, paper):
        calls.append(1)
        return real(session, paper)

    monkeypatch.setattr(checks, "current_revisions", counting)
    monkeypatch.setattr(render, "current_revisions", counting)
    export(ctx, pid, "key")
    assert len(calls) == 1


def test_export_renders_parts(ex):
    ctx, pid, _ = ex
    _, passage = _real_citation(ctx, pid)
    parts = [{"label": "a", "question": "First part?", "answer": "Ans one", "citations": [passage],
              "rubric": [{"criterion": "crit one", "marks": 1}]},
             {"label": "b", "question": "Second part?", "answer": "Ans two", "citations": [passage],
              "rubric": [{"criterion": "crit two", "marks": 1}]}]
    _with_parts(ctx, pid, parts)
    q = export(ctx, pid, "paper")["sections"][0]["questions"][0]
    assert [p["question"] for p in q["parts"]] == ["First part?", "Second part?"]
    assert all("answer" not in p and "rubric" not in p for p in q["parts"])
    k = export(ctx, pid, "key")["sections"][0]["questions"][0]
    assert [p["answer"] for p in k["parts"]] == ["Ans one", "Ans two"]
    assert k["parts"][1]["rubric"] == [{"criterion": "crit two", "marks": 1}]
    cfg = ctx.snapshot.config.export
    assert render_pdf(export(ctx, pid, "key"), font_regular=None, font_bold=None, fallbacks=[], cfg=cfg)


def _part(label, text, marks=1, citations=()):
    return {"label": label, "question": f"{text}?", "answer": f"Ans {text}", "citations": list(citations),
            "correct_option": 1, "rubric": [{"criterion": "c", "marks": marks}]}


def _with_parts(ctx, pid, parts, **top):
    with ctx.session_factory.begin() as s:
        s.query(Slot).filter_by(paper_id=pid, number=1).one().parts = [1, 1]
    set_content(ctx, pid, 1, parts=parts, **top)
    approve(ctx, pid)


def test_parts_slot_without_top_level_answer_exports(ex):
    ctx, pid, _ = ex
    _, passage = _real_citation(ctx, pid)
    _with_parts(ctx, pid, [_part("a", "one", citations=[passage]), _part("b", "two", citations=[passage])],
                answer="", rubric=[], citations=[])
    assert export(ctx, pid, "key")["sections"][0]["questions"][0]["parts"][0]["answer"] == "Ans one"


def test_part_problems_block_export(ex):
    ctx, pid, _ = ex
    _with_parts(ctx, pid, [_part("a", "one", citations=["nope"]), _part("b", "two", marks=2)])
    set_content(ctx, pid, 1, parts=[_part("a", "one", citations=["nope"]),
                                    {**_part("b", "two", marks=2), "answer": " "}])
    with pytest.raises(ExportBlocked) as e:
        export(ctx, pid, "key")
    assert "question 1 part a cites a passage outside this paper's sources" in e.value.details
    assert "question 1 part b rubric totals 2, expected 1" in e.value.details
    assert "question 1 part b has a blank answer" in e.value.details


def _real_citation(ctx, pid):
    with ctx.session_factory() as s:
        return s.query(Slot).filter_by(paper_id=pid, number=1).one(), s.query(Passage).first().id


@pytest.mark.parametrize("on", [True, False])
def test_key_part_citations_follow_setting(ex, on):
    ctx, pid, doc = ex
    object.__setattr__(ctx.snapshot.config.export, "include_citations_in_answer_key", on)  # frozen; ctx is per-test
    _, passage = _real_citation(ctx, pid)
    _with_parts(ctx, pid, [_part("a", "one", citations=[passage]), _part("b", "two", citations=[passage])])
    key_part = export(ctx, pid, "key")["sections"][0]["questions"][0]["parts"][0]
    assert "correct_option" not in key_part
    if on:
        assert key_part["citations"][0]["passage_id"] == passage and key_part["citations"][0]["document"]
        assert key_part["citations"][0]["url"].startswith(f"/api/documents/{doc}/file#page=")
    else:
        assert "citations" not in key_part
    paper_part = export(ctx, pid, "paper")["sections"][0]["questions"][0]["parts"][0]
    assert set(paper_part) <= {"label", "question", "options", "marks"}  # nothing from the answer side


def test_parts_on_a_slot_without_parts_block_export(ex):
    ctx, pid, _ = ex
    set_content(ctx, pid, 1, parts=[{**_part("", "lorem", citations=["nope"]), "answer": ""}])
    approve(ctx, pid)
    with pytest.raises(ExportBlocked) as e:
        export(ctx, pid, "key")
    assert "question 1 has 1 parts, expected 0" in e.value.details


def test_parts_slot_citations_block_export(ex):
    ctx, pid, _ = ex
    _, passage = _real_citation(ctx, pid)
    _with_parts(ctx, pid, [_part("a", "one", citations=[passage]), _part("b", "two")], citations=["nope"])
    with pytest.raises(ExportBlocked) as e:
        export(ctx, pid, "key")
    assert "question 1 cites a passage outside this paper's sources" in e.value.details
    assert "question 1 part b has no citations" in e.value.details


def test_key_refuses_a_missing_passage(ex):
    ctx, _, _ = ex
    with ctx.session_factory() as s, pytest.raises(ExportBlocked) as e:
        _resolve(s, ["nope"])
    assert e.value.details == ["passage nope no longer exists"]


def set_header(ctx, pid, exam_title=None, course_code=None, duration=None):
    from tribunal.db.models import Subject

    with ctx.session_factory.begin() as s:
        paper = s.get(Paper, pid)
        paper.exam_title = exam_title
        s.get(Subject, paper.subject_id).course_code = course_code
        tpl = s.get(PaperTemplate, paper.template_id)
        tpl.spec = {**tpl.spec, **({"duration_minutes": duration} if duration else {})}


def test_export_carries_the_header_fields(ex):
    ctx, pid, _ = ex
    set_header(ctx, pid, "Mid-semester examination", "21CS71", 90)
    approve(ctx, pid)
    doc = export(ctx, pid, "paper")
    assert (doc["exam_title"], doc["course_code"], doc["duration_minutes"]) == ("Mid-semester examination", "21CS71", 90)
    q = doc["sections"][0]["questions"][0]
    assert q["type_label"] == "Short answer" and doc["total_marks"] == 6


def test_export_leaves_unset_header_fields_empty(ex):
    ctx, pid, _ = ex
    approve(ctx, pid)
    doc = export(ctx, pid, "paper")
    assert (doc["exam_title"], doc["course_code"], doc["duration_minutes"]) == (None, None, None)


def test_export_gives_each_part_its_marks(ex):
    ctx, pid, _ = ex
    with ctx.session_factory() as s:
        c = s.get(Revision, s.query(Slot).filter_by(paper_id=pid, number=1).one().current_revision_id).content
    def part(label, q):
        return {"label": label, "question": q, "answer": "An answer", "citations": c["citations"],
                "rubric": [{"criterion": "Explains it", "marks": 1}], "options": None, "correct_option": None}

    set_content(ctx, pid, 1, parts=[part("(a)", "Define pruning"), part("(b)", "Give one example of pruning")],
                rubric=[], answer="")
    with ctx.session_factory.begin() as s:
        s.query(Slot).filter_by(paper_id=pid, number=1).one().parts = [1, 1]
    approve(ctx, pid)
    q = export(ctx, pid, "paper")["sections"][0]["questions"][0]
    assert [(p["label"], p["marks"]) for p in q["parts"]] == [("(a)", 1), ("(b)", 1)]


def _layout_doc(**over):
    q = {"number": 1, "marks": 2, "question": "Define pruning in decision trees.", "options": None,
         "type_label": "Short answer"}
    parts_q = {"number": 2, "marks": 3, "question": "Answer both parts.", "options": None, "type_label": "Long answer",
               "parts": [{"label": "a", "question": "Explain overfitting.", "options": None, "marks": 2},
                         {"label": "(b)", "question": "Name one remedy.", "options": None, "marks": 1}]}
    doc = {"title": "Test 1", "exam_title": "Mid-semester examination", "subject": "Machine Learning",
           "course_code": "21CS71", "duration_minutes": 90, "total_marks": 5, "instructions": ["Answer all questions"],
           "sections": [{"title": "Section A", "answer_any": None, "questions": [q, parts_q]}]}
    return {**doc, **over}


def _pdf_text(data: bytes) -> list[str]:
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(data)
    try:  # whitespace normalised: a cell may wrap its text onto several lines
        return [" ".join(pdf[i].get_textpage().get_text_range().split()) for i in range(len(pdf))]
    finally:
        pdf.close()


def test_pdf_has_the_exam_header_and_question_tables(cfg):
    text = " ".join(_pdf_text(render(_layout_doc(), cfg)))
    for want in ("Mid-semester examination", "Course: Machine Learning", "Course code: 21CS71", "Paper: Test 1",
                 "Duration: 90 minutes", "Maximum marks: 5", "Answer all questions", "No.", "Marks", "Type",
                 "Short answer", "Long answer", "(a) Explain overfitting.", "(b) Name one remedy."):
        assert want in text, want
    assert "[2]" not in text and "[3]" not in text


def test_pdf_leaves_out_header_lines_that_are_not_set(cfg):
    text = " ".join(_pdf_text(render(_layout_doc(exam_title=None, course_code=None, duration_minutes=None), cfg)))
    assert "Course code" not in text and "Duration" not in text and "Course: Machine Learning" in text


def test_pdf_repeats_the_column_headings_on_every_page(cfg):
    long_q = [{"number": n, "marks": 2, "question": ("A long question about pruning. " * 12).strip(),
               "options": ["First option", "Second option", "Third option", "Fourth option"], "type_label": "Multiple choice"}
              for n in range(1, 31)]
    pages = _pdf_text(render(_layout_doc(sections=[{"title": "Section A", "answer_any": None, "questions": long_q}]), cfg))
    assert len(pages) > 1
    for page in pages:
        assert "Marks" in page and "Type" in page
    assert " ".join(pages).count("Fourth option") == 30  # no option lost across page breaks


def test_pdf_answer_key_shows_answers_and_rubrics(cfg):
    doc = _layout_doc()
    q = doc["sections"][0]["questions"][0]
    q.update(answer="Removing branches that add little.", rubric=[{"criterion": "Defines pruning", "marks": 2}])
    text = " ".join(_pdf_text(render(doc, cfg)))
    assert "Answer: Removing branches that add little." in text and "Defines pruning (2)" in text


def test_pdf_keeps_devanagari_in_a_table_cell(cfg):
    # The Devanagari font is the regular font here: configured fallback fonts are never registered (pre-existing, reported).
    font = Path("/usr/share/fonts/noto/NotoSansDevanagari-Regular.ttf")
    if not font.exists():
        pytest.skip("Devanagari font not installed")
    doc = _layout_doc()
    doc["sections"][0]["questions"][0]["question"] = "वृक्ष क्या है?"
    text = " ".join(_pdf_text(render(doc, cfg, font)))
    assert "वृ" in text


def test_pdf_answer_key_with_an_answer_longer_than_a_page(cfg):
    doc = _layout_doc()
    q = doc["sections"][0]["questions"][0]
    q.update(question=("A very long question stem. " * 400) + "STEMEND",
             answer=("The model answer goes on at length. " * 150) + "ANSWEREND",
             rubric=[{"criterion": "Covers the idea", "marks": 2}])
    text = " ".join(_pdf_text(render(doc, cfg)))
    assert "STEMEND" in text and "ANSWEREND" in text and "Covers the idea (2)" in text


def test_pdf_header_details_wrap_inside_the_page(cfg):
    import pypdfium2 as pdfium

    doc = _layout_doc(subject="Advanced Computer Architecture and Parallel Processing for Engineers",
                      title="Unit test on caches " * 25)
    page = pdfium.PdfDocument(render(doc, cfg))[0]
    tp = page.get_textpage()
    right = max(tp.get_charbox(i)[2] for i in range(tp.count_chars()))
    assert right <= page.get_width() - cfg.export.pdf_margin_mm * 72 / 25.4 + 1
    assert "Course code: 21CS71" in " ".join(_pdf_text(render(doc, cfg)))
