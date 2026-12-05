from __future__ import annotations

import pytest
from conftest import DECK_PAGES, make_subject, make_user, with_outliner
from pdf_fixtures import FakeOcrEngine, digital_pdf, encrypted_pdf, mixed_pdf, scanned_pdf, zero_page_pdf
from sqlalchemy import select

from tribunal.context import build_context
from tribunal.db.models import Document, Page, Paper, PaperTemplate, Passage, Slot, Topic
from tribunal.generation.providers.base import ProviderError
from tribunal.ingestion.ocr import OcrUnavailable
from tribunal.ingestion.pipeline import extraction_version, ingest_document, page_flags
from tribunal.retrieval.search import retrieve
from tribunal.runtime_config import ConfigSnapshot
from tribunal.settings import load_settings, reset_settings_cache


def _doc(ctx, data: bytes, languages=None) -> str:
    ctx.store.put("docs/x.pdf", data)
    with ctx.session_factory.begin() as s:
        user = make_user(s, "T@Example.com")
        subject = make_subject(s, user, "S")
        doc = Document(subject_id=subject.id, uploaded_by=user.id, filename="x.pdf", content_hash="h",
                       storage_key="docs/x.pdf", size_bytes=len(data),
                       ocr_languages=languages or ["eng"])
        s.add(doc)
        s.flush()
        return doc.id


def _run(ctx, doc_id):
    ingest_document(ctx, ctx.snapshot, doc_id)
    with ctx.session_factory() as s:
        return s.get(Document, doc_id)


def test_digital_document_ready(ctx, fake_ocr):
    pdf = digital_pdf(["Decision trees split data. " * 20, "Linear regression fits lines. " * 20],
                      [("Decision Trees", 1), ("Linear Regression", 2)])
    doc = _run(ctx, _doc(ctx, pdf))
    assert doc.status == "ready" and doc.page_count == 2 and doc.extraction_version.startswith("x-")
    with ctx.session_factory() as s:
        assert {p.method for p in s.scalars(select(Page))} == {"native"}
        passages = list(s.scalars(select(Passage)))
        assert passages and {p.page_number for p in passages} <= {1, 2}
        topics = s.scalars(select(Topic).order_by(Topic.page_start)).all()
        assert [t.title for t in topics] == ["Decision Trees", "Linear Regression"]
    assert fake_ocr.calls == []


def test_scanned_document_uses_ocr(ctx, fake_ocr):
    fake_ocr.texts = {1: "1 The French Revolution\n" + "text " * 40, 2: "2 The Industrial Revolution\n" + "text " * 40}
    doc = _run(ctx, _doc(ctx, scanned_pdf(2)))
    assert doc.status == "ready"
    assert fake_ocr.calls == [([1, 2], ["eng"])]
    with ctx.session_factory() as s:
        assert [p.method for p in s.scalars(select(Page).order_by(Page.page_number))] == ["ocr", "ocr"]
        titles = [t.title for t in s.scalars(select(Topic).order_by(Topic.page_start))]
    assert any("French Revolution" in t for t in titles) and any("Industrial Revolution" in t for t in titles)


def test_mixed_page_gets_ocr(ctx, fake_ocr):
    fake_ocr.texts = {1: "OCR BODY TEXT"}
    doc = _run(ctx, _doc(ctx, mixed_pdf()))
    assert doc.status == "ready"
    with ctx.session_factory() as s:
        page = s.scalars(select(Page).where(Page.page_number == 1)).one()
    assert page.method == "native+ocr" and "OCR BODY TEXT" in page.text and len(page.text) > len("OCR BODY TEXT") + 1


def test_nul_in_page_text_is_stripped(ctx, fake_ocr):
    # PostgreSQL text and JSONB reject NUL, so it must never reach the database.
    fake_ocr.texts = {1: "a\x00b " * 40}
    doc = _run(ctx, _doc(ctx, scanned_pdf(1)))
    assert doc.status == "ready"
    with ctx.session_factory() as s:
        assert [p.text for p in s.scalars(select(Page))] == ["ab " * 40]
        passages = [p.text for p in s.scalars(select(Passage))]
    assert passages and all("\x00" not in t and t.startswith("ab ") for t in passages)


def test_not_a_pdf_fails_visibly(ctx):
    doc = _run(ctx, _doc(ctx, b"not a pdf"))
    assert doc.status == "failed" and doc.error == "file is not a readable PDF"


def test_encrypted_pdf_fails_visibly(ctx):
    doc = _run(ctx, _doc(ctx, encrypted_pdf()))
    assert doc.status == "failed" and doc.error == "file is not a readable PDF"


def test_ocr_unavailable_fails_visibly(ctx):
    class Missing:
        def ocr_pages(self, data, pages, languages):
            raise OcrUnavailable("OCR engine 'ocrmypdf' is not installed; scanned pages cannot be read")

    ctx.ocr_override = Missing()
    doc = _run(ctx, _doc(ctx, scanned_pdf(1)))
    assert doc.status == "failed" and "not installed" in doc.error


def test_unexpected_error_fails_and_reraises(ctx):
    class Broken:
        def ocr_pages(self, data, pages, languages):
            raise RuntimeError("disk on fire")

    ctx.ocr_override = Broken()
    doc_id = _doc(ctx, scanned_pdf(1))
    with pytest.raises(RuntimeError):
        ingest_document(ctx, ctx.snapshot, doc_id)
    with ctx.session_factory() as s:
        assert s.get(Document, doc_id).status == "failed"


def _ids(ctx, model):
    with ctx.session_factory() as s:
        return set(s.scalars(select(model.id)))


def test_reingest_same_version_is_noop(ctx):
    doc_id = _doc(ctx, digital_pdf(["Alpha beta gamma. " * 30, "Delta epsilon. " * 30], [("Intro", 1)]))
    _run(ctx, doc_id)
    before = (_ids(ctx, Page), _ids(ctx, Passage), _ids(ctx, Topic))
    assert _run(ctx, doc_id).status == "ready"
    assert (_ids(ctx, Page), _ids(ctx, Passage), _ids(ctx, Topic)) == before


def _rechunked(ctx) -> ConfigSnapshot:
    cfg = ctx.snapshot.config
    cfg = cfg.model_copy(update={"retrieval": cfg.retrieval.model_copy(update={"chunk_chars": 400})})
    return ConfigSnapshot(config=cfg, content_hash="rechunked")


def test_reingest_new_version_keeps_old_passages(ctx):
    doc_id = _doc(ctx, digital_pdf(["Decision trees split data. " * 20, "Linear regression fits lines. " * 20]))
    old_version = _run(ctx, doc_id).extraction_version
    old = _ids(ctx, Passage)
    snap = _rechunked(ctx)
    ingest_document(ctx, snap, doc_id)
    with ctx.session_factory() as s:
        doc = s.get(Document, doc_id)
        assert doc.status == "ready" and doc.extraction_version != old_version
        assert all(s.get(Passage, pid) is not None for pid in old)
        new = set(s.scalars(select(Passage.id).where(Passage.extraction_version == doc.extraction_version)))
        found = retrieve(s, ctx.embedder(snap), snap.config.retrieval, subject_id=doc.subject_id,
                         document_ids=[doc_id], query="decision trees")
    assert new and not new & old
    assert found.gap is None and {p.passage_id for p in found.passages} <= new


def test_reingest_back_to_earlier_version_reuses_its_passages(ctx):
    doc_id = _doc(ctx, digital_pdf(["Decision trees split data. " * 20]))
    _run(ctx, doc_id)
    first = _ids(ctx, Passage)
    ingest_document(ctx, _rechunked(ctx), doc_id)
    second = _ids(ctx, Passage) - first
    _run(ctx, doc_id)
    assert _ids(ctx, Passage) == first | second


def test_reingest_keeps_outline_topic_used_by_slot(ctx):
    doc_id = _doc(ctx, digital_pdf(["Decision trees split data. " * 20] * 2, [("Decision Trees", 1)]))
    _run(ctx, doc_id)
    with ctx.session_factory.begin() as s:
        doc = s.get(Document, doc_id)
        topic = s.scalars(select(Topic).where(Topic.document_id == doc_id)).one()
        tpl = PaperTemplate(owner_id=doc.uploaded_by, name="t", version=1, spec={})
        s.add(tpl)
        s.flush()
        paper = Paper(subject_id=doc.subject_id, created_by=doc.uploaded_by, template_id=tpl.id, title="P",
                      config_snapshot_id=ctx.snapshot.snapshot_id, document_ids=[doc_id], topic_ids=[topic.id])
        s.add(paper)
        s.flush()
        s.add(Slot(paper_id=paper.id, number=1, section="A", question_type="short_answer", marks=2,
                   bloom="understand", difficulty="easy", topic_id=topic.id, topic_title=topic.title))
        topic_id = topic.id
    ingest_document(ctx, _rechunked(ctx), doc_id)
    with ctx.session_factory() as s:
        assert s.get(Document, doc_id).status == "ready"
        assert [t.id for t in s.scalars(select(Topic).where(Topic.document_id == doc_id))] == [topic_id]


def test_ocr_language_from_config(test_env, monkeypatch):
    monkeypatch.setenv("TRIBUNAL_OCR_LANGUAGE", "hin")
    reset_settings_cache()
    fake = FakeOcrEngine({1: "page text " * 20})
    ctx = build_context(load_settings(), ocr_override=fake, migrate=True)
    languages = ctx.snapshot.config.ingestion.ocr.languages
    assert languages == ["hin"]
    doc = _run(ctx, _doc(ctx, scanned_pdf(1), languages))
    assert doc.status == "ready" and fake.calls[0][1] == ["hin"]


def test_extraction_version_changes_with_language(cfg):
    assert extraction_version(cfg, ["eng"], "e") != extraction_version(cfg, ["hin"], "e")
    assert extraction_version(cfg, ["eng"], "e") == extraction_version(cfg, ["eng"], "e")


def _limited(ctx, **limits):
    cfg = ctx.snapshot.config
    cfg = cfg.model_copy(update={"ingestion": cfg.ingestion.model_copy(update=limits)})
    return ConfigSnapshot(config=cfg, content_hash="x")


def test_over_size_limit_fails(ctx):
    doc_id = _doc(ctx, digital_pdf(["Alpha beta. " * 20]))
    ingest_document(ctx, _limited(ctx, max_upload_bytes=10), doc_id)
    with ctx.session_factory() as s:
        d = s.get(Document, doc_id)
    assert d.status == "failed" and d.error == "file is larger than the 10 byte limit"


def test_over_page_limit_fails(ctx):
    doc_id = _doc(ctx, digital_pdf(["Alpha beta. " * 20] * 3))
    ingest_document(ctx, _limited(ctx, max_pages=2), doc_id)
    with ctx.session_factory() as s:
        d = s.get(Document, doc_id)
    assert d.status == "failed" and d.error == "PDF has 3 pages; the limit is 2"


def test_zero_page_pdf_fails(ctx):
    doc = _run(ctx, _doc(ctx, zero_page_pdf()))
    assert doc.status == "failed" and doc.error == "file is not a readable PDF"


def test_failed_refresh_keeps_index_searchable_and_reports_error(ctx, monkeypatch):
    from tribunal.db.models import Job
    from tribunal.errors import ValidationFailed
    from tribunal.jobs.queue import enqueue
    from tribunal.jobs.worker import run_once

    doc_id = _doc(ctx, digital_pdf(["Decision trees split data. " * 20]))
    original = _run(ctx, doc_id)
    snap = _rechunked(ctx)
    pages, passages = _ids(ctx, Page), _ids(ctx, Passage)
    with ctx.session_factory.begin() as s:
        job_id = enqueue(s, "ingest", doc_id, snap.snapshot_id).id
    monkeypatch.setattr(type(ctx), "snapshot_for", lambda self, sid: snap)

    def check_search():
        with ctx.session_factory() as s:
            doc = s.get(Document, doc_id)
            assert (doc.status, doc.extraction_version) == ("ready", original.extraction_version)
            found = retrieve(s, ctx.embedder(snap), snap.config.retrieval, subject_id=doc.subject_id,
                             document_ids=[doc_id], query="decision trees")
            assert found.gap is None and {p.passage_id for p in found.passages} <= passages

    def bad_read(*_args):
        check_search()
        raise ValidationFailed("refresh failed")

    monkeypatch.setattr("tribunal.ingestion.pipeline.read_pdf", bad_read)
    assert run_once(ctx)
    check_search()
    assert (_ids(ctx, Page), _ids(ctx, Passage)) == (pages, passages)
    with ctx.session_factory() as s:
        assert s.get(Document, doc_id).error == "refresh failed"
        job = s.get(Job, job_id)
        assert (job.status, job.error, job.attempts) == ("failed", "refresh failed", 1)


FORMULA_PAGE = "Entropy of a node\nH(S) = -Σ p_i log2 p_i\n" + "entropy measures impurity " * 10
PLAIN_PAGE = "Pruning removes branches that do not help. " * 6


def _evidence_pages(ctx, doc_id) -> set[int]:
    with ctx.session_factory() as s:
        doc = s.get(Document, doc_id)
        return {p.page_number for p in s.scalars(select(Passage).where(
            Passage.document_id == doc_id, Passage.extraction_version == doc.extraction_version))}


def _excluded(ctx, doc_id):
    with ctx.session_factory() as s:
        return {p.page_number: p.excluded for p in s.scalars(select(Page).where(Page.document_id == doc_id))}


def test_formula_on_ocr_page_is_not_evidence(ctx, fake_ocr):
    fake_ocr.texts = {1: FORMULA_PAGE, 2: PLAIN_PAGE}
    doc_id = _doc(ctx, scanned_pdf(2))
    doc = _run(ctx, doc_id)
    assert doc.status == "ready"
    assert doc.error is None
    assert _evidence_pages(ctx, doc_id) == {2}
    assert _excluded(ctx, doc_id) == {1: True, 2: False}
    with ctx.session_factory() as s:
        found = retrieve(s, ctx.embedder(ctx.snapshot), ctx.snapshot.config.retrieval,
                         subject_id=doc.subject_id, document_ids=[doc_id], query="entropy impurity")
        assert {p.page_number for p in found.passages} <= {2}
        assert len(s.scalars(select(Page)).all()) == 2  # the page text stays for inspection
    assert _run(ctx, doc_id).error is None  # same version again: nothing is lost
    assert _excluded(ctx, doc_id) == {1: True, 2: False}
    ingest_document(ctx, _limited(ctx, flagged_page_policy="include"), doc_id)
    assert _evidence_pages(ctx, doc_id) == {1, 2}


def test_table_on_ocr_page_is_not_evidence(ctx, fake_ocr):
    table = "Model     Accuracy    Recall\nTree      0.91        0.88\nRandom Forest    0.94    0.90\n"
    fake_ocr.texts = {1: table + "results of the comparison " * 8, 2: PLAIN_PAGE}
    doc_id = _doc(ctx, scanned_pdf(2))
    assert _run(ctx, doc_id).status == "ready"
    assert _evidence_pages(ctx, doc_id) == {2}


def test_formula_on_native_page_kept_when_only_ocr_is_flagged(ctx):
    doc_id = _doc(ctx, digital_pdf(["Accuracy = correct / total predictions. " * 5]))
    doc = _run(ctx, doc_id)
    assert doc.error is None and _evidence_pages(ctx, doc_id) == {1}


@pytest.mark.parametrize("text, flags", [
    ("Trees split data into branches.", set()),
    ("The ratio is 3:2, and costs fell - sharply.", set()),
    ("y = mx + c", {"formula"}),
    ("x² grows faster", {"formula"}),
    ("√2 is irrational", {"formula"}),
    ("Name  Age  City\nAnn  30  Pune\nBob  41  Agra", {"table"}),
    ("Only  one  wide line\nthen prose", set()),
    ("if x < 0.5 go left", {"formula"}),
    ("y > 2", {"formula"}),
    ("a \u2212 b", {"formula"}),
    ("\u03a3 p log p", {"formula"}),
    ("\u03c3 and \u03bc", {"formula"}),
    ("P(A|B) / P(B)", {"formula"}),
    ("n log n + 1", {"formula"}),
    ("x - y", {"formula"}),
    ("2*3", {"formula"}),
    ("a well-known, cost-effective method", set()),
    ("see pages 10-12", set()),
    ("and/or", set()),
])
def test_page_flags(text, flags):
    assert page_flags(text) == flags


@pytest.mark.parametrize("languages", [["ell"], ["eng", "grc"]])
def test_greek_letters_are_text_in_a_greek_document(languages):
    assert page_flags("\u03c3 and \u03bc", languages) == set()
    assert page_flags("x < 0.5", languages) == {"formula"}


def test_greek_document_keeps_greek_page_as_evidence(ctx, fake_ocr):
    fake_ocr.texts = {1: "\u03c3 and \u03bc " + "text " * 40}
    doc_id = _doc(ctx, scanned_pdf(1), ["ell"])
    _run(ctx, doc_id)
    assert _excluded(ctx, doc_id) == {1: False}


def test_extraction_version_changes_with_flag_policy_and_outline(cfg):
    ing = cfg.ingestion
    base = extraction_version(cfg, ["eng"], "e")
    for update in ({"flagged_page_policy": "include"}, {"flag_formulas_on": []},
                   {"flag_tables_on": ["native", "ocr"]},
                   {"outline": ing.outline.model_copy(update={"use_headings": False})}):
        changed = cfg.model_copy(update={"ingestion": ing.model_copy(update=update)})
        assert extraction_version(changed, ["eng"], "e") != base


def test_outline_change_retires_and_restores_topics(ctx):
    doc_id = _doc(ctx, digital_pdf(["1 Decision Trees\n" + "Trees split data. " * 20,
                                    "2 Linear Regression\n" + "Lines fit data. " * 20]))
    _run(ctx, doc_id)

    def current():
        with ctx.session_factory() as s:
            return {t.title: t.id for t in s.scalars(select(Topic).where(Topic.retired_at.is_(None)))}

    before = current()
    assert set(before) == {"1 Decision Trees", "2 Linear Regression"}
    outline = ctx.snapshot.config.ingestion.outline.model_copy(update={"use_headings": False})
    ingest_document(ctx, _limited(ctx, outline=outline), doc_id)
    assert current() == {}
    _run(ctx, doc_id)
    assert current() == before


DECK_PDF_PAGES = [DECK_PAGES[n] for n in sorted(DECK_PAGES)]
THREE_SECTIONS = ('{"sections": [{"title": "Basics", "first_page": 1, "last_page": 3}, '
                  '{"title": "Protocols", "first_page": 4, "last_page": 6}, '
                  '{"title": "Synchronization", "first_page": 7, "last_page": 8}]}')


def _topics(ctx):
    with ctx.session_factory() as s:
        return [(t.title, t.page_start, t.page_end, t.source)
                for t in s.scalars(select(Topic).order_by(Topic.page_start))]


def test_deck_without_bookmarks_gets_model_sections(model_ctx):
    ctx, snap, fake = model_ctx
    fake.reply = THREE_SECTIONS
    doc_id = _doc(ctx, digital_pdf(DECK_PDF_PAGES))
    ingest_document(ctx, snap, doc_id)
    assert _topics(ctx) == [("Basics", 1, 3, "model"), ("Protocols", 4, 6, "model"),
                            ("Synchronization", 7, 8, "model")]


def test_bookmarks_skip_the_model(model_ctx):
    ctx, snap, fake = model_ctx
    fake.reply = THREE_SECTIONS
    doc_id = _doc(ctx, digital_pdf(DECK_PDF_PAGES, [("Intro", 1), ("Protocols", 5)]))
    ingest_document(ctx, snap, doc_id)
    assert fake.users == [] and {t[3] for t in _topics(ctx)} == {"bookmark"}


def test_model_failure_falls_back_to_headings(model_ctx):
    ctx, snap, fake = model_ctx
    fake.error = ProviderError("provider is down", transient=False)
    pages = ["1 Shared memory\n" + DECK_PAGES[1], *DECK_PDF_PAGES[1:]]
    doc_id = _doc(ctx, digital_pdf(pages))
    ingest_document(ctx, snap, doc_id)
    with ctx.session_factory() as s:
        assert s.get(Document, doc_id).status == "ready"
    assert [(t[0], t[3]) for t in _topics(ctx)] == [("1 Shared memory", "heading")]


def test_extraction_version_tracks_the_outliner(snapshot):
    def version(use_model, model="m1"):
        return extraction_version(with_outliner(snapshot, use_model, model).config, ["eng"], "emb")

    assert len({version(True, "m1"), version(True, "m2"), version(False)}) == 3


def test_rebuilt_topic_takes_the_new_source(model_ctx):
    ctx, snap, fake = model_ctx
    pages = list(DECK_PDF_PAGES)
    for i, heading in ((0, "1 Alpha part"), (2, "2 Beta part"), (4, "3 Gamma part")):
        pages[i] = f"{heading}\n{pages[i]}"
    doc_id = _doc(ctx, digital_pdf(pages))
    ingest_document(ctx, ctx.snapshot, doc_id)  # the fixture config has the model off
    assert [t[1:] for t in _topics(ctx)] == [(1, 2, "heading"), (3, 4, "heading"), (5, 8, "heading")]
    fake.reply = ('{"sections": [{"title": "Alpha", "first_page": 1, "last_page": 2}, '
                  '{"title": "Beta", "first_page": 3, "last_page": 4}, '
                  '{"title": "Gamma", "first_page": 5, "last_page": 8}]}')
    ingest_document(ctx, snap, doc_id)
    assert _topics(ctx) == [("Alpha", 1, 2, "model"), ("Beta", 3, 4, "model"), ("Gamma", 5, 8, "model")]


def test_reprocess_retries_a_failed_model(model_ctx):
    ctx, snap, fake = model_ctx
    fake.error = ProviderError("provider is down", transient=False)
    doc_id = _doc(ctx, digital_pdf(DECK_PDF_PAGES))
    ingest_document(ctx, snap, doc_id)
    with ctx.session_factory() as s:
        assert s.get(Document, doc_id).outline_fallback is True
    fake.error, fake.reply = None, THREE_SECTIONS
    ingest_document(ctx, snap, doc_id)  # the same snapshot, so the same extraction version
    assert [t[0] for t in _topics(ctx)] == ["Basics", "Protocols", "Synchronization"]
    with ctx.session_factory() as s:
        assert s.get(Document, doc_id).outline_fallback is False


def test_failed_rebuild_keeps_model_sections(model_ctx):
    ctx, snap, fake = model_ctx
    fake.reply = THREE_SECTIONS
    doc_id = _doc(ctx, digital_pdf(DECK_PDF_PAGES))
    ingest_document(ctx, snap, doc_id)
    fake.error = ProviderError("provider is down", transient=False)
    ingest_document(ctx, with_outliner(ctx.snapshot, model="m2", content_hash="m2"), doc_id)
    with ctx.session_factory() as s:
        current = [(t.title, t.source) for t in s.scalars(
            select(Topic).where(Topic.retired_at.is_(None)).order_by(Topic.page_start))]
        assert current == [("Basics", "model"), ("Protocols", "model"), ("Synchronization", "model")]
        assert s.get(Document, doc_id).outline_fallback is True
