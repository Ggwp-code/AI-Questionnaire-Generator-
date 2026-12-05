from __future__ import annotations

import io
import threading

import pypdfium2 as pdfium
import pytest
from PIL import Image
from pdf_fixtures import digital_pdf

from tribunal.errors import ValidationFailed
from tribunal.ingestion.render import PageNotFound, PageRenderer


def _pdf(*sizes: tuple[float, float]) -> bytes:
    doc = pdfium.PdfDocument.new()
    for w, h in sizes:
        doc.new_page(w, h)
    buf = io.BytesIO()
    doc.save(buf)
    doc.close()
    return buf.getvalue()


def _image(data: bytes) -> Image.Image:
    return Image.open(io.BytesIO(data))


def test_render_gives_webp_1400_wide_for_a4():
    img = _image(PageRenderer().render("a4", lambda: digital_pdf(["x"]), 1))
    assert img.format == "WEBP" and abs(img.width - 1400) <= 1


def test_render_caps_huge_and_tall_pages():
    r = PageRenderer()
    huge = _image(r.render("huge", lambda: _pdf((5000, 5000)), 1))
    tall = _image(r.render("tall", lambda: _pdf((600, 3000)), 1))
    assert max(huge.size) <= 2000 and max(tall.size) <= 2000
    assert abs(tall.height - 2000) <= 1


def test_small_page_is_not_upscaled_beyond_3x():
    img = _image(PageRenderer().render("small", lambda: _pdf((100, 100)), 1))
    assert abs(img.width - 300) <= 1 and abs(img.height - 300) <= 1


def test_page_out_of_range_is_not_found():
    r = PageRenderer()
    for page in (0, 2):
        with pytest.raises(PageNotFound):
            r.render("one", lambda: _pdf((200, 200)), page)


def test_page_count():
    assert PageRenderer().page_count("three", lambda: digital_pdf(["a", "b", "c"])) == 3


def test_keeps_two_documents_open():
    calls = {"a": 0, "b": 0, "c": 0}

    def loader(key):
        def load():
            calls[key] += 1
            return _pdf((200, 200))
        return load

    r = PageRenderer(keep=2)
    for key in ("a", "b", "c", "b", "a"):
        r.render(key, loader(key), 1)
    assert calls == {"a": 2, "b": 1, "c": 1}  # "a" was closed when "c" opened; "b" stayed open


def test_renders_from_two_threads():
    r = PageRenderer()
    docs = {"x": _pdf((300, 300), (300, 300)), "y": _pdf((400, 200))}
    results, errors = [], []

    def work(i):
        try:
            for _ in range(5):
                key = "x" if i % 2 else "y"
                results.append(r.render(key, lambda k=key: docs[k], 1))
        except Exception as exc:  # pragma: no cover - the assertion below reports it
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == [] and len(results) == 40 and all(_image(b).format == "WEBP" for b in results)


def test_unreadable_pdf_raises_validation_failed():
    with pytest.raises(ValidationFailed):
        PageRenderer().render("bad", lambda: b"%PDF-not really", 1)
