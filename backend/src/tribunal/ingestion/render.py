"""One PDF page at a time as a WebP image, for the in-app page viewer."""

from __future__ import annotations

import io
import threading
from collections import OrderedDict
from collections.abc import Callable
from typing import TypeVar

import pypdfium2 as pdfium

from tribunal.errors import NotFound, ServiceUnavailable
from tribunal.ingestion.pdf import _open

_WIDTH = 1400  # pixels across for an ordinary page
_MAX_SCALE = 3.0  # never more than 3x the page's own size
_MAX_SIDE = 2000  # pixels on either side, whatever the page size
T = TypeVar("T")


class PageNotFound(NotFound):
    def __init__(self):
        super().__init__("page not found")


class PageRenderer:
    """Renders pages of stored PDFs. pdfium is not thread-safe, so every pdfium call holds one lock; the most
    recently used documents stay open so paging through one does not re-read the file each time. Files load
    outside the lock, and a request that cannot get the lock in time is told the renderer is busy."""

    def __init__(self, keep: int = 2, lock_timeout: float = 10.0):
        self._keep = keep
        self._lock_timeout = lock_timeout
        self._lock = threading.Lock()
        self._open: OrderedDict[str, pdfium.PdfDocument] = OrderedDict()

    def _with_doc(self, key: str, load: Callable[[], bytes], use: Callable[[pdfium.PdfDocument], T]) -> T:
        data = None
        while True:
            if not self._lock.acquire(timeout=self._lock_timeout):
                raise ServiceUnavailable("the page renderer is busy; try again in a moment")
            try:
                doc = self._open.get(key)
                if doc is None and data is not None:
                    doc = self._open[key] = _open(data)
                    while len(self._open) > self._keep:
                        self._open.popitem(last=False)[1].close()
                if doc is not None:
                    self._open.move_to_end(key)
                    return use(doc)
            finally:
                self._lock.release()
            data = load()  # outside the lock: a slow storage read must not hold up other pages

    def page_count(self, key: str, load: Callable[[], bytes]) -> int:
        return self._with_doc(key, load, len)

    def render(self, key: str, load: Callable[[], bytes], page: int) -> bytes:
        image = self._with_doc(key, load, lambda doc: _page_image(doc, page))
        out = io.BytesIO()
        image.save(out, format="WEBP", quality=85)
        return out.getvalue()


def _page_image(doc: pdfium.PdfDocument, page: int):
    if not 1 <= page <= len(doc):
        raise PageNotFound()
    p = doc[page - 1]
    try:
        width, height = p.get_size()
        bitmap = p.render(scale=min(_WIDTH / width, _MAX_SCALE, _MAX_SIDE / max(width, height)))
        try:
            return bitmap.to_pil()
        finally:
            bitmap.close()
    finally:
        p.close()
