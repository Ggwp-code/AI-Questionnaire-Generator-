"""One PDF page at a time as a WebP image, for the in-app page viewer."""

from __future__ import annotations

import io
import threading
from collections import OrderedDict
from collections.abc import Callable

import pypdfium2 as pdfium

from tribunal.errors import NotFound
from tribunal.ingestion.pdf import _open

_WIDTH = 1400  # pixels across for an ordinary page
_MAX_SCALE = 3.0  # never more than 3x the page's own size
_MAX_SIDE = 2000  # pixels on either side, whatever the page size


class PageNotFound(NotFound):
    def __init__(self):
        super().__init__("page not found")


class PageRenderer:
    """Renders pages of stored PDFs. pdfium is not thread-safe, so every call holds one lock; the most
    recently used documents stay open so paging through one does not re-read the file each time."""

    def __init__(self, keep: int = 2):
        self._keep = keep
        self._lock = threading.Lock()
        self._open: OrderedDict[str, pdfium.PdfDocument] = OrderedDict()

    def _doc(self, key: str, load: Callable[[], bytes]) -> pdfium.PdfDocument:
        if key in self._open:
            self._open.move_to_end(key)
            return self._open[key]
        doc = _open(load())
        self._open[key] = doc
        while len(self._open) > self._keep:
            self._open.popitem(last=False)[1].close()
        return doc

    def page_count(self, key: str, load: Callable[[], bytes]) -> int:
        with self._lock:
            return len(self._doc(key, load))

    def render(self, key: str, load: Callable[[], bytes], page: int) -> bytes:
        with self._lock:
            doc = self._doc(key, load)
            if not 1 <= page <= len(doc):
                raise PageNotFound()
            p = doc[page - 1]
            try:
                width, height = p.get_size()
                scale = min(_WIDTH / width, _MAX_SCALE, _MAX_SIDE / max(width, height))
                bitmap = p.render(scale=scale)
                try:
                    image = bitmap.to_pil()
                finally:
                    bitmap.close()
            finally:
                p.close()
        out = io.BytesIO()
        image.save(out, format="WEBP", quality=85)
        return out.getvalue()
