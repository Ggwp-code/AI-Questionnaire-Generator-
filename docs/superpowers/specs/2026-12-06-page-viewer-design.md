# In-page page viewer

Status: draft for the instructor's approval (2026-12-06).

## Why

Every "Open" or "Open page" button sends the faculty member to a new browser tab holding the whole PDF, which
breaks the flow of checking a question against its source. The instructor wants the page shown inside the
current page instead: first in place, with an Enlarge button that turns it into a floating window, and a
Minimize button on the window. Highlighting the cited text was considered and dropped by the instructor.

## Goals

- The citation "Open page" (paper page), the topic "Open page" (Topics tab) and the document "Open"
  (Library tab) show the page inside the app instead of opening a tab.
- The viewer has three states: in place (directly below what was clicked), floating (an enlarged window over
  the page) and minimized (a small bar). It moves between them with Enlarge, Minimize, Restore and Close.
- Prev and Next move through the document's pages; the title shows the file name and "Page N of M".
- The server sends one page at a time as an image, so the viewer behaves the same in every browser, phones
  included, and a large book is never downloaded whole to look at one page.

## Non-goals

- Highlighting the cited text (dropped by the instructor).
- Zooming or panning inside the page beyond what the enlarged window gives.
- Text selection or search inside the viewer.
- Exported papers: they keep opening as a whole PDF in a new tab (`openPdf`), since that is a download, not
  source checking.
- Several viewers at once.

## Anti-goals (a failure even if it works)

- A page of a document the user cannot reach (not a member of its subject) being rendered for them.
- The viewer covering the page with no way to get it out of the way (every state has Minimize or Close).
- Rendering a page from an untrusted PDF without limits on the image size the server produces.

## Constraints

- The PDF library already in the backend (pypdfium2) renders pages; Pillow (already a dependency) encodes
  them. No new backend or frontend dependency.
- pdfium is not safe to call from several threads at once, and FastAPI runs sync endpoints in a thread pool:
  rendering is serialized by a lock in the API process. Under the same lock the renderer keeps the two most
  recently used documents open (keyed by document id), so paging through one document does not re-read the
  whole file for every page; older ones are closed (my call).
- Uploaded PDFs reach the API only from signed-in, allow-listed faculty; pdfium (Chrome's PDF engine) already
  parses the same files in the worker during ingestion. Rendering in the API process adds that parsing to the
  internet-facing service; the output size is capped (below) and the page number is checked against the real
  page count.
- Faculty frontend rules: no emojis; errors through `ErrorNotice`; every action a button with text; inputs
  labelled; the existing theme; `lucide-react` icons only beside text.
- Requests go through the existing API client (`X-Dev-User` in dev builds, the Access header in production),
  so images are fetched as blobs and shown through object URLs, not plain `<img src="/api/...">`.

## Approaches

- **A. The browser's own PDF viewer embedded in the panel.** No backend change; free scrolling and zoom. But
  Android usually downloads the file instead, iPhones show only the first page, large books download whole
  each time, and the look differs per browser.
- **B. The server renders one page at a time as an image (chosen).** Works the same everywhere, light on slow
  connections, looks like part of Tribunal; costs a small backend endpoint and gives no free zoom.

## Design (decided)

**Endpoints** (both in `api/routers/documents.py`, both behind `require_member` on the document's subject):

- `GET /api/documents/{did}`: the document's JSON as the Library lists it (`_doc_json`), so the viewer knows the
  file name and page count from only a document id. When `page_count` is not recorded yet (a document still
  queued or processing, or one that failed), the endpoint fills it from the PDF itself (my call).
- `GET /api/documents/{did}/pages/{n}`: page `n` (1-based) as a WebP image (`image/webp`, quality 85), rendered
  at a scale that makes the page 1400 pixels wide, capped at 3x the page's own size and at 2000 pixels on
  either side; `Cache-Control: private, max-age=3600`. A page number outside 1..page count is a 404 with the
  message "page not found". A file pdfium cannot open is the existing `ValidationFailed` ("file is not a
  readable PDF"). The page count comes from the PDF itself, so a document still processing can be viewed.

**Viewer state** (frontend). One viewer for the whole app, held in a React context provided by `App`:
`{ documentId, page, owner, mode }`, where `owner` names the place that opened it (for example
`citation:<question number>:<passage id>`, so a passage cited under two questions opens under the one clicked;
`topic:<topic id>`; `document:<document id>`) and `mode` is `inline`, `floating` or
`minimized`. Opening a page replaces whatever was open. A component shows the in-place panel only when the
viewer's `owner` matches its own key; the floating window and the minimized bar are drawn once, by the
provider, over the page. If the in-place panel's owner unmounts while the viewer is in place (a tab switch,
leaving the page), the viewer closes; a floating or minimized viewer is not tied to an owner and stays (my
call).

**In place.** Directly below what was clicked (Enlarge moves the viewer to floating and the in-place panel goes
away; getting it back in place means opening it again from its button, my call): under the passage on the paper page; as a full-width row
under the topic's or document's row in the Topics and Library tables. Its header shows the file name and
"Page N of M" with Enlarge and Close; the page image below; Prev and Next under it.

**Floating.** A window (about 60% of the viewport, at most 900 by 1100 pixels) over the page: a title bar with
the file name and "Page N of M", Minimize and Close; the page image scaled to fit; Prev and Next. Dragged by
its title bar (pointer events, kept inside the viewport), resizable from its corner. Escape closes it. It is
a non-modal dialog (`role="dialog"`, labelled by its title); the page behind stays usable. On narrow screens
(below Tailwind's `sm`, 640 pixels) it is a full-screen sheet without dragging or resizing; on wider touch
screens the title bar uses `touch-action: none` so dragging works with a finger (my calls).

**Minimized.** A small bar in the bottom-right corner (full width along the bottom on narrow screens): "<file name>, page N" with Restore (back to floating) and
Close.

**Pages.** Prev and Next cover the whole document; a topic opens at its first page but is not a limit (my call).
Prev is disabled on page 1 and Next on the last page; the left and right arrow keys do the same
while the viewer has focus. Each page image is fetched once per viewer session and kept as an object URL in a
small cache, revoked when the viewer closes. While a page loads, the previous image stays with a quiet loading
note; a failed page shows `ErrorNotice` inside the viewer. The image's alt text is "Page N of <file name>".

**Replacing new tabs.** `PassageViewer`, `TopicsPage` and `LibraryPage` call the viewer instead of `openPdf`.
`openPdf` stays for exported papers only.

## Left to the builder

- Exact sizes, shadows and transitions of the panel, window and bar within the theme.
- The drag implementation details and how the window is clamped to the viewport.
- Test fixtures for page images (a tiny PDF made in the test, as the existing PDF fixtures do).

## Acceptance

- Backend tests: a page renders as `image/webp` with the expected width for a known page size; the size caps
  hold for a huge page; page 0 and page count + 1 are 404; a non-member gets the same 404 as other document
  routes; `GET /api/documents/{did}` returns the file name and page count; renders from two threads at once
  succeed (the lock).
- Frontend tests: each of the three places opens the in-place panel instead of a tab; Enlarge, Minimize,
  Restore and Close move between the states; opening another page replaces the first; Prev and Next fetch the
  neighbouring pages and stop at the ends; Escape closes the floating window; a failed page shows the server's
  message; object URLs are revoked on close.
- On the deployed stack the instructor opens a cited page, enlarges it, drags it, minimizes and restores it.
