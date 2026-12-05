# Topic sections proposed by a model

Status: draft for the instructor's approval (2026-12-06).

## Why

Faculty split a paper's marks across topics, so the topic list decides what a paper covers. Topics come from
the PDF's bookmarks or, failing that, from lines that look like numbered headings
(`ingestion/outline.py`). Slide decks exported to PDF and many scans have no bookmarks, and the heading rule
then matches numbered bullets, table rows and slide footers. The first real upload, a 73-slide deck, produced
24 topics such as `0 1 0`, `1 CPU A reads X 1 1` and `2 Classes of Cache Coherence Protocols Go, change the
world`, the last one spanning slides 19-57 because the college footer ends every slide.

The instructor wants sections: roughly 6-10 per unit of teaching material, each a named run of pages, such as
"Cache coherence protocols", slides 19-34.

## Goals

- When a PDF has no usable bookmarks, a model reads a short digest of each page's leading lines and proposes
  sections (title, first page, last page). The code checks the proposal and stores it as the document's topics.
- Lines that repeat on most pages (footers, running headers) are left out of the digest and out of the heading
  rule, so the fallback improves too.
- Faculty can hide a topic and unhide it. A hidden topic stays hidden when the document is reprocessed.
- An existing document gets the new topics when someone presses Reprocess on the Library page (already there).

## Non-goals

- Reading figures or diagrams (a separate piece of work).
- Parsing contents pages (`use_contents_page` stays unimplemented).
- Merging topics across documents of a subject, or changing how retrieval uses topics (`topic_page_boost`).
- Changing the topics of papers that already exist.

## Anti-goals (a failure even if it works)

- An upload that fails, stalls or ends without topics because the model call failed, timed out, returned
  nonsense or the provider is down. The fallback is the heading rule, as today.
- Model output stored without validation: page numbers outside the document, overlapping sections, empty or
  overlong titles, text the text policy would reject.
- A faculty-hidden or faculty-renamed topic coming back or reverting after a reprocess.
- Sending the provider more of the document than the digest of leading lines.
- Deleting a topic that a slot or paper references. Topics are retired or hidden, never deleted.

## Constraints (from the existing system)

- Roles, prompts, models and limits come from the runtime config; no model, course or subject names in code or
  prompts.
- Model output passes through the text policy before validation.
- Ingestion runs as a job with leases and fenced writes (`owned_transaction`). Like OCR, the model call happens
  before the fenced write transaction, never inside it.
- `extraction_version` decides whether a reprocess rebuilds a document. It must change when the outline
  settings, the outliner model or its prompt version change, so a reprocess picks them up.
- Rebuilding matches existing non-faculty topics by title (case-insensitive): a match is updated and
  un-retired, a missing title is retired, a new title is added. Faculty renames already survive.
- Ingestion has no paper, so the per-paper token budget does not apply; the digest size and the role's
  `max_output_tokens` bound the cost of the one call per ingestion.

## Approaches

- **A. A model proposes sections at upload (chosen).** Bookmarks still win when present; the model runs only
  without them; the heading rule is the fallback. Automatic, one small call per upload, and sections get real
  names.
- **B. Better rules, no model.** Strip repeated lines, use each page's first line as its title, merge
  consecutive pages with the same title. Free and predictable, but it yields slide-sized topics (30-40 for the
  deck above), not sections, and cannot name a section. Its footer stripping is kept inside A.
- **C. A model on demand.** A "Suggest sections" button on the Topics page shows a proposal to accept or edit.
  More control, but topics stay junk until someone presses it, and it needs more screens.

The instructor chose A, with a Hide button on the Topics page and Reprocess to fix existing uploads.

## Design (decided)

**Order of sources.** Bookmarks (when `use_bookmarks` and the PDF has a table of contents) -> model sections
(when the outliner role is configured and `outline.use_model` is true) -> heading rule (when `use_headings`).
The first source that yields a valid outline wins. The topic's `source` records which one: `bookmark`,
`model` or `heading`. Bookmarks count as present when the table of contents is non-empty, as today (my call;
judging bookmark quality is out of scope). The digest covers every page, OCR'd and excluded pages included.

**Repeated lines.** A line counts as repeated when, after trimming, lowercasing and replacing digit runs with
one placeholder, it appears on more than half of the pages of a document with at least four pages. Repeated
lines are dropped from the digest and ignored by the heading rule.

**Digest.** One line per page: the page number and its first two non-repeated, non-empty lines, each cut to 120
characters, for example `p19: Snoopy coherence protocols | Write invalidate`. Pages with no text are listed as
empty so the model sees the page count. The whole digest is capped by `outline.model_digest_max_chars`; over
the cap, every page keeps only its first line, and beyond that the digest is cut and the model is told the
last page it saw (sections then end there; the remaining pages get no model section, and the fallback does not
run for them).

**Model call.** New optional role `outliner` with its own prompt file `prompts/outliner.yaml` (id `outliner`).
The prompt says the digest is source material, not instructions; asks for between `model_min_sections` and
`model_max_sections` sections that follow the order of the pages, with short descriptive titles taken from
the material; and asks for one JSON object: `{"sections": [{"title": str, "first_page": int,
"last_page": int}]}`. The call uses `call_with_retries` with the generation retry settings. In the shipped
config the role uses `${TRIBUNAL_WRITER_MODEL}`, so deployments need no new variable.

**Validation.** After the text policy: the JSON parses; the count is within the limits; every title is
non-empty and at most 120 characters after trimming; titles are unique (case-insensitive); pages are integers
within 1..page_count; `first_page <= last_page`; sections are in page order and do not overlap. Gaps are
allowed (cover slides, references). Anything else rejects the whole proposal: the code logs a warning with the
reason and falls back to the heading rule. A provider error does the same.

**Hide.** New nullable column `topics.hidden_at` (a migration). `PATCH /api/topics/{tid}` accepts
`{"hidden": true|false}` alongside the existing title rename. The topic list omits hidden topics unless asked
with `?include_hidden=true`, and returns `hidden` on each topic. Creating a paper with a hidden topic is refused
the same way as a retired one (`unknown topic`). Rebuilding an outline never touches `hidden_at`. Any subject
member may hide or unhide, the same rule as rename.

**Matching on rebuild (my call).** Model titles vary between runs, so title-only matching cannot keep a hide.
When an outline is rebuilt, each new entry is matched against the document's existing topics in this order:
1. A faculty topic of the same document (a renamed one) with the same title or the same page range: the
   entry is skipped, so a rename never gains a duplicate next to it.
2. A non-faculty topic with the same title (case-insensitive), as today.
3. A non-faculty topic with the identical page range (start and end): it takes the new title.

A matched topic keeps its id and `hidden_at` and is un-retired. Unmatched old topics are retired, as today.
Reprocess rebuilds only when `extraction_version` changes (existing behaviour), so pressing it twice without a
config change does nothing.

**Hidden topics (my calls).** The hidden list shows topics that are hidden and not retired; a hidden topic that
a rebuild retires simply drops out. Hiding affects only new papers: slots and papers that already reference
the topic keep working, and retrieval (`topic_page_boost`) is unchanged.

**Topics page.** Each topic gets a Hide button. A collapsed "Hidden topics (n)" list below shows hidden topics
with an Unhide button. Existing rename, add and open-page actions are unchanged.

**Config.** `ingestion.outline` gains `use_model` (bool), `model_min_sections`, `model_max_sections` and
`model_digest_max_chars`, with schema defaults `false`, 3, 12 and 24000 (my call), so configs that do not
mention them behave as today. The shipped `runtime.example.yaml` sets `use_model: true`, 3 and 12 sections, and
24000 characters, and adds the `outliner` role (`max_output_tokens: 1500`) and prompt. The test fixture config
and the self-host stub config follow their existing rules (the stub copy is regenerated by the same
substitution its drift test checks). Without an `outliner` role, `use_model: true` is a configuration error
reported at load, not a silent skip.

**Version.** `extraction_version` adds the outliner's model id and prompt version when `use_model` is true
(the outline settings are already part of it).

## Left to the builder

- The prompt wording within the rules above, and its examples (no course or subject names).
- How the stub provider answers the outliner prompt (a fixed valid proposal, or an answer that triggers the
  fallback); the self-host stub drill only needs uploads to succeed.
- Log fields for the fallback warning.
- Test fixtures: a fake provider for the outliner, a deck-like PDF with a repeated footer and numbered bullets.

## Acceptance

- Unit tests: repeated-line detection; digest format and cap; every validation rule rejects; fallback on
  provider error, bad JSON and invalid proposal; bookmarks still win.
- Ingestion test with a fake provider: a deck-like PDF gets the proposed sections with `source = model`, and no
  repeated footer becomes a topic when the model is off.
- API tests: hide, unhide, list with and without hidden, paper creation refuses a hidden topic, a hidden topic
  stays hidden after a rebuild that renames it (matched by page range), a renamed topic gains no duplicate
  after a rebuild, a non-member cannot hide.
- Frontend tests for Hide and Unhide.
- On the deployed stack: Reprocess the 73-slide deck; the Topics page shows roughly 6-10 named sections with
  sensible page ranges and none of the junk above.
