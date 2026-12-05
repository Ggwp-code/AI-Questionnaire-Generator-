# Faculty dashboard and page restyle

Status: draft for the instructor's approval (2026-12-06).

## Why

Tribunal is the instructor's showcase project, and the first screen looks unfinished: the start page is a
"Subjects" heading, a list and one text box, so with one subject most of the screen is empty. The instructor
asked for "a normal dashboard in general, things about them, the previous papers generated"; the information
the pages show is fine, it should be "more intuitive and filling".

## Goals

- The start page becomes a dashboard about the signed-in person: their counts, their newest papers across all
  their subjects, and their subjects with how much each holds. Creating a subject moves here.
- One new endpoint, `GET /api/dashboard`, supplies everything the dashboard shows in one request.
- The other pages keep their information and get a clearer layout: a top bar with a Dashboard link, a subject
  header with counts above the tabs, coloured status labels instead of plain status words, and empty areas
  that say what to do next.

## Non-goals

- A getting-started or onboarding strip (the instructor asked for it to be left out).
- A new brand, colour palette or fonts; a component library; a marketing or landing page.
- New information that the API does not already hold (no activity feed, no charts, no per-user statistics
  beyond the counts below).
- The source page view with highlighted text, and figures in PDFs (later pieces of work, which will reuse
  this look).
- Replacing the Tailwind CDN script in `index.html`.

## Anti-goals (a failure even if it works)

- The dashboard showing a subject, document, topic or paper the user is not a member of.
- A failed request leaving a blank or half-filled screen without the server's message.
- Counts computed by different rules from the subject's own tabs, or a subject header left stale after the
  user's own change on that page.
- Sample or placeholder data (course names, fake papers) anywhere in the shipped frontend.

## Constraints (from the existing system and the faculty frontend plan)

- No emojis in any interface text, code, tests or docs.
- Every failed request shows the server's message and each of its `details` (`ErrorNotice`).
- No course, subject, topic or model names in `frontend/components/faculty/` or `frontend/services/tribunal*`.
- Same-origin requests under `/api`; the dev sign-in appears only when `VITE_AUTH_MODE === 'dev'`.
- No new runtime dependencies. `lucide-react` (already a dependency, 0.378.0) may be used for icons.
- Every input has a visible label; every action is a button or link with text (an icon never replaces the
  text).
- The look stays: Tailwind as loaded in `index.html`, its `ink`, `accent`, `warm`, `surface` and `paper`
  colours, DM Sans and Space Grotesk.

## Approaches

- **A. One new endpoint, `GET /api/dashboard` (chosen).** One request returns the counts, the newest papers
  with approval progress, and per-subject numbers; the server does the arithmetic and tests it.
- **B. Frontend only.** List subjects, then fetch each subject's documents, topics and papers (three requests
  per subject). No backend change, but it slows with every subject and cannot show approval progress, which
  no current endpoint returns.
- **C. Extend existing endpoints.** Counts on `GET /api/subjects` and a cross-subject `GET /api/papers?limit=5`.
  Two endpoints to change for no gain over A.

## Design (decided)

**Endpoint.** `GET /api/dashboard` for the signed-in user, scoped to subjects where they are a member:

```json
{
  "user": {"email": "...", "is_admin": false},
  "counts": {"subjects": 2, "documents": 3, "papers": 5, "awaiting_approval": 2},
  "recent_papers": [
    {"id": "...", "title": "...", "subject_id": "...", "subject_name": "...", "status": "drafted",
     "created_at": "...", "questions": 5, "approved": 3}
  ],
  "subjects": [
    {"id": "...", "name": "...", "role": "owner", "documents": 3, "topics": 8, "papers": 5}
  ]
}
```

- `recent_papers`: the five newest papers across the user's subjects, newest first (`created_at`, then id).
- `questions` and `approved`: the paper's slot count and how many of its slots are `approved`. Slots exist
  from the moment a paper is created (`POST /api/papers` adds them), so `questions` is meaningful in every
  status.
- `awaiting_approval`: papers with status `drafted` whose `approved` is below `questions`, across all the
  user's subjects (not only papers they created), matching `recent_papers` (my call). A paper with no slots
  is never waiting.
- `documents`: every document of the subject, whatever its status.
- `topics`: the subject's current topics, the same set its Topics tab shows (not retired, not hidden).
- `papers`: all papers of the subject.
- `subjects`: in the order of `GET /api/subjects` (creation order).
- Counts come from grouped queries, not one query per subject.

**Routes.** The route view `subjects` is renamed `dashboard` (only `route.ts` and its test use the name) and is
the default: `formatHash` returns `#/` for it, and `parseHash` maps an empty hash, `#/`, the old `#/subjects`
and any unknown hash to it, so existing links keep working (my call). The subject, tab and paper routes are unchanged.
`SubjectsPage` is replaced by the dashboard; its create-subject form moves into the dashboard's subjects
panel.

**Top bar** (in `App`, shared by every page). "Tribunal" (links to the dashboard), a "Dashboard" link, and on the right the signed-in email with
an "Admin" label when `is_admin`.

**Dashboard page** (layout of the sketch the instructor saw, without the getting-started strip):
- A heading ("Welcome back") and a row of four count tiles: Subjects, Documents, Papers, Waiting for approval.
- Two columns on wide screens, stacked on narrow ones:
  - Recent papers: each row shows the title, the subject name, a status label, approval progress
    ("3 of 5 approved") once the paper is drafted, and a relative date ("2 hours ago"), and opens the paper.
    Empty: "No papers yet. Open a subject to build one."
  - Your subjects: a card per subject with its name, role, and "3 documents, 8 topics, 5 papers" (or "No
    documents yet"), opening the subject's Library tab; below the cards, the create-subject form.
    Empty: "No subjects yet. Create one to start."
- While loading, the tiles and panels show a quiet placeholder state, not zeros.

**Status labels.** One shared `StatusBadge` component maps a status to a label and a colour, used on the
dashboard, the Library (documents), Papers list and the paper page (slots):
- documents: queued "Queued", processing "Processing", ready "Ready", failed "Failed";
- papers: queued "Queued", running "Generating", drafted "Drafted", failed "Failed";
- slots: pending "Pending", running "Generating", drafted "Drafted", needs_review "Needs review",
  approved "Approved", failed "Failed";
- an unknown status shows the raw word in the neutral colour.
Colours: neutral for queued and pending, accent for processing and running, green for ready, drafted and
approved, amber for needs review, red for failed. Every label is text; colour is never the only signal.

**Subject page.** A breadcrumb ("Dashboard / <subject name>") replaces "All subjects"; the header shows the
subject's counts from the dashboard response's entry for that subject; the tabs stay. Keeping the header in
step (my calls): the subject page fetches `GET /api/dashboard` when it opens and when the tab changes, and each
tab takes an `onChanged` callback that it calls after the user's own changes (upload, add topic, hide or
unhide a topic, create a paper), which refetches the header. When the subject is missing from the response
(an administrator opening a subject they are not a member of) the header shows no counts; when the fetch
fails, `ErrorNotice` shows the error and the tabs still work. The add-member form
moves into a small "Members" panel below the tabs' content, unchanged in behaviour.

**Library, Topics, Papers and Paper pages.** Same information and actions; status words become `StatusBadge`;
tables and lists get consistent cards, spacing and headings; each empty state says what to do next (for
example the Library: "No documents yet. Upload a PDF to start."). Icons from `lucide-react` may sit beside text
labels.

## Left to the builder

- Exact spacing, card styles and icon choices within the existing theme.
- The relative-date wording beyond the examples (a small local helper; no date library).
- How the loading placeholder looks.

## Acceptance

- Backend tests for `GET /api/dashboard`: counts, newest-five ordering across subjects, approval numbers,
  `awaiting_approval`, topics counted like the Topics tab, membership scoping (another user's subject never
  appears), and a user with no subjects (all zeros, empty lists).
- Frontend tests: the dashboard renders counts, recent papers and subject cards from a mocked response; its
  empty states; an API error shows `ErrorNotice`; creating a subject adds a card; the default and `#/subjects`
  routes open the dashboard; `StatusBadge` maps every listed status and falls back for an unknown one; the
  subject header shows the subject's counts.
- `npm run typecheck`, `npm test`, the backend suite and ruff all pass.
- On the deployed stack the instructor signs in and sees the dashboard with their subject and paper.
