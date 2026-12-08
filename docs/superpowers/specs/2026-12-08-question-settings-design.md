# Changing a question's type, marks and difficulty

Status: draft for the instructor's approval (2026-12-08).

## Why

A question's type, marks and difficulty are fixed by the template when the paper is made; Edit can change only
the text. The instructor wants to change all three from Edit ("length" means the type: MCQ, short answer, long
answer and so on).

## Goals

- **Edit gains three controls:** Type (the enabled question types from `GET /api/options`), Marks, and
  Difficulty (the configured difficulty levels). For a question with parts, Marks is one number per part and
  the question's marks are their sum.
- **The form follows the type:** MCQ shows the option boxes and the correct-answer choice; the other types
  show answer and rubric, as today. A running total ("Rubric marks: 3 of 4") shows whether the rubric matches
  the marks; Save is refused with the usual error list until the content fits the new settings.
- **Save** stores the new settings on the question together with the new text, as one change.
- **Regenerate with these settings** stores the new settings and asks the model for a new question of that
  type, marks and difficulty on the same topic, exactly as today's Regenerate does.
- **Totals follow:** the paper's total marks is computed from its questions (the PDF header, the paper page),
  not taken from the template.

## Non-goals

- Changing Bloom level, topic, section or number; adding or removing questions or parts.
- A history of earlier settings (every earlier version of the text is still kept).
- Changing the template itself.

## Anti-goals

- Settings saved with content that does not fit them (a rubric that does not add up, an MCQ without its
  options, a part count that does not match).
- A numerical, trace or computational MCQ question released without a fresh check after its type or text
  changed: such a question goes to "Needs review", as edits to those types do today.
- A total that disagrees with the questions it is made of.
- Changing a question while it is being generated (refused, as today).

## Approaches

- **A. Change the question's own settings (chosen).** Each question (slot) already carries `question_type`,
  `marks`, `parts` and `difficulty`, and generation, checks, verification, the dashboard and the export read
  them there; Save and Regenerate update them. Earlier settings are not kept.
- **B. Settings on each version of the question.** Every version records its own settings; every reader
  (generation, checks, verification, dashboard, export) would read them from the current version. Much more
  change for a history nobody asked for.

## Design (decided)

- `PATCH`-style change through the existing routes:
  - `POST /api/papers/{pid}/slots/{n}/edit` accepts an optional `settings` object next to `content`:
    `{question_type, difficulty, marks}` or `{question_type, difficulty, parts}` (one of `marks` or `parts`,
    matching whether the question has parts). The content is checked against the new settings with the
    existing `check_draft`; only when it passes are the slot's settings and the new revision saved, in one
    transaction.
  - `POST /api/papers/{pid}/slots/{n}/regenerate` accepts the same optional `settings` body; it stores them and
    queues the regeneration exactly as today.
  - Validation: `question_type` must be an enabled type; `difficulty` a configured level; `marks` and each part
    a positive integer; `parts` keeps the question's part count. Errors use the usual 422 with details.
- After either route, a computational type (numerical, trace, computational MCQ) is checked again: an edit
  goes to "Needs review" as today; a regeneration runs the full pipeline, verification included.
- **Totals (my call):** a paper's total is the sum of its questions' marks; in a section where students answer
  any `k` of its questions, the section counts as the sum of its `k` highest-marked questions (the most a
  student can score there). The PDF header and the paper page use this total.
- **Re-approval:** a saved change is a new revision, so the question needs approving again, as with any edit.

## Left to the builder

- The exact layout of the three controls in the editor and the wording of the running rubric total.
- Whether changing Type in the form clears fields that the new type does not use (for example options when
  leaving MCQ) or keeps them hidden until Save.

## Acceptance

- API tests: a type change with fitting content saves both; content that does not fit is refused and nothing
  changes; an unknown type or difficulty is refused; a parts question keeps its part count; a regeneration with
  settings stores them and queues one job; a computational type after an edit is "Needs review"; a question
  being generated is refused; the paper total follows a marks change, including an answer-any section.
- Frontend tests: the controls show the current settings; picking MCQ shows the option boxes; the rubric total
  updates as marks change; Save sends `settings` with `content`; "Regenerate with these settings" sends them.
- On the deployed site the instructor changes a short answer into a 4-mark MCQ and back.
