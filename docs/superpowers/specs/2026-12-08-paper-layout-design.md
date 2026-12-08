# An exam-paper layout for the exported PDF

Status: draft for the instructor's approval (2026-12-08).

## Why

The exported paper is a plain list: the title, "subject - Total marks", section names, then `1. question [2]`.
The instructor wants it to look like a real question paper: a header with the exam title, duration, course
name, course code and paper name; sections; question numbers and sub-numbers; and each question's marks and
type in their own columns beside it, not in brackets. Bloom level and course outcome columns were considered and
declined by the instructor.

## Goals

- **Header**, centred at the top of both PDFs (question paper and answer key):
  - the exam title (for example "Mid-semester examination, December 2026");
  - Course: the subject's name; Course code;
  - Paper: the paper's name; Duration; Maximum marks (the paper's total, computed from its questions as in the
    question-settings design);
  - the template's instructions, one per line.
  A field that is not set is left out, never shown as a placeholder.
- **One table per section**, with a header row `No. | <section title, with "answer any k" when set> | Marks |
  Type`, and one row per question: its number, its text (MCQ options listed under it), its marks and its type
  label (for example "Short answer"). A question with parts shows its stem on the numbered row and one row per
  part with the part's label ("(a)") in the text column and the part's marks.
- **Answer key:** the same header and tables, with each question's answer, rubric (criterion and marks) and, when
  enabled, citations under the question text in the same cell.
- **Where the new fields are set:**
  - Course code: on the subject (set once; the course name is the subject's name).
  - Duration (minutes) and instructions: on the template (instructions already exist in the template spec; the
    template form gains both fields).
  - Exam title: on the paper, set in the paper builder next to the paper's name.

## Non-goals

- Bloom level and course outcome columns (declined).
- An institution name or logo in the header.
- Changing the in-app paper page, which keeps its editing cards.
- Editing course code, duration or exam title after creation from anywhere except where they are set.

## Anti-goals

- A header line with an empty or placeholder value.
- A total in the header that disagrees with the questions.
- A table that breaks the text of a long question or its options across columns, or cuts a row in half at a
  page break without repeating the column headings.
- Text the PDF font cannot show silently dropped (the existing font fallback and its error stay).

## Approaches

One sensible way: draw the header and the tables with fpdf2's table support (`pdf.table()`), which the
exporter already depends on, repeating the heading row on each page. An HTML-to-PDF renderer would add a
dependency for no gain.

## Design (decided)

- Data: `subjects.course_code` (nullable text, at most 50 characters) and `papers.exam_title` (nullable, at most
  200) in one migration; `TemplateSpec.duration_minutes` (optional positive integer) in the template's JSON.
- API: subject creation and a subject update accept `course_code`; template creation accepts
  `duration_minutes` and `instructions`; paper creation accepts `exam_title`.
- The export document (`build_export`) gains `exam_title`, `course_code`, `duration_minutes`, each question's
  `type_label`, and part marks; the total is the computed total.
- Rendering keeps the existing font configuration and fallbacks.

## Left to the builder

- Column widths, fonts and spacing; the page size stays as configured.
- Where on the subject page the course code is entered (a small field in the subject header or the members
  panel).

## Acceptance

- Tests on the export document: header fields present when set and absent when not; type labels and part marks;
  the computed total; an answer-any section's heading note.
- Tests on the PDF: it renders for a paper with parts, MCQ options and a long question that crosses a page
  (text extracted with pypdfium2 shows "No.", "Marks", "Type", the course code and "(a)"; no bracketed marks).
- On the deployed site the instructor exports a paper and checks it against the college format.
