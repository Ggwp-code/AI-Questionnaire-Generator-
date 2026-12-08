"""Assemble the export document from approved revisions and render it to PDF."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from fpdf import FPDF, FontFace
from fpdf.enums import TableHeadingsDisplay
from sqlalchemy.orm import Session

from tribunal.db.models import Document, PaperTemplate, Passage, Subject, User
from tribunal.errors import ValidationFailed
from tribunal.export.checks import ExportBlocked, current_revisions, export_problems
from tribunal.generation.blueprint import paper_total, parse_template_spec
from tribunal.runtime_config import ConfigSnapshot, ExportConfig
from tribunal.textpolicy import TextPolicy

__all__ = ["ExportBlocked", "build_export", "render_pdf"]


def _resolve(session: Session, ids: list[str]) -> list[dict]:
    out = []
    for pid in ids:
        p = session.get(Passage, pid)
        if p is None:  # export_problems vets citations; never dereference a passage that is gone
            raise ExportBlocked("Paper cannot be exported", details=[f"passage {pid} no longer exists"])
        doc = session.get(Document, p.document_id)
        out.append({"passage_id": pid, "document": doc.filename, "page": p.page_number,
                    "url": f"/api/documents/{p.document_id}/file#page={p.page_number}"})
    return out


def build_export(session: Session, paper, part: Literal["paper", "key"], snapshot: ConfigSnapshot,
                 policy: TextPolicy) -> dict:
    revisions = current_revisions(session, paper)  # read once: what is checked is what is exported
    problems = export_problems(session, paper, snapshot.config, revisions=revisions)
    if problems:
        raise ExportBlocked("Paper cannot be exported", details=problems)
    tpl = session.get(PaperTemplate, paper.template_id)
    spec = parse_template_spec(tpl.spec)
    answer_any = {s.title: s.answer_any for s in spec.sections}
    key = part == "key"
    types = snapshot.config.generation.question_types
    cite = key and snapshot.config.export.include_citations_in_answer_key
    sections: dict[str, dict] = {}
    approvals = []
    for slot, rev in revisions:
        c = rev.content
        q = {"number": slot.number, "marks": slot.marks, "question": c["question"], "options": c.get("options"),
             "type_label": types[slot.question_type].label if slot.question_type in types else slot.question_type}
        if c.get("parts"):
            q["parts"] = [{**{k: v for k, v in pt.items() if k in ("label", "question", "options")},
                           "marks": (slot.parts or [None] * len(c["parts"]))[i]}
                          for i, pt in enumerate(c["parts"])]
        if key:
            q["answer"] = c["answer"]
            q["rubric"] = c.get("rubric", [])
            for qp, pt in zip(q.get("parts", []), c.get("parts") or [], strict=True):
                qp["answer"], qp["rubric"] = pt["answer"], pt.get("rubric", [])
                if cite:
                    qp["citations"] = _resolve(session, pt.get("citations", []))
            if cite:
                q["citations"] = _resolve(session, c.get("citations", []))
            approvals.append({"number": slot.number, "revision_id": rev.id,
                              "approved_by": session.get(User, rev.approved_by).email,
                              "approved_at": rev.approved_at.isoformat()})
        sec = sections.setdefault(slot.section, {"title": slot.section, "answer_any": answer_any.get(slot.section),
                                                 "questions": []})
        sec["questions"].append(q)
    subject = session.get(Subject, paper.subject_id)
    doc = {"paper_id": paper.id, "title": paper.title, "exam_title": paper.exam_title, "subject": subject.name,
           "course_code": subject.course_code, "duration_minutes": spec.duration_minutes,
           "template": {"name": tpl.name, "version": tpl.version},
           "total_marks": paper_total([(slot.section, slot.marks) for slot, _ in revisions], answer_any),
           "instructions": spec.instructions, "sections": list(sections.values())}
    if key:
        doc["approvals"] = approvals
    return policy.clean_value(doc)[0]


def _strings(v):
    if isinstance(v, str):
        yield v
    elif isinstance(v, dict):
        for x in v.values():
            yield from _strings(x)
    elif isinstance(v, list):
        for x in v:
            yield from _strings(x)


def render_pdf(doc: dict, *, font_regular: Path | None, font_bold: Path | None, fallbacks: list[str],
               cfg: ExportConfig) -> bytes:
    if font_regular is None:
        for s in _strings(doc):
            try:
                s.encode("latin-1")
            except UnicodeEncodeError:
                raise ValidationFailed(
                    "PDF_FONT_REGULAR is required to export this paper's characters") from None
    pdf = FPDF()
    pdf.set_margins(cfg.pdf_margin_mm, cfg.pdf_margin_mm)
    pdf.set_auto_page_break(True, cfg.pdf_margin_mm)
    if font_regular is None:
        family = "Helvetica"
    else:
        family = "body"
        pdf.add_font(family, "", str(font_regular))
        pdf.add_font(family, "B", str(font_bold or font_regular))
        pdf.set_fallback_fonts(fallbacks)
    pdf.add_page()
    size = cfg.pdf_font_size

    def line(text: str, style: str = "", scale: float = 1.0, align: str = "L"):
        pdf.set_font(family, style, size * scale)
        pdf.multi_cell(0, size * scale * 0.5, text, new_x="LMARGIN", new_y="NEXT", align=align)

    # Header: only the fields that are set, never a placeholder.
    if doc.get("exam_title"):
        line(doc["exam_title"], "B", 1.4, "C")
    pdf.ln(size * 0.2)
    details = [f"Course: {doc['subject']}"]
    if doc.get("course_code"):
        details.append(f"Course code: {doc['course_code']}")
    details.append(f"Paper: {doc['title']}")
    if doc.get("duration_minutes"):
        details.append(f"Duration: {doc['duration_minutes']} minutes")
    details.append(f"Maximum marks: {doc['total_marks']:g}")
    for i in range(0, len(details), 2):
        pdf.set_font(family, "", size)
        pair = details[i:i + 2]
        half = (pdf.w - pdf.l_margin - pdf.r_margin) / 2
        pdf.cell(half, size * 0.55, pair[0])
        pdf.cell(half, size * 0.55, pair[1] if len(pair) > 1 else "", align="R", new_x="LMARGIN", new_y="NEXT")
    if doc["instructions"]:
        pdf.ln(size * 0.2)
        line("Instructions:", "B")
        for ins in doc["instructions"]:
            line(ins)

    def label(raw: str) -> str:
        return raw if raw.startswith("(") else f"({raw})"

    def options(opts) -> list[str]:
        return [f"{chr(65 + i)}. {o}" for i, o in enumerate(opts or [])]

    def key_lines(unit: dict) -> list[str]:
        if "answer" not in unit:
            return []
        out = [f"Answer: {unit['answer']}"] if unit.get("answer") else []
        out += [f"- {r['criterion']} ({r['marks']:g})" for r in unit.get("rubric", [])]
        out += [f"Source: {c['document']} p.{c['page']}" for c in unit.get("citations", [])]
        return out

    # One table per section: No. | question | Marks | Type, the heading row repeated on every page.
    for sec in doc["sections"]:
        pdf.ln(size * 0.4)
        any_note = f" (answer any {sec['answer_any']})" if sec["answer_any"] else ""
        pdf.set_font(family, "", size)
        with pdf.table(col_widths=(8, 64, 10, 18), text_align=("CENTER", "LEFT", "CENTER", "CENTER"),
                       line_height=size * 0.5, padding=1.5, repeat_headings=TableHeadingsDisplay.ON_TOP_OF_EVERY_PAGE,
                       headings_style=FontFace(emphasis="BOLD")) as table:
            head = table.row()
            for heading in ("No.", sec["title"] + any_note, "Marks", "Type"):
                head.cell(heading)
            for q in sec["questions"]:
                row = table.row()
                row.cell(str(q["number"]))
                row.cell("\n".join([q["question"], *options(q["options"]), *key_lines(q)]))
                row.cell(f"{q['marks']:g}")
                row.cell(q.get("type_label", ""))
                for pt in q.get("parts", []):
                    prow = table.row()
                    prow.cell("")
                    prow.cell("\n".join([f"{label(pt['label'])} {pt['question']}", *options(pt.get("options")),
                                          *key_lines(pt)]))
                    prow.cell(f"{pt['marks']:g}" if pt.get("marks") is not None else "")
                    prow.cell("")
    return bytes(pdf.output())
