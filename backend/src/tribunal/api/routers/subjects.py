"""Identity, subjects and their members."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy import case, func, select
from sqlalchemy.orm import Session

from tribunal.api.auth import get_or_create_user
from tribunal.api.deps import DB, current_user, get_ctx, require_member
from tribunal.context import AppContext
from tribunal.db.models import Document, Paper, PaperTemplate, Slot, Subject, SubjectMember, Topic, User
from tribunal.errors import Forbidden

router = APIRouter(prefix="/api")


class Named(BaseModel, extra="forbid"):
    name: str = Field(min_length=1, max_length=300)
    course_code: str | None = Field(None, max_length=50)


class SubjectPatch(BaseModel, extra="forbid"):
    course_code: str | None = Field(max_length=50)  # required: null clears it, a missing field is refused


def _code(value: str | None) -> str | None:
    return (value or "").strip() or None  # a blank code is no code


class MemberIn(BaseModel, extra="forbid"):
    email: str = Field(min_length=3, max_length=320)


@router.get("/me")
def me(user: User = Depends(current_user)) -> dict:
    return {"id": user.id, "email": user.email, "is_admin": user.is_admin}


@router.post("/subjects", status_code=201)
def create_subject(body: Named, user: User = Depends(current_user), session: Session = DB) -> dict:
    subject = Subject(name=body.name.strip(), course_code=_code(body.course_code), owner_id=user.id)
    session.add(subject)
    session.flush()
    session.add(SubjectMember(subject_id=subject.id, user_id=user.id, role="owner"))
    return {"id": subject.id, "name": subject.name, "course_code": subject.course_code, "role": "owner"}


@router.patch("/subjects/{sid}")
def update_subject(sid: str, body: SubjectPatch, user: User = Depends(current_user), session: Session = DB) -> dict:
    subject = require_member(session, sid, user)
    mine = session.get(SubjectMember, (sid, user.id))
    if not (mine is not None and mine.role == "owner") and not user.is_admin:
        raise Forbidden("only the subject owner can change its details")
    subject.course_code = _code(body.course_code)
    return {"id": subject.id, "name": subject.name, "course_code": subject.course_code,
            "role": mine.role if mine else "admin"}


@router.get("/subjects")
def list_subjects(user: User = Depends(current_user), session: Session = DB) -> list[dict]:
    rows = session.execute(
        select(Subject, SubjectMember.role).join(SubjectMember, SubjectMember.subject_id == Subject.id)
        .where(SubjectMember.user_id == user.id).order_by(Subject.created_at, Subject.id)
    )
    return [{"id": s.id, "name": s.name, "course_code": s.course_code, "role": role} for s, role in rows]


@router.post("/subjects/{sid}/members", status_code=201)
def add_member(sid: str, body: MemberIn, user: User = Depends(current_user), session: Session = DB,
               ctx: AppContext = Depends(get_ctx)) -> dict:
    subject = require_member(session, sid, user)
    mine = session.get(SubjectMember, (sid, user.id))
    if not (mine is not None and mine.role == "owner") and not user.is_admin:
        raise Forbidden("only the subject owner can add members")
    member = get_or_create_user(session, ctx, body.email)
    if session.get(SubjectMember, (sid, member.id)) is None:
        session.add(SubjectMember(subject_id=subject.id, user_id=member.id, role="member"))
    return {"subject_id": sid, "email": member.email}


@router.get("/subjects/{sid}/papers")
def list_papers(sid: str, user: User = Depends(current_user), session: Session = DB) -> list[dict]:
    require_member(session, sid, user)
    rows = session.execute(
        select(Paper, PaperTemplate).join(PaperTemplate, PaperTemplate.id == Paper.template_id)
        .where(Paper.subject_id == sid).order_by(Paper.created_at.desc(), Paper.id.desc()))
    return [{"id": p.id, "title": p.title, "status": p.status, "created_at": p.created_at,
             "template": {"name": t.name, "version": t.version}} for p, t in rows]


@router.get("/options")
def options(_: User = Depends(current_user), ctx: AppContext = Depends(get_ctx)) -> dict:
    cfg = ctx.snapshot.config
    return {
        "question_types": [{"key": k, "label": v.label} for k, v in cfg.generation.question_types.items() if v.enabled],
        "bloom_levels": [{"key": b.key, "label": b.label} for b in cfg.generation.bloom_levels],
        "difficulty_levels": [{"key": d.key, "label": d.label} for d in cfg.generation.difficulty_levels],
        "default_ocr_languages": cfg.ingestion.ocr.languages,
    }


@router.get("/dashboard")
def dashboard(user: User = Depends(current_user), session: Session = DB) -> dict:
    """Counts, the newest papers and per-subject numbers, for the subjects the user is a member of."""
    rows = session.execute(
        select(Subject, SubjectMember.role).join(SubjectMember, SubjectMember.subject_id == Subject.id)
        .where(SubjectMember.user_id == user.id).order_by(Subject.created_at, Subject.id)).all()
    ids = [s.id for s, _ in rows]

    def per_subject(model, *where) -> dict[str, int]:
        return dict(session.execute(select(model.subject_id, func.count()).where(model.subject_id.in_(ids), *where)
                                    .group_by(model.subject_id)).all())

    documents = per_subject(Document)
    topics = per_subject(Topic, Topic.retired_at.is_(None), Topic.hidden_at.is_(None))  # as the Topics tab lists
    papers = per_subject(Paper)
    progress = {pid: (total, int(approved or 0)) for pid, total, approved in session.execute(
        select(Slot.paper_id, func.count(), func.sum(case((Slot.status == "approved", 1), else_=0)))
        .join(Paper, Paper.id == Slot.paper_id).where(Paper.subject_id.in_(ids)).group_by(Slot.paper_id))}
    drafted = session.scalars(select(Paper.id).where(Paper.subject_id.in_(ids), Paper.status == "drafted")).all()
    waiting = sum(1 for pid in drafted if progress.get(pid, (0, 0))[1] < progress.get(pid, (0, 0))[0])
    recent = session.execute(
        select(Paper, Subject.name).join(Subject, Subject.id == Paper.subject_id).where(Paper.subject_id.in_(ids))
        .order_by(Paper.created_at.desc(), Paper.id.desc()).limit(5)).all()
    return {
        "user": {"email": user.email, "is_admin": user.is_admin},
        "counts": {"subjects": len(ids), "documents": sum(documents.values()), "papers": sum(papers.values()),
                   "awaiting_approval": waiting},
        "recent_papers": [{"id": p.id, "title": p.title, "subject_id": p.subject_id, "subject_name": name,
                           "status": p.status, "created_at": p.created_at,
                           "questions": progress.get(p.id, (0, 0))[0], "approved": progress.get(p.id, (0, 0))[1]}
                          for p, name in recent],
        "subjects": [{"id": s.id, "name": s.name, "role": role, "documents": documents.get(s.id, 0),
                      "topics": topics.get(s.id, 0), "papers": papers.get(s.id, 0)} for s, role in rows],
    }
