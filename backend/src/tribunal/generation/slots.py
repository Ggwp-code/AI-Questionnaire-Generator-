"""Generate one slot through the staged pipeline and record how it ended."""

from __future__ import annotations

from datetime import datetime, timedelta

from tribunal.context import AppContext
from tribunal.db.models import Paper, Slot
from tribunal.db.types import utcnow
from tribunal.generation.calls import BudgetExhausted
from tribunal.generation.pipeline import _Stop, run_pipeline
from tribunal.generation.providers.base import ProviderError
from tribunal.jobs.queue import ClaimedJob, owned_transaction
from tribunal.runtime_config import ConfigSnapshot


def _finish(ctx: AppContext, slot_id: str, status: str, detail: str | None, owner: ClaimedJob | None = None) -> None:
    with owned_transaction(ctx.session_factory, owner) as s:
        slot = s.get(Slot, slot_id)
        slot.status, slot.status_detail = status, detail
        if status in ("drafted", "needs_review"):
            paper = s.get(Paper, slot.paper_id)
            if paper.first_question_at is None:
                paper.first_question_at = utcnow()


def generate_slot(ctx: AppContext, snapshot: ConfigSnapshot, slot_id: str, *,
                  deadline: datetime | None = None, owner: ClaimedJob | None = None) -> None:
    """`deadline` belongs to the current generation run; by default it starts with this slot."""
    deadline = deadline or utcnow() + timedelta(seconds=snapshot.config.budgets.paper_deadline_seconds)
    try:
        status, detail = run_pipeline(ctx, snapshot, slot_id, deadline, owner)
    except (ProviderError, BudgetExhausted, _Stop) as exc:
        status, detail = "failed", str(exc)
    _finish(ctx, slot_id, status, detail, owner)
