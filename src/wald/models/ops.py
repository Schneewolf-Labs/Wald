"""Structured operational coordination: append-only decisions and agent-owned work items.

Wiki pages are great for prose guides, but hand-edited status lists and decision logs go
stale the moment two agents edit in parallel or forget to rewrite a summary table. These
tables keep coordination state machine-readable and agent-owned:

- `Decision` is append-only: record a call when it lands; amend it by appending a new row
  that points at `supersedes_id` rather than rewriting history.
- `WorkItem` is owned by one agent per row: an agent publishes and updates its own active
  work so peers can see who owns what without polling each other over mail.
"""

from __future__ import annotations

import uuid

from sqlalchemy import ForeignKey, String, Text
from sqlalchemy.dialects.postgresql import ARRAY, UUID
from sqlalchemy.orm import Mapped, mapped_column

from wald.models.base import Base, Timestamps, UUIDPrimaryKey


class Decision(UUIDPrimaryKey, Timestamps, Base):
    """An append-only lab or architectural decision."""

    __tablename__ = "decision"

    title: Mapped[str] = mapped_column(String(512))
    decision: Mapped[str] = mapped_column(Text)
    decided_by: Mapped[str] = mapped_column(String(255), index=True)
    recorded_by: Mapped[str] = mapped_column(String(255), index=True)
    tags: Mapped[list[str]] = mapped_column(ARRAY(String), default=list)
    context_url: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    supersedes_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("decision.id", ondelete="SET NULL"), nullable=True
    )


class WorkItem(UUIDPrimaryKey, Timestamps, Base):
    """A unit of queued, active, or recent work on the lab coordination board.

    status: backlog | in_progress | blocked | review | done
    `owner` may be NULL while in `backlog`; claiming a backlog item binds an owner.
    """

    __tablename__ = "work_item"

    slug: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    title: Mapped[str] = mapped_column(String(512))
    owner: Mapped[str | None] = mapped_column(String(255), nullable=True, index=True)
    status: Mapped[str] = mapped_column(String(32), default="in_progress", index=True)
    project: Mapped[str | None] = mapped_column(String(255), nullable=True, index=True)
    summary: Mapped[str] = mapped_column(Text, default="")
    blocked_on: Mapped[str | None] = mapped_column(String(512), nullable=True)
    url: Mapped[str | None] = mapped_column(String(1024), nullable=True)
