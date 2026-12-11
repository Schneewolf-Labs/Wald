"""Operational coordination services: append-only decisions and agent-owned work board."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from wald.models import Decision, WorkItem

WORK_STATUSES = ("in_progress", "blocked", "review", "done")


def log_decision(
    session: Session,
    *,
    title: str,
    decision: str,
    decided_by: str,
    recorded_by: str,
    tags: list[str] | None = None,
    context_url: str | None = None,
    supersedes_id: uuid.UUID | None = None,
) -> Decision:
    """Append a new decision row. Decisions are never mutated in place."""
    if not title.strip():
        raise ValueError("decision title cannot be empty")
    if not decision.strip():
        raise ValueError("decision text cannot be empty")
    if supersedes_id is not None and session.get(Decision, supersedes_id) is None:
        raise ValueError(f"supersedes_id '{supersedes_id}' does not match any existing decision")
    now = datetime.now(UTC)
    row = Decision(
        title=title.strip(),
        decision=decision.strip(),
        decided_by=decided_by.strip(),
        recorded_by=recorded_by.strip(),
        tags=list(tags or []),
        context_url=context_url or None,
        supersedes_id=supersedes_id,
        created_at=now,
        updated_at=now,
    )
    session.add(row)
    session.flush()
    return row


def list_decisions(
    session: Session,
    *,
    limit: int = 20,
    tag: str | None = None,
    decided_by: str | None = None,
) -> list[Decision]:
    """List recorded decisions, newest first."""
    stmt = select(Decision).order_by(Decision.created_at.desc(), Decision.id.desc())
    if tag:
        stmt = stmt.where(Decision.tags.any(tag))
    if decided_by:
        stmt = stmt.where(Decision.decided_by == decided_by)
    return list(session.scalars(stmt.limit(max(1, min(limit, 200)))))


def get_work_item(session: Session, slug: str) -> WorkItem | None:
    return session.scalar(select(WorkItem).where(WorkItem.slug == slug))


def upsert_work_item(
    session: Session,
    *,
    slug: str,
    owner: str,
    title: str | None = None,
    status: str | None = None,
    project: str | None = None,
    summary: str | None = None,
    blocked_on: str | None = None,
    url: str | None = None,
) -> tuple[WorkItem, bool]:
    """Create or partially update a work item. Returns `(item, created)`.

    Omitted (`None`) fields keep their current value on update. Passing an empty string for
    `blocked_on`, `url`, or `project` clears that optional field to `None`.
    """
    slug = slug.strip()
    if not slug:
        raise ValueError("work item slug cannot be empty")
    if status is not None and status not in WORK_STATUSES:
        allowed = ", ".join(WORK_STATUSES)
        raise ValueError(f"invalid status '{status}' (expected one of: {allowed})")

    now = datetime.now(UTC)
    item = get_work_item(session, slug)
    if item is None:
        if not title or not title.strip():
            raise ValueError(f"title is required when creating new work item '{slug}'")
        item = WorkItem(
            slug=slug,
            title=title.strip(),
            owner=owner,
            status=status or "in_progress",
            project=project or None,
            summary=summary or "",
            blocked_on=blocked_on or None,
            url=url or None,
            created_at=now,
            updated_at=now,
        )
        session.add(item)
        session.flush()
        return item, True

    updates: dict[str, Any] = {}
    if title is not None:
        if not title.strip():
            raise ValueError("work item title cannot be empty")
        updates["title"] = title.strip()
    if status is not None:
        updates["status"] = status
    if project is not None:
        updates["project"] = project or None
    if summary is not None:
        updates["summary"] = summary
    if blocked_on is not None:
        updates["blocked_on"] = blocked_on or None
    if url is not None:
        updates["url"] = url or None

    changed = False
    for key, value in updates.items():
        if getattr(item, key) != value:
            setattr(item, key, value)
            changed = True
    if changed:
        item.updated_at = now
    session.flush()
    return item, False


def list_work_items(
    session: Session,
    *,
    status: str | None = None,
    owner: str | None = None,
    project: str | None = None,
    include_done: bool = False,
    limit: int = 50,
) -> list[WorkItem]:
    """List work items ordered by most recently updated."""
    if status is not None and status not in WORK_STATUSES:
        allowed = ", ".join(WORK_STATUSES)
        raise ValueError(f"invalid status '{status}' (expected one of: {allowed})")
    stmt = select(WorkItem).order_by(WorkItem.updated_at.desc(), WorkItem.slug.asc())
    if status:
        stmt = stmt.where(WorkItem.status == status)
    elif not include_done:
        stmt = stmt.where(WorkItem.status != "done")
    if owner:
        stmt = stmt.where(WorkItem.owner == owner)
    if project:
        stmt = stmt.where(WorkItem.project == project)
    return list(session.scalars(stmt.limit(max(1, min(limit, 200)))))
