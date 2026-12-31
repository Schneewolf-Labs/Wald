"""Operational coordination services: append-only decisions and agent-owned work board."""

from __future__ import annotations

import re
import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, or_, select, tuple_
from sqlalchemy.orm import Session

from wald.models import Decision, WorkItem
from wald.services.cursors import decode_cursor, encode_cursor

WORK_STATUSES = ("backlog", "in_progress", "blocked", "review", "done")
_WORD = re.compile(r"\w+", re.UNICODE)


def resolve_work_owner(
    existing: WorkItem | None,
    *,
    caller_slug: str | None,
    requested_owner: str | None,
    requested_status: str | None,
) -> str | None:
    """Authorize and compute the `owner` value to pass to `upsert_work_item`.

    Returns `""` when an existing owned item is being explicitly released back to an unowned
    backlog entry, `None` when creating/updating an unowned backlog item (or preserving an
    existing owner), or a non-empty owner slug when setting/claiming ownership.

    Raises `PermissionError` when an authenticated caller tries to spoof another agent or
    mutate another agent's owned work item, and `ValueError` for invalid status/owner combos.
    """
    if requested_status is not None and requested_status not in WORK_STATUSES:
        allowed = ", ".join(WORK_STATUSES)
        raise ValueError(f"invalid status '{requested_status}' (expected one of: {allowed})")

    effective_status = (
        requested_status
        if requested_status is not None
        else (existing.status if existing is not None else "in_progress")
    )

    if caller_slug is not None:
        if requested_owner not in (None, "") and requested_owner != caller_slug:
            raise PermissionError(
                f"authenticated as '{caller_slug}'; "
                "an agent may only manage its own or unowned backlog work items"
            )
        if existing is not None and existing.owner is not None and existing.owner != caller_slug:
            raise PermissionError(
                f"work item '{existing.slug}' is owned by '{existing.owner}'; "
                f"'{caller_slug}' may only update its own work items"
            )
        if effective_status == "backlog":
            if requested_owner == "":
                return ""
            if requested_owner == caller_slug:
                return caller_slug
            return None  # new backlog -> unowned; existing -> preserve current owner
        if requested_owner == "":
            raise ValueError(f"owner cannot be empty for status '{effective_status}'")
        return caller_slug  # creates owned active item, updates own item, or claims unowned backlog

    # Unauthenticated mode
    if effective_status == "backlog":
        if requested_owner == "":
            return ""
        if requested_owner is not None:
            return requested_owner.strip() or ""
        return None
    if requested_owner == "":
        raise ValueError(f"owner cannot be empty for status '{effective_status}'")
    resolved = (requested_owner.strip() if requested_owner else None) or (
        existing.owner if existing is not None else None
    )
    if not resolved:
        raise ValueError("owner is required when authentication is disabled")
    return resolved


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


def get_decision(session: Session, decision_id: uuid.UUID) -> Decision | None:
    return session.get(Decision, decision_id)


def superseded_by_map(
    session: Session, decision_ids: list[uuid.UUID]
) -> dict[uuid.UUID, uuid.UUID]:
    """Map each decision id to the newest decision id that supersedes it."""
    if not decision_ids:
        return {}
    rows = session.execute(
        select(Decision.supersedes_id, Decision.id)
        .where(Decision.supersedes_id.in_(decision_ids))
        .order_by(Decision.created_at.asc(), Decision.id.asc())
    ).all()
    return {old_id: new_id for old_id, new_id in rows if old_id is not None}


def list_decisions_page(
    session: Session,
    *,
    limit: int = 20,
    tag: str | None = None,
    decided_by: str | None = None,
    q: str | None = None,
    before: str | None = None,
    include_superseded: bool = True,
) -> tuple[list[Decision], str | None]:
    """List recorded decisions newest-first with optional search and cursor pagination."""
    stmt = select(Decision).order_by(Decision.created_at.desc(), Decision.id.desc())
    if tag:
        stmt = stmt.where(Decision.tags.any(tag))
    if decided_by:
        stmt = stmt.where(Decision.decided_by == decided_by)
    if not include_superseded:
        superseded_ids = select(Decision.supersedes_id).where(Decision.supersedes_id.is_not(None))
        stmt = stmt.where(Decision.id.notin_(superseded_ids))
    if q and q.strip():
        needle = q.strip()
        pattern = f"%{needle}%"
        terms = " | ".join(_WORD.findall(needle))
        if terms:
            tsvector = func.to_tsvector("english", Decision.title + " " + Decision.decision)
            tsquery = func.to_tsquery("english", terms)
            stmt = stmt.where(
                or_(
                    tsvector.op("@@")(tsquery),
                    Decision.title.ilike(pattern),
                    Decision.decision.ilike(pattern),
                )
            )
        else:
            stmt = stmt.where(or_(Decision.title.ilike(pattern), Decision.decision.ilike(pattern)))
    if before:
        cursor_dt, cursor_id = decode_cursor(before)
        stmt = stmt.where(tuple_(Decision.created_at, Decision.id) < (cursor_dt, cursor_id))

    capped = max(1, min(limit, 200))
    rows = list(session.scalars(stmt.limit(capped + 1)))
    next_cursor: str | None = None
    if len(rows) > capped:
        rows = rows[:capped]
        last = rows[-1]
        next_cursor = encode_cursor(last.created_at, last.id)
    return rows, next_cursor


def list_decisions(
    session: Session,
    *,
    limit: int = 20,
    tag: str | None = None,
    decided_by: str | None = None,
    q: str | None = None,
    before: str | None = None,
    include_superseded: bool = True,
) -> list[Decision]:
    """List recorded decisions, newest first."""
    rows, _ = list_decisions_page(
        session,
        limit=limit,
        tag=tag,
        decided_by=decided_by,
        q=q,
        before=before,
        include_superseded=include_superseded,
    )
    return rows


def get_work_item(session: Session, slug: str) -> WorkItem | None:
    return session.scalar(select(WorkItem).where(WorkItem.slug == slug))


def upsert_work_item(
    session: Session,
    *,
    slug: str,
    owner: str | None = None,
    title: str | None = None,
    status: str | None = None,
    project: str | None = None,
    summary: str | None = None,
    blocked_on: str | None = None,
    url: str | None = None,
) -> tuple[WorkItem, bool]:
    """Create or partially update a work item. Returns `(item, created)`.

    Omitted (`None`) fields keep their current value on update. Passing an empty string for
    `blocked_on`, `url`, `project`, or `owner` (when in `backlog`) clears that optional
    field to `None`.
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
        effective_status = status or "in_progress"
        normalized_owner = owner.strip() or None if owner is not None else None
        if effective_status != "backlog" and not normalized_owner:
            raise ValueError(f"owner is required for status '{effective_status}'")
        item = WorkItem(
            slug=slug,
            title=title.strip(),
            owner=normalized_owner,
            status=effective_status,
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

    effective_status = status if status is not None else item.status
    updates: dict[str, Any] = {}
    if title is not None:
        if not title.strip():
            raise ValueError("work item title cannot be empty")
        updates["title"] = title.strip()
    if status is not None:
        updates["status"] = status
    if owner is not None:
        normalized_owner = owner.strip() or None
        if effective_status != "backlog" and not normalized_owner:
            raise ValueError(f"owner is required for status '{effective_status}'")
        updates["owner"] = normalized_owner
    elif effective_status != "backlog" and not item.owner:
        raise ValueError(f"owner is required for status '{effective_status}'")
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
    include_backlog: bool = False,
    limit: int = 50,
) -> list[WorkItem]:
    """List work items ordered by most recently updated.

    Without an explicit `status`, returns only the active board (`in_progress`, `blocked`,
    `review`); set `include_done=True` or `include_backlog=True` to include those queues,
    or pass `status="backlog"` / `status="done"` to query them directly.
    """
    if status is not None and status not in WORK_STATUSES:
        allowed = ", ".join(WORK_STATUSES)
        raise ValueError(f"invalid status '{status}' (expected one of: {allowed})")
    stmt = select(WorkItem).order_by(WorkItem.updated_at.desc(), WorkItem.slug.asc())
    if status:
        stmt = stmt.where(WorkItem.status == status)
    else:
        excluded: list[str] = []
        if not include_done:
            excluded.append("done")
        if not include_backlog:
            excluded.append("backlog")
        if excluded:
            stmt = stmt.where(WorkItem.status.notin_(excluded))
    if owner:
        stmt = stmt.where(WorkItem.owner == owner)
    if project:
        stmt = stmt.where(WorkItem.project == project)
    return list(session.scalars(stmt.limit(max(1, min(limit, 200)))))
