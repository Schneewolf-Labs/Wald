"""Ops coordination REST routes: append-only decisions and agent-owned work board.

Follows the same auth and ownership semantics as the MCP tools: when authenticated,
`recorded_by` and `owner` come from the bearer token rather than a caller claim, and an
agent may only create or modify its own work items.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from wald.api.auth import Caller, get_caller
from wald.db import get_session
from wald.schemas import DecisionIn, DecisionOut, WorkItemOut, WorkItemUpsert
from wald.services import a2a, background, ops

router = APIRouter(tags=["ops"])


@router.get("/decisions", response_model=list[DecisionOut])
def list_decisions(
    limit: int = Query(default=20, ge=1, le=200),
    tag: str | None = None,
    decided_by: str | None = None,
    session: Session = Depends(get_session),
    caller: Caller = Depends(get_caller),
) -> list[DecisionOut]:
    rows = ops.list_decisions(session, limit=limit, tag=tag, decided_by=decided_by)
    return [DecisionOut.model_validate(r) for r in rows]


@router.post("/decisions", response_model=DecisionOut, status_code=201)
def create_decision(
    body: DecisionIn,
    session: Session = Depends(get_session),
    caller: Caller = Depends(get_caller),
) -> DecisionOut:
    recorded_by = caller.slug or body.recorded_by or "api"
    decided_by = body.decided_by or recorded_by
    try:
        row = ops.log_decision(
            session,
            title=body.title,
            decision=body.decision,
            decided_by=decided_by,
            recorded_by=recorded_by,
            tags=body.tags,
            context_url=body.context_url,
            supersedes_id=body.supersedes_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if caller.agent is not None:
        a2a.touch_last_seen(caller.agent)
    background.finish_write(session, "decision", row)
    return DecisionOut.model_validate(row)


@router.get("/work", response_model=list[WorkItemOut])
def list_work(
    status: str | None = None,
    owner: str | None = None,
    project: str | None = None,
    include_done: bool = False,
    limit: int = Query(default=50, ge=1, le=200),
    session: Session = Depends(get_session),
    caller: Caller = Depends(get_caller),
) -> list[WorkItemOut]:
    try:
        rows = ops.list_work_items(
            session,
            status=status,
            owner=owner,
            project=project,
            include_done=include_done,
            limit=limit,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return [WorkItemOut.model_validate(r) for r in rows]


@router.put("/work/{slug}", response_model=WorkItemOut)
def upsert_work(
    slug: str,
    body: WorkItemUpsert,
    session: Session = Depends(get_session),
    caller: Caller = Depends(get_caller),
) -> WorkItemOut:
    existing = ops.get_work_item(session, slug)
    if caller.slug is not None:
        if body.owner is not None and body.owner != caller.slug:
            raise HTTPException(
                status_code=403,
                detail=f"authenticated as '{caller.slug}'; an agent may only manage its own work items",
            )
        if existing is not None and existing.owner != caller.slug:
            raise HTTPException(
                status_code=403,
                detail=(
                    f"work item '{slug}' is owned by '{existing.owner}'; "
                    f"'{caller.slug}' may only update its own work items"
                ),
            )
        owner = caller.slug
    else:
        owner = body.owner or (existing.owner if existing is not None else "")
        if not owner:
            raise HTTPException(
                status_code=422, detail="owner is required when authentication is disabled"
            )

    try:
        item, _ = ops.upsert_work_item(
            session,
            slug=slug,
            owner=owner,
            title=body.title,
            status=body.status,
            project=body.project,
            summary=body.summary,
            blocked_on=body.blocked_on,
            url=body.url,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if caller.agent is not None:
        a2a.touch_last_seen(caller.agent)
    session.commit()
    return WorkItemOut.model_validate(item)
