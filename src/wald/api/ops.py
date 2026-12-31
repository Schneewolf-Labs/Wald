"""Ops coordination REST routes: append-only decisions and agent-owned work board.

Follows the same auth and ownership semantics as the MCP tools: when authenticated,
`recorded_by` and `owner` come from the bearer token rather than a caller claim, and an
agent may only create or modify its own work items.
"""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from sqlalchemy.orm import Session

from wald.api.auth import Caller, get_caller
from wald.db import get_session
from wald.schemas import DecisionIn, DecisionOut, WorkItemOut, WorkItemUpsert
from wald.services import a2a, background, ops

router = APIRouter(tags=["ops"])


def _decision_out(row, superseded_by_id: uuid.UUID | None = None) -> DecisionOut:
    return DecisionOut.model_validate(row).model_copy(
        update={"superseded_by_id": superseded_by_id}
    )


@router.get("/decisions", response_model=list[DecisionOut])
def list_decisions(
    response: Response,
    limit: int = Query(default=20, ge=1, le=200),
    tag: str | None = None,
    decided_by: str | None = None,
    q: str | None = None,
    before: str | None = None,
    include_superseded: bool = True,
    session: Session = Depends(get_session),
    caller: Caller = Depends(get_caller),
) -> list[DecisionOut]:
    try:
        rows, next_cursor = ops.list_decisions_page(
            session,
            limit=limit,
            tag=tag,
            decided_by=decided_by,
            q=q,
            before=before,
            include_superseded=include_superseded,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if next_cursor:
        response.headers["X-Next-Cursor"] = next_cursor
    sup_map = ops.superseded_by_map(session, [r.id for r in rows])
    return [_decision_out(r, sup_map.get(r.id)) for r in rows]


@router.get("/decisions/{decision_id}", response_model=DecisionOut)
def get_decision(
    decision_id: uuid.UUID,
    session: Session = Depends(get_session),
    caller: Caller = Depends(get_caller),
) -> DecisionOut:
    row = ops.get_decision(session, decision_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"decision '{decision_id}' not found")
    sup_map = ops.superseded_by_map(session, [row.id])
    return _decision_out(row, sup_map.get(row.id))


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
    return _decision_out(row)


@router.get("/work", response_model=list[WorkItemOut])
def list_work(
    status: str | None = None,
    owner: str | None = None,
    project: str | None = None,
    include_done: bool = False,
    include_backlog: bool = False,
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
            include_backlog=include_backlog,
            limit=limit,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return [WorkItemOut.model_validate(r) for r in rows]


@router.get("/work/{slug}", response_model=WorkItemOut)
def get_work(
    slug: str,
    session: Session = Depends(get_session),
    caller: Caller = Depends(get_caller),
) -> WorkItemOut:
    item = ops.get_work_item(session, slug)
    if item is None:
        raise HTTPException(status_code=404, detail=f"work item '{slug}' not found")
    return WorkItemOut.model_validate(item)


@router.put("/work/{slug}", response_model=WorkItemOut)
def upsert_work(
    slug: str,
    body: WorkItemUpsert,
    session: Session = Depends(get_session),
    caller: Caller = Depends(get_caller),
) -> WorkItemOut:
    existing = ops.get_work_item(session, slug)
    try:
        owner = ops.resolve_work_owner(
            existing,
            caller_slug=caller.slug,
            requested_owner=body.owner,
            requested_status=body.status,
        )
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
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if caller.agent is not None:
        a2a.touch_last_seen(caller.agent)
    background.finish_write(session, "work", item)
    return WorkItemOut.model_validate(item)
