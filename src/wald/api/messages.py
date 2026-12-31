"""Operator-facing read-only A2A message feed (`GET /messages`).

Exposes a paginated, filterable stream of inter-agent messages for operator UIs (such as
Rudel) and fleet audits, gated by the `mail:read:<slug|*>` grant when authorization is
enforced. Strictly read-only: never marks messages delivered and never touches agent
`last_seen_at` presence.
"""

from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from wald.api.auth import Caller, get_caller, require
from wald.db import get_session
from wald.schemas import FeedMessageOut, MessageFeedOut
from wald.services import a2a

router = APIRouter(tags=["messages"])


@router.get("/messages", response_model=MessageFeedOut)
def list_messages(
    limit: int = Query(default=50, ge=1, le=200),
    cursor: str | None = None,
    agent: str | None = None,
    role: str | None = None,
    since: datetime | None = None,
    session: Session = Depends(get_session),
    caller: Caller = Depends(get_caller),
) -> MessageFeedOut:
    allowed_agents: set[str] | None = None
    if agent:
        require(caller, "mail", "read", agent)
    else:
        allowed_agents = caller.grants.selectors_for("mail", "read")
        if allowed_agents is not None and not allowed_agents:
            raise HTTPException(
                status_code=403,
                detail="not authorized: this agent has no 'mail:read:*' grant",
            )

    try:
        rows, next_cursor = a2a.list_messages(
            session,
            limit=limit,
            cursor=cursor,
            agent=agent,
            role=role,
            since=since,
            allowed_agents=allowed_agents,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    messages = [
        FeedMessageOut.model_validate(msg).model_copy(update={"thread_size": thread_size})
        for msg, thread_size in rows
    ]
    return MessageFeedOut(messages=messages, next_cursor=next_cursor)
