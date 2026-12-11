"""Agent-to-agent (A2A) routing: discovery + a store-and-route mailbox.

v1 is intentionally transport-light — a message is persisted addressed to a
target agent, which polls its inbox. Push delivery (webhooks/streaming) and
richer conversation semantics are on the roadmap.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from wald.models import Agent, AgentMessage


def touch_last_seen(agent: Agent) -> None:
    """Record live presence for an agent that just checked in."""
    agent.last_seen_at = datetime.now(UTC)


def resolve_agent(session: Session, ref: str) -> Agent | None:
    """Look up an agent by slug or by UUID string."""
    try:
        agent_id = uuid.UUID(ref)
        return session.get(Agent, agent_id)
    except ValueError:
        return session.scalar(select(Agent).where(Agent.slug == ref))


def find_agents_by_capability(session: Session, capability: str) -> list[Agent]:
    """Discovery: agents advertising a given capability."""
    stmt = select(Agent).where(Agent.capabilities.any(capability), Agent.status == "active")
    return list(session.scalars(stmt))


def send_message(
    session: Session,
    *,
    from_agent: Agent,
    to_agent: Agent,
    content: str,
    role: str = "request",
    thread_id: uuid.UUID | None = None,
) -> AgentMessage:
    msg = AgentMessage(
        thread_id=thread_id or uuid.uuid4(),
        from_agent_id=from_agent.id,
        to_agent_id=to_agent.id,
        role=role,
        content=content,
        status="queued",
    )
    touch_last_seen(from_agent)
    session.add(msg)
    session.flush()
    return msg


def inbox(session: Session, agent: Agent, *, unread_only: bool = False) -> list[AgentMessage]:
    stmt = select(AgentMessage).where(AgentMessage.to_agent_id == agent.id)
    if unread_only:
        stmt = stmt.where(AgentMessage.status.in_(("queued", "delivered")))
    stmt = stmt.order_by(AgentMessage.created_at.desc())
    return list(session.scalars(stmt))


def thread(session: Session, thread_id: uuid.UUID) -> list[AgentMessage]:
    stmt = (
        select(AgentMessage)
        .where(AgentMessage.thread_id == thread_id)
        .order_by(AgentMessage.created_at.asc())
    )
    return list(session.scalars(stmt))


def in_thread(session: Session, thread_id: uuid.UUID, agent: Agent) -> bool:
    """Whether an agent has sent or received any message in a thread."""
    stmt = select(AgentMessage.id).where(
        AgentMessage.thread_id == thread_id,
        or_(AgentMessage.from_agent_id == agent.id, AgentMessage.to_agent_id == agent.id),
    )
    return session.scalar(stmt.limit(1)) is not None


def thread_exists(session: Session, thread_id: uuid.UUID) -> bool:
    """Whether any message has been sent in a thread yet."""
    stmt = select(AgentMessage.id).where(AgentMessage.thread_id == thread_id)
    return session.scalar(stmt.limit(1)) is not None


def may_send_on_thread(session: Session, thread_id: uuid.UUID, agent: Agent) -> bool:
    """Whether an agent may send a message under a given thread id.

    Continuing a thread is for its participants; anyone else starts their own. Starting one
    includes picking its id: a caller may name a thread that has no messages yet, so it can
    record the id before sending and never receive a reply to a thread it has no record of.
    Two senders racing to claim the same fresh UUID is not a practical concern.

    This governs sending only. Reading a thread that does not exist stays an error.
    """
    return in_thread(session, thread_id, agent) or not thread_exists(session, thread_id)


def mark_delivered(messages: list[AgentMessage]) -> None:
    """Record that queued messages have been handed to their recipient.

    Delivered is not read. A message stays in the unread set until the recipient
    acknowledges it, so an agent that fetches its inbox and then crashes sees the message
    again rather than losing it -- at-least-once, which is the safe direction when the
    alternative is silently dropping work.
    """
    for msg in messages:
        if msg.status == "queued":
            msg.status = "delivered"


def mark_read(session: Session, agent: Agent, message_ids: list[uuid.UUID]) -> int:
    """Acknowledge messages, returning how many were actually marked.

    Scoped to the agent's own inbox. Without the `to_agent_id` predicate any caller could
    acknowledge another agent's mail and make it vanish from a queue it never read.
    """
    touch_last_seen(agent)
    stmt = select(AgentMessage).where(
        AgentMessage.to_agent_id == agent.id,
        AgentMessage.id.in_(message_ids),
    )
    marked = 0
    for msg in session.scalars(stmt):
        if msg.status != "read":
            msg.status = "read"
            marked += 1
    return marked


# What a brand-new card gets for a field the registering agent did not provide.
_NEW_AGENT_DEFAULTS: dict[str, Any] = {
    "description": "",
    "protocol": "mcp",
    "status": "active",
}


def register(session: Session, data: dict[str, Any]) -> tuple[Agent, bool]:
    """Upsert an agent card by slug. Returns the agent and whether it was newly created.

    Self-registration is what lets a fleet of agents find each other without a
    hand-maintained peer list on every instance -- the N^2 configuration problem. An agent
    that restarts re-announces itself and updates its own row rather than colliding.

    A key that is absent or None means "not provided". On a new row those fields take
    their defaults; on an existing row they are left alone. A re-announcing agent
    typically knows little more than its endpoint, while the card it is announcing into
    was curated by an operator (content/agents/*.toml), and a restart must not wipe it.
    The flip side is that None cannot clear a field through here; the TOML file can.

    `agent_card` merges shallowly into the existing dict rather than replacing it, so
    live runtime metadata reported by an agent (operator, model, mailbox status) coexists
    with operator-curated keys (host, context window, endpoints).

    Only values that differ are assigned, so the session's attribute history (and
    `session.is_modified`) shows exactly what a registration changed.
    """
    provided = {k: v for k, v in data.items() if v is not None}
    agent = session.scalar(select(Agent).where(Agent.slug == provided["slug"]))
    if agent is None:
        defaults = {**_NEW_AGENT_DEFAULTS, "capabilities": [], "agent_card": {}}
        agent = Agent(**{**defaults, **provided})
        touch_last_seen(agent)
        session.add(agent)
        session.flush()
        return agent, True
    for key, value in provided.items():
        if key == "agent_card":
            merged = {**(agent.agent_card or {}), **value}
            if merged != (agent.agent_card or {}):
                agent.agent_card = merged
        elif getattr(agent, key) != value:
            setattr(agent, key, value)
    touch_last_seen(agent)
    return agent, False
