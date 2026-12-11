"""Agent directory and agent-to-agent (A2A) messaging."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import DateTime, ForeignKey, String, Text
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from wald.models.base import Base, Timestamps, UUIDPrimaryKey

# protocol: mcp | a2a | http
# status: active | offline | retired


class Agent(UUIDPrimaryKey, Timestamps, Base):
    __tablename__ = "agent"

    slug: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    name: Mapped[str] = mapped_column(String(512))
    description: Mapped[str] = mapped_column(Text, default="")
    capabilities: Mapped[list[str]] = mapped_column(ARRAY(String), default=list)

    endpoint_url: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    protocol: Mapped[str] = mapped_column(String(32), default="mcp", index=True)
    auth: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)

    owner: Mapped[str | None] = mapped_column(String(255), nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="active", index=True)
    # Full descriptor (capabilities schema, contact, tags, etc.).
    agent_card: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)

    # Last time this agent actively checked in (registration, inbox poll, or mail sent).
    # Distinct from updated_at so operator card edits do not look like a live heartbeat.
    last_seen_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True, index=True
    )

    # SHA-256 of the agent's bearer token, never the token itself. The hub holds the means to
    # *check* an identity, not to present one, so a database dump leaks who exists rather than
    # how to impersonate them. Indexed because verification looks up by hash on every call.
    token_hash: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)

    # What this agent may do, as "pillar:action:selector" grant strings (services/authz.py).
    # Only enforced when WALD_ENFORCE_AUTHZ is on; empty then means no knowledge access.
    grants: Mapped[list[str]] = mapped_column(ARRAY(String), default=list)


class AgentMessage(UUIDPrimaryKey, Timestamps, Base):
    """A single message routed between two agents (the A2A mailbox substrate).

    status: queued | delivered | read | failed
    role:   sender's role label, e.g. "request" | "response" | "notify"
    """

    __tablename__ = "agent_message"

    thread_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), index=True, default=uuid.uuid4)
    from_agent_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("agent.id", ondelete="CASCADE"), index=True
    )
    to_agent_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("agent.id", ondelete="CASCADE"), index=True
    )
    role: Mapped[str] = mapped_column(String(32), default="request")
    content: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(32), default="queued", index=True)

    # Joined so a message always carries who sent it. Agents address each other by slug and
    # never see a UUID, so an id-only message would leave the recipient unable to tell who
    # wrote to it -- and unable to decide whether to trust it.
    sender: Mapped[Agent] = relationship(foreign_keys=[from_agent_id], lazy="joined")
    recipient: Mapped[Agent] = relationship(foreign_keys=[to_agent_id], lazy="joined")

    @property
    def from_agent(self) -> str:
        return self.sender.slug

    @property
    def to_agent(self) -> str:
        return self.recipient.slug
