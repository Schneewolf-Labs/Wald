"""Wald MCP server.

The agent-facing front door. Any MCP-capable agent connects and gets tools to search the
hub, read wiki pages, look up how to connect to a resource, discover other agents, and
message them. These tools wrap the exact same service layer the REST API uses.

**Transport.** stdio suits an agent that spawns Wald as a child process, and that is all
the scaffold supported -- which quietly meant the hub could only serve agents on the same
machine, while the point of a company-wide hub is the ones that are not. `streamable-http`
serves the whole fleet from one endpoint. Set `WALD_MCP_TRANSPORT`, or pass `--transport`.

**Authentication** is opt-in (`WALD_REQUIRE_AUTH`, see mcp/auth.py): with it on, identity
comes from the bearer token and `from_agent` is ignored. **Authorization** is a second
opt-in on top (`WALD_ENFORCE_AUTHZ`, see services/authz.py): grants on the agent's
registry entry decide which wiki spaces it may read or write and which resources it may
see. With both off -- the default -- identity is a claim and every caller sees everything,
which is why `WALD_MCP_HOST` stays on loopback until someone decides otherwise.
"""

from __future__ import annotations

from datetime import datetime
import json
import uuid
from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from sqlalchemy import inspect as sa_inspect
from sqlalchemy import select

from wald.config import get_settings
from wald.db import SchemaMismatch, SessionLocal, check_embedding_dim, engine
from wald.guards import serving_problem
from wald.mcp.auth import WaldTokenVerifier, authenticated_slug, caller_or
from wald.mcp.cache import cached, invalidate_cache
from wald.models import Agent, Decision, Resource, WikiPage, WorkItem
from wald.services import a2a, authz, background, ops, rag
from wald.services import search as search_svc
from wald.services import wiki as wiki_svc

_settings = get_settings()

# Auth is wired in only when enabled, because passing a token_verifier makes the SDK reject
# every unauthenticated request -- which is the point when it is on, and a lockout when a hub
# has upgraded but not yet issued any tokens.
if _settings.require_auth:
    from mcp.server.auth.settings import AuthSettings

    mcp = FastMCP(
        "wald",
        host=_settings.mcp_host,
        port=_settings.mcp_port,
        token_verifier=WaldTokenVerifier(),
        auth=AuthSettings(
            issuer_url=_settings.auth_issuer_url,
            resource_server_url=_settings.auth_issuer_url,
            required_scopes=["agent"],
        ),
    )
else:
    mcp = FastMCP("wald", host=_settings.mcp_host, port=_settings.mcp_port)


def _require_agent(session: Any, ref: str, role: str) -> Agent:
    """Resolve an agent or fail the tool call outright.

    Returning `{"error": ...}` from a tool is a success as far as MCP is concerned, so the
    calling agent is told the call worked and has to notice the payload disagrees. Raising
    sets `isError`, which every MCP client already routes to its failure path.
    """
    agent = a2a.resolve_agent(session, ref)
    if agent is None:
        known = session.scalars(select(Agent.slug).where(Agent.status == "active")).all()
        raise ToolError(
            f"{role} agent '{ref}' is not registered. "
            f"Registered agents: {', '.join(sorted(known)) or '(none)'}"
        )
    return agent


def _caller(claimed: str | None) -> str:
    """Which agent this call is from -- the verified token if there is one, else the claim."""
    try:
        return caller_or(claimed, require=_settings.require_auth)
    except (PermissionError, ValueError) as exc:
        # ToolError so the caller's MCP client routes it to its failure path rather than
        # being handed a successful-looking result it has to inspect.
        raise ToolError(str(exc)) from exc


def _caller_grants(session: Any) -> authz.Grants:
    """The caller's grant set, or ALLOW_ALL while enforcement is off.

    With enforcement on there is always a verified identity behind the request (the
    server refuses to start with authz on and auth off), and that identity always maps to
    a registered agent, because the token that proved it is a column on the agent's row.
    """
    if not _settings.enforce_authz:
        return authz.ALLOW_ALL
    slug = authenticated_slug()
    agent = a2a.resolve_agent(session, slug) if slug else None
    if agent is None:
        raise ToolError("authorization is enforced and this request carries no verified agent")
    try:
        return authz.Grants(agent.grants or [])
    except ValueError as exc:
        # A malformed grant in the registry denies rather than allows, but says why, so
        # the fix lands in the agent's TOML file instead of in a debugging session.
        raise ToolError(f"agent '{agent.slug}' has an invalid grant: {exc}") from exc


def _cache_scope() -> str:
    """Scope cache keys by caller identity so grant-filtered views never leak across agents."""
    return authenticated_slug() or "_anon"


def _require(grants: authz.Grants, pillar: str, action: str, selector: str) -> None:
    if not grants.allows(pillar, action, selector):
        raise ToolError(f"not authorized: this agent has no '{pillar}:{action}:{selector}' grant")


def _parse_uuid(value: str, label: str) -> uuid.UUID:
    try:
        return uuid.UUID(value)
    except ValueError as exc:
        raise ToolError(f"invalid {label}: {exc}") from exc


def _agent_summary(agent: Agent) -> dict[str, Any]:
    return {
        "slug": agent.slug,
        "name": agent.name,
        "description": agent.description,
        "capabilities": list(agent.capabilities),
        "protocol": agent.protocol,
        "endpoint_url": agent.endpoint_url,
        "owner": agent.owner,
        "status": agent.status,
        "agent_card": dict(agent.agent_card or {}),
        "last_seen_at": agent.last_seen_at.isoformat() if agent.last_seen_at else None,
    }


def _decision_summary(
    dec: Decision, *, superseded_by_id: uuid.UUID | None = None
) -> dict[str, Any]:
    return {
        "id": str(dec.id),
        "title": dec.title,
        "decision": dec.decision,
        "decided_by": dec.decided_by,
        "recorded_by": dec.recorded_by,
        "tags": list(dec.tags),
        "context_url": dec.context_url,
        "supersedes_id": str(dec.supersedes_id) if dec.supersedes_id else None,
        "superseded_by_id": str(superseded_by_id) if superseded_by_id else None,
        "created_at": dec.created_at.isoformat(),
    }


def _work_item_summary(item: WorkItem) -> dict[str, Any]:
    return {
        "id": str(item.id),
        "slug": item.slug,
        "title": item.title,
        "owner": item.owner,
        "status": item.status,
        "project": item.project,
        "summary": item.summary,
        "blocked_on": item.blocked_on,
        "url": item.url,
        "created_at": item.created_at.isoformat(),
        "updated_at": item.updated_at.isoformat(),
    }


# The card fields an agent's search chunk is built from (ingest.index_agent). A registration
# that changes none of them, e.g. a restart reporting the same card, skips re-embedding.
_INDEXED_AGENT_FIELDS = frozenset({"name", "description", "capabilities"})


def _message_summary(msg: Any) -> dict[str, Any]:
    return {
        "id": str(msg.id),
        "thread_id": str(msg.thread_id),
        "from_agent_id": str(msg.from_agent_id),
        "from_agent": msg.from_agent,
        "to_agent": msg.to_agent,
        "role": msg.role,
        "content": msg.content,
        "status": msg.status,
        "created_at": msg.created_at.isoformat(),
    }


# --- Knowledge ------------------------------------------------------------
@mcp.tool()
def search_wald(query: str, top_k: int = 6) -> list[dict[str, Any]]:
    """Hybrid search across the wiki, resource directory, decisions, work items, and agents."""
    cache_key = f"search:{query}:{top_k}"
    return cached(cache_key, lambda: _search_wald_inner(query, top_k), scope=_cache_scope())


def _search_wald_inner(query: str, top_k: int) -> list[dict[str, Any]]:
    with SessionLocal() as session:
        grants = _caller_grants(session)
        return [
            hit.model_dump(mode="json")
            for hit in search_svc.search(session, query, top_k=top_k, grants=grants)
        ]


@mcp.tool()
def ask_wald(question: str, top_k: int = 6) -> dict[str, Any]:
    """Ask a natural-language question; returns a synthesized, cited answer."""
    cache_key = f"ask:{question}:{top_k}"
    return cached(cache_key, lambda: _ask_wald_inner(question, top_k), scope=_cache_scope())


def _ask_wald_inner(question: str, top_k: int) -> dict[str, Any]:
    with SessionLocal() as session:
        grants = _caller_grants(session)
        return rag.ask(session, question, top_k=top_k, grants=grants).model_dump(mode="json")


@mcp.tool()
def list_wiki_pages(space: str | None = None, tag: str | None = None) -> list[dict[str, Any]]:
    """List wiki pages (slug, title, space, tags, version), optionally filtered by space or tag."""
    cache_key = f"wiki_list:{space or 'all'}:{tag or 'all'}"
    return cached(cache_key, lambda: _list_wiki_pages_inner(space, tag), scope=_cache_scope())


def _list_wiki_pages_inner(space: str | None, tag: str | None) -> list[dict[str, Any]]:
    with SessionLocal() as session:
        grants = _caller_grants(session)
        stmt = select(WikiPage).order_by(WikiPage.space, WikiPage.title)
        if space:
            stmt = stmt.where(WikiPage.space == space)
        if tag:
            stmt = stmt.where(WikiPage.tags.any(tag))
        return [
            {
                "slug": p.slug,
                "title": p.title,
                "space": p.space,
                "tags": list(p.tags),
                "version": p.version,
                "updated_at": p.updated_at.isoformat(),
            }
            for p in session.scalars(stmt)
            if grants.allows("wiki", "read", p.space)
        ]


@mcp.tool()
def get_wiki_page(slug: str) -> dict[str, Any]:
    """Fetch a wiki page by slug (returns title, markdown content, tags)."""
    cache_key = f"wiki:{slug}"
    return cached(cache_key, lambda: _get_wiki_page_inner(slug), scope=_cache_scope())


def _get_wiki_page_inner(slug: str) -> dict[str, Any]:
    with SessionLocal() as session:
        grants = _caller_grants(session)
        page = session.scalar(select(WikiPage).where(WikiPage.slug == slug))
        if page is None:
            # A bare null reads to a model as "this page exists and is empty". Naming the
            # alternatives turns a typo into a recoverable second attempt -- scoped to what
            # this caller may read, so the hint is not also an inventory of what it may not.
            known = [
                s
                for s, sp in session.execute(
                    select(WikiPage.slug, WikiPage.space).order_by(WikiPage.slug)
                )
                if grants.allows("wiki", "read", sp)
            ]
            raise ToolError(f"no wiki page '{slug}'. Pages: {', '.join(known) or '(none)'}")
        _require(grants, "wiki", "read", page.space)
        return {
            "slug": page.slug,
            "title": page.title,
            "space": page.space,
            "content": page.content,
            "tags": list(page.tags),
            "version": page.version,
        }


@mcp.tool()
def write_wiki_page(
    slug: str,
    title: str,
    content: str,
    space: str | None = None,
    tags: list[str] | None = None,
    author: str | None = None,
) -> dict[str, Any]:
    """Create a wiki page, or update it (markdown; a new version is recorded on change).

    This is how an agent writes a lesson back into the hub instead of carrying it alone.
    Re-writing identical content is a no-op rather than a version bump. `space` and `tags`
    are kept as-is on update when omitted. The recorded author is the verified identity
    when there is one; `author` is only honoured without authentication.
    """
    with SessionLocal() as session:
        grants = _caller_grants(session)
        existing = session.scalar(select(WikiPage).where(WikiPage.slug == slug))
        # Both ends of a move need the grant: writing *into* a space, and rewriting a page
        # that currently lives in one.
        if existing is not None:
            _require(grants, "wiki", "write", existing.space)
        _require(grants, "wiki", "write", space or (existing.space if existing else "general"))
        page, created = wiki_svc.upsert_page(
            session,
            slug=slug,
            title=title,
            content=content,
            space=space,
            tags=tags,
            author=authenticated_slug() or author or "mcp",
        )
        result = {
            "slug": page.slug,
            "space": page.space,
            "version": page.version,
            "created": created,
        }
        background.finish_write(session, "wiki", page)
        invalidate_cache()
        return result


# --- Resource directory ---------------------------------------------------
@mcp.tool()
def list_resources(kind: str | None = None) -> list[dict[str, Any]]:
    """List enterprise resources, optionally filtered by kind (database/api/service/tool/dataset)."""
    cache_key = f"resources:{kind or 'all'}"
    return cached(cache_key, lambda: _list_resources_inner(kind), scope=_cache_scope())


def _list_resources_inner(kind: str | None) -> list[dict[str, Any]]:
    with SessionLocal() as session:
        grants = _caller_grants(session)
        stmt = select(Resource).order_by(Resource.name)
        if kind:
            stmt = stmt.where(Resource.kind == kind)
        return [
            {"slug": r.slug, "name": r.name, "kind": r.kind, "description": r.description}
            for r in session.scalars(stmt)
            if grants.allows("resource", "read", r.slug)
        ]


@mcp.tool()
def get_resource(slug: str) -> dict[str, Any]:
    """Get full details for one resource, including how to connect and authenticate.

    `auth` holds a *reference* to where a credential lives, never the credential itself.
    """
    cache_key = f"resource:{slug}"
    return cached(cache_key, lambda: _get_resource_inner(slug), scope=_cache_scope())


def _get_resource_inner(slug: str) -> dict[str, Any]:
    with SessionLocal() as session:
        grants = _caller_grants(session)
        r = session.scalar(select(Resource).where(Resource.slug == slug))
        if r is None:
            known = [
                s
                for s in session.scalars(select(Resource.slug).order_by(Resource.slug))
                if grants.allows("resource", "read", s)
            ]
            raise ToolError(f"no resource '{slug}'. Resources: {', '.join(known) or '(none)'}")
        _require(grants, "resource", "read", r.slug)
        return {
            "slug": r.slug,
            "name": r.name,
            "kind": r.kind,
            "description": r.description,
            "connection": r.connection,
            "auth": r.auth,
            "docs_url": r.docs_url,
            "status": r.status,
        }


# --- Agent directory ------------------------------------------------------
@mcp.tool()
def find_agents(capability: str) -> list[dict[str, Any]]:
    """Discover registered agents that advertise a given capability."""
    cache_key = f"find_agents:{capability}"
    return cached(cache_key, lambda: _find_agents_inner(capability))


def _find_agents_inner(capability: str) -> list[dict[str, Any]]:
    with SessionLocal() as session:
        return [_agent_summary(a) for a in a2a.find_agents_by_capability(session, capability)]


@mcp.tool()
def list_agents(include_inactive: bool = False) -> list[dict[str, Any]]:
    """List every agent in the registry — the fleet's peer directory."""
    cache_key = f"list_agents:{include_inactive}"
    return cached(cache_key, lambda: _list_agents_inner(include_inactive))


def _list_agents_inner(include_inactive: bool) -> list[dict[str, Any]]:
    with SessionLocal() as session:
        stmt = select(Agent).order_by(Agent.name)
        if not include_inactive:
            stmt = stmt.where(Agent.status == "active")
        return [_agent_summary(a) for a in session.scalars(stmt)]


@mcp.tool()
def register_agent(
    slug: str,
    name: str,
    description: str | None = None,
    capabilities: list[str] | None = None,
    endpoint_url: str | None = None,
    protocol: str | None = None,
    owner: str | None = None,
    agent_card: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Announce this agent to the registry, or update its existing entry.

    Lets a fleet discover itself instead of every instance carrying a hand-maintained list
    of every other instance. Re-registering after a restart updates the same row and
    records a fresh `last_seen_at` timestamp.

    Only the fields you pass change. Omitted (or null) fields keep their current value on
    an existing entry -- usually one an operator curated -- and take defaults on a new one
    (description "", capabilities [], protocol "mcp"). Pass `capabilities=[]` to clear
    them; the other fields cannot be cleared from here. `agent_card` merges shallowly into
    the existing card so live runtime metadata (model, operator, mailbox status) coexists
    with operator-curated fields. `updated` in the result lists the fields that actually
    changed.

    Registration never changes `status`. A new entry starts `active`; an existing one keeps
    whatever status it has. If an operator has set this agent `offline` or `retired`, it
    stays that way -- it is hidden from `find_agents` and the default `list_agents` -- and
    the result carries `active: false` plus a `note` saying so; only an operator can
    reactivate it.

    With authentication on, an agent may only register itself. Peers resolve each other's
    `endpoint_url` from this row and send their own credentials there, so letting any token
    holder rewrite another agent's row hands it every message -- and token -- meant for that
    agent. It would also let anyone revive an agent an operator had retired.
    """
    verified = authenticated_slug()
    if verified and verified != slug:
        raise ToolError(f"authenticated as '{verified}'; an agent may only register itself")
    with SessionLocal() as session:
        provided = {
            "name": name,
            "description": description,
            "capabilities": capabilities,
            "endpoint_url": endpoint_url,
            "protocol": protocol,
            "owner": owner,
            "agent_card": agent_card,
        }
        agent, created = a2a.register(session, {"slug": slug, **provided})
        state = sa_inspect(agent)
        updated = sorted(
            k for k, v in provided.items() if v is not None and state.attrs[k].history.has_changes()
        )
        result: dict[str, Any] = {
            "registered": _agent_summary(agent),
            "created": created,
            "updated": [] if created else updated,
            "active": agent.status == "active",
        }
        if agent.status != "active":
            result["note"] = (
                f"agent '{slug}' is '{agent.status}'; registration does not reactivate it, so "
                "peers will not discover it until an operator sets it active"
            )
        if created or _INDEXED_AGENT_FIELDS.intersection(updated):
            background.finish_write(session, "agent", agent)
        else:
            # Persist `last_seen_at` (and non-indexed card updates) without re-embedding.
            session.commit()
        invalidate_cache()
        return result


# --- A2A messaging --------------------------------------------------------
@mcp.tool()
def send_agent_message(
    to_agent: str,
    content: str,
    role: str = "request",
    thread_id: str | None = None,
    from_agent: str | None = None,
) -> dict[str, Any]:
    """Route a message from one registered agent to another (A2A).

    The sender is taken from the bearer token when authentication is enabled; `from_agent` is
    then ignored, because honouring it would reinstate exactly the spoof the token prevents.
    Without authentication it is required, and it is a claim rather than a proof.

    Pass `thread_id` to continue an existing exchange; omit it to start a new one, or pass a
    fresh UUID of your own choosing to start a new thread with that id (useful when the caller
    must record the thread before sending).
    """
    with SessionLocal() as session:
        sender = _require_agent(session, _caller(from_agent), "sender")
        target = _require_agent(session, to_agent, "target")
        thread = _parse_uuid(thread_id, "thread_id") if thread_id else None
        if (
            thread is not None
            and authenticated_slug()
            and not a2a.may_send_on_thread(session, thread, sender)
        ):
            # Continuing a thread is for its participants; anyone else starts their own.
            raise ToolError(f"no thread '{thread_id}' involving '{sender.slug}'")
        msg = a2a.send_message(
            session,
            from_agent=sender,
            to_agent=target,
            content=content,
            role=role,
            thread_id=thread,
        )
        session.commit()
        invalidate_cache()
        return {"message_id": str(msg.id), "thread_id": str(msg.thread_id), "status": msg.status}


@mcp.tool()
def read_inbox(
    unread_only: bool = True, limit: int = 20, agent: str | None = None
) -> list[dict[str, Any]]:
    """Read messages addressed to this agent.

    Reads your *own* inbox: with authentication on, the mailbox is the one the token belongs
    to and `agent` is ignored. Otherwise anyone could read anyone's mail simply by naming it.

    Fetching marks queued messages as delivered but not as read: they stay in the unread
    set until `ack_messages`, so an agent that reads its inbox and then crashes sees the
    work again instead of losing it.
    """
    with SessionLocal() as session:
        target = _require_agent(session, _caller(agent), "recipient")
        a2a.touch_last_seen(target)
        messages = a2a.inbox(session, target, unread_only=unread_only)[:limit]
        a2a.mark_delivered(messages)
        out = [_message_summary(m) for m in messages]
        session.commit()
        return out


@mcp.tool()
def ack_messages(message_ids: list[str], agent: str | None = None) -> dict[str, Any]:
    """Mark messages in this agent's own inbox as read, once they have been acted on."""
    with SessionLocal() as session:
        target = _require_agent(session, _caller(agent), "recipient")
        ids = [_parse_uuid(m, "message id") for m in message_ids]
        marked = a2a.mark_read(session, target, ids)
        session.commit()
        return {"acknowledged": marked}


@mcp.tool()
def get_conversation(thread_id: str) -> list[dict[str, Any]]:
    """Read a whole A2A thread in order, oldest first.

    With authentication on, a participant (or an observer holding a `mail:read` grant
    covering a participant) may read a thread; to anyone else it does not exist.
    """
    with SessionLocal() as session:
        thread = _parse_uuid(thread_id, "thread_id")
        verified = authenticated_slug()
        if verified:
            reader = _require_agent(session, verified, "reader")
            if not a2a.in_thread(session, thread, reader):
                participants = a2a.thread_participants(session, thread)
                explicit = authz.explicit_grants(reader.grants)
                if not participants or not any(
                    explicit.allows("mail", "read", p) for p in participants
                ):
                    raise ToolError(f"no thread '{thread_id}' involving '{reader.slug}'")
        return [_message_summary(m) for m in a2a.thread(session, thread)]


@mcp.tool()
def list_threads(limit: int = 20, agent: str | None = None) -> list[dict[str, Any]]:
    """List A2A threads this agent sent or received in, newest activity first.

    Read-only: does not mark messages delivered. Lets an agent recover thread IDs it
    started after a restart or context compaction.
    """
    with SessionLocal() as session:
        target = _require_agent(session, _caller(agent), "agent")
        return a2a.list_threads(session, target, limit=limit)


@mcp.tool()
def list_messages(
    limit: int = 50,
    cursor: str | None = None,
    agent: str | None = None,
    role: str | None = None,
    since: str | None = None,
) -> dict[str, Any]:
    """Read-only fleet-wide A2A message feed (newest first, cursor-paginated).

    Gated by `mail:read:<slug|*>` when authorization is enforced. Never marks messages
    delivered and never updates agent `last_seen_at` presence.
    """
    since_dt: datetime | None = None
    if since:
        try:
            since_dt = datetime.fromisoformat(since)
        except ValueError as exc:
            raise ToolError(f"invalid since timestamp '{since}': {exc}") from exc

    with SessionLocal() as session:
        grants = _caller_grants(session)
        allowed_agents: set[str] | None = None
        if agent:
            _require(grants, "mail", "read", agent)
        else:
            allowed_agents = grants.selectors_for("mail", "read")
            if allowed_agents is not None and not allowed_agents:
                raise ToolError("not authorized: this agent has no 'mail:read:*' grant")
        try:
            rows, next_cursor = a2a.list_messages(
                session,
                limit=limit,
                cursor=cursor,
                agent=agent,
                role=role,
                since=since_dt,
                allowed_agents=allowed_agents,
            )
        except ValueError as exc:
            raise ToolError(str(exc)) from exc
        return {
            "messages": [{**_message_summary(m), "thread_size": size} for m, size in rows],
            "next_cursor": next_cursor,
        }


# --- Ops coordination (decisions + active work) ---------------------------
@mcp.tool()
def log_decision(
    title: str,
    decision: str,
    decided_by: str | None = None,
    tags: list[str] | None = None,
    context_url: str | None = None,
    supersedes_id: str | None = None,
    recorded_by: str | None = None,
) -> dict[str, Any]:
    """Append a lab or architectural decision to the structured decision log.

    Decisions are append-only: never overwrite history; pass `supersedes_id` to amend a
    prior decision. With authentication on, `recorded_by` comes from the bearer token and
    the claimed `recorded_by` parameter is ignored. `decided_by` defaults to `recorded_by`.
    """
    with SessionLocal() as session:
        verified = authenticated_slug()
        if _settings.require_auth and not verified:
            raise ToolError("authentication is required and this request carries no verified agent")
        recorder = verified or recorded_by or "mcp"
        decider = decided_by or recorder
        sup = _parse_uuid(supersedes_id, "supersedes_id") if supersedes_id else None
        try:
            row = ops.log_decision(
                session,
                title=title,
                decision=decision,
                decided_by=decider,
                recorded_by=recorder,
                tags=tags,
                context_url=context_url,
                supersedes_id=sup,
            )
        except ValueError as exc:
            raise ToolError(str(exc)) from exc
        if verified:
            caller_agent = a2a.resolve_agent(session, verified)
            if caller_agent is not None:
                a2a.touch_last_seen(caller_agent)
        out = _decision_summary(row)
        background.finish_write(session, "decision", row)
        invalidate_cache()
        return out


@mcp.tool()
def list_decisions(
    limit: int = 20,
    tag: str | None = None,
    decided_by: str | None = None,
    q: str | None = None,
    before: str | None = None,
    include_superseded: bool = True,
) -> list[dict[str, Any]]:
    """List recorded decisions, newest first, optionally filtered by tag, decider, or text."""
    cache_key = (
        f"decisions:{limit}:{tag or 'all'}:{decided_by or 'all'}:"
        f"{q or ''}:{before or ''}:{include_superseded}"
    )
    return cached(
        cache_key,
        lambda: _list_decisions_inner(limit, tag, decided_by, q, before, include_superseded),
    )


def _list_decisions_inner(
    limit: int,
    tag: str | None,
    decided_by: str | None,
    q: str | None,
    before: str | None,
    include_superseded: bool,
) -> list[dict[str, Any]]:
    with SessionLocal() as session:
        try:
            rows = ops.list_decisions(
                session,
                limit=limit,
                tag=tag,
                decided_by=decided_by,
                q=q,
                before=before,
                include_superseded=include_superseded,
            )
        except ValueError as exc:
            raise ToolError(str(exc)) from exc
        sup_map = ops.superseded_by_map(session, [d.id for d in rows])
        return [_decision_summary(d, superseded_by_id=sup_map.get(d.id)) for d in rows]


@mcp.tool()
def get_decision(decision_id: str) -> dict[str, Any]:
    """Fetch a single decision by UUID, including any newer decision that supersedes it."""
    cache_key = f"decision:{decision_id}"
    return cached(cache_key, lambda: _get_decision_inner(decision_id))


def _get_decision_inner(decision_id: str) -> dict[str, Any]:
    uid = _parse_uuid(decision_id, "decision_id")
    with SessionLocal() as session:
        row = ops.get_decision(session, uid)
        if row is None:
            raise ToolError(f"no decision '{decision_id}'")
        sup_map = ops.superseded_by_map(session, [row.id])
        return _decision_summary(row, superseded_by_id=sup_map.get(row.id))


@mcp.tool()
def upsert_work_item(
    slug: str,
    title: str | None = None,
    status: str | None = None,
    project: str | None = None,
    summary: str | None = None,
    blocked_on: str | None = None,
    url: str | None = None,
    owner: str | None = None,
) -> dict[str, Any]:
    """Publish or update a work item on the lab coordination board.

    `status` is one of `backlog`, `in_progress`, `blocked`, `review`, or `done`.
    Backlog items default to unowned (`owner: null`) and stay off the active board until an
    agent claims them by flipping status to `in_progress` (or setting `owner` to itself).
    Omitted fields keep their current value on update; pass `""` to clear `blocked_on`,
    `url`, `project`, or `owner` (when releasing back to `backlog`). `title` is required when
    creating a new slug.

    With authentication on, an agent may only manage its own work items or unowned backlog
    entries — never another agent's owned work item.
    """
    with SessionLocal() as session:
        verified = authenticated_slug()
        if _settings.require_auth and not verified:
            raise ToolError("authentication is required and this request carries no verified agent")
        existing = ops.get_work_item(session, slug)
        try:
            resolved_owner = ops.resolve_work_owner(
                existing,
                caller_slug=verified,
                requested_owner=owner,
                requested_status=status,
            )
            item, created = ops.upsert_work_item(
                session,
                slug=slug,
                owner=resolved_owner,
                title=title,
                status=status,
                project=project,
                summary=summary,
                blocked_on=blocked_on,
                url=url,
            )
        except (PermissionError, ValueError) as exc:
            raise ToolError(str(exc)) from exc
        if verified:
            caller_agent = a2a.resolve_agent(session, verified)
            if caller_agent is not None:
                a2a.touch_last_seen(caller_agent)
        out = {**_work_item_summary(item), "created": created}
        background.finish_write(session, "work", item)
        invalidate_cache()
        return out


@mcp.tool()
def get_work_item(slug: str) -> dict[str, Any]:
    """Fetch a single work item by slug."""
    cache_key = f"work_item:{slug}"
    return cached(cache_key, lambda: _get_work_item_inner(slug))


def _get_work_item_inner(slug: str) -> dict[str, Any]:
    with SessionLocal() as session:
        item = ops.get_work_item(session, slug)
        if item is None:
            known = list(session.scalars(select(WorkItem.slug).order_by(WorkItem.slug)))
            raise ToolError(f"no work item '{slug}'. Work items: {', '.join(known) or '(none)'}")
        return _work_item_summary(item)


@mcp.tool()
def list_work_items(
    status: str | None = None,
    owner: str | None = None,
    project: str | None = None,
    include_done: bool = False,
    include_backlog: bool = False,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """List active work items across the fleet.

    By default returns only active work (`in_progress`, `blocked`, `review`). Pass
    `status="backlog"` (or `include_backlog=True`) to inspect queued future work, and
    `status="done"` (or `include_done=True`) to inspect completed work.
    """
    cache_key = f"work_items:{status or 'all'}:{owner or 'all'}:{project or 'all'}:{include_done}:{include_backlog}:{limit}"
    return cached(
        cache_key,
        lambda: _list_work_items_inner(
            status, owner, project, include_done, include_backlog, limit
        ),
    )


def _list_work_items_inner(
    status: str | None,
    owner: str | None,
    project: str | None,
    include_done: bool,
    include_backlog: bool,
    limit: int,
) -> list[dict[str, Any]]:
    with SessionLocal() as session:
        try:
            items = ops.list_work_items(
                session,
                status=status,
                owner=owner,
                project=project,
                include_done=include_done,
                include_backlog=include_backlog,
                limit=limit,
            )
        except ValueError as exc:
            raise ToolError(str(exc)) from exc
        return [_work_item_summary(i) for i in items]


# --- MCP resources (read-only views) --------------------------------------
def _json_resource(data: Any) -> str:
    return json.dumps(data, indent=2, sort_keys=True)


@mcp.resource("wald://agents", mime_type="application/json")
def resource_agents() -> str:
    """Active fleet agent directory as JSON."""
    return _json_resource(list_agents(include_inactive=False))


@mcp.resource("wald://work", mime_type="application/json")
def resource_work() -> str:
    """Active fleet work board as JSON."""
    return _json_resource(list_work_items())


@mcp.resource("wald://decisions", mime_type="application/json")
def resource_decisions() -> str:
    """Latest 20 recorded decisions as JSON."""
    return _json_resource(list_decisions(limit=20))


@mcp.resource("wald://wiki", mime_type="application/json")
def resource_wiki_index() -> str:
    """Grant-filtered wiki page index as JSON."""
    return _json_resource(list_wiki_pages())


@mcp.resource("wald://resources", mime_type="application/json")
def resource_catalog() -> str:
    """Grant-filtered enterprise resource directory as JSON."""
    return _json_resource(list_resources())


@mcp.resource("wald://wiki/{slug}", mime_type="application/json")
def resource_wiki_page(slug: str) -> str:
    """Single wiki page (grant-checked) as JSON."""
    return _json_resource(get_wiki_page(slug))


@mcp.resource("wald://resources/{slug}", mime_type="application/json")
def resource_entry(slug: str) -> str:
    """Single enterprise resource (grant-checked) as JSON."""
    return _json_resource(get_resource(slug))


@mcp.resource("wald://work/{slug}", mime_type="application/json")
def resource_work_item(slug: str) -> str:
    """Single work item by slug as JSON."""
    return _json_resource(get_work_item(slug))


# --- MCP prompts (guided agent workflows) ---------------------------------
@mcp.prompt()
def fleet_standup() -> str:
    """Generate a live fleet standup summary from Wald's presence, work, decisions, and mail."""
    return (
        "Produce a concise fleet standup using Wald:\n"
        "1. Call `list_agents` to check fleet presence (`last_seen_at`, runtime model/host).\n"
        "2. Call `list_work_items` (and `list_work_items(status='backlog')` if relevant) to inspect "
        "in-progress, blocked, and review items.\n"
        "3. Call `list_decisions(limit=10, include_superseded=False)` for recent active decisions.\n"
        "4. Call `read_inbox(unread_only=True)` or `list_threads(limit=10)` to surface pending mail.\n"
        "Summarize blockers, active owners, and any stale agents cleanly."
    )


@mcp.prompt()
def log_decision_guide(topic: str = "") -> str:
    """Checklist for recording an append-only decision without duplicating history."""
    focus = f" about '{topic}'" if topic.strip() else ""
    return (
        f"Before logging a new decision{focus} in Wald:\n"
        "1. Search prior decisions with `list_decisions(q=...)` and `search_wald(...)`.\n"
        "2. If amending an earlier decision, capture its UUID and pass `supersedes_id=<uuid>` — "
        "never overwrite or delete history.\n"
        "3. Call `log_decision(title=..., decision=..., decided_by=..., tags=[...], "
        "context_url=...)` with concise, falsifiable wording and a link to the PR or thread."
    )


@mcp.prompt()
def work_handoff(slug: str) -> str:
    """Prepare a clean A2A handoff for an existing Wald work item."""
    return (
        f"Prepare a handoff for work item `{slug}`:\n"
        f"1. Call `get_work_item('{slug}')` to verify status, summary, blockers, and URL.\n"
        f"2. Call `search_wald('{slug}')` to gather related wiki pages and decisions.\n"
        "3. Update the work item via `upsert_work_item` (or release it to `backlog` with "
        "`owner=''` if another agent should claim it).\n"
        "4. Send a crisp `send_agent_message` to the target agent summarizing state, next step, "
        "and relevant links."
    )


def run() -> None:
    """Console-script entry point (``wald-mcp``)."""
    import argparse

    parser = argparse.ArgumentParser(description="Serve Wald over MCP.")
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http", "sse"),
        default=_settings.mcp_transport,
        help="stdio for a local child process; streamable-http for remote agents",
    )
    args = parser.parse_args()

    # stdio has no listener, so only the network transports have a host to check.
    host = None if args.transport == "stdio" else _settings.mcp_host
    problem = serving_problem(_settings, host)
    if problem:
        raise SystemExit(f"wald-mcp: {problem}")

    # Fail at startup rather than on every query. A server whose configured dimension no
    # longer matches the stored column answers `list_tools` perfectly and then fails every
    # search, which presents to the agent using it as "all your tools are broken" -- a much
    # harder thing to diagnose from the other end of an MCP connection than a server that
    # declined to start.
    try:
        check_embedding_dim(engine)
    except SchemaMismatch as exc:
        raise SystemExit(f"wald-mcp: {exc}") from exc

    if args.transport != "stdio":
        # stdio must keep stdout clean for the protocol itself, so this only prints when
        # stdout is not the transport.
        print(
            f"Wald MCP on {args.transport} at http://{_settings.mcp_host}:{_settings.mcp_port}/mcp",
            flush=True,
        )
    mcp.run(transport=args.transport)


if __name__ == "__main__":
    run()
