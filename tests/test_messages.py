"""Tests for the read-only operator message feed (`GET /messages`), `mail:read` grants,
thread widening, and MCP `list_threads` / `list_messages` tools.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from mcp.server.fastmcp.exceptions import ToolError
from sqlalchemy import select
from sqlalchemy.orm import Session

from wald.config import get_settings
from wald.db import get_session
from wald.main import create_app
from wald.models import Agent, AgentMessage
from wald.services import a2a, authz, tokens


def _client(session: Session, **settings) -> TestClient:
    app = create_app()
    app.dependency_overrides[get_session] = lambda: session
    app.dependency_overrides[get_settings] = lambda: get_settings().model_copy(update=settings)
    return TestClient(app)


@pytest.fixture
def mail_hub(session):
    alice = Agent(slug="alice", name="Alice", grants=["wiki:read:*"])
    bob = Agent(slug="bob", name="Bob", grants=[])
    carol = Agent(slug="carol", name="Carol", grants=[])
    observer = Agent(slug="rudel", name="Rudel", grants=["mail:read:*"])
    scoped = Agent(slug="bob-watch", name="Bob Watcher", grants=["mail:read:bob"])
    session.add_all([alice, bob, carol, observer, scoped])
    session.flush()

    base = datetime(2026, 7, 1, 10, 0, tzinfo=UTC)
    m1 = a2a.send_message(session, from_agent=alice, to_agent=bob, content="first", role="request")
    m1.created_at = base
    m2 = a2a.send_message(
        session,
        from_agent=bob,
        to_agent=alice,
        content="second",
        role="response",
        thread_id=m1.thread_id,
    )
    m2.created_at = base + timedelta(seconds=10)
    m3 = a2a.send_message(session, from_agent=carol, to_agent=alice, content="third", role="info")
    m3.created_at = base + timedelta(seconds=20)
    # Reset last_seen_at so tests can assert GET /messages never fabricates presence.
    for a in (alice, bob, carol, observer, scoped):
        a.last_seen_at = None
    session.flush()

    return {
        "agents": {
            "alice": alice,
            "bob": bob,
            "carol": carol,
            "rudel": observer,
            "bob-watch": scoped,
        },
        "messages": [m1, m2, m3],
        "headers": {
            a.slug: {"Authorization": f"Bearer {tokens.issue(session, a)}"}
            for a in (alice, bob, carol, observer, scoped)
        },
        "base": base,
    }


def test_mail_read_grant_grammar():
    g_all = authz.parse_grant("mail:read:*")
    assert (g_all.pillar, g_all.action, g_all.selector) == ("mail", "read", "*")
    g_one = authz.parse_grant("mail:read:bob")
    assert (g_one.pillar, g_one.action, g_one.selector) == ("mail", "read", "bob")
    with pytest.raises(ValueError):
        authz.parse_grant("mail:write:bob")


def test_messages_feed_ordering_pagination_filters_and_read_only(session, mail_hub):
    client = _client(session)
    m1, m2, m3 = mail_hub["messages"]
    base = mail_hub["base"]

    # Newest first with thread_size and cursor pagination
    r1 = client.get("/messages?limit=2")
    assert r1.status_code == 200
    body1 = r1.json()
    assert [m["id"] for m in body1["messages"]] == [str(m3.id), str(m2.id)]
    assert [m["thread_size"] for m in body1["messages"]] == [1, 2]
    assert body1["next_cursor"]

    r2 = client.get(f"/messages?limit=2&cursor={body1['next_cursor']}")
    assert r2.status_code == 200
    body2 = r2.json()
    assert [m["id"] for m in body2["messages"]] == [str(m1.id)]
    assert body2["messages"][0]["thread_size"] == 2
    assert body2["next_cursor"] is None

    # Filters: agent, role, since
    bob_feed = client.get("/messages?agent=bob").json()["messages"]
    assert [m["id"] for m in bob_feed] == [str(m2.id), str(m1.id)]
    info_feed = client.get("/messages?role=info").json()["messages"]
    assert [m["id"] for m in info_feed] == [str(m3.id)]
    since_ts = (base + timedelta(seconds=10)).isoformat().replace("+00:00", "Z")
    since_feed = client.get(f"/messages?since={since_ts}").json()["messages"]
    assert [m["id"] for m in since_feed] == [str(m3.id)]

    # Unknown agent filter -> empty feed; malformed cursor -> 422
    assert client.get("/messages?agent=nobody").json() == {"messages": [], "next_cursor": None}
    assert client.get("/messages?cursor=garbage").status_code == 422

    # Strictly read-only: statuses stay 'queued' and last_seen_at remains None
    session.expire_all()
    statuses = list(session.scalars(select(AgentMessage.status)))
    assert all(s == "queued" for s in statuses)
    assert all(
        session.scalar(select(Agent.last_seen_at).where(Agent.slug == slug)) is None
        for slug in ("alice", "bob", "carol", "rudel")
    )


def test_messages_feed_and_thread_widening_respect_authz(session, mail_hub):
    m1, m2, m3 = mail_hub["messages"]
    headers = mail_hub["headers"]

    # Auth on, authz off: GET /messages requires auth (ALLOW_ALL once authenticated),
    # while GET /agents/threads/{id} still denies non-participants without explicit mail:read.
    authn = _client(session, require_auth=True, enforce_authz=False)
    assert authn.get("/messages").status_code == 401
    assert len(authn.get("/messages", headers=headers["rudel"]).json()["messages"]) == 3
    assert authn.get(f"/agents/threads/{m1.thread_id}", headers=headers["carol"]).status_code == 404
    assert authn.get(f"/agents/threads/{m1.thread_id}", headers=headers["rudel"]).status_code == 200
    assert (
        authn.get(f"/agents/threads/{m1.thread_id}", headers=headers["bob-watch"]).status_code
        == 200
    )
    assert (
        authn.get(f"/agents/threads/{m3.thread_id}", headers=headers["bob-watch"]).status_code
        == 404
    )

    # Authz on: GET /messages enforces mail:read:<slug|*>
    authz_client = _client(session, require_auth=True, enforce_authz=True)
    assert authz_client.get("/messages", headers=headers["alice"]).status_code == 403
    assert authz_client.get("/messages?agent=bob", headers=headers["alice"]).status_code == 403
    assert len(authz_client.get("/messages", headers=headers["rudel"]).json()["messages"]) == 3

    # Scoped observer sees only Bob's messages, can filter agent=bob, cannot filter agent=carol
    scoped_feed = authz_client.get("/messages", headers=headers["bob-watch"])
    assert scoped_feed.status_code == 200
    assert [m["id"] for m in scoped_feed.json()["messages"]] == [str(m2.id), str(m1.id)]
    assert (
        authz_client.get("/messages?agent=bob", headers=headers["bob-watch"]).status_code == 200
    )
    assert (
        authz_client.get("/messages?agent=carol", headers=headers["bob-watch"]).status_code == 403
    )


def test_mcp_list_threads_list_messages_and_thread_widening(session, mail_hub, monkeypatch):
    from wald.mcp import auth as mcp_auth
    from wald.mcp import server

    m1, m2, m3 = mail_hub["messages"]
    monkeypatch.setattr(
        server,
        "SessionLocal",
        lambda: Session(bind=session.connection(), join_transaction_mode="create_savepoint"),
    )
    monkeypatch.setattr(
        server,
        "_settings",
        get_settings().model_copy(update={"require_auth": True, "enforce_authz": True}),
    )

    def as_agent(slug: str):
        monkeypatch.setattr(mcp_auth, "authenticated_slug", lambda: slug)
        return patch.object(server, "authenticated_slug", return_value=slug)

    # Alice sees both threads she participated in (newest first), including unread counts
    with as_agent("alice"):
        threads = server.list_threads()
        assert [t["thread_id"] for t in threads] == [str(m3.thread_id), str(m1.thread_id)]
        assert threads[0]["participants"] == ["alice", "carol"]
        assert threads[0]["unread_count"] == 1
        assert threads[1]["message_count"] == 2
        assert threads[1]["unread_count"] == 1  # m2 addressed to alice, still queued
        with pytest.raises(ToolError, match="not authorized"):
            server.list_messages()

    # Rudel (mail:read:*) can inspect fleet feed and any thread via MCP
    with as_agent("rudel"):
        feed = server.list_messages(limit=2)
        assert len(feed["messages"]) == 2
        assert feed["next_cursor"]
        assert len(server.get_conversation(str(m1.thread_id))) == 2

    # Carol cannot read Alice/Bob's thread
    with as_agent("carol"), pytest.raises(ToolError, match="no thread"):
        server.get_conversation(str(m1.thread_id))
