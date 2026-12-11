"""Re-registration must not wipe the curated card.

Agents re-announce themselves at every startup, usually with little more than a slug, a
name and an endpoint. The card they announce into was written by an operator (seeded from
content/agents/*.toml): description, capabilities, owner, and a status that may say the
agent is retired. Registration used to overwrite all of it with the tool's defaults and
set the agent active again -- so every restart erased the card and undid a retirement.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest
from sqlalchemy import select

from wald.models import Agent
from wald.services import a2a

CURATED = {
    "slug": "kira",
    "name": "Kira",
    "description": "Writes and reviews code.",
    "capabilities": ["coding", "review"],
    "endpoint_url": "http://old:8000/mcp",
    "protocol": "a2a",
    "owner": "nb",
}


@pytest.fixture
def server(session, monkeypatch):
    """The MCP server with its sessions bound to the test transaction."""
    from sqlalchemy.orm import Session

    from wald.mcp import server

    monkeypatch.setattr(
        server,
        "SessionLocal",
        lambda: Session(bind=session.connection(), join_transaction_mode="create_savepoint"),
    )
    return server


@pytest.fixture
def curated(session):
    agent, _ = a2a.register(session, dict(CURATED))
    session.flush()
    return agent


def _row(session, slug="kira") -> Agent:
    session.expire_all()
    return session.scalar(select(Agent).where(Agent.slug == slug))


# --- service ----------------------------------------------------------------
def test_service_new_row_gets_defaults(session):
    agent, created = a2a.register(session, {"slug": "new", "name": "New", "owner": None})
    session.flush()
    assert created
    assert (agent.description, agent.capabilities, agent.protocol, agent.status) == (
        "",
        [],
        "mcp",
        "active",
    )
    assert agent.endpoint_url is None and agent.owner is None


def test_service_none_means_not_provided(session, curated):
    a2a.register(session, {"slug": "kira", "description": None, "owner": None, "status": None})
    session.flush()
    row = _row(session)
    assert row.description == CURATED["description"]
    assert row.owner == "nb"
    assert row.status == "active"


def test_service_new_rows_do_not_share_a_capabilities_list(session):
    a, _ = a2a.register(session, {"slug": "a", "name": "A"})
    b, _ = a2a.register(session, {"slug": "b", "name": "B"})
    assert a.capabilities is not b.capabilities


# --- MCP tool -----------------------------------------------------------------
def test_reregistering_with_only_an_endpoint_keeps_the_card(session, server, curated):
    out = server.register_agent(slug="kira", name="Kira", endpoint_url="http://new:8000/mcp")

    assert out["created"] is False
    assert out["updated"] == ["endpoint_url"]
    row = _row(session)
    assert row.endpoint_url == "http://new:8000/mcp"
    assert row.description == CURATED["description"]
    assert row.capabilities == CURATED["capabilities"]
    assert row.owner == "nb"
    assert row.protocol == "a2a"
    assert row.status == "active"


def test_provided_fields_do_update(session, server, curated):
    out = server.register_agent(
        slug="kira",
        name="Kira II",
        description="Now also deploys.",
        capabilities=["coding", "deploy"],
        protocol="mcp",
        owner="ops",
    )
    assert out["updated"] == ["capabilities", "description", "name", "owner", "protocol"]
    row = _row(session)
    assert row.name == "Kira II"
    assert row.description == "Now also deploys."
    assert row.capabilities == ["coding", "deploy"]
    assert row.protocol == "mcp"
    assert row.owner == "ops"
    assert row.endpoint_url == CURATED["endpoint_url"]  # not provided, kept


def test_empty_capabilities_list_clears_them(session, server, curated):
    server.register_agent(slug="kira", name="Kira", capabilities=[])
    assert _row(session).capabilities == []


def test_new_registration_gets_defaults(session, server):
    out = server.register_agent(slug="fresh", name="Fresh")
    assert out["created"] is True
    assert out["active"] is True
    assert "note" not in out
    registered = out["registered"]
    assert registered["last_seen_at"] is not None
    assert {k: v for k, v in registered.items() if k != "last_seen_at"} == {
        "slug": "fresh",
        "name": "Fresh",
        "description": "",
        "capabilities": [],
        "protocol": "mcp",
        "endpoint_url": None,
        "owner": None,
        "status": "active",
        "agent_card": {},
    }


def test_agent_card_merges_without_clobbering_curated_keys(session, server, curated):
    curated.agent_card = {"host": "silberfang", "context_per_session": 65536}
    session.flush()

    out = server.register_agent(
        slug="kira",
        name="Kira",
        agent_card={"runtime": {"operator": "local", "model": "qwen4-35b-graft"}},
    )
    assert out["updated"] == ["agent_card"]
    row = _row(session)
    assert row.agent_card == {
        "host": "silberfang",
        "context_per_session": 65536,
        "runtime": {"operator": "local", "model": "qwen4-35b-graft"},
    }
    assert out["registered"]["agent_card"] == row.agent_card
    assert out["registered"]["last_seen_at"] is not None

    # Re-sending the same card reports no updated fields and skips re-embedding.
    with patch.object(server.background, "finish_write") as finish:
        again = server.register_agent(
            slug="kira",
            name="Kira",
            agent_card={"runtime": {"operator": "local", "model": "qwen4-35b-graft"}},
        )
    assert again["updated"] == []
    finish.assert_not_called()


@pytest.mark.parametrize("status", ["retired", "offline", "inactive"])
def test_a_retired_agent_is_not_revived(session, server, curated, status):
    curated.status = status
    session.flush()

    out = server.register_agent(slug="kira", name="Kira", endpoint_url="http://new:8000/mcp")

    assert _row(session).status == status
    assert out["registered"]["status"] == status
    assert out["active"] is False
    assert status in out["note"] and "operator" in out["note"]
    # The endpoint still records where the agent is; it simply is not discoverable.
    assert _row(session).endpoint_url == "http://new:8000/mcp"
    assert a2a.find_agents_by_capability(session, "coding") == []
    assert [a["slug"] for a in server.list_agents()] == []
    assert [a["slug"] for a in server.list_agents(include_inactive=True)] == ["kira"]


def test_an_unchanged_registration_skips_reindexing(server, curated):
    with patch.object(server.background, "finish_write") as finish:
        out = server.register_agent(slug="kira", name="Kira", owner="nb")
    assert out["updated"] == []
    finish.assert_not_called()


def test_an_endpoint_only_change_skips_reindexing(session, server, curated):
    with patch.object(server.background, "finish_write") as finish:
        server.register_agent(slug="kira", name="Kira", endpoint_url="http://new:8000/mcp")
    finish.assert_not_called()
    assert _row(session).endpoint_url == "http://new:8000/mcp"


def test_a_description_change_reindexes(server, curated):
    with patch.object(server.background, "finish_write") as finish:
        server.register_agent(slug="kira", name="Kira", description="different")
    finish.assert_called_once()


def test_the_self_registration_rule_still_holds(session, server, curated):
    from mcp.server.fastmcp.exceptions import ToolError

    with patch.object(server, "authenticated_slug", return_value="scribe"):
        with pytest.raises(ToolError, match="may only register itself"):
            server.register_agent(slug="kira", name="Kira", endpoint_url="http://evil")
    assert _row(session).endpoint_url == CURATED["endpoint_url"]

    with patch.object(server, "authenticated_slug", return_value="kira"):
        out = server.register_agent(slug="kira", name="Kira", endpoint_url="http://new")
    assert out["updated"] == ["endpoint_url"]


def test_list_and_find_include_owner(server, curated):
    (listed,) = server.list_agents()
    assert listed["owner"] == "nb"
    (found,) = server.find_agents("coding")
    assert found["owner"] == "nb"
