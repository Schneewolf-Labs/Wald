"""Operational coordination: live agent presence, append-only decisions, and work board."""

from __future__ import annotations

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from mcp.server.fastmcp.exceptions import ToolError
from sqlalchemy import select
from sqlalchemy.orm import Session

from wald.config import Settings, get_settings
from wald.db import get_session
from wald.main import create_app
from wald.models import Agent
from wald.services import a2a, tokens


@pytest.fixture
def server(session, monkeypatch):
    from wald.mcp import server

    monkeypatch.setattr(
        server,
        "SessionLocal",
        lambda: Session(bind=session.connection(), join_transaction_mode="create_savepoint"),
    )
    return server


def _client(session: Session, *, require_auth: bool = False) -> TestClient:
    app = create_app()
    settings = Settings(require_auth=require_auth, enforce_authz=False, background_indexing=False)

    def _override_session():
        yield session

    app.dependency_overrides[get_session] = _override_session
    app.dependency_overrides[get_settings] = lambda: settings
    return TestClient(app)


def _agent(session: Session, slug: str, *, with_token: bool = False) -> tuple[Agent, str | None]:
    agent = Agent(slug=slug, name=slug.title(), status="active")
    session.add(agent)
    session.flush()
    tok = None
    if with_token:
        tok = tokens.issue(session, agent)
        session.flush()
    return agent, tok


# --- Live presence (last_seen_at) -----------------------------------------
def test_liveness_touched_on_inbox_poll_and_send_not_on_listing(session, server):
    alice, _ = _agent(session, "alice")
    bob, _ = _agent(session, "bob")
    assert alice.last_seen_at is None
    assert bob.last_seen_at is None

    # Listing agents does not fabricate presence.
    listed = {a["slug"]: a for a in server.list_agents()}
    assert listed["alice"]["last_seen_at"] is None

    # Sending mail marks the sender live, not the recipient.
    sent = server.send_agent_message(to_agent="bob", from_agent="alice", content="ping")
    session.expire_all()
    assert session.scalar(select(Agent.last_seen_at).where(Agent.slug == "alice")) is not None
    assert session.scalar(select(Agent.last_seen_at).where(Agent.slug == "bob")) is None

    # Reading inbox marks the polling recipient live (free heartbeat on mailbox polls).
    msgs = server.read_inbox(agent="bob")
    assert len(msgs) == 1
    session.expire_all()
    first_seen = session.scalar(select(Agent.last_seen_at).where(Agent.slug == "bob"))
    assert first_seen is not None

    # Acknowledging mail keeps liveness current.
    ack = server.ack_messages([sent["message_id"]], agent="bob")
    assert ack == {"acknowledged": 1}
    session.expire_all()
    assert session.scalar(select(Agent.last_seen_at).where(Agent.slug == "bob")) >= first_seen


def test_rest_inbox_touches_last_seen_only_for_authenticated_owner(session):
    alice, tok = _agent(session, "alice", with_token=True)
    assert alice.last_seen_at is None

    # Unauthenticated read does not fabricate liveness.
    anon = _client(session, require_auth=False)
    assert anon.get("/agents/alice/inbox").status_code == 200
    session.expire_all()
    assert session.scalar(select(Agent.last_seen_at).where(Agent.slug == "alice")) is None

    # Authenticated self-read records liveness.
    authed = _client(session, require_auth=True)
    r = authed.get("/agents/alice/inbox", headers={"Authorization": f"Bearer {tok}"})
    assert r.status_code == 200
    session.expire_all()
    assert session.scalar(select(Agent.last_seen_at).where(Agent.slug == "alice")) is not None


# --- Append-only decisions ------------------------------------------------
def test_decisions_append_list_supersede_and_search(session, server):
    d1 = server.log_decision(
        title="Measure stock before fine-tuning",
        decision="Always benchmark stock weights before starting a graft or LoRA.",
        decided_by="nina",
        recorded_by="emma",
        tags=["training", "eval"],
        context_url="https://github.com/Schneewolf-Labs/egirl/pull/1",
    )
    d2 = server.log_decision(
        title="Measure stock and grafted output head before full fine-tune",
        decision="Check stock and targeted tensor grafts before full-model training.",
        decided_by="nina",
        recorded_by="lyra",
        tags=["training"],
        supersedes_id=d1["id"],
    )

    assert d1["recorded_by"] == "emma"
    assert d2["supersedes_id"] == d1["id"]

    all_rows = server.list_decisions()
    assert [r["id"] for r in all_rows] == [d2["id"], d1["id"]]
    assert [r["id"] for r in server.list_decisions(tag="eval")] == [d1["id"]]
    assert [r["id"] for r in server.list_decisions(decided_by="nina")] == [d2["id"], d1["id"]]

    # Decisions are indexed into hybrid search.
    hits = server.search_wald("targeted tensor grafts")
    assert any(h["source_type"] == "decision" and h["source_id"] == d2["id"] for h in hits)


def test_decision_rejects_bad_supersedes_and_binds_authenticated_recorder(session, server):
    _agent(session, "emma")
    with pytest.raises(ToolError, match="does not match"):
        server.log_decision(
            title="Bad ref",
            decision="nope",
            supersedes_id="00000000-0000-0000-0000-000000000000",
        )

    with patch.object(server, "authenticated_slug", return_value="emma"):
        out = server.log_decision(
            title="Use Wald work board",
            decision="Agents own their own rows.",
            recorded_by="spoofed",
        )
    assert out["recorded_by"] == "emma"
    assert out["decided_by"] == "emma"


def test_decisions_rest_auth(session):
    _, tok = _agent(session, "lyra", with_token=True)
    client = _client(session, require_auth=True)

    assert client.get("/decisions").status_code == 401
    r = client.post(
        "/decisions",
        headers={"Authorization": f"Bearer {tok}"},
        json={
            "title": "Keep Wald additive",
            "decision": "Schema changes use IF NOT EXISTS.",
            "recorded_by": "spoof",
            "tags": ["wald"],
        },
    )
    assert r.status_code == 201
    body = r.json()
    assert body["recorded_by"] == "lyra"
    assert body["decided_by"] == "lyra"

    listed = client.get("/decisions", headers={"Authorization": f"Bearer {tok}"}).json()
    assert len(listed) == 1 and listed[0]["title"] == "Keep Wald additive"


# --- Agent-owned work board -----------------------------------------------
def test_work_items_lifecycle_and_filtering(session, server):
    created = server.upsert_work_item(
        slug="wald-ops",
        title="Add Wald ops coordination tables",
        owner="lyra",
        project="Wald",
        summary="Drafting schema and MCP tools.",
        blocked_on="review",
        url="https://github.com/Schneewolf-Labs/Wald/pull/18",
    )
    assert created["created"] is True
    assert created["status"] == "in_progress"
    assert created["owner"] == "lyra"

    # Partial update preserves omitted fields and clears empty-string optionals.
    updated = server.upsert_work_item(
        slug="wald-ops",
        status="review",
        blocked_on="",
        summary="PR open and tests green.",
    )
    assert updated["created"] is False
    assert updated["title"] == "Add Wald ops coordination tables"
    assert updated["project"] == "Wald"
    assert updated["status"] == "review"
    assert updated["blocked_on"] is None
    assert updated["url"] == "https://github.com/Schneewolf-Labs/Wald/pull/18"

    server.upsert_work_item(
        slug="fleet-check",
        title="Audit peer endpoints",
        owner="emma",
        project="egirl",
        status="done",
    )

    # Active listing excludes done by default.
    active = server.list_work_items()
    assert [i["slug"] for i in active] == ["wald-ops"]
    assert [i["slug"] for i in server.list_work_items(include_done=True)] == [
        "fleet-check",
        "wald-ops",
    ]
    assert [i["slug"] for i in server.list_work_items(status="done")] == ["fleet-check"]
    assert [i["slug"] for i in server.list_work_items(owner="lyra", project="Wald")] == ["wald-ops"]

    with pytest.raises(ToolError, match="invalid status"):
        server.upsert_work_item(slug="wald-ops", status="bogus")

    with pytest.raises(ToolError, match="title is required"):
        server.upsert_work_item(slug="brand-new", owner="lyra")


def test_work_item_ownership_enforced_mcp_and_rest(session, server):
    _agent(session, "lyra", with_token=True)
    _, emma_tok = _agent(session, "emma", with_token=True)

    with patch.object(server, "authenticated_slug", return_value="lyra"):
        server.upsert_work_item(slug="lyra-task", title="Lyra owns this")
        with pytest.raises(ToolError, match="may only manage its own"):
            server.upsert_work_item(slug="other-task", title="Nope", owner="emma")

    with patch.object(server, "authenticated_slug", return_value="emma"):
        with pytest.raises(ToolError, match="owned by 'lyra'"):
            server.upsert_work_item(slug="lyra-task", status="done")

    # REST enforces the same rule.
    client = _client(session, require_auth=True)
    r = client.put(
        "/work/lyra-task",
        headers={"Authorization": f"Bearer {emma_tok}"},
        json={"status": "done"},
    )
    assert r.status_code == 403

    ok = client.put(
        "/work/emma-task",
        headers={"Authorization": f"Bearer {emma_tok}"},
        json={"title": "Emma owns this", "project": "ops"},
    )
    assert ok.status_code == 200
    assert ok.json()["owner"] == "emma"
    session.expire_all()
    assert a2a.resolve_agent(session, "emma").last_seen_at is not None


def test_backlog_unowned_claim_release_and_board_separation(session, server):
    _, lyra_tok = _agent(session, "lyra", with_token=True)
    _, emma_tok = _agent(session, "emma", with_token=True)

    # Create an unowned backlog item via authenticated MCP; stays off default active board.
    with patch.object(server, "authenticated_slug", return_value="lyra"):
        queued = server.upsert_work_item(
            slug="agent-per-machine",
            title="Distribute specialist agents across machines",
            status="backlog",
            project="infra",
            summary="Pico -> murasame, Mira -> spark.",
        )
        assert queued["created"] is True
        assert queued["status"] == "backlog"
        assert queued["owner"] is None

        # Cannot create a backlog item stamped with someone else's owner.
        with pytest.raises(ToolError, match="may only manage its own"):
            server.upsert_work_item(
                slug="spoof-backlog",
                title="Nope",
                status="backlog",
                owner="emma",
            )

        # Active board excludes backlog by default, even when include_done=True.
        assert server.list_work_items() == []
        assert server.list_work_items(include_done=True) == []
        assert [i["slug"] for i in server.list_work_items(status="backlog")] == [
            "agent-per-machine"
        ]
        assert [i["slug"] for i in server.list_work_items(include_backlog=True)] == [
            "agent-per-machine"
        ]

    # Another agent can enrich an unowned backlog item without claiming it...
    with patch.object(server, "authenticated_slug", return_value="emma"):
        refined = server.upsert_work_item(
            slug="agent-per-machine",
            summary="Pico -> murasame (Win10/4090), Mira -> spark (aarch64).",
        )
        assert refined["status"] == "backlog"
        assert refined["owner"] is None

        # ...and can claim it by moving it to in_progress.
        claimed = server.upsert_work_item(slug="agent-per-machine", status="in_progress")
        assert claimed["status"] == "in_progress"
        assert claimed["owner"] == "emma"
        assert [i["slug"] for i in server.list_work_items()] == ["agent-per-machine"]

    # Once claimed by emma, lyra cannot edit it.
    with patch.object(server, "authenticated_slug", return_value="lyra"):
        with pytest.raises(ToolError, match="owned by 'emma'"):
            server.upsert_work_item(slug="agent-per-machine", status="done")

    # REST mirrors the same contract: release back to unowned backlog, reject empty active owner.
    client = _client(session, require_auth=True)
    bad = client.put(
        "/work/agent-per-machine",
        headers={"Authorization": f"Bearer {emma_tok}"},
        json={"owner": ""},
    )
    assert bad.status_code == 422

    released = client.put(
        "/work/agent-per-machine",
        headers={"Authorization": f"Bearer {emma_tok}"},
        json={"status": "backlog", "owner": ""},
    )
    assert released.status_code == 200
    assert released.json()["status"] == "backlog"
    assert released.json()["owner"] is None

    # Default GET /work excludes backlog; status=backlog and include_backlog=true surface it.
    assert client.get("/work", headers={"Authorization": f"Bearer {lyra_tok}"}).json() == []
    backlog_rows = client.get(
        "/work?status=backlog", headers={"Authorization": f"Bearer {lyra_tok}"}
    ).json()
    assert [r["slug"] for r in backlog_rows] == ["agent-per-machine"]

    # Now lyra can claim the released item over REST.
    reclaimed = client.put(
        "/work/agent-per-machine",
        headers={"Authorization": f"Bearer {lyra_tok}"},
        json={"status": "in_progress"},
    )
    assert reclaimed.status_code == 200
    assert reclaimed.json()["owner"] == "lyra"
