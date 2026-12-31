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


def test_decisions_superseded_by_search_pagination_and_single_get(session, server):
    from datetime import UTC, datetime, timedelta

    from wald.models import Decision

    base = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    d1 = Decision(
        title="Use fp16 weights",
        decision="Serve fp16 everywhere.",
        decided_by="nina",
        recorded_by="lyra",
        tags=["inference"],
        created_at=base,
        updated_at=base,
    )
    session.add(d1)
    session.flush()
    d2 = Decision(
        title="Use quantized Q4_K_M weights",
        decision="Prefer Q4_K_M quantization for VRAM headroom.",
        decided_by="nina",
        recorded_by="emma",
        tags=["inference", "quant"],
        supersedes_id=d1.id,
        created_at=base + timedelta(minutes=1),
        updated_at=base + timedelta(minutes=1),
    )
    d3 = Decision(
        title="Adopt pgvector HNSW",
        decision="Keep embeddings indexed with pgvector.",
        decided_by="lyra",
        recorded_by="lyra",
        tags=["wald"],
        created_at=base + timedelta(minutes=2),
        updated_at=base + timedelta(minutes=2),
    )
    session.add_all([d2, d3])
    session.flush()

    client = _client(session)

    # First page of 2 returns d3, d2 and X-Next-Cursor pointing to d1
    r1 = client.get("/decisions?limit=2")
    assert r1.status_code == 200
    page1 = r1.json()
    assert [d["id"] for d in page1] == [str(d3.id), str(d2.id)]
    assert page1[0]["superseded_by_id"] is None
    assert page1[1]["superseded_by_id"] is None
    cursor = r1.headers.get("x-next-cursor")
    assert cursor

    r2 = client.get(f"/decisions?limit=2&before={cursor}")
    assert r2.status_code == 200
    page2 = r2.json()
    assert [d["id"] for d in page2] == [str(d1.id)]
    assert page2[0]["superseded_by_id"] == str(d2.id)
    assert "x-next-cursor" not in r2.headers

    # Malformed cursor -> 422
    assert client.get("/decisions?before=not-a-cursor").status_code == 422

    # Full-text / substring filter q=
    q_rows = client.get("/decisions?q=quantization").json()
    assert [d["id"] for d in q_rows] == [str(d2.id)]

    # Exclude superseded decisions
    active_only = client.get("/decisions?include_superseded=false").json()
    assert [d["id"] for d in active_only] == [str(d3.id), str(d2.id)]

    # Single decision lookup (REST + MCP)
    one = client.get(f"/decisions/{d1.id}")
    assert one.status_code == 200
    assert one.json()["superseded_by_id"] == str(d2.id)
    assert client.get("/decisions/00000000-0000-0000-0000-000000000000").status_code == 404

    mcp_one = server.get_decision(str(d1.id))
    assert mcp_one["superseded_by_id"] == str(d2.id)
    mcp_list = server.list_decisions(q="Q4_K_M")
    assert [d["id"] for d in mcp_list] == [str(d2.id)]


def test_work_item_single_get_and_search_indexing(session, server):
    from wald.mcp.cache import invalidate_cache

    invalidate_cache()
    created = server.upsert_work_item(
        slug="quantum-cache-fix",
        owner="lyra",
        title="Fix quantum cache invalidation",
        project="Wald",
        summary="Ensure hyperdrive cache keys isolate callers cleanly.",
    )
    assert created["slug"] == "quantum-cache-fix"

    # Single GET over MCP and REST
    assert server.get_work_item("quantum-cache-fix")["title"] == "Fix quantum cache invalidation"
    with pytest.raises(ToolError, match="no work item"):
        server.get_work_item("does-not-exist")

    client = _client(session)
    r = client.get("/work/quantum-cache-fix")
    assert r.status_code == 200
    assert r.json()["slug"] == "quantum-cache-fix"
    assert client.get("/work/does-not-exist").status_code == 404

    # Searchable through hybrid search with slug populated
    hits = server.search_wald("hyperdrive cache keys")
    assert any(
        h["source_type"] == "work" and h["slug"] == "quantum-cache-fix" for h in hits
    )


def test_mcp_list_wiki_pages_filters_and_respects_authz(session, server, monkeypatch):
    from wald.mcp import auth as mcp_auth
    from wald.mcp.cache import invalidate_cache
    from wald.models import WikiPage

    invalidate_cache()
    alice = Agent(slug="alice", name="Alice", grants=["wiki:read:engineering"])
    session.add(alice)
    session.add_all(
        [
            WikiPage(slug="eng-ops", title="Eng Ops", space="engineering", tags=["ops"]),
            WikiPage(slug="eng-dev", title="Eng Dev", space="engineering", tags=["dev"]),
            WikiPage(slug="hr-pay", title="HR Pay", space="hr", tags=["ops"]),
        ]
    )
    session.flush()

    assert len(server.list_wiki_pages()) == 3
    assert [p["slug"] for p in server.list_wiki_pages(space="engineering", tag="ops")] == [
        "eng-ops"
    ]

    invalidate_cache()
    monkeypatch.setattr(
        server,
        "_settings",
        get_settings().model_copy(update={"require_auth": True, "enforce_authz": True}),
    )
    monkeypatch.setattr(mcp_auth, "authenticated_slug", lambda: "alice")
    with patch.object(server, "authenticated_slug", return_value="alice"):
        visible = server.list_wiki_pages()
        assert {p["slug"] for p in visible} == {"eng-ops", "eng-dev"}
