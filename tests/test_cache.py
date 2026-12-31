"""Tests for the MCP read-cache (TTL, LRU bounds, thread-safety, and authz isolation)."""

from __future__ import annotations

import threading
import time
from unittest.mock import patch

import pytest
from mcp.server.fastmcp.exceptions import ToolError
from sqlalchemy.orm import Session

import wald.mcp.cache as cache_mod
from wald.mcp.cache import cached, get_cached, invalidate_cache, set_cached
from wald.models import Agent, Resource, WikiPage
from wald.services import ingest


def test_cached_returns_computed_value_on_miss():
    invalidate_cache()
    call_count = 0

    def compute():
        nonlocal call_count
        call_count += 1
        return {"value": 42}

    result = cached("test:miss", compute)
    assert result == {"value": 42}
    assert call_count == 1


def test_cached_returns_cached_value_on_hit():
    invalidate_cache()
    call_count = 0

    def compute():
        nonlocal call_count
        call_count += 1
        return {"value": 42}

    cached("test:hit", compute)
    result = cached("test:hit", compute)
    assert result == {"value": 42}
    assert call_count == 1  # second call used cache


def test_cached_expires_after_ttl():
    invalidate_cache()
    set_cached("test:expiry", {"value": 42})
    cache_mod._cache["test:expiry"] = (time.monotonic() - 31.0, {"value": 42})
    assert get_cached("test:expiry") is None


def test_invalidate_cache_clears_everything():
    set_cached("test:inv1", 1)
    set_cached("test:inv2", 2)
    invalidate_cache()
    assert get_cached("test:inv1") is None
    assert get_cached("test:inv2") is None


def test_get_cached_returns_none_for_missing_key():
    invalidate_cache()
    assert get_cached("test:nonexistent") is None


def test_cache_scopes_isolate_callers():
    invalidate_cache()
    set_cached("wiki:secret", {"content": "classified"}, scope="alice")
    assert get_cached("wiki:secret", scope="alice") == {"content": "classified"}
    assert get_cached("wiki:secret", scope="bob") is None


def test_cache_evicts_least_recently_used_at_capacity(monkeypatch):
    invalidate_cache()
    monkeypatch.setattr(cache_mod, "_MAX_ENTRIES", 3)
    set_cached("k1", 1)
    set_cached("k2", 2)
    set_cached("k3", 3)
    # Touch k1 so k2 becomes the least recently used entry
    assert get_cached("k1") == 1
    set_cached("k4", 4)
    assert get_cached("k1") == 1
    assert get_cached("k2") is None
    assert get_cached("k3") == 3
    assert get_cached("k4") == 4


def test_cache_handles_concurrent_reads_and_writes():
    invalidate_cache()
    errors: list[Exception] = []

    def worker(idx: int) -> None:
        try:
            for i in range(50):
                key = f"k:{(idx + i) % 10}"
                cached(key, lambda v=i: v, scope=f"agent-{idx % 3}")
                if i % 15 == 0:
                    invalidate_cache()
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors


def test_mcp_cache_does_not_leak_across_callers_under_authz(session, monkeypatch):
    """Caching must never hand an unauthorized agent another caller's grant-filtered data."""
    from wald.config import get_settings
    from wald.mcp import auth as mcp_auth
    from wald.mcp import server

    invalidate_cache()
    alice = Agent(
        slug="alice",
        name="Alice",
        grants=["wiki:read:restricted", "resource:read:secret-db"],
    )
    bob = Agent(slug="bob", name="Bob", grants=[])
    page = WikiPage(
        slug="secret-plan",
        title="Secret Plan",
        space="restricted",
        content="confidential launch schedule",
    )
    res = Resource(
        slug="secret-db",
        name="Secret DB",
        kind="database",
        description="confidential analytics database",
    )
    session.add_all([alice, bob, page, res])
    session.flush()
    ingest.index_wiki_page(session, page)
    ingest.index_resource(session, res)
    session.flush()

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

    # Alice populates the cache for wiki, resources, and search
    with as_agent("alice"):
        assert server.get_wiki_page("secret-plan")["slug"] == "secret-plan"
        assert [r["slug"] for r in server.list_resources()] == ["secret-db"]
        assert server.get_resource("secret-db")["slug"] == "secret-db"
        alice_hits = server.search_wald("confidential")
        assert {h["title"] for h in alice_hits} >= {"Secret Plan", "Secret DB"}

    # Bob must NOT receive Alice's cached entries
    with as_agent("bob"):
        with pytest.raises(ToolError, match="not authorized"):
            server.get_wiki_page("secret-plan")
        assert server.list_resources() == []
        with pytest.raises(ToolError, match="not authorized"):
            server.get_resource("secret-db")
        bob_hits = server.search_wald("confidential")
        assert not ({"Secret Plan", "Secret DB"} & {h["title"] for h in bob_hits})
