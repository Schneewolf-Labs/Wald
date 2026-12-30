"""Tests for the MCP read-cache."""

from __future__ import annotations

import time

from wald.mcp.cache import cached, get_cached, invalidate_cache, set_cached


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
    # Manually backdate the entry to simulate expiry
    import wald.mcp.cache as cache_mod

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
