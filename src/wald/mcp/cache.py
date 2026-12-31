"""In-process TTL + LRU cache for read-heavy MCP tools.

Every tool call opens a fresh SQLAlchemy session and runs a query. For read-only
tools that are called frequently (list_agents, list_resources, list_work_items,
list_decisions, find_agents, get_wiki_page, get_resource), a short-lived cache
avoids redundant DB round-trips without risking stale data — the TTL is short
and writes invalidate the cache immediately.

Callers that return grant-filtered views pass `scope` (the authenticated agent
slug) so one caller's cached view never leaks to another agent under
`WALD_ENFORCE_AUTHZ=true`.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Any, TypeVar

T = TypeVar("T")

_TTL_SECONDS = 30.0
_MAX_ENTRIES = 256
_MISSING = object()

_lock = threading.Lock()
_cache: OrderedDict[str, tuple[float, Any]] = OrderedDict()


def _scoped_key(key: str, scope: str | None) -> str:
    return f"{scope}:{key}" if scope is not None else key


def _prune_expired_locked(now: float) -> None:
    expired = [k for k, (ts, _) in _cache.items() if now - ts > _TTL_SECONDS]
    for k in expired:
        _cache.pop(k, None)


def get_cached(key: str, *, scope: str | None = None) -> Any | None:
    """Return a cached value if it exists and is fresh, else None."""
    full_key = _scoped_key(key, scope)
    with _lock:
        entry = _cache.get(full_key)
        if entry is None:
            return None
        ts, value = entry
        if time.monotonic() - ts > _TTL_SECONDS:
            _cache.pop(full_key, None)
            return None
        _cache.move_to_end(full_key)
        return value


def set_cached(key: str, value: Any, *, scope: str | None = None) -> None:
    """Store a value with the current timestamp, evicting oldest entries past capacity."""
    full_key = _scoped_key(key, scope)
    now = time.monotonic()
    with _lock:
        if full_key in _cache:
            _cache[full_key] = (now, value)
            _cache.move_to_end(full_key)
            return
        if len(_cache) >= _MAX_ENTRIES:
            _prune_expired_locked(now)
        while len(_cache) >= _MAX_ENTRIES:
            _cache.popitem(last=False)
        _cache[full_key] = (now, value)


def invalidate_cache() -> None:
    """Clear the entire cache. Called after any write."""
    with _lock:
        _cache.clear()


def cached(key: str, compute: Callable[[], T], *, scope: str | None = None) -> T:
    """Return a cached value, computing and storing it if absent or stale."""
    full_key = _scoped_key(key, scope)
    with _lock:
        entry = _cache.get(full_key)
        if entry is not None:
            ts, value = entry
            if time.monotonic() - ts <= _TTL_SECONDS:
                _cache.move_to_end(full_key)
                return value
            _cache.pop(full_key, None)

    value = compute()
    set_cached(key, value, scope=scope)
    return value
