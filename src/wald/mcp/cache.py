"""In-process TTL cache for read-heavy MCP tools.

Every tool call opens a fresh SQLAlchemy session and runs a query. For read-only
tools that are called frequently (list_agents, list_resources, list_work_items,
list_decisions, find_agents, get_wiki_page, get_resource), a short-lived cache
avoids redundant DB round-trips without risking stale data — the TTL is short
and writes invalidate the cache immediately.
"""

from __future__ import annotations

import time
from typing import Any, Callable, TypeVar

T = TypeVar("T")

_TTL_SECONDS = 30.0
_cache: dict[str, tuple[float, Any]] = {}


def get_cached(key: str) -> Any | None:
    """Return a cached value if it exists and is fresh, else None."""
    entry = _cache.get(key)
    if entry is None:
        return None
    ts, value = entry
    if time.monotonic() - ts > _TTL_SECONDS:
        _cache.pop(key, None)
        return None
    return value


def set_cached(key: str, value: Any) -> None:
    """Store a value with the current timestamp."""
    _cache[key] = (time.monotonic(), value)


def invalidate_cache() -> None:
    """Clear the entire cache. Called after any write."""
    _cache.clear()


def cached(key: str, compute: Callable[[], T]) -> T:
    """Return a cached value, computing and storing it if absent or stale."""
    value = get_cached(key)
    if value is not None:
        return value
    value = compute()
    set_cached(key, value)
    return value
