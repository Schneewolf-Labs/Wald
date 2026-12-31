"""Opaque keyset cursors for newest-first `(created_at, id)` pagination."""

from __future__ import annotations

import base64
import uuid
from datetime import UTC, datetime


def encode_cursor(created_at: datetime, row_id: uuid.UUID) -> str:
    """Encode a `(created_at, id)` pair as a URL-safe opaque string."""
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=UTC)
    payload = f"{created_at.isoformat()}|{row_id}".encode()
    return base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")


def decode_cursor(cursor: str) -> tuple[datetime, uuid.UUID]:
    """Decode an opaque cursor back into `(created_at, id)`, raising ValueError if malformed."""
    try:
        padded = cursor + "=" * (-len(cursor) % 4)
        raw = base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8")
        ts_str, id_str = raw.split("|", 1)
        dt = datetime.fromisoformat(ts_str)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return dt, uuid.UUID(id_str)
    except Exception as exc:
        raise ValueError(f"invalid cursor '{cursor}'") from exc
