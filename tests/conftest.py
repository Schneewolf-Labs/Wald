"""Shared fixtures.

Two rules.

**Tests never touch the real hub.** They run against a side database (`<db>_test`), created
on demand. Wald exists to hold an organization's private material, so a suite that wrote
into the configured database would be writing into exactly the data nobody can afford to
have clobbered -- and the quickstart tells people to load content into it.

**Tests that do not need Postgres never open a connection**, and tests that do skip
cleanly when it is absent, so `pytest` stays useful on a machine with no Docker.
"""

from __future__ import annotations

import os

import pytest
from sqlalchemy import create_engine
from sqlalchemy.engine import make_url
from sqlalchemy.exc import SQLAlchemyError

# Environment pinned before anything imports wald.config (get_settings caches on first
# call; wald is only imported inside fixtures and tests). Inline indexing, for both rules
# above: tests assert chunks exist the moment a write returns, and the background worker
# opens its own sessions on the *configured* engine -- the real hub, exactly what the
# suite must never touch. And the suite must not inherit the developer's .env or shell:
# a configured embedding endpoint would make it depend on a live local server (and its
# dimension), and real API keys would turn dev-mode assertions into billed network calls.
os.environ.setdefault("WALD_BACKGROUND_INDEXING", "false")
for _var in ("WALD_EMBED_BASE_URL", "WALD_LLM_BASE_URL", "VOYAGE_API_KEY", "ANTHROPIC_API_KEY"):
    os.environ[_var] = ""
os.environ["WALD_EMBED_DIM"] = "1024"
os.environ["WALD_REQUIRE_AUTH"] = "false"
os.environ["WALD_ENFORCE_AUTHZ"] = "false"
os.environ["WALD_WEB_UI_OPEN"] = "false"


@pytest.fixture(scope="session")
def _engine():
    from wald.config import get_settings

    url = make_url(get_settings().database_url)
    test_url = url.set(database=f"{url.database}_test")

    # CREATE DATABASE cannot run inside a transaction, hence AUTOCOMMIT on a connection to
    # the configured database rather than the one being created.
    admin = create_engine(url, isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as conn:
            exists = conn.exec_driver_sql(
                "SELECT 1 FROM pg_database WHERE datname = %s", (test_url.database,)
            ).scalar()
            if not exists:
                conn.exec_driver_sql(f'CREATE DATABASE "{test_url.database}"')
    except SQLAlchemyError as exc:
        pytest.skip(f"no database available: {type(exc).__name__}")
    finally:
        admin.dispose()

    # Built through the production path, so the suite cannot pass against a schema the
    # application would never produce.
    from wald.db import init_schema

    engine = create_engine(test_url, future=True)
    init_schema(engine)

    # Tests roll back, but the few that must commit (a worker session cannot see a
    # savepoint) leave rows behind if a run dies before their cleanup. Those survive into
    # every later run and break any test that expects an empty hub, so start from one.
    # Only ever the `_test` database built above, never the configured one.
    from wald.models.base import Base

    tables = ", ".join(f'"{t.name}"' for t in Base.metadata.sorted_tables)
    with engine.begin() as conn:
        conn.exec_driver_sql(f"TRUNCATE {tables} CASCADE")
    yield engine
    engine.dispose()


@pytest.fixture
def session(_engine):
    """A session on a transaction that is always rolled back.

    Every test therefore sees the same empty starting state regardless of order, which is
    what lets a test assert on the difference between "created" and "unchanged".
    """
    from sqlalchemy.orm import Session

    connection = _engine.connect()
    transaction = connection.begin()
    # join_transaction_mode keeps a commit() inside the code under test as a savepoint
    # release, so the outer rollback still discards everything.
    db = Session(bind=connection, expire_on_commit=False, join_transaction_mode="create_savepoint")
    try:
        yield db
    finally:
        db.close()
        transaction.rollback()
        connection.close()
