"""Smoke tests that need neither a database nor API keys."""

from __future__ import annotations

from wald.config import get_settings
from wald.schemas import AskRequest, WikiPageIn
from wald.services.embeddings import HashEmbeddingProvider, get_embedding_provider
from wald.services.ingest import _chunk


def test_app_imports():
    from wald.main import create_app

    app = create_app()
    paths = set(app.openapi()["paths"])
    assert "/health" in paths
    assert "/wiki" in paths
    assert "/ask" in paths
    assert "/agents/messages" in paths


def test_dev_mode_uses_hash_embeddings():
    settings = get_settings()
    assert not settings.has_llm  # no key in test env
    assert not settings.has_embeddings
    provider = get_embedding_provider(settings)
    assert isinstance(provider, HashEmbeddingProvider)


def test_has_embeddings_detects_self_hosted_embed_base_url():
    settings = get_settings().model_copy(
        update={"voyage_api_key": None, "embed_base_url": "http://127.0.0.1:8082/v1"}
    )
    assert settings.has_embeddings is True


def test_health_reports_version_and_embeddings():
    from fastapi.testclient import TestClient

    from wald import __version__
    from wald.main import create_app

    r = TestClient(create_app()).get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["version"] == __version__
    assert "embeddings" in body
    assert "embed_dim" in body


def test_hash_embedding_is_deterministic_and_correct_dim():
    settings = get_settings()
    provider = HashEmbeddingProvider(settings.embed_dim)
    a = provider.embed(["how do I connect to the warehouse"])[0]
    b = provider.embed(["how do I connect to the warehouse"])[0]
    assert len(a) == settings.embed_dim
    assert a == b


def test_chunking():
    assert _chunk("") == []
    big = "x" * 3000
    chunks = _chunk(big, size=1200)
    assert len(chunks) == 3
    assert "".join(chunks) == big


def test_schemas_validate():
    page = WikiPageIn(slug="onboarding", title="Onboarding", content="welcome")
    assert page.tags == []
    ask = AskRequest(question="what is our deploy process?")
    assert ask.top_k == 6


def test_mcp_server_constructs():
    from wald.mcp.server import mcp

    assert mcp.name == "wald"


def test_mcp_resources_and_prompts_registered():
    import asyncio

    from wald.mcp.server import mcp

    resources = {str(r.uri) for r in asyncio.run(mcp.list_resources())}
    templates = {t.uriTemplate for t in asyncio.run(mcp.list_resource_templates())}
    prompts = {p.name for p in asyncio.run(mcp.list_prompts())}

    assert {
        "wald://agents",
        "wald://work",
        "wald://decisions",
        "wald://wiki",
        "wald://resources",
    } <= resources
    assert {"wald://wiki/{slug}", "wald://resources/{slug}", "wald://work/{slug}"} <= templates
    assert {"fleet_standup", "log_decision_guide", "work_handoff"} <= prompts
