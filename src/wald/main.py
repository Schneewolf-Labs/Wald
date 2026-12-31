"""FastAPI application: the core REST surface (humans + web UI)."""

from __future__ import annotations

from fastapi import FastAPI

from wald import __version__, web
from wald.api import agents, messages, ops, resources, search, wiki
from wald.config import get_settings


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="Wald",
        version=__version__,
        summary="Enterprise information hub for AI agents and humans.",
    )

    @app.get("/health", tags=["meta"])
    def health() -> dict[str, object]:
        return {
            "status": "ok",
            "version": __version__,
            "env": settings.env,
            "llm_synthesis": settings.has_llm,
            "embeddings": settings.has_embeddings,
            "embed_dim": settings.embed_dim,
            "voyage_embeddings": bool(settings.voyage_api_key),
        }

    app.include_router(wiki.router)
    app.include_router(resources.router)
    app.include_router(agents.router)
    app.include_router(messages.router)
    app.include_router(ops.router)
    app.include_router(search.router)
    # Last, so the JSON API keeps ownership of the paths it already defines; the web UI
    # lives at / and under /ui and cannot shadow them.
    app.include_router(web.router)
    return app


app = create_app()


def run() -> None:
    """Console-script entry point (``wald-api``)."""
    import uvicorn

    from wald.db import SchemaMismatch, check_embedding_dim, engine

    from wald.guards import serving_problem

    settings = get_settings()
    problem = serving_problem(settings, settings.host)
    if problem:
        raise SystemExit(f"wald-api: {problem}")

    # Same reasoning as the MCP server: a dimension mismatch makes every search fail while
    # the service looks healthy, so refuse to start instead.
    try:
        check_embedding_dim(engine)
    except SchemaMismatch as exc:
        raise SystemExit(f"wald-api: {exc}") from exc

    uvicorn.run(
        "wald.main:app", host=settings.host, port=settings.port, reload=settings.env == "dev"
    )
