"""FastAPI application factory for CORA's authenticated API boundary."""

from __future__ import annotations

from fastapi import FastAPI

from app.api.routes.auth import router as auth_router
from app.api.routes.chat import router as chat_router
from app.api.routes.documents import router as documents_router
from app.api.routes.models import router as models_router


def create_app() -> FastAPI:
    app = FastAPI(
        title="CORA API",
        description="Governance-first conversational access to CORA.",
        version="0.2.0",
        docs_url="/docs",
        redoc_url=None,
    )
    app.include_router(auth_router)
    app.include_router(chat_router)
    app.include_router(documents_router)
    app.include_router(models_router)

    @app.get("/health", tags=["operations"])
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    return app
