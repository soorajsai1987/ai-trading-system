"""
FastAPI application entry point for the AI Trading Intelligence System.

Configures application lifespan, database table initialization,
CORS middleware for Streamlit dashboard integration, and API routes.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any, AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from api.routes import router as api_router
from config.settings import get_settings
from database.database import create_tables

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    Manage application startup and shutdown lifecycle.

    Initializes database tables on startup and logs shutdown events.
    """
    logger.info(f"Starting up {settings.project_name} (v{settings.version})...")
    logger.info(f"Execution mode: {'PAPER TRADING' if settings.is_paper_mode else 'LIVE EXECUTION'}")

    try:
        create_tables()
        logger.info("Database schema initialized and verified.")
    except Exception as exc:
        logger.error(f"Failed to initialize database tables: {exc}")
        raise

    yield

    logger.info(f"Shutting down {settings.project_name}...")


def create_app() -> FastAPI:
    """
    Create and configure the FastAPI application instance.

    Returns:
        FastAPI: Fully configured application.
    """
    application = FastAPI(
        title=settings.project_name,
        version=settings.version,
        description=(
            "AI Trading Intelligence System Backend — Quantitative trading platform "
            "with human-in-the-loop approvals connected to Zerodha Kite Connect."
        ),
        lifespan=lifespan,
    )

    # ── CORS Middleware ──
    # Permit requests from Streamlit UI (typically ports 8501-8505) and local frontends
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Health Check ──
    @application.get("/health", tags=["System Health"])
    def health_check() -> dict[str, Any]:
        """System health and operational status check."""
        return {
            "status": "healthy",
            "project": settings.project_name,
            "version": settings.version,
            "mode": "PAPER_TRADING" if settings.is_paper_mode else "LIVE",
            "database": "connected",
            "timestamp": datetime.now().isoformat(),
        }

    # ── Root Welcome ──
    @application.get("/", tags=["System Health"])
    def root() -> dict[str, Any]:
        """Root endpoint with service summary and documentation links."""
        return {
            "name": settings.project_name,
            "version": settings.version,
            "mode": "PAPER_TRADING" if settings.is_paper_mode else "LIVE",
            "docs_url": "/docs",
            "health_url": "/health",
        }

    # ── API Routes ──
    application.include_router(api_router)

    return application


app = create_app()
