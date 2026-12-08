"""
FastAPI application package for the AI Trading Intelligence System.

Exports the configured FastAPI app instance and factory function.
"""
from __future__ import annotations

from api.main import app, create_app

__all__ = ["app", "create_app"]
