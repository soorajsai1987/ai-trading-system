"""
Dashboard package for the AI Trading Intelligence System.

Contains the Streamlit web interface, page views, and paper trading state management.
"""
from __future__ import annotations

from dashboard.paper_engine import (
    PaperTradingEngine,
    format_inr,
    format_percent,
    get_paper_engine,
)

__all__ = [
    "PaperTradingEngine",
    "get_paper_engine",
    "format_inr",
    "format_percent",
]
