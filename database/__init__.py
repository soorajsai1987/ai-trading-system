"""
Database package for the AI Trading Intelligence System.

Exports database engine configuration, session management,
SQLAlchemy ORM models, and the repository access layer.
"""
from __future__ import annotations

from database.database import create_tables, get_db, get_engine, get_session
from database.models import (
    ApprovalRecord,
    Base,
    DailyPnLRecord,
    OrderRecord,
    PositionRecord,
    RiskEventRecord,
    TradeProposalRecord,
)
from database.repository import TradingRepository

__all__ = [
    "create_tables",
    "get_db",
    "get_engine",
    "get_session",
    "Base",
    "TradeProposalRecord",
    "ApprovalRecord",
    "OrderRecord",
    "PositionRecord",
    "DailyPnLRecord",
    "RiskEventRecord",
    "TradingRepository",
]
