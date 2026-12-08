"""
Equity trading strategies package.

Provides fundamental screening, technical analysis, and swing trading proposal generation.
"""
from __future__ import annotations

from strategies.equity.intraday_scanner import (
    IntradayScanResult,
    IntradayScanner,
    IntradaySignalType,
)
from strategies.equity.pattern_scanner import (
    BacktestTradeRecord,
    MarketBreadthSnapshot,
    PatternBacktestSummary,
    PatternPreset,
    PatternScanResult,
    PatternScanner,
    QuadrantState,
    SectorRotationPoint,
    SetupStage,
)
from strategies.equity.stock_screener import ScreenerCriteria, ScreenerResult, StockScreener
from strategies.equity.swing_strategy import SwingStrategy
from strategies.equity.technical_signals import TechnicalAnalyzer

__all__ = [
    "StockScreener",
    "ScreenerCriteria",
    "ScreenerResult",
    "TechnicalAnalyzer",
    "SwingStrategy",
    "IntradayScanner",
    "IntradayScanResult",
    "IntradaySignalType",
    "PatternScanner",
    "PatternScanResult",
    "PatternPreset",
    "SetupStage",
    "QuadrantState",
    "MarketBreadthSnapshot",
    "SectorRotationPoint",
    "PatternBacktestSummary",
    "BacktestTradeRecord",
]
