"""
Strategy engines package for the AI Trading Intelligence System.

Exposes equity swing trading engines and NIFTY options iron condor engines.
"""
from __future__ import annotations

from strategies.equity import (
    BacktestTradeRecord,
    IntradayScanResult,
    IntradayScanner,
    IntradaySignalType,
    MarketBreadthSnapshot,
    PatternBacktestSummary,
    PatternPreset,
    PatternScanResult,
    PatternScanner,
    QuadrantState,
    SectorRotationPoint,
    SetupStage,
    StockScreener,
    SwingStrategy,
    TechnicalAnalyzer,
)
from strategies.options import GreeksAnalyzer, IronCondorStrategy, VolatilityAnalyzer

__all__ = [
    "StockScreener",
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
    "VolatilityAnalyzer",
    "GreeksAnalyzer",
    "IronCondorStrategy",
]
