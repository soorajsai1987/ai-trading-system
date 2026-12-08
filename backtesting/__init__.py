"""
Backtesting package for the AI Trading Intelligence System.

Includes:
  - Equity swing backtester (EquityBacktester)
  - Options iron condor backtester (OptionsBacktester)
  - Backtest result container (BacktestResult)
  - Performance metrics and reporting (calculate_metrics, compare_with_benchmark, generate_performance_report)
"""
from __future__ import annotations

from backtesting.equity_backtest import BacktestResult, EquityBacktester
from backtesting.options_backtest import OptionsBacktester
from backtesting.performance import (
    PerformanceMetrics,
    calculate_metrics,
    compare_with_benchmark,
    generate_performance_report,
)

__all__ = [
    "BacktestResult",
    "EquityBacktester",
    "OptionsBacktester",
    "PerformanceMetrics",
    "calculate_metrics",
    "compare_with_benchmark",
    "generate_performance_report",
]
