"""
Unit tests for the Backtesting Framework.

Tests:
  - EquityBacktester on synthetic historical OHLCV data
  - OptionsBacktester on synthetic NIFTY and India VIX data
  - Performance metrics calculation (Sharpe, Sortino, Drawdown, Calmar)
  - Benchmark comparison (Alpha, Beta, Information Ratio)
  - Performance report generation
"""
from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from backtesting.equity_backtest import BacktestResult, EquityBacktester
from backtesting.options_backtest import OptionsBacktester
from backtesting.performance import (
    PerformanceMetrics,
    calculate_metrics,
    compare_with_benchmark,
    generate_performance_report,
)


def test_calculate_metrics_math() -> None:
    """Verify performance metrics mathematical accuracy."""
    # 5 days: 100 -> 105 -> 102 -> 108 -> 110
    equity_curve = [100.0, 105.0, 102.0, 108.0, 110.0]
    trades = [
        {"pnl": 5.0, "holding_days": 2},
        {"pnl": -3.0, "holding_days": 1},
        {"pnl": 8.0, "holding_days": 2},
    ]

    metrics = calculate_metrics(equity_curve, trades)

    assert metrics.total_return_pct == 10.0  # (110 - 100) / 100 * 100
    assert metrics.total_trades == 3
    assert metrics.winning_trades == 2
    assert metrics.losing_trades == 1
    assert metrics.win_rate == round((2 / 3) * 100.0, 2)
    assert metrics.avg_win == 6.5  # (5 + 8) / 2
    assert metrics.avg_loss == -3.0
    assert metrics.profit_factor == round(13.0 / 3.0, 2)
    assert metrics.max_drawdown_pct > 0.0
    assert metrics.sharpe_ratio > 0.0
    assert metrics.sortino_ratio > 0.0
    assert metrics.avg_holding_days == round((2 + 1 + 2) / 3.0, 1)


def test_compare_with_benchmark() -> None:
    """Verify benchmark comparison metrics (alpha, beta, IR)."""
    # Strategy that moves 1.5x of benchmark
    b_eq = [100.0, 102.0, 101.0, 104.0, 106.0, 105.0, 108.0]
    # Strategy returns: approx 1.5x benchmark returns
    s_eq = [100.0, 103.0, 101.5, 106.0, 109.0, 107.5, 112.0]

    comparison = compare_with_benchmark(s_eq, b_eq)

    assert "alpha" in comparison
    assert "beta" in comparison
    assert "information_ratio" in comparison
    assert comparison["beta"] > 1.0  # More volatile / higher beta


def test_generate_performance_report() -> None:
    """Verify string report formatting."""
    metrics = PerformanceMetrics(
        total_return_pct=15.5,
        cagr_pct=18.2,
        max_drawdown_pct=4.5,
        sharpe_ratio=1.85,
        sortino_ratio=2.45,
        profit_factor=2.1,
        win_rate=65.0,
        expectancy=420.0,
        avg_win=1200.0,
        avg_loss=-650.0,
        max_consecutive_losses=2,
        recovery_factor=3.44,
        calmar_ratio=4.04,
        total_trades=20,
        winning_trades=13,
        losing_trades=7,
        avg_holding_days=5.2,
    )
    report = generate_performance_report(metrics)

    assert "STRATEGY PERFORMANCE REPORT" in report
    assert "15.50 %" in report
    assert "1.85" in report
    assert "Total Trades:                    20" in report


def test_equity_backtester(sample_market_data: pd.DataFrame) -> None:
    """Verify EquityBacktester simulation runs without error and returns BacktestResult."""
    backtester = EquityBacktester(
        slippage_pct=0.001,
        brokerage_pct=0.0003,
        taxes_pct=0.001,
    )
    result = backtester.run(
        symbol="SYNTH_RELIANCE",
        historical_df=sample_market_data,
        risk_per_trade=2500.0,
        initial_capital=500_000.0,
    )

    assert isinstance(result, BacktestResult)
    assert result.symbol == "SYNTH_RELIANCE"
    assert result.initial_capital == 500_000.0
    assert len(result.equity_curve) == len(sample_market_data)
    assert result.final_capital > 0.0
    assert result.metrics is not None


def test_options_backtester(sample_market_data: pd.DataFrame) -> None:
    """Verify OptionsBacktester runs and simulates delta-neutral Iron Condors."""
    # Synthetic VIX data
    n_days = len(sample_market_data)
    vix_dates = sample_market_data["date"]
    # VIX in 16 - 20 sweet spot range
    vix_values = np.linspace(16.0, 19.5, n_days)
    vix_df = pd.DataFrame({"date": vix_dates, "close": vix_values})

    backtester = OptionsBacktester(
        target_profit_pct=0.50,
        stop_loss_mult=1.0,
        lot_size=25,
        dte_target=7,
    )
    result = backtester.run(
        nifty_df=sample_market_data,
        vix_df=vix_df,
        risk_per_trade=2500.0,
        initial_capital=500_000.0,
    )

    assert isinstance(result, BacktestResult)
    assert result.initial_capital == 500_000.0
    assert len(result.equity_curve) == n_days
    assert result.metrics is not None
