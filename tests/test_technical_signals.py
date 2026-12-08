"""
Unit tests for the Technical Analysis and Signal Generation Engine.

Tests:
  - SMA calculation mathematical accuracy
  - RSI range boundaries (strictly within 0 - 100)
  - Bullish technical scoring on uptrending data
  - Bearish technical scoring on downtrending data
  - Volume expansion confirmation detection
"""
from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from core.models import MarketTrend, TechnicalAnalysisResult
from strategies.equity.technical_signals import TechnicalAnalyzer


def test_sma_calculation() -> None:
    """Verify that SMA calculation matches the true arithmetic mean of the window."""
    prices = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0]
    series = pd.Series(prices)

    window = 5
    expected_sma = series.rolling(window).mean().iloc[-1]
    # Mean of [60, 70, 80, 90, 100] = 400 / 5 = 80.0
    assert expected_sma == 80.0

    # Test via TechnicalAnalyzer indicators
    dates = pd.date_range("2024-01-01", periods=len(prices), freq="B")
    df = pd.DataFrame({
        "open": prices,
        "high": [p + 2 for p in prices],
        "low": [p - 2 for p in prices],
        "close": prices,
        "volume": [10000] * len(prices),
    }, index=dates)

    analyzer = TechnicalAnalyzer(sma_fast_len=5, sma_slow_len=10)
    indicators = analyzer._compute_indicators(df)

    assert "sma_50" in indicators or "sma_fast" in indicators or "sma_50" in indicators
    fast_sma = indicators["sma_50"].iloc[-1]
    assert fast_sma == 80.0


def test_rsi_range(sample_market_data: pd.DataFrame) -> None:
    """RSI values must be strictly bounded within [0, 100] across any price series."""
    analyzer = TechnicalAnalyzer(rsi_len=14)

    # 1. Test on random walk market data
    indicators = analyzer._compute_indicators(sample_market_data)
    rsi_series = indicators["rsi"].dropna()
    assert len(rsi_series) > 0
    assert (rsi_series >= 0.0).all()
    assert (rsi_series <= 100.0).all()

    # 2. Test on extreme continuous surge (high RSI)
    surging_close = pd.Series([100.0 * (1.05 ** i) for i in range(50)])
    rsi_high = analyzer._calculate_rsi_fallback(surging_close, period=14).dropna()
    assert (rsi_high >= 0.0).all()
    assert (rsi_high <= 100.0).all()
    assert rsi_high.iloc[-1] > 80.0  # Must reflect intense overbought state

    # 3. Test on extreme continuous drop (low RSI)
    crashing_close = pd.Series([500.0 * (0.95 ** i) for i in range(50)])
    rsi_low = analyzer._calculate_rsi_fallback(crashing_close, period=14).dropna()
    assert (rsi_low >= 0.0).all()
    assert (rsi_low <= 100.0).all()
    assert rsi_low.iloc[-1] < 20.0  # Must reflect intense oversold state


def test_bullish_signals() -> None:
    """Strong uptrending data must produce a bullish overall composite score (>= 60)."""
    n_bars = 60
    base = 1000.0
    dates = pd.date_range("2024-01-01", periods=n_bars, freq="B")

    # Generate steady uptrend with rising highs and lows
    closes = [base + (i * 15.0) + (np.sin(i) * 3.0) for i in range(n_bars)]
    highs = [c + 10.0 for c in closes]
    lows = [c - 5.0 for c in closes]
    opens = [c - 2.0 for c in closes]
    volumes = [1_000_000 + (i * 20_000) for i in range(n_bars)]

    uptrend_df = pd.DataFrame({
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
        "volume": volumes,
    }, index=dates)

    analyzer = TechnicalAnalyzer(sma_fast_len=20, sma_slow_len=50)
    result = analyzer.analyze("BULL_STOCK", uptrend_df)

    assert isinstance(result, TechnicalAnalysisResult)
    assert result.overall_score >= 60.0
    assert result.trend_direction == MarketTrend.TRENDING_UP


def test_bearish_signals() -> None:
    """Downtrending data must produce a bearish composite score (<= 45)."""
    n_bars = 60
    base = 2000.0
    dates = pd.date_range("2024-01-01", periods=n_bars, freq="B")

    # Generate steady downtrend with lower highs and lower lows
    closes = [base - (i * 15.0) - (np.sin(i) * 3.0) for i in range(n_bars)]
    highs = [c + 5.0 for c in closes]
    lows = [c - 10.0 for c in closes]
    opens = [c + 3.0 for c in closes]
    volumes = [1_000_000 + (i * 25_000) for i in range(n_bars)]  # Heavy volume on drop

    downtrend_df = pd.DataFrame({
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
        "volume": volumes,
    }, index=dates)

    analyzer = TechnicalAnalyzer(sma_fast_len=20, sma_slow_len=50)
    result = analyzer.analyze("BEAR_STOCK", downtrend_df)

    assert isinstance(result, TechnicalAnalysisResult)
    assert result.overall_score <= 45.0
    assert result.trend_direction == MarketTrend.TRENDING_DOWN


def test_volume_confirmation() -> None:
    """Volume expansion of >= 1.3x average on an up bar confirms institutional accumulation."""
    n_bars = 40
    dates = pd.date_range("2024-01-01", periods=n_bars, freq="B")

    closes = [500.0 + (i * 1.0) for i in range(n_bars)]
    highs = [c + 5.0 for c in closes]
    lows = [c - 5.0 for c in closes]
    opens = [c - 1.0 for c in closes]
    # Standard volume 1,000,000; final breakout day volume 2,500,000 (2.5x volume expansion)
    volumes = [1_000_000] * (n_bars - 1) + [2_500_000]

    df = pd.DataFrame({
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
        "volume": volumes,
    }, index=dates)

    analyzer = TechnicalAnalyzer()
    result = analyzer.analyze("VOL_CONFIRM_STOCK", df)

    assert result.volume_confirmation is True
