"""
Tests for 20 EMA Pullback Swing Strategy Engine & Dashboard View.
"""
from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd

from core.models import Product, TradeDirection
from strategies.equity.swing_pullback_scanner import (
    SwingPullbackScanner,
    load_swing_nifty500_meta,
)


def _make_pullback_df(pattern: str = "Bullish Engulfing") -> pd.DataFrame:
    """Build an established daily uptrend followed by a 3-day low-vol pullback and bullish reversal at 20 EMA."""
    start_dt = datetime(2026, 7, 1)
    rows = []
    px = 400.0
    # 70 bars of clean steady uptrend so 20 EMA > 50 EMA and rising
    for i in range(70):
        c = round(px * 1.0035, 2)
        rows.append({
            "timestamp": start_dt + timedelta(days=i),
            "open": round(px, 2),
            "high": round(c + 1.5, 2),
            "low": round(px - 1.0, 2),
            "close": c,
            "volume": 350000,
        })
        px = c

    # 3-day pullback on lower volume toward 20 EMA
    for k in range(3):
        o = px
        c = round(px * 0.990, 2)
        rows.append({
            "timestamp": start_dt + timedelta(days=70 + k),
            "open": round(o, 2),
            "high": round(o + 0.5, 2),
            "low": round(c - 0.8, 2),
            "close": c,
            "volume": 190000,
        })
        px = c

    # Prior bearish candle if testing Bullish Engulfing, then reversal bar
    if pattern == "Bullish Engulfing":
        o_prev, c_prev = round(px + 2.0, 2), round(px - 2.0, 2)
        rows[-1]["open"] = o_prev
        rows[-1]["high"] = round(o_prev + 0.8, 2)
        rows[-1]["low"] = round(c_prev - 0.5, 2)
        rows[-1]["close"] = c_prev
        rows.append({
            "timestamp": start_dt + timedelta(days=73),
            "open": round(c_prev - 0.3, 2),
            "high": round(o_prev + 4.0, 2),
            "low": round(c_prev - 1.5, 2),
            "close": round(o_prev + 3.5, 2),
            "volume": 480000,
        })
    else:
        # Hammer reversal candle
        rows.append({
            "timestamp": start_dt + timedelta(days=73),
            "open": round(px, 2),
            "high": round(px + 1.4, 2),
            "low": round(px - 8.5, 2),
            "close": round(px + 1.2, 2),
            "volume": 460000,
        })

    return pd.DataFrame(rows)


def test_position_sizing_exact_formula():
    """Verify exact formula: Qty = (Capital * Risk%) / (Entry - StopLoss)."""
    sz = SwingPullbackScanner.calculate_position_size(
        capital=200000.0,
        risk_pct=0.5,
        entry_price=509.0,
        stop_loss=494.0,
    )
    assert sz["risk_budget"] == 1000.0
    assert sz["risk_per_share"] == 15.0
    assert sz["qty"] == 66
    assert sz["investment"] == 33594.0
    assert sz["planned_loss"] == 990.0


def test_candlestick_patterns_and_pullback_evaluation():
    """Verify Bullish Engulfing + Hammer detection and full Stage 1 + Stage 2 evaluation."""
    scanner = SwingPullbackScanner()

    eng_df = _make_pullback_df("Bullish Engulfing")
    pat_e, ok_e = scanner.detect_bullish_reversal_candle(eng_df, idx=-1)
    assert ok_e is True and pat_e == "Bullish Engulfing"

    ham_df = _make_pullback_df("Hammer")
    pat_h, ok_h = scanner.detect_bullish_reversal_candle(ham_df, idx=-1)
    assert ok_h is True and pat_h == "Hammer"

    ev = scanner.evaluate_stock_pullback(
        "TITAN",
        eng_df,
        rsi_min=45.0,
        rsi_max=70.0,
        max_dist_ema20_pct=3.5,
        capital=200000.0,
        risk_pct=0.5,
        rr_ratio=2.0,
    )
    assert ev is not None
    assert ev["ema20"] > ev["ema50"]
    assert ev["is_reversal"] is True
    assert ev["checks"]["pb_vol_low"] is True
    assert ev["entry"] > ev["stop_loss"]
    assert ev["target_2r"] > ev["target_1r"] > ev["entry"]
    assert ev["target_3r"] > ev["target_2r"]

    prop = scanner.create_cnc_proposal(ev)
    assert prop.symbol == "TITAN"
    assert prop.direction == TradeDirection.BUY
    assert prop.product == Product.CNC


def test_swing_pullback_backtest_and_diagrams():
    """Verify next-day confirmation backtest, 10-day max hold, year filter & view charts."""
    from dashboard.views.swing_trading import (
        _build_pullback_textbook_diagram,
        _build_reversal_patterns_diagram,
        _build_swing_daily_fig,
    )

    meta = load_swing_nifty500_meta()
    assert len(meta) >= 450

    df = _make_pullback_df("Bullish Engulfing")
    # Add follow-through days so Day i+1 confirms entry and hits 2R target within 10 trading days
    last_ts = pd.Timestamp(df["timestamp"].iloc[-1])
    last_close = float(df["close"].iloc[-1])
    extra = []
    for k in range(1, 8):
        c = round(last_close + k * 4.5, 2)
        extra.append({
            "timestamp": last_ts + timedelta(days=k),
            "open": round(last_close + (k - 1) * 4.5 + 0.5, 2),
            "high": round(c + 1.0, 2),
            "low": round(last_close + (k - 1) * 4.5, 2),
            "close": c,
            "volume": 420000,
        })
    full_df = pd.concat([df, pd.DataFrame(extra)], ignore_index=True)

    scanner = SwingPullbackScanner()
    trades = scanner.backtest_symbol_pullback(
        "TITAN",
        full_df,
        year=2026,
        rsi_min=45.0,
        rsi_max=70.0,
        max_dist_ema20_pct=3.5,
        capital=200000.0,
        risk_pct=0.5,
        rr_ratio=2.0,
        max_hold_days=10,
    )
    assert len(trades) >= 1
    assert trades[0].holding_days <= 10
    assert trades[0].pnl_inr > 0
    assert scanner.backtest_symbol_pullback("TITAN", full_df, year=2025) == []

    ev = scanner.evaluate_stock_pullback("TITAN", df, rsi_min=45.0, rsi_max=70.0, max_dist_ema20_pct=3.5)
    assert ev is not None
    assert len(_build_swing_daily_fig(ev).data) >= 6
    assert len(_build_pullback_textbook_diagram().data) >= 4
    assert len(_build_reversal_patterns_diagram().data) >= 3
