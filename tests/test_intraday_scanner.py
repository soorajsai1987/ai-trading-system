"""
Unit tests for the Intraday Stock Scanner engine.

Tests:
1. Mathematical accuracy of VWAP calculation
2. Opening Range Breakout (ORB) detection
3. Relative Volume (RVOL) multiplier calculation
4. Intraday proposal generation and risk limits
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import pytest

from core.models import Product, StrategySource, TradeDirection
from strategies.equity.intraday_scanner import (
    IntradayScanResult,
    IntradayScanner,
    IntradaySignalType,
)


@pytest.fixture
def sample_intraday_bars() -> pd.DataFrame:
    """Generate 10 synthetic 5-minute bars."""
    start = datetime.now().replace(hour=9, minute=15, second=0, microsecond=0)
    data = []
    prices = [100.0, 101.5, 101.0, 102.5, 103.0, 102.8, 103.5, 104.0, 105.0, 106.0]
    volumes = [10000, 12000, 8000, 15000, 14000, 11000, 13000, 16000, 25000, 45000]

    for i in range(10):
        c = prices[i]
        o = prices[i - 1] if i > 0 else 99.5
        h = max(o, c) + 0.5
        l = min(o, c) - 0.5
        data.append({
            "timestamp": start + timedelta(minutes=5 * i),
            "open": o,
            "high": h,
            "low": l,
            "close": c,
            "volume": volumes[i],
        })
    return pd.DataFrame(data)


def test_calculate_vwap_math(sample_intraday_bars: pd.DataFrame) -> None:
    """Verify VWAP equals sum(Typical_Price * Volume) / sum(Volume)."""
    vwap = IntradayScanner.calculate_vwap(sample_intraday_bars)
    assert len(vwap) == len(sample_intraday_bars)

    # Check terminal point manually
    typical = (sample_intraday_bars["high"] + sample_intraday_bars["low"] + sample_intraday_bars["close"]) / 3.0
    expected_terminal_vwap = float((typical * sample_intraday_bars["volume"]).sum() / sample_intraday_bars["volume"].sum())
    assert abs(float(vwap.iloc[-1]) - expected_terminal_vwap) < 1e-4


def test_calculate_orb_range(sample_intraday_bars: pd.DataFrame) -> None:
    """Verify ORB extracts high and low of first N minutes (3 bars for 15m)."""
    orb_high, orb_low = IntradayScanner.calculate_orb(sample_intraday_bars, minutes=15)
    first_3 = sample_intraday_bars.iloc[:3]
    assert orb_high == float(first_3["high"].max())
    assert orb_low == float(first_3["low"].min())
    assert orb_high > orb_low


def test_calculate_rvol(sample_intraday_bars: pd.DataFrame) -> None:
    """Verify RVOL correctly divides current volume by lookback average."""
    rvol = IntradayScanner.calculate_rvol(sample_intraday_bars, lookback_bars=5)
    prior_5 = sample_intraday_bars["volume"].iloc[-6:-1]
    expected_rvol = round(float(sample_intraday_bars["volume"].iloc[-1] / prior_5.mean()), 2)
    assert rvol == expected_rvol
    assert rvol > 1.5  # Surge in bar 10


def test_scan_stock_bullish_orb(sample_intraday_bars: pd.DataFrame) -> None:
    """Verify scan_stock flags ORB breakout when price surpasses 15m range."""
    scanner = IntradayScanner(orb_minutes=15, rvol_threshold=1.5, max_risk_per_trade=2500.0)
    res = scanner.scan_stock("INFY", sample_intraday_bars)

    assert res is not None
    assert res.symbol == "INFY"
    assert res.direction == TradeDirection.BUY
    assert res.quality_score >= 70.0
    assert res.suggested_entry > res.suggested_stop
    assert res.suggested_target > res.suggested_entry
    assert res.risk_reward_ratio >= 1.5


def test_generate_intraday_proposal(sample_intraday_bars: pd.DataFrame) -> None:
    """Verify generated proposal sets MIS product, tight expiry, and valid risk sizing."""
    scanner = IntradayScanner(orb_minutes=15, rvol_threshold=1.5, max_risk_per_trade=2500.0)
    res = scanner.scan_stock("RELIANCE", sample_intraday_bars)
    assert res is not None

    prop = scanner.generate_intraday_proposal(res)
    assert prop.symbol == "RELIANCE"
    assert prop.product == Product.MIS
    assert prop.holding_period_days == 0
    assert prop.risk_amount <= 2500.0
    assert prop.quantity >= 1

    # Check 120s fast expiry
    lifespan = (prop.expires_at - prop.proposed_at).total_seconds()
    assert 115 <= lifespan <= 125


def test_multiday_session_isolation_and_zero_vol_opening_bar() -> None:
    """Verify multi-day bars isolate latest session for VWAP/ORB and handle 0-volume 09:15 bars."""
    day1_start = datetime(2026, 11, 30, 9, 15)
    day2_start = datetime(2026, 12, 1, 9, 15)

    rows = []
    # Day 1 bars around 1000
    for i in range(6):
        rows.append({
            "timestamp": day1_start + timedelta(minutes=5 * i),
            "open": 1000.0,
            "high": 1005.0,
            "low": 995.0,
            "close": 1000.0,
            "volume": 20000,
        })

    # Day 2 bars around 1140 (bar 0 has volume=0 like Yahoo Finance 09:15 NSE ticks)
    d2_closes = [1145.0, 1140.0, 1143.0, 1148.0, 1152.0, 1160.0]
    d2_vols = [0, 22000, 21000, 24000, 28000, 55000]
    for i, (c, v) in enumerate(zip(d2_closes, d2_vols)):
        o = d2_closes[i - 1] if i > 0 else 1147.0
        rows.append({
            "timestamp": day2_start + timedelta(minutes=5 * i),
            "open": o,
            "high": max(o, c) + 1.0,
            "low": min(o, c) - 1.0,
            "close": c,
            "volume": v,
        })

    df = pd.DataFrame(rows)
    scanner = IntradayScanner(orb_minutes=15, rvol_threshold=1.5)
    metrics = scanner.get_session_metrics("SBIN", df)
    assert metrics is not None
    # VWAP & ORB must be from Day 2 (~1140s), NOT polluted by Day 1 (~1000s)
    assert metrics["vwap"] > 1100.0
    assert metrics["orb_high"] > 1100.0
    assert metrics["ltp"] == 1160.0
    # Change % compared against Day 1 close (1000.0) -> +16.0%
    assert metrics["change_pct"] == 16.0
    assert metrics["rvol"] == 2.75

    res = scanner.scan_stock("SBIN", df)
    assert res is not None
    assert res.ltp == 1160.0
    assert res.suggested_stop < res.suggested_entry


def test_live_feed_offline_fallback() -> None:
    """Verify live_feed falls back cleanly to baseline prices when offline."""
    from data.live_feed import get_live_intraday_bars, get_live_prices

    prices = get_live_prices(["SBIN", "RELIANCE", "BHARTIARTL", "AXISBANK"], allow_network=False)
    assert prices["SBIN"] > 1000.0
    assert prices["RELIANCE"] > 1000.0
    assert prices["BHARTIARTL"] > 1800.0
    assert prices["AXISBANK"] > 1100.0

    bars_map, is_live = get_live_intraday_bars(["SBIN"], allow_network=False)
    assert bars_map == {}
    assert is_live is False


def test_evaluate_vwap_orb_rules_buy_and_sell() -> None:
    """Verify exact 5-condition VWAP + 15m ORB rules (20-bar avg vol, candle SL, 1:2 target)."""
    start_dt = datetime(2026, 12, 9, 9, 15)
    # Build 22 bars: first 3 bars form 9:15-9:30 ORB [998..1006], bars 3..20 coil around 1002 with vol ~20k,
    # bar 21 breaks out strongly above 1006 & VWAP on 50k vol (> 1.5x avg of prev 20 bars)
    rows = []
    for i in range(21):
        c = 1002.0 + (2.0 if i == 1 else 0.0)
        rows.append({
            "timestamp": start_dt + timedelta(minutes=5 * i),
            "open": 1001.0,
            "high": 1006.0 if i < 3 else 1004.0,
            "low": 998.0 if i < 3 else 1000.0,
            "close": c,
            "volume": 20000,
        })
    rows.append({
        "timestamp": start_dt + timedelta(minutes=5 * 21),
        "open": 1004.0,
        "high": 1018.0,
        "low": 1003.0,
        "close": 1016.0,
        "volume": 50000,
    })

    scanner = IntradayScanner()
    buy_ev = scanner.evaluate_vwap_orb_rules("SBIN", pd.DataFrame(rows), nifty_above_vwap=True)
    assert buy_ev is not None
    assert buy_ev["signal_side"] == "BUY"
    assert buy_ev["buy_checks"]["above_vwap"] is True
    assert buy_ev["buy_checks"]["breaks_orb_high"] is True
    assert buy_ev["buy_checks"]["vol_1_5x"] is True
    assert buy_ev["vol_ratio_20"] == 2.5
    assert buy_ev["stop"] == 1003.0
    assert buy_ev["target"] == 1042.0  # 1016 + 2 * (1016 - 1003)
    assert buy_ev["bar_time"] == "11:00"
    assert buy_ev["signal_time"] == "11:00"
    assert buy_ev["signal_bar_idx"] == 21

    # Reverse for SELL below 9:15-9:30 low (998.0) & below VWAP
    sell_rows = list(rows[:-1]) + [{
        "timestamp": start_dt + timedelta(minutes=5 * 21),
        "open": 999.0,
        "high": 1000.0,
        "low": 988.0,
        "close": 990.0,
        "volume": 50000,
    }]
    sell_ev = scanner.evaluate_vwap_orb_rules("SBIN", pd.DataFrame(sell_rows), nifty_above_vwap=False)
    assert sell_ev is not None
    assert sell_ev["signal_side"] == "SELL"
    assert sell_ev["sell_checks"]["below_vwap"] is True
    assert sell_ev["sell_checks"]["breaks_orb_low"] is True
    assert sell_ev["sell_checks"]["vol_1_5x"] is True
    assert sell_ev["stop"] == 1000.0
    assert sell_ev["target"] == 970.0  # 990 - 2 * (1000 - 990)
    assert sell_ev["bar_time"] == "11:00"
    assert sell_ev["signal_time"] == "11:00"


def test_intraday_nifty500_universe_loaded() -> None:
    """Verify full Nifty 500 constituents (symbols, company names, sectors) load cleanly."""
    from data.live_feed import _to_yf_ticker
    from strategies.equity.intraday_scanner import load_intraday_nifty500_meta

    meta = load_intraday_nifty500_meta()
    assert len(meta) >= 490
    assert "RELIANCE" in meta
    assert "HDFCBANK" in meta
    comp, sec = meta["RELIANCE"]
    assert comp
    assert sec
    assert _to_yf_ticker("HEGRAPHITE") == "HEG.NS"


def test_intraday_signal_badge_and_chart_builder() -> None:
    """Verify clear BUY/SELL signal badge helpers, technicals, and multi-day Plotly chart builder."""
    from dashboard.views.intraday_trading import (
        _build_live_vwap_orb_fig,
        _compute_intraday_technicals,
        _format_signal_badge,
        _format_signal_time,
        _style_signal_cell,
    )
    from strategies.equity.intraday_scanner import generate_synthetic_intraday_bars

    assert _format_signal_badge("BUY") == "🟢 BUY"
    assert _format_signal_badge("SELL") == "🔴 SELL"
    assert "166534" in _style_signal_cell("🟢 BUY")
    assert "991b1b" in _style_signal_cell("🔴 SELL")
    assert _format_signal_time({"signal_side": "BUY", "signal_time": "10:15", "bar_time": "15:25"}) == "10:15 IST"
    assert _format_signal_time({"signal_side": "WATCH (LONG)", "signal_time": "", "bar_time": "15:25"}) == "Watch (15:25)"

    scanner = IntradayScanner()
    df = generate_synthetic_intraday_bars("RELIANCE", 1300.0)
    ev = scanner.evaluate_vwap_orb_rules("RELIANCE", df, nifty_above_vwap=True)
    assert ev is not None
    ev["full_df"] = df
    tech = _compute_intraday_technicals(df)
    assert 0.0 <= tech["rsi"] <= 100.0
    assert tech["ema9"] > 0 and tech["ema21"] > 0

    fig = _build_live_vwap_orb_fig(
        ev,
        height=540,
        bars_window="5 Days (Full 5m)",
        show_ema9=True,
        show_ema21=True,
        show_bb=True,
        show_rsi=True,
    )
    assert len(fig.data) >= 7


def test_custom_orb_time_window_recalculation() -> None:
    """Verify changing ORB time window dynamically updates ORB levels, signals, and diagrams."""
    from dashboard.views.intraday_trading import _build_strategy_diagram

    start_dt = datetime(2026, 12, 9, 9, 15)
    rows = []
    # First 3 bars (9:15-9:30): range 998..1006
    # Next 3 bars (9:30-9:45): push higher to 1012, so 30m ORB (9:15-9:45) high becomes 1012
    # Final bar (09:50): closes at 1010 -> BUY under 9:15-9:30 ORB, but WATCH under 9:15-9:45 ORB!
    for i in range(8):
        hi = 1006.0 if i < 3 else (1012.0 if i < 6 else 1011.0)
        lo = 998.0 if i < 3 else 1003.0
        c = 1002.0 if i < 3 else (1008.0 if i < 6 else 1010.0)
        v = 55000 if i == 7 else 20000
        rows.append({
            "timestamp": start_dt + timedelta(minutes=5 * i),
            "open": c - 1.0,
            "high": hi,
            "low": lo,
            "close": c,
            "volume": v,
        })

    df = pd.DataFrame(rows)
    scanner = IntradayScanner()

    ev_15 = scanner.evaluate_vwap_orb_rules("SBIN", df, nifty_above_vwap=True, orb_start="09:15", orb_end="09:30")
    assert ev_15 is not None
    assert ev_15["orb_high"] == 1006.0
    assert ev_15["orb_minutes"] == 15
    assert ev_15["orb_end_idx"] == 2
    assert ev_15["signal_side"] == "BUY"

    ev_30 = scanner.evaluate_vwap_orb_rules("SBIN", df, nifty_above_vwap=True, orb_start="09:15", orb_end="09:45")
    assert ev_30 is not None
    assert ev_30["orb_high"] == 1012.0
    assert ev_30["orb_minutes"] == 30
    assert ev_30["orb_end_idx"] == 5
    assert ev_30["signal_side"] == "WATCH (LONG)"

    diag = _build_strategy_diagram(is_buy=True, orb_start="09:15", orb_end="09:45", orb_mins=30)
    assert "09:15–09:45" in diag.layout.title.text


def test_intraday_backtest_engine_and_year_filter() -> None:
    """Verify historical intraday backtest simulation, Year filtering, P&L, and aggregation."""
    rows = []
    # Warmup session in 2025 (10 bars)
    d_warm = datetime(2025, 12, 31, 9, 15)
    for i in range(10):
        rows.append({
            "timestamp": d_warm + timedelta(minutes=5 * i),
            "open": 1000.0, "high": 1002.0, "low": 998.0, "close": 1000.0, "volume": 20000,
        })

    # Session 1 in 2026: ORB [998..1006], bar 4 breaks out BUY at 1012 (low=1003, SL=1003, Target=1030), bar 6 hits 1031!
    d1 = datetime(2026, 10, 5, 9, 15)
    d1_bars = [
        (1000, 1006, 998, 1002, 20000),
        (1002, 1005, 999, 1003, 20000),
        (1003, 1005, 1000, 1002, 20000),
        (1002, 1005, 1001, 1004, 20000),
        (1004, 1013, 1003, 1012, 55000),  # BUY signal: entry=1012, stop=1003, target=1030 (+2R)
        (1012, 1022, 1010, 1020, 30000),
        (1020, 1031, 1018, 1029, 32000),  # Hits Target 1030!
        (1029, 1030, 1025, 1027, 22000),
    ]
    for i, (o, h, l, c, v) in enumerate(d1_bars):
        rows.append({"timestamp": d1 + timedelta(minutes=5 * i), "open": o, "high": h, "low": l, "close": c, "volume": v})

    # Session 2 in 2026: ORB [998..1006], bar 4 breaks SELL at 990 (high=1000, SL=1000, Target=970), bar 6 hits SL 1001 (-1R)
    d2 = datetime(2026, 10, 6, 9, 15)
    d2_bars = [
        (1002, 1006, 998, 1001, 20000),
        (1001, 1005, 999, 1000, 20000),
        (1000, 1004, 998, 1001, 20000),
        (1001, 1002, 998, 999, 20000),
        (999, 1000, 989, 990, 60000),  # SELL signal: entry=990, stop=1000, target=970 (-1R)
        (990, 995, 988, 994, 25000),
        (994, 1001, 993, 999, 28000),  # Hits SL 1000!
        (999, 1000, 995, 997, 22000),
    ]
    for i, (o, h, l, c, v) in enumerate(d2_bars):
        rows.append({"timestamp": d2 + timedelta(minutes=5 * i), "open": o, "high": h, "low": l, "close": c, "volume": v})

    df = pd.DataFrame(rows)
    scanner = IntradayScanner()

    trades_2025 = scanner.backtest_symbol_intraday("RELIANCE", df, year=2025, orb_start="09:15", orb_end="09:30", use_nifty_bias=False)
    assert len(trades_2025) == 0

    trades_2026 = scanner.backtest_symbol_intraday("RELIANCE", df, year=2026, orb_start="09:15", orb_end="09:30", use_nifty_bias=False, risk_per_trade=2500.0)
    assert len(trades_2026) == 2
    assert trades_2026[0].direction == "BUY"
    assert "Target" in trades_2026[0].exit_reason
    assert trades_2026[0].pnl_inr > 0
    assert trades_2026[1].direction == "SELL"
    assert trades_2026[1].exit_reason == "Stop Loss"
    assert trades_2026[1].pnl_inr < 0

    summary = scanner.aggregate_backtest(
        trades=trades_2026,
        year_label="2026 (Last 60D · Exact 5m)",
        data_resolution="5-Minute Intraday",
        orb_window="09:15–09:30 IST (15m)",
        universe_label="Single Stock (1 stock)",
        stocks_tested=1,
    )
    assert summary.total_trades == 2
    assert summary.win_rate_pct == 50.0
    assert summary.profit_factor > 1.5
    assert summary.total_pnl_inr > 0
    assert len(summary.period_breakdown) == 1
    assert summary.period_breakdown[0]["Period"] == "2026-10"
    assert len(summary.stock_leaderboard) == 1


def test_momentum_trading_scanner_resample_and_backtest() -> None:
    """Verify Momentum rules (9:15-10:00, RSI>60, Vol surge, 0.5-1% SL, 15m resample & backtest)."""
    from dashboard.views.momentum_trading_panel import _build_live_momentum_fig, _build_momentum_diagram

    start_dt = datetime(2026, 12, 10, 9, 15)
    rows = []
    # Build 15 steadily rising 5m bars so RSI > 60 and final bar breaks recent high on heavy volume
    price = 700.0
    for i in range(15):
        o = price
        c = price + (1.2 if i < 14 else 6.0)
        h = c + 0.5
        l = o - 0.5
        v = 20000 if i < 14 else 60000
        rows.append({"timestamp": start_dt + timedelta(minutes=5 * i), "open": o, "high": h, "low": l, "close": c, "volume": v})
        price = c

    df = pd.DataFrame(rows)
    scanner = IntradayScanner()

    # Check 15m resampling (15 5m bars -> 5 15m bars)
    df_15m = scanner.resample_ohlcv(df, timeframe="15m")
    assert len(df_15m) == 5

    ev = scanner.evaluate_momentum_rules(
        "TATAMOTORS", df, timeframe="5m", rsi_buy_threshold=60.0, stop_loss_pct=0.75
    )
    assert ev is not None
    assert ev["signal_side"] == "BUY"
    assert ev["rsi14"] >= 60.0
    assert ev["vol_ratio_20"] >= 1.5
    assert ev["stop"] == round(ev["entry"] * (1.0 - 0.0075), 2)
    assert ev["morning_move_pct"] > 1.0

    # Verify diagrams & chart builder
    fig_live = _build_live_momentum_fig(ev, height=420, rsi_thresh=60.0)
    fig_diag = _build_momentum_diagram(is_buy=True, sl_pct=0.75, rsi_thresh=60.0)
    assert len(fig_live.data) >= 3
    assert len(fig_diag.data) >= 3

    # Test Momentum backtest with volume-drop slowdown exit
    bt_rows = list(rows)
    # Add 3 stalling/low-volume bars after entry bar 14 so backtest tests entry on bar 13 and slowdown/EOD
    bt_rows[13]["volume"] = 60000
    bt_rows[13]["close"] = bt_rows[13]["high"] + 3.0
    bt_rows[13]["high"] = bt_rows[13]["close"] + 0.5
    bt_rows.append({"timestamp": start_dt + timedelta(minutes=5 * 15), "open": price, "high": price + 0.3, "low": price - 0.2, "close": price + 0.1, "volume": 12000})
    bt_rows.append({"timestamp": start_dt + timedelta(minutes=5 * 16), "open": price + 0.1, "high": price + 0.2, "low": price - 0.4, "close": price - 0.3, "volume": 8000})
    bt_trades = scanner.backtest_symbol_momentum("TATAMOTORS", pd.DataFrame(bt_rows), year=2026, stop_loss_pct=0.75, exit_on_volume_drop=True)
    assert len(bt_trades) >= 1
    assert bt_trades[0].direction == "BUY"


def test_reversal_trading_scanner_and_backtest():
    """Verify Mean-Reversion candlestick patterns, Overbought SELL signal, diagrams & VWAP backtest."""
    from dashboard.views.reversal_trading_panel import (
        _build_live_reversal_fig,
        _build_reversal_diagram,
    )

    scanner = IntradayScanner()

    # 1. Candlestick pattern detection: Shooting Star + Hammer
    candle_df = pd.DataFrame([
        {"open": 100.0, "high": 101.0, "low": 99.5, "close": 100.8, "volume": 50000},
        {"open": 102.0, "high": 106.0, "low": 101.8, "close": 102.1, "volume": 25000},  # Shooting star (long upper wick)
        {"open": 101.0, "high": 101.3, "low": 97.0, "close": 100.9, "volume": 26000},   # Hammer (long lower wick)
    ])
    lbl_ss, bear_ss, bull_ss = scanner.detect_candlestick_reversal(candle_df, idx=1)
    assert bear_ss is True and "Shooting Star" in lbl_ss
    lbl_hm, bear_hm, bull_hm = scanner.detect_candlestick_reversal(candle_df, idx=2)
    assert bull_hm is True and "Hammer" in lbl_hm

    # 2. Overbought pharma spike -> Shooting Star exhaustion bar with falling volume -> SELL signal
    start_dt = datetime(2026, 12, 10, 9, 15)
    rows = []
    price = 500.0
    for i in range(15):
        o = price
        if i < 14:
            c = o + 2.8
            h = c + 0.4
            l = o - 0.3
            vol = 90000 if i < 8 else 55000
        else:
            # Shooting Star exhaustion bar: small body near low, long upper wick, falling volume
            c = o + 0.2
            h = o + 4.5
            l = o - 0.2
            vol = 22000
        rows.append({
            "timestamp": start_dt + timedelta(minutes=5 * i),
            "open": round(o, 2),
            "high": round(h, 2),
            "low": round(l, 2),
            "close": round(c, 2),
            "volume": vol,
        })
        price = c

    ev = scanner.evaluate_reversal_rules(
        "LAURUSLABS",
        pd.DataFrame(rows),
        timeframe="5m",
        rsi_overbought=80.0,
        rsi_oversold=20.0,
        max_sl_pct=0.60,
        sharp_move_pct=1.5,
    )
    assert ev is not None
    assert ev["signal_side"] == "SELL"
    assert ev["rsi14"] >= 80.0
    assert ev["vol_falling"] is True
    assert ev["stop"] <= round(ev["entry"] * (1.0 + 0.0061), 2)
    assert ev["target"] < ev["entry"]

    # 3. Verify Reversal diagrams & live chart builders
    fig_live = _build_live_reversal_fig(ev, height=440, rsi_ob=80.0, rsi_os=20.0)
    fig_ob = _build_reversal_diagram(is_overbought_short=True, sl_pct=0.60, rsi_ob=80.0, rsi_os=20.0)
    fig_os = _build_reversal_diagram(is_overbought_short=False, sl_pct=0.60, rsi_ob=80.0, rsi_os=20.0)
    assert len(fig_live.data) >= 3
    assert len(fig_ob.data) >= 3
    assert len(fig_os.data) >= 3

    # 4. Backtest reversal with pullback to VWAP + verify year filtering
    bt_rows = list(rows)
    for k in range(15, 22):
        o = price
        c = o - 3.5
        bt_rows.append({
            "timestamp": start_dt + timedelta(minutes=5 * k),
            "open": round(o, 2),
            "high": round(o + 0.2, 2),
            "low": round(c - 0.5, 2),
            "close": round(c, 2),
            "volume": 20000,
        })
        price = c
    bt_df = pd.DataFrame(bt_rows)
    bt_trades = scanner.backtest_symbol_reversal(
        "LAURUSLABS",
        bt_df,
        year=2026,
        timeframe="5m",
        rsi_overbought=80.0,
        rsi_oversold=20.0,
        max_sl_pct=0.60,
        target_mode="VWAP Mean Target",
    )
    assert len(bt_trades) >= 1
    assert bt_trades[0].direction == "SELL"
    assert scanner.backtest_symbol_reversal("LAURUSLABS", bt_df, year=2025) == []


def test_gap_and_go_scanner_and_backtest():
    """Verify Gap and Go setup (HDFC Bank style Gap Up + 15m hold + Vol continuation), gap-fill warning & backtest."""
    from dashboard.views.gap_and_go_panel import (
        _build_gap_diagram,
        _build_live_gap_fig,
    )

    scanner = IntradayScanner()

    # Prior session closing at ₹1,700
    d1 = datetime(2026, 12, 9, 9, 15)
    prior_rows = [
        {
            "timestamp": d1 + timedelta(minutes=5 * i),
            "open": 1695.0,
            "high": 1703.0,
            "low": 1692.0,
            "close": 1700.0,
            "volume": 25000,
        }
        for i in range(12)
    ]

    # Next morning opens at ₹1,740 (+₹40 gap = +2.35%), holds first 15m (bars 0..2), pushes past ₹1,745 on high volume
    d2 = datetime(2026, 12, 10, 9, 15)
    today_rows = [
        {"timestamp": d2 + timedelta(minutes=5 * 0), "open": 1740.0, "high": 1744.0, "low": 1738.0, "close": 1742.0, "volume": 60000},
        {"timestamp": d2 + timedelta(minutes=5 * 1), "open": 1742.0, "high": 1744.5, "low": 1740.0, "close": 1743.0, "volume": 40000},
        {"timestamp": d2 + timedelta(minutes=5 * 2), "open": 1743.0, "high": 1745.0, "low": 1741.0, "close": 1744.0, "volume": 38000},
        {"timestamp": d2 + timedelta(minutes=5 * 3), "open": 1744.0, "high": 1747.5, "low": 1743.5, "close": 1747.0, "volume": 72000},
        {"timestamp": d2 + timedelta(minutes=5 * 4), "open": 1747.0, "high": 1756.0, "low": 1746.5, "close": 1755.0, "volume": 68000},
        {"timestamp": d2 + timedelta(minutes=5 * 5), "open": 1755.0, "high": 1771.0, "low": 1754.0, "close": 1769.0, "volume": 65000},
    ]
    full_df = pd.DataFrame(prior_rows + today_rows)

    ev = scanner.evaluate_gap_and_go_rules(
        "HDFCBANK",
        full_df,
        wait_minutes=15,
        min_gap_pct=1.5,
        rvol_threshold=1.5,
        max_sl_pct=1.0,
    )
    assert ev is not None
    assert ev["prev_close"] == 1700.0
    assert ev["open_price"] == 1740.0
    assert ev["gap_pct"] > 2.0
    assert ev["signal_side"] == "BUY"
    assert ev["checks"]["gap_held"] is True
    assert ev["checks"]["volume_strong"] is True
    assert ev["gap_filled"] is False

    # Diagram & live chart builders
    fig_live = _build_live_gap_fig(ev, height=430)
    fig_up = _build_gap_diagram(is_gap_up=True, wait_minutes=15, max_sl_pct=1.0)
    fig_dn = _build_gap_diagram(is_gap_up=False, wait_minutes=15, max_sl_pct=1.0)
    assert len(fig_live.data) >= 2
    assert len(fig_up.data) >= 2
    assert len(fig_dn.data) >= 2

    # Backtest verification & year filter
    bt_trades = scanner.backtest_symbol_gap_and_go(
        "HDFCBANK",
        full_df,
        year=2026,
        wait_minutes=15,
        min_gap_pct=1.5,
        rvol_threshold=1.5,
        max_sl_pct=1.0,
        rr_ratio=2.0,
        exit_on_gap_fail=True,
    )
    assert len(bt_trades) == 1
    assert bt_trades[0].direction == "BUY"
    assert bt_trades[0].pnl_inr > 0
    assert scanner.backtest_symbol_gap_and_go("HDFCBANK", full_df, year=2025) == []


def test_stock_news_website_links_hub():
    """Verify all major stock news portal links are generated cleanly for a clicked stock."""
    from dashboard.views.stock_news_links import build_stock_news_sites

    sites = build_stock_news_sites("NSE:HDFCBANK", company_name="HDFC Bank Ltd.")
    names = [s["name"] for s in sites]
    for expected in [
        "Google News",
        "Moneycontrol",
        "Economic Times",
        "LiveMint",
        "Business Standard",
        "TradingView News",
        "Yahoo Finance",
        "NSE Filings",
        "Screener Filings",
        "Trendlyne",
        "NDTV Profit",
        "StockEdge",
        "Tickertape",
    ]:
        assert expected in names

    for site in sites:
        assert site["url"].startswith("https://")
        assert "HDFCBANK" in site["url"] or "HDFC" in site["url"]


def test_ema_crossover_adx_filter_and_backtest():
    """Verify 9/21 EMA crossover, ADX > 20 trend gate vs choppy skip, swing SL/target & backtest."""
    from dashboard.views.ema_crossover_panel import (
        _build_ema_diagram,
        _build_live_ema_fig,
    )

    scanner = IntradayScanner()

    # 1. Trending session: initial slight dip so 9 EMA < 21 EMA, then strong uptrend pushing ADX > 20 + bullish cross
    d_trend = datetime(2026, 12, 11, 9, 15)
    trend_rows = []
    px = 1000.0
    for i in range(36):
        if i < 16:
            c = px - 1.2 if i % 2 == 0 else px - 0.6
        else:
            c = px + 3.5
        trend_rows.append({
            "timestamp": d_trend + timedelta(minutes=5 * i),
            "open": round(px, 2),
            "high": round(max(px, c) + 0.8, 2),
            "low": round(min(px, c) - 0.8, 2),
            "close": round(c, 2),
            "volume": 45000,
        })
        px = c
    trend_df = pd.DataFrame(trend_rows)

    ev_t = scanner.evaluate_ema_crossover_rules("RELIANCE", trend_df, adx_threshold=20.0, rr_ratio=1.5)
    assert ev_t is not None
    assert ev_t["adx_trending"] is True
    assert ev_t["active_adx"] > 20.0
    assert ev_t["signal_side"] == "BUY"
    assert ev_t["stop"] < ev_t["entry"] < ev_t["target"]

    # 2. Choppy range-bound session: back-and-forth whipsaw keeps ADX low -> skipped when threshold high/20
    d_chop = datetime(2026, 12, 11, 9, 15)
    chop_rows = []
    for i in range(36):
        c = 1002.0 if i % 2 == 0 else 999.0
        chop_rows.append({
            "timestamp": d_chop + timedelta(minutes=5 * i),
            "open": 1000.5,
            "high": 1003.0,
            "low": 998.0,
            "close": c,
            "volume": 20000,
        })
    chop_df = pd.DataFrame(chop_rows)
    ev_c = scanner.evaluate_ema_crossover_rules("SBIN", chop_df, adx_threshold=25.0, rr_ratio=1.5)
    assert ev_c is not None
    assert ev_c["adx_trending"] is False
    assert ev_c["signal_side"] == "SKIP (CHOPPY)"

    # 3. Chart & diagram builders
    assert len(_build_live_ema_fig(ev_t, height=440, adx_thresh=20.0).data) >= 4
    assert len(_build_ema_diagram(is_trending=True, adx_thresh=20.0, rr_ratio=1.5).data) >= 4
    assert len(_build_ema_diagram(is_trending=False, adx_thresh=20.0, rr_ratio=1.5).data) >= 4

    # 4. Backtest Trending Only vs Choppy Only + year filtering
    t_trades = scanner.backtest_symbol_ema_crossover("RELIANCE", trend_df, year=2026, adx_threshold=20.0, adx_regime="TRENDING_ONLY")
    assert len(t_trades) >= 1
    assert t_trades[0].direction == "BUY"
    assert scanner.backtest_symbol_ema_crossover("RELIANCE", trend_df, year=2025, adx_regime="TRENDING_ONLY") == []
