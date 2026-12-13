"""
Intraday Trading — Strategy Playbook & Live 5-Minute NSE Scanner.

First Strategy:
    Strategy: VWAP + Opening Range Breakout
    - Indicators: VWAP, First 15-Minute Opening Range (9:15-9:30), Volume (>1.5x prev 20 candles)
    - Timeframe: 5-minute candles | NSE equity stocks | 9:15 AM - 3:30 PM IST
    - Strict Buy & Sell Conditions with NIFTY-vs-VWAP trend check, Breakout Candle SL, and >= 1:2 R:R
"""
from __future__ import annotations

import importlib
import inspect
import json
import math
import os
import time
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import quote_plus

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import streamlit.components.v1 as components

from core.models import TradeDirection
from dashboard.paper_engine import format_inr, get_paper_engine
import data.live_feed as _live_feed_mod
from data.zerodha_client import DEFAULT_MOCK_PRICES
import strategies.equity.intraday_scanner as _intraday_mod

# Reload cleanly during Streamlit Cloud/local hot-reloads BEFORE importing subpanels
if "use_yfinance_fallback" not in inspect.signature(_live_feed_mod.get_live_intraday_bars).parameters:
    _live_feed_mod = importlib.reload(_live_feed_mod)

get_live_intraday_bars = _live_feed_mod.get_live_intraday_bars
get_live_prices = _live_feed_mod.get_live_prices

_reloaded_intra = False
if (
    not hasattr(_intraday_mod, "INTRADAY_UNIVERSE_SYMBOLS")
    or not hasattr(_intraday_mod, "load_intraday_nifty500_meta")
    or not hasattr(_intraday_mod.IntradayScanner, "evaluate_vwap_orb_rules")
    or not getattr(_intraday_mod.IntradayScanner, "_SUPPORTS_SIGNAL_TIME", False)
    or not getattr(_intraday_mod.IntradayScanner, "_SUPPORTS_CUSTOM_ORB_WINDOW", False)
    or not getattr(_intraday_mod.IntradayScanner, "_SUPPORTS_BACKTEST", False)
    or not getattr(_intraday_mod.IntradayScanner, "_SUPPORTS_MOMENTUM_TRADING", False)
    or not getattr(_intraday_mod.IntradayScanner, "_SUPPORTS_REVERSAL_TRADING", False)
    or not getattr(_intraday_mod.IntradayScanner, "_SUPPORTS_GAP_AND_GO", False)
    or not getattr(_intraday_mod.IntradayScanner, "_SUPPORTS_EMA_CROSSOVER", False)
):
    _intraday_mod = importlib.reload(_intraday_mod)
    _reloaded_intra = True

import dashboard.views.momentum_trading_panel as _momentum_panel_mod
if _reloaded_intra or getattr(_momentum_panel_mod, "_MOMENTUM_PANEL_VERSION", 0) < 3 or not hasattr(_momentum_panel_mod, "render_momentum_trading_section"):
    _momentum_panel_mod = importlib.reload(_momentum_panel_mod)
render_momentum_trading_section = _momentum_panel_mod.render_momentum_trading_section

import dashboard.views.reversal_trading_panel as _reversal_panel_mod
if _reloaded_intra or getattr(_reversal_panel_mod, "_REVERSAL_PANEL_VERSION", 0) < 2 or not hasattr(_reversal_panel_mod, "render_reversal_trading_section"):
    _reversal_panel_mod = importlib.reload(_reversal_panel_mod)
render_reversal_trading_section = _reversal_panel_mod.render_reversal_trading_section

import dashboard.views.gap_and_go_panel as _gap_panel_mod
if _reloaded_intra or getattr(_gap_panel_mod, "_GAP_PANEL_VERSION", 0) < 4 or not hasattr(_gap_panel_mod, "render_gap_and_go_section"):
    _gap_panel_mod = importlib.reload(_gap_panel_mod)
render_gap_and_go_section = _gap_panel_mod.render_gap_and_go_section

import dashboard.views.ema_crossover_panel as _ema_panel_mod
if _reloaded_intra or getattr(_ema_panel_mod, "_EMA_PANEL_VERSION", 0) < 1 or not hasattr(_ema_panel_mod, "render_ema_crossover_section"):
    _ema_panel_mod = importlib.reload(_ema_panel_mod)
render_ema_crossover_section = _ema_panel_mod.render_ema_crossover_section

import dashboard.views.stock_news_links as _news_hub_mod
if getattr(_news_hub_mod, "_STOCK_NEWS_HUB_VERSION", 0) < 2:
    _news_hub_mod = importlib.reload(_news_hub_mod)
render_stock_news_hub = _news_hub_mod.render_stock_news_hub

INTRADAY_UNIVERSE_SYMBOLS = _intraday_mod.INTRADAY_UNIVERSE_SYMBOLS
IntradayBacktestSummary = _intraday_mod.IntradayBacktestSummary
IntradayScanResult = _intraday_mod.IntradayScanResult
IntradayScanner = _intraday_mod.IntradayScanner
IntradaySignalType = _intraday_mod.IntradaySignalType
generate_synthetic_intraday_bars = _intraday_mod.generate_synthetic_intraday_bars
load_intraday_nifty500_meta = _intraday_mod.load_intraday_nifty500_meta


_ORB_PRESETS: dict[str, tuple[str, str] | None] = {
    "15m (09:15–09:30)": ("09:15", "09:30"),
    "30m (09:15–09:45)": ("09:15", "09:45"),
    "45m (09:15–10:00)": ("09:15", "10:00"),
    "60m (09:15–10:15)": ("09:15", "10:15"),
    "Custom": None,
}


def _generate_nse_5m_slots() -> list[str]:
    """Return 5-minute IST clock strings from 09:15 to 15:00."""
    slots: list[str] = []
    cur = datetime(2026, 1, 1, 9, 15)
    end = datetime(2026, 1, 1, 15, 0)
    while cur <= end:
        slots.append(cur.strftime("%H:%M"))
        cur += timedelta(minutes=5)
    return slots


_NSE_5M_SLOTS: list[str] = _generate_nse_5m_slots()


def _on_orb_preset_change() -> None:
    preset = st.session_state.get("it_orb_preset", "15m (09:15–09:30)")
    bounds = _ORB_PRESETS.get(preset)
    if bounds is not None:
        st.session_state["it_orb_start"] = bounds[0]
        st.session_state["it_orb_end"] = bounds[1]


def _on_orb_time_change() -> None:
    s_t = st.session_state.get("it_orb_start", "09:15")
    e_t = st.session_state.get("it_orb_end", "09:30")
    if e_t <= s_t:
        s_idx = _NSE_5M_SLOTS.index(s_t) if s_t in _NSE_5M_SLOTS else 0
        e_idx = min(len(_NSE_5M_SLOTS) - 1, s_idx + 1)
        st.session_state["it_orb_end"] = _NSE_5M_SLOTS[e_idx]
        e_t = st.session_state["it_orb_end"]
    matched = next((k for k, v in _ORB_PRESETS.items() if v == (s_t, e_t)), "Custom")
    st.session_state["it_orb_preset"] = matched


def _build_strategy_diagram(
    is_buy: bool,
    orb_start: str = "09:15",
    orb_end: str = "09:30",
    orb_mins: int = 15,
) -> go.Figure:
    """Build an interactive Plotly illustrative 5-min VWAP + ORB chart for Buy or Sell rules."""
    start_t = IntradayScanner._parse_hhmm(orb_start, 9, 15)
    start_dt = datetime(2026, 12, 9, start_t.hour, start_t.minute)
    orb_bars = max(2, min(6, orb_mins // 5))
    total_bars = orb_bars + 9
    times = [start_dt + timedelta(minutes=5 * i) for i in range(total_bars)]
    labels = [t.strftime("%H:%M") for t in times]

    bo_idx = orb_bars + 2
    opens, closes, highs, lows, vols, vwap = [], [], [], [], [], []
    if is_buy:
        for i in range(total_bars):
            if i < orb_bars:
                o = 1000.0 + (i % 2) * 3.0
                c = 1003.0 - (i % 2) * 2.0
                hi, lo = 1006.0, 998.0
                v, vw = 25 + (3 if i == 0 else 0), 1002.0
            elif i < bo_idx:
                o, c, hi, lo = 1002.5, 1004.5, 1005.8, 1001.0
                v, vw = 24, 1003.0
            else:
                step = i - bo_idx
                o = 1005.0 + step * 5.0
                c = 1012.0 + step * 5.0
                hi = c + 2.0
                lo = o - 1.0
                v = 58 if step == 0 else max(32, 46 - step * 2)
                vw = 1006.0 + step * 3.5
            opens.append(o); closes.append(c); highs.append(hi); lows.append(lo); vols.append(v); vwap.append(vw)
        orb_hi, orb_lo = 1006.0, 998.0
        entry_p, stop_p, tgt_p = closes[bo_idx], lows[bo_idx], closes[bo_idx] + 2 * (closes[bo_idx] - lows[bo_idx])
        title = f"BUY Setup Example: 5m Close Above {orb_start}–{orb_end} High & VWAP (>1.5x Vol)"
    else:
        for i in range(total_bars):
            if i < orb_bars:
                o = 1003.0 - (i % 2) * 2.0
                c = 1000.0 + (i % 2) * 2.0
                hi, lo = 1006.0, 998.0
                v, vw = 25 + (3 if i == 0 else 0), 1002.0
            elif i < bo_idx:
                o, c, hi, lo = 1001.0, 999.0, 1002.0, 998.2
                v, vw = 24, 1000.5
            else:
                step = i - bo_idx
                o = 998.0 - step * 5.5
                c = 991.0 - step * 5.5
                hi = o + 1.0
                lo = c - 2.0
                v = 60 if step == 0 else max(32, 46 - step * 2)
                vw = 997.0 - step * 3.5
            opens.append(o); closes.append(c); highs.append(hi); lows.append(lo); vols.append(v); vwap.append(vw)
        orb_hi, orb_lo = 1006.0, 998.0
        entry_p, stop_p, tgt_p = closes[bo_idx], highs[bo_idx], closes[bo_idx] - 2 * (highs[bo_idx] - closes[bo_idx])
        title = f"SELL Setup Example: 5m Close Below {orb_start}–{orb_end} Low & VWAP (>1.5x Vol)"

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.74, 0.26],
    )
    fig.add_trace(
        go.Candlestick(
            x=labels, open=opens, high=highs, low=lows, close=closes,
            increasing=dict(line=dict(color="#15803d"), fillcolor="#16a34a"),
            decreasing=dict(line=dict(color="#b91c1c"), fillcolor="#dc2626"),
            name="5m Candle", showlegend=False,
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=labels, y=vwap, mode="lines", line=dict(color="#7c3aed", width=2), name="VWAP"),
        row=1, col=1,
    )

    # Opening Range shaded box
    fig.add_shape(
        type="rect",
        x0=labels[0], x1=labels[orb_bars - 1], y0=orb_lo, y1=orb_hi,
        fillcolor="rgba(59, 130, 246, 0.14)",
        line=dict(color="#2563eb", width=1.2, dash="dot"),
        row=1, col=1,
    )
    fig.add_annotation(
        x=labels[orb_bars // 2], y=orb_hi, text=f"<b>{orb_start}–{orb_end} ORB</b>",
        showarrow=False, yshift=10, font=dict(size=9.5, color="#1d4ed8"),
        row=1, col=1,
    )

    fig.add_hline(y=orb_hi, line_dash="dash", line_color="#16a34a", line_width=1.1, row=1, col=1)
    fig.add_hline(y=orb_lo, line_dash="dash", line_color="#dc2626", line_width=1.1, row=1, col=1)
    fig.add_hline(
        y=stop_p, line_dash="dot", line_color="#ef4444", line_width=1.2,
        annotation_text=f"SL ({stop_p:.0f})", annotation_position="bottom right",
        row=1, col=1,
    )
    fig.add_hline(
        y=tgt_p, line_dash="dot", line_color="#15803d", line_width=1.2,
        annotation_text=f"1:2 Target ({tgt_p:.0f})", annotation_position="top right",
        row=1, col=1,
    )
    fig.add_annotation(
        x=labels[bo_idx], y=entry_p,
        text="<b>Breakout Entry</b>",
        showarrow=True, arrowhead=2, ay=-26 if is_buy else 26,
        bgcolor="#15803d" if is_buy else "#dc2626",
        font=dict(color="#ffffff", size=9.5),
        row=1, col=1,
    )

    v_cols = ["#f59e0b" if i == bo_idx else ("rgba(22,163,74,0.45)" if closes[i] >= opens[i] else "rgba(220,38,38,0.40)") for i in range(len(vols))]
    fig.add_trace(
        go.Bar(x=labels, y=vols, marker=dict(color=v_cols), name="Volume", showlegend=False),
        row=2, col=1,
    )
    fig.add_annotation(
        x=labels[bo_idx], y=vols[bo_idx], text="<b>&gt;1.5x Vol</b>",
        showarrow=False, yshift=8, font=dict(size=9, color="#b45309"),
        row=2, col=1,
    )

    fig.update_layout(
        title=dict(text=title, font=dict(size=12.5, color="#0f172a")),
        height=315,
        margin=dict(l=8, r=12, t=36, b=16),
        template="plotly_white",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
    )
    fig.update_yaxes(showgrid=True, gridcolor="#f1f5f9", row=1, col=1)
    fig.update_yaxes(showticklabels=False, row=2, col=1)
    return fig


@st.cache_resource(ttl=300, show_spinner=False)
def _load_raw_intraday_bundle() -> dict[str, Any]:
    """Fetch and cache raw live 5m NSE bars for NIFTY 50 + all Nifty 500 stocks."""
    return _fetch_raw_intraday_bundle(force_refresh=False)


def _fetch_raw_intraday_bundle(force_refresh: bool = False) -> dict[str, Any]:
    scanner = IntradayScanner(orb_minutes=15, rvol_threshold=1.5, max_risk_per_trade=2500.0)
    nifty500_meta = load_intraday_nifty500_meta()
    nifty500_syms = list(nifty500_meta.keys())
    all_syms = ["NIFTY 50"] + nifty500_syms
    bar_kwargs: dict[str, Any] = {
        "interval": "5m",
        "period": "5d",
        "force_refresh": force_refresh,
    }
    if "use_yfinance_fallback" in inspect.signature(get_live_intraday_bars).parameters:
        bar_kwargs["use_yfinance_fallback"] = False
    bars_map, is_live = get_live_intraday_bars(all_syms, **bar_kwargs)
    fallback_px = get_live_prices(all_syms, force_refresh=force_refresh) if not is_live else {}

    nifty_df = bars_map.get("NIFTY 50")
    if nifty_df is None or nifty_df.empty:
        nifty_df = generate_synthetic_intraday_bars("NIFTY 50", fallback_px.get("NIFTY 50", 24500.0))

    nifty_today, _ = scanner._split_latest_session(nifty_df)
    nifty_vwap_s = scanner.calculate_vwap(nifty_today)
    nifty_ltp = round(float(nifty_today["close"].iloc[-1]), 2) if not nifty_today.empty else 0.0
    nifty_vwap = round(float(nifty_vwap_s.iloc[-1]), 2) if not nifty_vwap_s.empty else 0.0
    nifty_above_vwap = bool(nifty_ltp > nifty_vwap) if nifty_vwap > 0 else None
    _, _, nifty_adx = scanner._build_nifty_adx_map(nifty_df, period=14) if hasattr(scanner, "_build_nifty_adx_map") else ({}, {}, 0.0)

    stock_frames: dict[str, tuple[pd.DataFrame, bool]] = {}
    live_stock_count = 0
    for sym in nifty500_syms:
        df = bars_map.get(sym)
        has_live_df = df is not None and not df.empty
        if has_live_df:
            live_stock_count += 1
        else:
            df = generate_synthetic_intraday_bars(sym, fallback_px.get(sym, DEFAULT_MOCK_PRICES.get(sym, 850.0)))
        stock_frames[sym] = (df, has_live_df)

    ist_now = datetime.now(timezone(timedelta(hours=5, minutes=30)))
    return {
        "nifty500_meta": nifty500_meta,
        "nifty500_syms": nifty500_syms,
        "stock_frames": stock_frames,
        "nifty_ltp": nifty_ltp,
        "nifty_vwap": nifty_vwap,
        "nifty_above_vwap": nifty_above_vwap,
        "nifty_df": nifty_df,
        "nifty_adx": nifty_adx,
        "total_universe": len(nifty500_syms),
        "live_stock_count": live_stock_count,
        "is_live": is_live,
        "refreshed_at": ist_now.strftime("%H:%M:%S IST"),
        "loaded_at": time.time(),
    }


def _evaluate_orb_bundle(
    raw_bundle: dict[str, Any],
    orb_start: str = "09:15",
    orb_end: str = "09:30",
) -> dict[str, Any]:
    """Evaluate cached 5m bars cleanly for any custom [orb_start, orb_end) IST window."""
    scanner = IntradayScanner(orb_minutes=15, rvol_threshold=1.5, max_risk_per_trade=2500.0)
    nifty500_meta = raw_bundle["nifty500_meta"]
    nifty500_syms = raw_bundle["nifty500_syms"]
    stock_frames = raw_bundle["stock_frames"]
    nifty_above_vwap = raw_bundle["nifty_above_vwap"]

    evals: list[dict[str, Any]] = []
    for sym in nifty500_syms:
        comp_name, sector = nifty500_meta[sym]
        df, has_live_df = stock_frames[sym]
        ev = scanner.evaluate_vwap_orb_rules(
            sym,
            df,
            nifty_above_vwap=nifty_above_vwap,
            orb_start=orb_start,
            orb_end=orb_end,
        )
        if ev:
            ev["company"] = comp_name
            ev["sector"] = sector
            ev["is_live_bar"] = has_live_df
            ev["full_df"] = df
            evals.append(ev)

    evals.sort(key=lambda x: (x["signal_side"] in ("BUY", "SELL"), max(x["buy_score"], x["sell_score"]), x["vol_ratio_20"]), reverse=True)
    last_bar_date = evals[0].get("bar_date", "") if evals else ""
    last_bar_time = evals[0].get("bar_time", "—") if evals else "—"
    return {
        "nifty_ltp": raw_bundle["nifty_ltp"],
        "nifty_vwap": raw_bundle["nifty_vwap"],
        "nifty_above_vwap": nifty_above_vwap,
        "evals": evals,
        "total_universe": raw_bundle["total_universe"],
        "live_stock_count": raw_bundle["live_stock_count"],
        "is_live": raw_bundle["is_live"],
        "last_bar_date": last_bar_date,
        "last_bar_time": last_bar_time,
        "refreshed_at": raw_bundle["refreshed_at"],
        "loaded_at": raw_bundle["loaded_at"],
    }


def _format_signal_time(ev: dict[str, Any]) -> str:
    """Format signal breakout time or latest 5m bar time in IST."""
    sig_t = ev.get("signal_time")
    bar_t = ev.get("bar_time", "—")
    if sig_t and ev.get("signal_side") in ("BUY", "SELL"):
        return f"{sig_t} IST"
    return f"Watch ({bar_t})" if bar_t and bar_t != "—" else "—"


def _format_signal_badge(signal_side: str) -> str:
    """Format signal side with an unambiguous directional color badge."""
    if signal_side == "BUY":
        return "🟢 BUY"
    if signal_side == "SELL":
        return "🔴 SELL"
    if signal_side == "WATCH (LONG)":
        return "🟡 WATCH (LONG)"
    if signal_side == "WATCH (SHORT)":
        return "🟠 WATCH (SHORT)"
    return signal_side


def _style_signal_cell(val: Any) -> str:
    """Return CSS style for Signal table cells so BUY vs SELL stand out clearly."""
    s = str(val or "")
    if "BUY" in s and "WATCH" not in s:
        return "background-color: #dcfce7; color: #166534; font-weight: 700;"
    if "SELL" in s and "WATCH" not in s:
        return "background-color: #fee2e2; color: #991b1b; font-weight: 700;"
    if "WATCH (LONG)" in s:
        return "background-color: #fef9c3; color: #854d0e; font-weight: 600;"
    if "WATCH (SHORT)" in s:
        return "background-color: #ffedd5; color: #9a3412; font-weight: 600;"
    return ""


def _chart_app_urls(symbol: str) -> dict[str, str]:
    """Build free external chart and stock-research URLs for an NSE symbol."""
    clean = symbol.split(":")[-1].strip().upper()
    return {
        "tradingview": f"https://www.tradingview.com/chart/?symbol=NSE:{quote_plus(clean)}",
        "yahoo": f"https://finance.yahoo.com/quote/{quote_plus(clean)}.NS/chart",
        "screener": f"https://www.screener.in/company/{quote_plus(clean)}/",
        "nse": f"https://www.nseindia.com/get-quotes/equity?symbol={quote_plus(clean)}",
    }


def _clear_it_popup() -> None:
    """Reset active Intraday Trading popup symbol when modal is closed."""
    st.session_state["it_popup_symbol"] = None


def _compute_intraday_technicals(df: pd.DataFrame) -> dict[str, Any]:
    """Compute RSI(14), MACD, EMA9, EMA21, BB(20,2), and ATR(14) on 5m bars."""
    if df is None or df.empty:
        return {"rsi": 50.0, "macd": 0.0, "macd_hist": 0.0, "ema9": 0.0, "ema21": 0.0, "bb_u": 0.0, "bb_l": 0.0, "atr14": 0.0}
    c = df["close"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    ema9 = float(c.ewm(span=9, adjust=False).mean().iloc[-1])
    ema21 = float(c.ewm(span=21, adjust=False).mean().iloc[-1])
    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14, min_periods=1).mean()
    loss = (-delta.clip(upper=0)).rolling(14, min_periods=1).mean()
    rs = gain / loss.replace(0, 1e-6)
    rsi = float((100.0 - 100.0 / (1.0 + rs)).iloc[-1])
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd_s = ema12 - ema26
    sig_s = macd_s.ewm(span=9, adjust=False).mean()
    sma20 = c.rolling(20, min_periods=1).mean()
    std20 = c.rolling(20, min_periods=1).std().fillna(0.0)
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    atr14 = float(tr.rolling(14, min_periods=1).mean().iloc[-1])
    return {
        "rsi": round(rsi, 1),
        "macd": round(float(macd_s.iloc[-1]), 2),
        "macd_hist": round(float((macd_s - sig_s).iloc[-1]), 2),
        "ema9": round(ema9, 2),
        "ema21": round(ema21, 2),
        "bb_u": round(float((sma20 + 2.0 * std20).iloc[-1]), 2),
        "bb_l": round(float((sma20 - 2.0 * std20).iloc[-1]), 2),
        "atr14": round(atr14, 2),
    }


def _select_bars_window(chosen: dict[str, Any], bars_window: str) -> tuple[pd.DataFrame, pd.Series]:
    """Slice Today / 2D / 5D 5-minute candles and calculate session-reset VWAP."""
    full_df = chosen.get("full_df")
    if full_df is None or full_df.empty or bars_window == "Today (5m)":
        return chosen["today_df"], chosen["vwap_series"]

    work = full_df.copy().reset_index(drop=True)
    ts = pd.to_datetime(work["timestamp"])
    dates = ts.dt.date
    unique_dates = sorted(dates.unique())
    if bars_window == "2 Days (5m)" and len(unique_dates) > 2:
        keep_dates = set(unique_dates[-2:])
        work = work[dates.isin(keep_dates)].reset_index(drop=True)

    tp = (work["high"].astype(float) + work["low"].astype(float) + work["close"].astype(float)) / 3.0
    vol = work["volume"].astype(float).replace(0, 1.0)
    work_dates = pd.to_datetime(work["timestamp"]).dt.date
    vwap_s = (tp * vol).groupby(work_dates).cumsum() / vol.groupby(work_dates).cumsum()
    return work, vwap_s


def _build_live_vwap_orb_fig(
    chosen: dict[str, Any],
    height: int = 420,
    bars_window: str = "Today (5m)",
    show_vwap: bool = True,
    show_ema9: bool = False,
    show_ema21: bool = False,
    show_bb: bool = False,
    show_rsi: bool = False,
) -> go.Figure:
    """Build interactive 5-minute Plotly VWAP + 9:15-9:30 ORB + Technical Indicators chart."""
    tdf, vws = _select_bars_window(chosen, bars_window)
    x_vals = (
        pd.to_datetime(tdf["timestamp"]).dt.strftime("%d-%b %H:%M")
        if bars_window != "Today (5m)"
        else tdf["timestamp"]
    )
    rows = 3 if show_rsi else 2
    row_heights = [0.60, 0.20, 0.20] if show_rsi else [0.74, 0.26]
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=row_heights)
    fig.add_trace(
        go.Candlestick(
            x=x_vals, open=tdf["open"], high=tdf["high"], low=tdf["low"], close=tdf["close"],
            increasing=dict(line=dict(color="#15803d"), fillcolor="#16a34a"),
            decreasing=dict(line=dict(color="#b91c1c"), fillcolor="#dc2626"),
            name="5m Price", showlegend=False,
        ),
        row=1, col=1,
    )
    # Invisible clickable close-price markers so single clicks anywhere on the chart trigger selection
    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=tdf["close"],
            mode="markers",
            marker=dict(size=12, opacity=0.01, color="#0f172a"),
            hoverinfo="skip",
            showlegend=False,
            name="Click to expand",
        ),
        row=1, col=1,
    )
    if show_vwap:
        fig.add_trace(
            go.Scatter(x=x_vals, y=vws, mode="lines", line=dict(color="#7c3aed", width=2), name="VWAP"),
            row=1, col=1,
        )

    closes = tdf["close"].astype(float)
    if show_ema9:
        fig.add_trace(
            go.Scatter(x=x_vals, y=closes.ewm(span=9, adjust=False).mean(), mode="lines", line=dict(color="#2563eb", width=1.4), name="9 EMA"),
            row=1, col=1,
        )
    if show_ema21:
        fig.add_trace(
            go.Scatter(x=x_vals, y=closes.ewm(span=21, adjust=False).mean(), mode="lines", line=dict(color="#db2777", width=1.4, dash="dot"), name="21 EMA"),
            row=1, col=1,
        )
    if show_bb:
        sma20 = closes.rolling(20, min_periods=1).mean()
        std20 = closes.rolling(20, min_periods=1).std().fillna(0.0)
        fig.add_trace(
            go.Scatter(x=x_vals, y=sma20 + 2.0 * std20, mode="lines", line=dict(color="#94a3b8", width=1, dash="dash"), name="BB Upper"),
            row=1, col=1,
        )
        fig.add_trace(
            go.Scatter(x=x_vals, y=sma20 - 2.0 * std20, mode="lines", line=dict(color="#94a3b8", width=1, dash="dash"), fill="tonexty", fillcolor="rgba(148,163,184,0.08)", name="BB Lower"),
            row=1, col=1,
        )

    orb_s_idx = max(0, min(len(tdf) - 1, int(chosen.get("orb_start_idx", 0))))
    orb_e_idx = max(orb_s_idx, min(len(tdf) - 1, int(chosen.get("orb_end_idx", min(2, len(tdf) - 1)))))
    if bars_window == "Today (5m)" and len(tdf) >= 2:
        fig.add_shape(
            type="rect",
            x0=x_vals.iloc[orb_s_idx],
            x1=x_vals.iloc[orb_e_idx],
            y0=chosen["orb_low"],
            y1=chosen["orb_high"],
            fillcolor="rgba(59, 130, 246, 0.12)",
            line=dict(color="#2563eb", width=1.1, dash="dot"),
            row=1, col=1,
        )

    fig.add_hline(y=chosen["orb_high"], line_dash="dash", line_color="#16a34a", annotation_text=f"ORB High ₹{chosen['orb_high']:,.2f}", row=1, col=1)
    fig.add_hline(y=chosen["orb_low"], line_dash="dash", line_color="#dc2626", annotation_text=f"ORB Low ₹{chosen['orb_low']:,.2f}", row=1, col=1)
    fig.add_hline(y=chosen["stop"], line_dash="dot", line_color="#ef4444", annotation_text=f"SL ₹{chosen['stop']:,.2f}", row=1, col=1)
    fig.add_hline(y=chosen["target"], line_dash="dot", line_color="#15803d", annotation_text=f"1:2 Target ₹{chosen['target']:,.2f}", row=1, col=1)

    sig = chosen["signal_side"]
    if sig in ("BUY", "SELL") and not tdf.empty:
        is_buy = sig == "BUY"
        sig_idx = chosen.get("signal_bar_idx")
        if bars_window == "Today (5m)" and sig_idx is not None and 0 <= sig_idx < len(tdf):
            ann_x = x_vals.iloc[sig_idx]
            ann_y = float(tdf["close"].iloc[sig_idx])
        else:
            ann_x = x_vals.iloc[-1]
            ann_y = chosen["ltp"]
        sig_t_lbl = f" {chosen['signal_time']}" if chosen.get("signal_time") else ""
        fig.add_annotation(
            x=ann_x,
            y=ann_y,
            text=f"<b>{sig}{sig_t_lbl} @ ₹{ann_y:,.2f}</b>",
            showarrow=True,
            arrowhead=2,
            ay=-28 if is_buy else 28,
            bgcolor="#15803d" if is_buy else "#dc2626",
            font=dict(color="#ffffff", size=10),
            row=1, col=1,
        )

    vcols = ["rgba(22,163,74,0.45)" if c >= o else "rgba(220,38,38,0.40)" for o, c in zip(tdf["open"], tdf["close"])]
    fig.add_trace(go.Bar(x=x_vals, y=tdf["volume"], marker=dict(color=vcols), showlegend=False), row=2, col=1)
    fig.add_hline(y=chosen["avg_vol_20"] * 1.5, line_dash="dot", line_color="#f59e0b", annotation_text="1.5x Vol (20-avg)", row=2, col=1)

    if show_rsi:
        delta = closes.diff()
        gain = delta.clip(lower=0).rolling(14, min_periods=1).mean()
        loss = (-delta.clip(upper=0)).rolling(14, min_periods=1).mean()
        rsi_s = 100.0 - 100.0 / (1.0 + (gain / loss.replace(0, 1e-6)))
        fig.add_trace(go.Scatter(x=x_vals, y=rsi_s, mode="lines", line=dict(color="#0ea5e9", width=1.6), name="RSI(14)"), row=3, col=1)
        fig.add_hline(y=70, line_dash="dot", line_color="#dc2626", line_width=0.8, row=3, col=1)
        fig.add_hline(y=30, line_dash="dot", line_color="#16a34a", line_width=0.8, row=3, col=1)
        fig.update_yaxes(title_text="RSI", range=[10, 95], row=3, col=1)

    orb_s = chosen.get("orb_start", "09:15")
    orb_e = chosen.get("orb_end", "09:30")
    fig.update_layout(
        title=f"{chosen['symbol']} ({_format_signal_badge(sig)}) — {bars_window} VWAP + {orb_s}–{orb_e} ORB",
        height=height,
        margin=dict(l=8, r=12, t=38, b=16),
        template="plotly_white",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        xaxis_rangeslider_visible=False,
        clickmode="event+select",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
    )
    return fig


def _render_intraday_lightweight_chart(chosen: dict[str, Any], height: int = 560, bars_window: str = "5 Days (Full 5m)") -> None:
    """Render TradingView Lightweight Charts (5m OHLCV + VWAP + 9/21 EMA + ORB + SL/Target lines)."""
    tdf, vws = _select_bars_window(chosen, bars_window)
    tdf = tdf.copy().reset_index(drop=True)
    closes = tdf["close"].astype(float)
    ema9_s = closes.ewm(span=9, adjust=False).mean()
    ema21_s = closes.ewm(span=21, adjust=False).mean()

    candles = []
    vols = []
    vwap_pts = []
    ema9_pts = []
    ema21_pts = []
    epoch = pd.Timestamp("1970-01-01")
    seen_ts: set[int] = set()

    for idx_i, row in tdf.iterrows():
        ts_val = int((pd.Timestamp(row["timestamp"]) - epoch).total_seconds())
        if ts_val in seen_ts:
            continue
        seen_ts.add(ts_val)
        o, h, l, c = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
        v = float(row["volume"])
        candles.append({"time": ts_val, "open": round(o, 2), "high": round(h, 2), "low": round(l, 2), "close": round(c, 2)})
        vols.append({"time": ts_val, "value": v, "color": "rgba(22,163,74,0.45)" if c >= o else "rgba(220,38,38,0.40)"})
        vwap_val = float(vws.iloc[idx_i]) if idx_i < len(vws) else c
        vwap_pts.append({"time": ts_val, "value": round(vwap_val, 2)})
        ema9_pts.append({"time": ts_val, "value": round(float(ema9_s.iloc[idx_i]), 2)})
        ema21_pts.append({"time": ts_val, "value": round(float(ema21_s.iloc[idx_i]), 2)})

    sym = chosen["symbol"]
    sig_badge = _format_signal_badge(chosen["signal_side"])
    today_bars = max(40, len(chosen["today_df"]))
    html_code = f"""
    <div style="position:relative; width:100%; height:{height}px; border:1px solid #e2e8f0; border-radius:8px; overflow:hidden; background:#ffffff;">
      <div id="it_lw_legend" style="position:absolute; top:8px; left:12px; z-index:10; font-family:system-ui,sans-serif; font-size:12px; color:#0f172a; background:rgba(255,255,255,0.92); padding:4px 10px; border-radius:4px; pointer-events:none;">
        <b>{sym} · {bars_window} (NSE)</b> ({sig_badge}) &nbsp;|&nbsp; <span style="color:#7c3aed;">VWAP</span> · <span style="color:#2563eb;">9 EMA</span> · <span style="color:#db2777;">21 EMA</span> · <span style="color:#15803d;">ORB Hi ₹{chosen['orb_high']:,.1f}</span> · <span style="color:#dc2626;">ORB Lo ₹{chosen['orb_low']:,.1f}</span>
      </div>
      <div id="it_lw_box" style="width:100%; height:{height}px;"></div>
    </div>
    <script src="https://unpkg.com/lightweight-charts@4.2.1/dist/lightweight-charts.standalone.production.js"></script>
    <script>
      (function() {{
        const box = document.getElementById("it_lw_box");
        const legend = document.getElementById("it_lw_legend");
        if (typeof LightweightCharts === "undefined") {{
          box.innerHTML = "<div style='padding:30px; text-align:center; color:#475569; font-family:sans-serif;'>Unable to load chart script. Click <b>TradingView</b> or <b>Yahoo Chart</b> button above.</div>";
          return;
        }}
        const chart = LightweightCharts.createChart(box, {{
          width: box.clientWidth || 1200,
          height: {height},
          layout: {{ background: {{ color: "#ffffff" }}, textColor: "#334155" }},
          grid: {{ vertLines: {{ color: "#f1f5f9" }}, horzLines: {{ color: "#f1f5f9" }} }},
          crosshair: {{ mode: LightweightCharts.CrosshairMode.Normal }},
          rightPriceScale: {{ borderColor: "#cbd5e1" }},
          timeScale: {{ borderColor: "#cbd5e1", timeVisible: true, secondsVisible: false }},
        }});
        const candleSeries = chart.addCandlestickSeries({{
          upColor: "#16a34a", downColor: "#dc2626", borderVisible: false,
          wickUpColor: "#15803d", wickDownColor: "#b91c1c"
        }});
        const cData = {json.dumps(candles)};
        candleSeries.setData(cData);
        candleSeries.createPriceLine({{ price: {float(chosen['orb_high'])}, color: "#16a34a", lineWidth: 1, lineStyle: LightweightCharts.LineStyle.Dashed, axisLabelVisible: true, title: "ORB Hi" }});
        candleSeries.createPriceLine({{ price: {float(chosen['orb_low'])}, color: "#dc2626", lineWidth: 1, lineStyle: LightweightCharts.LineStyle.Dashed, axisLabelVisible: true, title: "ORB Lo" }});
        candleSeries.createPriceLine({{ price: {float(chosen['stop'])}, color: "#ef4444", lineWidth: 1, lineStyle: LightweightCharts.LineStyle.Dotted, axisLabelVisible: true, title: "SL" }});
        candleSeries.createPriceLine({{ price: {float(chosen['target'])}, color: "#15803d", lineWidth: 1, lineStyle: LightweightCharts.LineStyle.Dotted, axisLabelVisible: true, title: "1:2 Tgt" }});

        const vwapSeries = chart.addLineSeries({{ color: "#7c3aed", lineWidth: 2, priceLineVisible: false }});
        vwapSeries.setData({json.dumps(vwap_pts)});
        const e9Series = chart.addLineSeries({{ color: "#2563eb", lineWidth: 1.2, priceLineVisible: false }});
        e9Series.setData({json.dumps(ema9_pts)});
        const e21Series = chart.addLineSeries({{ color: "#db2777", lineWidth: 1.2, lineStyle: LightweightCharts.LineStyle.Dotted, priceLineVisible: false }});
        e21Series.setData({json.dumps(ema21_pts)});

        const volSeries = chart.addHistogramSeries({{ priceFormat: {{ type: "volume" }}, priceScaleId: "vol" }});
        chart.priceScale("vol").applyOptions({{ scaleMargins: {{ top: 0.80, bottom: 0.0 }} }});
        volSeries.setData({json.dumps(vols)});

        if (cData.length > {today_bars} + 15) {{
          chart.timeScale().setVisibleLogicalRange({{ from: cData.length - ({today_bars} + 15), to: cData.length + 4 }});
        }} else {{
          chart.timeScale().fitContent();
        }}
        chart.subscribeCrosshairMove(param => {{
          if (!param || !param.time) return;
          const bar = param.seriesData.get(candleSeries);
          if (bar) {{
            const dt = new Date(param.time * 1000).toISOString().slice(0, 16).replace("T", " ");
            const col = bar.close >= bar.open ? "#15803d" : "#dc2626";
            legend.innerHTML = "<b>{sym}</b> " + dt + " &nbsp; O <b>" + bar.open + "</b> H <b>" + bar.high + "</b> L <b>" + bar.low + "</b> C <b style='color:" + col + ";'>" + bar.close + "</b> &nbsp;|&nbsp; <span style='color:#7c3aed;'>VWAP</span> · <span style='color:#2563eb;'>9EMA</span> · <span style='color:#db2777;'>21EMA</span>";
          }}
        }});
        new ResizeObserver(() => {{ chart.applyOptions({{ width: box.clientWidth }}); }}).observe(box);
      }})();
    </script>
    """
    components.html(html_code, height=height + 10)


def _push_intraday_proposal(scanner: IntradayScanner, chosen: dict[str, Any]) -> None:
    """Push an Intraday VWAP + 15m ORB setup to Trade Approvals."""
    sel_sym = chosen["symbol"]
    engine = get_paper_engine()
    if any(p.symbol == sel_sym for p in engine.proposals):
        st.warning(f"A proposal for {sel_sym} is already active in Trade Approvals.")
        return

    is_short = chosen["signal_side"].startswith("SELL") or chosen["signal_side"].endswith("(SHORT)")
    sig_res = IntradayScanResult(
        symbol=sel_sym,
        ltp=chosen["ltp"],
        vwap=chosen["vwap"],
        change_pct=0.0,
        rvol=chosen["vol_ratio_20"],
        orb_high=chosen["orb_high"],
        orb_low=chosen["orb_low"],
        day_high=float(chosen["today_df"]["high"].max()),
        day_low=float(chosen["today_df"]["low"].min()),
        signal_type=IntradaySignalType.ORB_BEARISH_BREAKOUT if is_short else IntradaySignalType.ORB_BULLISH_BREAKOUT,
        direction=TradeDirection.SELL if is_short else TradeDirection.BUY,
        quality_score=85.0 if chosen["signal_side"] in ("BUY", "SELL") else 70.0,
        suggested_entry=chosen["entry"],
        suggested_stop=chosen["stop"],
        suggested_target=chosen["target"],
        risk_reward_ratio=2.0,
        atr=max(1.0, abs(chosen["entry"] - chosen["stop"])),
        description=f"VWAP + {chosen.get('orb_minutes', 15)}m ORB [{chosen.get('orb_start', '09:15')}–{chosen.get('orb_end', '09:30')}] ({chosen['signal_side']}) with {chosen['vol_ratio_20']:.2f}x volume vs prev 20 bars.",
    )
    prop = scanner.generate_intraday_proposal(sig_res)
    engine.proposals.insert(0, prop)
    engine.system_status.pending_approvals = len(engine.proposals)
    st.success(f"Sent {sel_sym} Intraday MIS proposal to Trade Approvals!")
    st.toast(f"{sel_sym} added to Trade Approvals!", icon="🛡️")


@st.dialog("💹 Full Chart & Intraday Trade Plan", width="large", on_dismiss=_clear_it_popup)
def _show_intraday_popup_dialog(chosen: dict[str, Any], scanner: IntradayScanner, all_results: list[dict[str, Any]] | None = None) -> None:
    """Full-width Banana-Pattern-style modal popup with multi-day 5m interactive chart, technicals & BUY/SELL plan."""
    st.markdown(
        "<style>div[role='dialog'] { max-width: 94vw !important; width: 94vw !important; }</style>",
        unsafe_allow_html=True,
    )
    sym = chosen["symbol"]
    comp = chosen.get("company", sym)
    sector = chosen.get("sector", "NSE Equities")
    sig = chosen["signal_side"]
    urls = _chart_app_urls(sym)
    tech = _compute_intraday_technicals(chosen.get("full_df") if chosen.get("full_df") is not None else chosen["today_df"])

    is_sell = sig.startswith("SELL") or sig.endswith("(SHORT)")
    chk = chosen["sell_checks"] if is_sell else chosen["buy_checks"]
    if sig == "BUY":
        sig_bg, sig_fg, sig_txt = "#dcfce7", "#166534", "🟢 BUY SIGNAL CONFIRMED"
    elif sig == "SELL":
        sig_bg, sig_fg, sig_txt = "#fee2e2", "#991b1b", "🔴 SELL SIGNAL CONFIRMED"
    elif sig == "WATCH (LONG)":
        sig_bg, sig_fg, sig_txt = "#fef9c3", "#854d0e", "🟡 WATCH (LONG BIAS)"
    else:
        sig_bg, sig_fg, sig_txt = "#ffedd5", "#9a3412", "🟠 WATCH (SHORT BIAS)"

    hdr_l, hdr_r = st.columns([2.8, 1.2])
    bar_time_disp = f"{chosen.get('bar_date', '')} {chosen.get('bar_time', '—')} IST".strip()
    sig_time_disp = _format_signal_time(chosen)
    orb_s = chosen.get("orb_start", "09:15")
    orb_e = chosen.get("orb_end", "09:30")
    orb_m = int(chosen.get("orb_minutes", 15))
    with hdr_l:
        st.markdown(
            f"<div style='display:flex; align-items:center; gap:8px; flex-wrap:wrap;'>"
            f"<span style='font-size:1.35rem; font-weight:800; color:#0f172a;'>{comp}</span>"
            f"<span style='color:#64748b; font-size:0.9rem; font-weight:600;'>{sym}</span>"
            f"<span style='background:#15803d; color:#fff; padding:1px 6px; border-radius:4px; font-size:0.7rem; font-weight:700;'>NSE</span>"
            f"<span style='background:{sig_bg}; color:{sig_fg}; padding:2px 10px; border-radius:999px; font-size:0.8rem; font-weight:700;'>{sig_txt}</span>"
            f"</div>"
            f"<div style='margin-top:4px; font-size:0.84rem; color:#334155;'>"
            f"{sector} &nbsp;·&nbsp; LTP: <b>₹{chosen['ltp']:,.2f}</b> &nbsp;·&nbsp; VWAP: <b>₹{chosen['vwap']:,.2f}</b> &nbsp;·&nbsp; {orb_m}m ORB ({orb_s}–{orb_e}): <b>₹{chosen['orb_low']:,.1f} – ₹{chosen['orb_high']:,.1f}</b> &nbsp;·&nbsp; Signal Time: <b>{sig_time_disp}</b> &nbsp;·&nbsp; Last Bar: <b>{bar_time_disp}</b>"
            f"</div>",
            unsafe_allow_html=True,
        )
    with hdr_r:
        if st.button("🚀 Send to Trade Approvals", key=f"it_dlg_prop_{sym}", type="primary", use_container_width=True):
            _push_intraday_proposal(scanner, chosen)

    # Chart mode + timeframe + external free full-screen chart links
    eng_c, tf_c, l1, l2, l3, l4 = st.columns([2.0, 1.4, 0.85, 0.85, 0.75, 0.65])
    with eng_c:
        chart_mode = st.radio(
            "Chart Engine",
            options=["📈 Full Interactive Chart", "📊 Technicals (VWAP · EMA · BB · RSI)"],
            horizontal=True,
            label_visibility="collapsed",
            key=f"it_dlg_eng_{sym}",
        )
    with tf_c:
        bars_window = st.radio(
            "Window",
            options=["Today (5m)", "2 Days (5m)", "5 Days (Full 5m)"],
            index=2 if chart_mode == "📈 Full Interactive Chart" else 0,
            horizontal=True,
            label_visibility="collapsed",
            key=f"it_dlg_win_{sym}",
        )
    with l1:
        st.link_button("📈 TradingView", urls["tradingview"], use_container_width=True)
    with l2:
        st.link_button("📊 Yahoo Chart", urls["yahoo"], use_container_width=True)
    with l3:
        st.link_button("📋 Screener", urls["screener"], use_container_width=True)
    with l4:
        st.link_button("🏛️ NSE", urls["nse"], use_container_width=True)

    # 5-Rule Verification + Technical Indicators Strip
    vwap_ok = "✅" if (chk["below_vwap"] if is_sell else chk["above_vwap"]) else "❌"
    orb_ok = "✅" if chk["candle_close"] else "❌"
    vol_ok = "✅" if chk["vol_1_5x"] else "❌"
    nifty_ok = "✅" if chk["nifty_trend"] else ("—" if chk["nifty_trend"] is None else "❌")
    rsi_col = "#dc2626" if tech["rsi"] >= 70 else ("#15803d" if tech["rsi"] >= 55 else "#475569")
    macd_col = "#15803d" if tech["macd_hist"] >= 0 else "#dc2626"
    st.markdown(
        f"<div style='background:#f8fafc; border:1px solid #e2e8f0; border-radius:6px; padding:6px 10px; "
        f"margin:4px 0 8px 0; font-size:0.8rem; color:#334155; display:flex; flex-wrap:wrap; gap:14px;'>"
        f"<span>Direction: <b style='color:{sig_fg};'>{sig}</b></span>"
        f"<span>Price {'<' if is_sell else '>'} VWAP: <b>{vwap_ok}</b></span>"
        f"<span>5m Close {'<' if is_sell else '>'} ORB ({orb_s}–{orb_e}): <b>{orb_ok}</b></span>"
        f"<span>Vol &gt;1.5×: <b>{vol_ok} {chosen['vol_ratio_20']:.2f}×</b></span>"
        f"<span>NIFTY Bias: <b>{nifty_ok}</b></span>"
        f"<span>|</span>"
        f"<span>RSI(14): <b style='color:{rsi_col};'>{tech['rsi']:.1f}</b></span>"
        f"<span>MACD: <b style='color:{macd_col};'>{tech['macd']:+.2f}</b></span>"
        f"<span>9 EMA: <b>₹{tech['ema9']:,.1f}</b></span>"
        f"<span>21 EMA: <b>₹{tech['ema21']:,.1f}</b></span>"
        f"<span>ATR(14): <b>₹{tech['atr14']:,.1f}</b></span>"
        f"</div>",
        unsafe_allow_html=True,
    )

    if chart_mode == "📈 Full Interactive Chart":
        st.caption(f"Full zoomable 5-minute TradingView canvas for **NSE:{sym}** (scroll to zoom across days, drag to pan, hover for OHLCV).")
        _render_intraday_lightweight_chart(chosen, height=550, bars_window=bars_window)
    else:
        t1, t2, t3, t4, t5 = st.columns(5)
        st.session_state.setdefault(f"it_ind_vwap_{sym}", True)
        st.session_state.setdefault(f"it_ind_ema9_{sym}", True)
        st.session_state.setdefault(f"it_ind_ema21_{sym}", True)
        st.session_state.setdefault(f"it_ind_bb_{sym}", False)
        st.session_state.setdefault(f"it_ind_rsi_{sym}", True)
        show_vwap = t1.checkbox("VWAP", key=f"it_ind_vwap_{sym}")
        show_ema9 = t2.checkbox("9 EMA", key=f"it_ind_ema9_{sym}")
        show_ema21 = t3.checkbox("21 EMA", key=f"it_ind_ema21_{sym}")
        show_bb = t4.checkbox("BB (20,2)", key=f"it_ind_bb_{sym}")
        show_rsi = t5.checkbox("RSI (14)", key=f"it_ind_rsi_{sym}")
        full_fig = _build_live_vwap_orb_fig(
            chosen,
            height=540,
            bars_window=bars_window,
            show_vwap=show_vwap,
            show_ema9=show_ema9,
            show_ema21=show_ema21,
            show_bb=show_bb,
            show_rsi=show_rsi,
        )
        st.plotly_chart(full_fig, use_container_width=True, key=f"it_dlg_plt_{sym}_{bars_window}")

    risk_ps = max(0.5, abs(chosen["entry"] - chosen["stop"]))
    qty = max(1, math.floor(2500.0 / risk_ps))
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Entry Price", f"₹{chosen['entry']:,.2f}")
    k2.metric("Stop Loss", f"₹{chosen['stop']:,.2f}")
    k3.metric("Target (1:2 R:R)", f"₹{chosen['target']:,.2f}")
    k4.metric("MIS Qty (₹2.5K Risk)", f"{qty} shares")
    k5.metric("Vol vs 20-Avg", f"{chosen['vol_ratio_20']:.2f}x")

    render_stock_news_hub(sym, company_name=comp, key_prefix=f"it_dlg_{sym}", expanded=True)

    if all_results:
        peers = [p for p in all_results if p.get("sector") == sector and p["symbol"] != sym][:12]
        with st.expander(f"🏢 Same-Sector Nifty 500 Peers ({sector} · {len(peers)} shown)"):
            if not peers:
                st.caption("No peer stocks in this sector.")
            else:
                st.dataframe(
                    pd.DataFrame([
                        {
                            "Symbol": p["symbol"],
                            "Company": p.get("company", p["symbol"]),
                            "Signal": _format_signal_badge(p["signal_side"]),
                            "Time (IST)": _format_signal_time(p),
                            "LTP (₹)": p["ltp"],
                            "VWAP (₹)": p["vwap"],
                            "Vol (vs 20-Avg)": f"{p['vol_ratio_20']:.2f}x",
                            "Entry (₹)": p["entry"],
                            "Target 1:2 (₹)": p["target"],
                        }
                        for p in peers
                    ]),
                    use_container_width=True,
                    hide_index=True,
                )


def _render_vwap_orb_strategy_section(scanner: IntradayScanner) -> None:
    """Render Strategy #1: VWAP + Opening Range Breakout playbook + live NSE rule checker."""
    st.session_state.setdefault("it_orb_preset", "15m (09:15–09:30)")
    st.session_state.setdefault("it_orb_start", "09:15")
    st.session_state.setdefault("it_orb_end", "09:30")

    orb_start = st.session_state["it_orb_start"]
    orb_end = st.session_state["it_orb_end"]
    s_t = IntradayScanner._parse_hhmm(orb_start, 9, 15)
    e_t = IntradayScanner._parse_hhmm(orb_end, 9, 30)
    orb_mins = max(5, (e_t.hour * 60 + e_t.minute) - (s_t.hour * 60 + s_t.minute))
    orb_col_lbl = f"{orb_mins}m ORB ({orb_start}–{orb_end})"

    st.markdown(
        f"<div style='background:linear-gradient(135deg,#eff6ff 0%,#dbeafe 100%); border:2px solid #2563eb; "
        f"border-radius:12px; padding:14px 18px; margin-bottom:12px;'>"
        f"<div style='display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:8px;'>"
        f"<span style='font-size:1.35rem; font-weight:800; color:#1e40af;'>📈 Strategy 1: VWAP + Opening Range Breakout</span>"
        f"<span style='background:#2563eb; color:#fff; padding:3px 10px; border-radius:999px; font-size:0.75rem; font-weight:700;'>"
        f"5m Candles · {orb_start}–{orb_end} ({orb_mins}m ORB) · &gt;1.5× Vol</span></div>"
        f"<div style='margin-top:8px; font-size:0.9rem; color:#1e293b; line-height:1.5;'>"
        f"<b>VWAP:</b> Intraday buying/selling pressure &nbsp;|&nbsp; "
        f"<b>Opening Range:</b> {orb_mins}-minute high/low (<code>{orb_start} – {orb_end} IST</code>) &nbsp;|&nbsp; "
        f"<b>Volume:</b> Confirms genuine breakout participation."
        f"</div></div>",
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        tc1, tc2, tc3 = st.columns([2.8, 1.0, 1.0])
        with tc1:
            st.radio(
                "⏱️ Opening Range Time Window (IST) — change to recalculate all rules, charts & Nifty 500 signals:",
                options=list(_ORB_PRESETS.keys()),
                horizontal=True,
                key="it_orb_preset",
                on_change=_on_orb_preset_change,
            )
        with tc2:
            st.selectbox(
                "Start Time (IST)",
                options=_NSE_5M_SLOTS[:-1],
                key="it_orb_start",
                on_change=_on_orb_time_change,
            )
        with tc3:
            s_cur = st.session_state["it_orb_start"]
            end_opts = [t for t in _NSE_5M_SLOTS if t > s_cur] or [_NSE_5M_SLOTS[-1]]
            if st.session_state["it_orb_end"] not in end_opts:
                st.session_state["it_orb_end"] = end_opts[0]
            st.selectbox(
                "End Time (IST)",
                options=end_opts,
                key="it_orb_end",
                on_change=_on_orb_time_change,
            )

    tab_live, tab_bt = st.tabs([
        "🔍 Live Nifty 500 Scanner & Rules",
        "⏮️ Backtest Engine (Select Year)",
    ])

    with tab_live:
        _render_live_playbook_and_scanner(scanner, orb_start, orb_end, orb_mins, orb_col_lbl)

    with tab_bt:
        _render_vwap_backtest_engine(scanner, orb_start, orb_end, orb_mins)


_BT_YEAR_CONFIGS: dict[str, tuple[int | None, str, str, str, bool]] = {
    "2026 (Last 60D · Exact 5m)": (2026, "60d", "5m", "5-Minute Intraday (Exact 5m · Last 60 Trading Days)", False),
    "2026 (Full Year · 60m)": (2026, "2y", "60m", "60-Minute Intraday (Calendar Year 2026)", False),
    "2025 (Full Year · 60m)": (2025, "2y", "60m", "60-Minute Intraday (Calendar Year 2025)", False),
    "2024 (Full Year · 1D)": (2024, "6y", "1d", "Daily Historical Proxy (Calendar Year 2024 · 1D)", False),
    "2023 (Full Year · 1D)": (2023, "6y", "1d", "Daily Historical Proxy (Calendar Year 2023 · 1D)", False),
    "2022 (Full Year · 1D)": (2022, "6y", "1d", "Daily Historical Proxy (Calendar Year 2022 · 1D)", False),
    "2021 (Full Year · 1D)": (2021, "6y", "1d", "Daily Historical Proxy (Calendar Year 2021 · 1D)", False),
    "All Years (2021–2026 · 1D)": (None, "6y", "1d", "Multi-Year Daily Proxy (2021–2026 · 1D)", True),
}


@st.cache_resource(ttl=900, show_spinner=False)
def _load_backtest_bars_cached(
    symbols_key: tuple[str, ...],
    range_str: str,
    interval_str: str,
) -> tuple[dict[str, pd.DataFrame], bool]:
    """Download & cache historical bars for backtesting a chosen Year and resolution."""
    all_syms = ["NIFTY 50"] + list(symbols_key)
    kwargs: dict[str, Any] = {
        "interval": interval_str,
        "period": range_str,
        "force_refresh": False,
    }
    if "use_yfinance_fallback" in inspect.signature(get_live_intraday_bars).parameters:
        kwargs["use_yfinance_fallback"] = False
    return get_live_intraday_bars(all_syms, **kwargs)


def _render_vwap_backtest_engine(
    scanner: IntradayScanner,
    orb_start: str,
    orb_end: str,
    orb_mins: int,
) -> None:
    """Render Year-selectable historical backtest engine for VWAP + ORB."""
    st.markdown(f"### ⏮️ Historical Backtest Engine — VWAP + {orb_mins}m ORB (`{orb_start}–{orb_end} IST`)")
    st.caption(
        "Backtest across **selected calendar years (`2021`–`2026`)** on live NSE history. "
        "Note: Yahoo Finance provides **exact 5-min bars** for the last 60 days (`2026`), **60-min bars** for 2025–2026, "
        "and **daily (1D) bars** for earlier years (`2021`–`2024` / multi-year)."
    )

    nifty500_meta = load_intraday_nifty500_meta()
    all_n500_syms = list(nifty500_meta.keys())

    c1, c2, c3, c4, c5 = st.columns([1.45, 1.45, 1.0, 0.85, 0.95])
    with c1:
        year_opt = st.selectbox(
            "Select Year / Period",
            options=list(_BT_YEAR_CONFIGS.keys()),
            index=0,
            key="it_bt_year",
        )
    with c2:
        univ_opt = st.selectbox(
            "Stock Universe",
            options=[
                "Top 25 Nifty 500 Leaders",
                "Single Stock (Pick)",
                "Top 50 Nifty 500",
                "Full Nifty 500",
            ],
            index=0,
            key="it_bt_universe",
        )
    with c3:
        dir_opt = st.selectbox("Direction", options=["BOTH", "BUY", "SELL"], index=0, key="it_bt_dir")
    with c4:
        rr_opt = st.selectbox("Target R:R", options=[2.0, 1.5, 3.0], format_func=lambda x: f"1:{x:g}", index=0, key="it_bt_rr")
    with c5:
        risk_inr = float(
            st.number_input("Risk / Trade (₹)", min_value=500, max_value=50000, value=2500, step=500, key="it_bt_risk")
        )

    o1, o2, o3 = st.columns([1.8, 1.2, 1.2])
    picked_sym = all_n500_syms[0] if all_n500_syms else "RELIANCE"
    with o1:
        if univ_opt == "Single Stock (Pick)":
            picked_sym = st.selectbox(
                "Pick Nifty 500 Stock",
                options=all_n500_syms,
                format_func=lambda s: f"{s} — {nifty500_meta[s][0]}",
                key="it_bt_single_sym",
            )
        else:
            st.caption(f"**Active ORB Window:** `{orb_start} – {orb_end} IST` ({orb_mins} min) • Volume > `1.5×` prev 20 bars")
    with o2:
        use_nifty_bias = st.checkbox("Require NIFTY Bias Match", value=True, key="it_bt_nifty_bias")
    with o3:
        run_bt = st.button("🚀 Run Backtest", key="it_bt_run_btn", type="primary", use_container_width=True)

    target_year, range_str, interval_str, res_desc, by_year = _BT_YEAR_CONFIGS[year_opt]

    if univ_opt == "Single Stock (Pick)":
        bt_syms = [picked_sym]
    elif univ_opt == "Top 25 Nifty 500 Leaders":
        bt_syms = all_n500_syms[:25]
    elif univ_opt == "Top 50 Nifty 500":
        bt_syms = all_n500_syms[:50]
    else:
        bt_syms = all_n500_syms

    if run_bt:
        with st.spinner(f"Fetching {res_desc} bars for {len(bt_syms)} NSE stocks & running backtest..."):
            bars_map, _ = _load_backtest_bars_cached(tuple(bt_syms), range_str, interval_str)
            nifty_df = bars_map.get("NIFTY 50")
            all_trades = []
            for sym in bt_syms:
                df_sym = bars_map.get(sym)
                if df_sym is None or df_sym.empty:
                    continue
                sym_trades = scanner.backtest_symbol_intraday(
                    symbol=sym,
                    df=df_sym,
                    nifty_df=nifty_df,
                    year=target_year,
                    orb_start=orb_start,
                    orb_end=orb_end,
                    direction_filter=dir_opt,
                    rvol_threshold=1.5,
                    rr_ratio=float(rr_opt),
                    risk_per_trade=risk_inr,
                    use_nifty_bias=use_nifty_bias,
                )
                all_trades.extend(sym_trades)

            summary = scanner.aggregate_backtest(
                trades=all_trades,
                year_label=year_opt,
                data_resolution=res_desc,
                orb_window=f"{orb_start}–{orb_end} IST ({orb_mins}m)",
                universe_label=f"{univ_opt} ({len(bt_syms)} stocks)",
                stocks_tested=len(bt_syms),
                group_by_year=by_year,
            )
            st.session_state["it_bt_summary"] = summary

    summary: IntradayBacktestSummary | None = st.session_state.get("it_bt_summary")
    if summary is None:
        st.info("👆 Select your **Year**, **Stock Universe**, and click **🚀 Run Backtest** to see historical win rate, profit factor, equity curve, and full trade log.")
        return

    st.caption(
        f"📊 **Backtest Result:** `{summary.year_label}` • **{summary.data_resolution}** • "
        f"**ORB:** `{summary.orb_window}` • **Universe:** `{summary.universe_label}`"
    )
    if summary.total_trades == 0:
        st.warning("No matching VWAP + ORB breakout trades were triggered for the selected year, ORB window, and filters. Try widening Direction to BOTH or unchecking NIFTY Bias Match.")
        return

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Total Trades", summary.total_trades, delta=f"BUY {summary.buy_trades} | SELL {summary.sell_trades}")
    k2.metric("Win Rate", f"{summary.win_rate_pct:.1f}%", delta=f"BUY {summary.buy_win_rate_pct:.0f}% / SELL {summary.sell_win_rate_pct:.0f}%")
    k3.metric("Profit Factor", f"{summary.profit_factor:.2f}")
    k4.metric("Net P&L (₹)", format_inr(summary.total_pnl_inr))
    k5.metric("Avg R-Multiple", f"{summary.avg_r_multiple:+.2f}R")
    k6.metric("Max Drawdown", format_inr(-summary.max_drawdown_inr))

    # Cumulative Equity Curve
    eq_df = pd.DataFrame(summary.equity_curve)
    if not eq_df.empty:
        fig_eq = go.Figure()
        fig_eq.add_trace(
            go.Scatter(
                x=eq_df["date"],
                y=eq_df["cum_pnl_inr"],
                mode="lines+markers",
                fill="tozeroy",
                line=dict(color="#15803d" if summary.total_pnl_inr >= 0 else "#dc2626", width=2.2),
                fillcolor="rgba(22, 163, 74, 0.12)" if summary.total_pnl_inr >= 0 else "rgba(220, 38, 38, 0.12)",
                name="Cumulative P&L (₹)",
                customdata=eq_df[["daily_pnl_inr", "drawdown_inr"]],
                hovertemplate="Date: %{x}<br>Cumulative P&L: ₹%{y:,.0f}<br>Day P&L: ₹%{customdata[0]:,.0f}<br>Drawdown: ₹%{customdata[1]:,.0f}<extra></extra>",
            )
        )
        fig_eq.add_hline(y=0, line_dash="dot", line_color="#94a3b8")
        fig_eq.update_layout(
            title=f"Cumulative Backtest Equity Curve (₹) — {summary.year_label}",
            height=340,
            margin=dict(l=10, r=12, t=38, b=16),
            template="plotly_white",
            paper_bgcolor="#ffffff",
            plot_bgcolor="#ffffff",
        )
        st.plotly_chart(fig_eq, use_container_width=True, key="it_bt_eq_plt")

    p_col, lb_col = st.columns(2)
    with p_col:
        st.markdown("#### 📅 Period Breakdown (Month / Year)")
        st.dataframe(pd.DataFrame(summary.period_breakdown), use_container_width=True, hide_index=True, height=280)
    with lb_col:
        st.markdown("#### 🏆 Top / Stock Performance Leaderboard")
        st.dataframe(pd.DataFrame(summary.stock_leaderboard), use_container_width=True, hide_index=True, height=280)

    # Complete Simulated Trade Log + CSV Export
    st.markdown(f"#### 📜 Simulated Trade Log ({len(summary.trades)} trades)")
    log_df = pd.DataFrame([
        {
            "Symbol": t.symbol,
            "Date": t.trade_date,
            "Direction": _format_signal_badge(t.direction),
            "Signal Time": t.signal_time,
            "Exit Time": t.exit_time,
            "Entry (₹)": t.entry_price,
            "Stop Loss (₹)": t.stop_loss,
            "Target (₹)": t.target_price,
            "Exit (₹)": t.exit_price,
            "Qty": t.qty,
            "Exit Reason": t.exit_reason,
            "P&L (₹)": t.pnl_inr,
            "R": f"{t.r_multiple:+.2f}R",
        }
        for t in summary.trades
    ])
    st.dataframe(log_df, use_container_width=True, hide_index=True, height=380)
    st.download_button(
        "⬇️ Download Backtest Trades CSV",
        data=log_df.to_csv(index=False).encode("utf-8"),
        file_name=f"vwap_orb_backtest_{range_str}_{orb_start.replace(':', '')}_{orb_end.replace(':', '')}.csv",
        mime="text/csv",
        key="it_bt_csv_dl",
    )


def _render_live_playbook_and_scanner(
    scanner: IntradayScanner,
    orb_start: str,
    orb_end: str,
    orb_mins: int,
    orb_col_lbl: str,
) -> None:
    """Render Strategy #1 Playbook + Live Nifty 500 Rule Checker."""

    st.markdown("### 2. Trading Rules")
    r1, r2, r3 = st.columns(3)
    r1.info("**Trading timeframe:** 5-minute candles")
    r2.info(f"**Opening Range:** `{orb_start} – {orb_end} IST` ({orb_mins} min)")
    r3.info("**Market & Hours:** NSE Equities • 9:15 AM – 3:30 PM IST")

    # Side-by-Side Buy & Sell Conditions Cards
    buy_col, sell_col = st.columns(2)

    with buy_col:
        with st.container(border=True):
            st.markdown("#### A. Buy Conditions")
            st.caption("Enter a **BUY** position only when all these conditions are satisfied:")
            buy_df = pd.DataFrame([
                {"Condition": "Price", "Requirement": "Above VWAP"},
                {"Condition": "Opening range", "Requirement": f"Price breaks above {orb_start}–{orb_end} high"},
                {"Condition": "Candle", "Requirement": "5-minute candle closes above breakout"},
                {"Condition": "Volume", "Requirement": "Above 1.5 times the average volume of previous 20 candles"},
                {"Condition": "Market trend", "Requirement": "NIFTY is preferably above VWAP"},
            ])
            st.dataframe(buy_df, use_container_width=True, hide_index=True)
            st.plotly_chart(
                _build_strategy_diagram(is_buy=True, orb_start=orb_start, orb_end=orb_end, orb_mins=orb_mins),
                use_container_width=True,
                key=f"it_buy_diag_{orb_start}_{orb_end}",
            )
            st.success(
                "**Buy Execution Rules:**\n\n"
                f"- **Entry:** Buy after the 5-minute candle closes above the `{orb_start}–{orb_end}` opening range high.\n"
                "- **Stop loss:** Below the breakout candle low or the nearest logical support, whichever gives a sensible risk level.\n"
                "- **Target:** Minimum risk-reward ratio of **1:2**."
            )

    with sell_col:
        with st.container(border=True):
            st.markdown("#### B. Sell Conditions")
            st.caption("Reverse the conditions:")
            sell_df = pd.DataFrame([
                {"Condition": "Price", "Requirement": "Below VWAP"},
                {"Condition": "Opening range", "Requirement": f"Price breaks below {orb_start}–{orb_end} low"},
                {"Condition": "Candle", "Requirement": "5-minute candle closes below breakout"},
                {"Condition": "Volume", "Requirement": "Above 1.5 times average volume"},
                {"Condition": "Market trend", "Requirement": "NIFTY preferably below VWAP"},
            ])
            st.dataframe(sell_df, use_container_width=True, hide_index=True)
            st.plotly_chart(
                _build_strategy_diagram(is_buy=False, orb_start=orb_start, orb_end=orb_end, orb_mins=orb_mins),
                use_container_width=True,
                key=f"it_sell_diag_{orb_start}_{orb_end}",
            )
            st.error(
                "**Sell Execution Rules:**\n\n"
                f"- **Entry:** Sell after confirmation (5-minute candle closes below `{orb_start}–{orb_end}` breakout).\n"
                "- **Stop loss:** Above breakout candle high or nearest logical resistance.\n"
                "- **Target:** Minimum **1:2** risk-reward."
            )

    st.markdown("---")
    st.markdown(f"### 🔍 Live Nifty 500 Intraday Rule Checker (5-Min Candles • VWAP + {orb_col_lbl})")

    h_l, h_r = st.columns([3.8, 1.1])
    with st.spinner(f"Scanning Nifty 500 5-minute NSE candles for {orb_col_lbl}..."):
        raw_bundle = _load_raw_intraday_bundle()
        bundle = _evaluate_orb_bundle(raw_bundle, orb_start=orb_start, orb_end=orb_end)

    with h_l:
        n_ltp = bundle["nifty_ltp"]
        n_vwap = bundle["nifty_vwap"]
        n_above = bundle["nifty_above_vwap"]
        live_cnt = bundle.get("live_stock_count", len(bundle["evals"]))
        tot_cnt = bundle.get("total_universe", len(bundle["evals"]))
        last_bd = bundle.get("last_bar_date", "")
        last_bt = bundle.get("last_bar_time", "—")
        ref_t = bundle.get("refreshed_at", "")
        trend_txt = "Above VWAP (Bullish Bias ✅)" if n_above else "Below VWAP (Bearish Bias 🔻)"
        mode_dot = f"🟢 Live NSE 5m Data ({live_cnt}/{tot_cnt} Nifty 500 stocks)" if bundle["is_live"] else "🟡 Baseline Fallback Mode"
        time_txt = f"Last 5m Bar: **{last_bd} {last_bt} IST** • Refreshed: **{ref_t}**" if last_bt != "—" else f"Refreshed: **{ref_t}**"
        st.caption(f"{mode_dot} • ORB: **{orb_start}–{orb_end} IST** • {time_txt} • **NIFTY 50:** `₹{n_ltp:,.2f}` vs VWAP `₹{n_vwap:,.2f}` — **{trend_txt}**")
    with h_r:
        if st.button("🔄 Refresh 5m Scan", key="it_refresh_btn", use_container_width=True):
            _load_raw_intraday_bundle.clear()
            _fetch_raw_intraday_bundle(force_refresh=True)
            st.rerun()

    evals: list[dict[str, Any]] = bundle["evals"]
    if not evals:
        st.info("No intraday 5m session bars available yet.")
        return

    st.session_state.setdefault("it_popup_symbol", None)
    st.session_state.setdefault("it_tbl_last_row", None)

    all_by_sym = {e["symbol"]: e for e in evals}
    buy_list = [e for e in evals if e["signal_side"] == "BUY"]
    sell_list = [e for e in evals if e["signal_side"] == "SELL"]
    vol_cnt = sum(1 for e in evals if e["vol_ratio_20"] > 1.5)
    above_vwap_cnt = sum(1 for e in evals if e["buy_checks"]["above_vwap"])

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Nifty 500 Scanned", len(evals))
    m2.metric("🟢 BUY Signals", len(buy_list))
    m3.metric("🔴 SELL Signals", len(sell_list))
    m4.metric(">1.5x Vol Breakouts", vol_cnt)
    m5.metric("Above VWAP", above_vwap_cnt)

    # Quick-click top BUY & SELL Signal pills -> opens Banana-style popup chart immediately
    if buy_list or sell_list:
        quick_items = buy_list[:4] + sell_list[:4]
        st.caption("⚡ **Quick Signal Charts (Click any BUY / SELL stock to open chart popup):**")
        q_cols = st.columns(min(8, max(1, len(quick_items))))
        for idx, q_ev in enumerate(quick_items[:8]):
            q_sym = q_ev["symbol"]
            q_tag = "🟢 BUY" if q_ev["signal_side"] == "BUY" else "🔴 SELL"
            q_tm = f" ({q_ev['signal_time']})" if q_ev.get("signal_time") else ""
            with q_cols[idx]:
                if st.button(f"{q_tag} · {q_sym}{q_tm}", key=f"it_qbtn_{q_sym}", use_container_width=True):
                    st.session_state["it_popup_symbol"] = q_sym

    f1, f2, f3 = st.columns([1.4, 1.4, 1.8])
    with f1:
        sig_filter = st.selectbox(
            "Signal Filter",
            options=["All Nifty 500", "BUY / SELL Signals", "BUY", "SELL", "WATCH (LONG)", "WATCH (SHORT)"],
            key="it_sig_filter",
        )
    with f2:
        sectors = ["All Sectors"] + sorted({e.get("sector", "NSE Equities") for e in evals})
        sector_filter = st.selectbox("Sector", options=sectors, key="it_sector_filter")
    with f3:
        search_q = st.text_input("Search Symbol or Company", placeholder="e.g. RELIANCE, HDFC, TRENT...", key="it_search_q").strip().upper()

    filtered_evals = []
    for ev in evals:
        sig = ev["signal_side"]
        if sig_filter == "BUY / SELL Signals" and sig not in ("BUY", "SELL"):
            continue
        elif sig_filter not in ("All Nifty 500", "BUY / SELL Signals") and sig != sig_filter:
            continue
        if sector_filter != "All Sectors" and ev.get("sector", "NSE Equities") != sector_filter:
            continue
        if search_q and search_q not in ev["symbol"].upper() and search_q not in ev.get("company", "").upper():
            continue
        filtered_evals.append(ev)

    rows = []
    for ev in filtered_evals:
        b = ev["buy_checks"]
        s = ev["sell_checks"]
        is_sell = ev["signal_side"].startswith("SELL") or ev["signal_side"].endswith("(SHORT)")
        chk = s if is_sell else b
        rows.append({
            "Symbol": ev["symbol"],
            "Company": ev.get("company", ev["symbol"]),
            "Sector": ev.get("sector", "NSE Equities"),
            "Signal": _format_signal_badge(ev["signal_side"]),
            "Time (IST)": _format_signal_time(ev),
            "LTP (₹)": ev["ltp"],
            "VWAP (₹)": ev["vwap"],
            orb_col_lbl: f"₹{ev['orb_low']:,.1f} – ₹{ev['orb_high']:,.1f}",
            "Price vs VWAP": "✅" if (chk["below_vwap"] if is_sell else chk["above_vwap"]) else "❌",
            "ORB Break + 5m Close": "✅" if chk["candle_close"] else "❌",
            "Vol (vs 20-Avg)": f"{'✅' if chk['vol_1_5x'] else '❌'} {ev['vol_ratio_20']:.2f}x",
            "NIFTY Bias": "✅" if chk["nifty_trend"] else ("—" if chk["nifty_trend"] is None else "❌"),
            "Entry (₹)": ev["entry"],
            "Stop Loss (₹)": ev["stop"],
            "Target 1:2 (₹)": ev["target"],
        })

    st.caption(
        f"Showing **{len(rows)}** of **{len(evals)}** Nifty 500 stocks · "
        "💡 **Tick any row's left checkbox to open its BUY/SELL Chart Popup** (just like Banana Pattern)"
    )
    df_table = pd.DataFrame(rows)
    if not df_table.empty:
        styled_table = df_table.style.map(_style_signal_cell, subset=["Signal"])
    else:
        styled_table = df_table

    tbl_ev = st.dataframe(
        styled_table,
        use_container_width=True,
        hide_index=True,
        height=450,
        on_select="rerun",
        selection_mode="single-row",
        key="it_vwap_tbl",
    )
    sel_row_idx = (
        int(tbl_ev.selection.rows[0])
        if (tbl_ev and getattr(tbl_ev, "selection", None) and tbl_ev.selection.rows)
        else None
    )
    if sel_row_idx is None:
        st.session_state["it_tbl_last_row"] = None
    elif 0 <= sel_row_idx < len(filtered_evals) and sel_row_idx != st.session_state.get("it_tbl_last_row"):
        st.session_state["it_tbl_last_row"] = sel_row_idx
        clicked_sym = filtered_evals[sel_row_idx]["symbol"]
        st.session_state["it_sel_sym"] = clicked_sym
        st.session_state["it_popup_symbol"] = clicked_sym

    if not filtered_evals:
        st.info("No Nifty 500 stocks match the current filter. Adjust the filter above to inspect a stock chart.")
        return

    # Interactive 5-min chart & 1-click popup / approval queue push
    eval_by_sym = {e["symbol"]: e for e in filtered_evals}
    if st.session_state.get("it_sel_sym") not in eval_by_sym:
        st.session_state["it_sel_sym"] = filtered_evals[0]["symbol"]

    sel_col, btn_col = st.columns([3.2, 1.0])
    with sel_col:
        sel_sym = st.selectbox(
            "Inspect Stock on 5m Strategy Chart:",
            options=[e["symbol"] for e in filtered_evals],
            format_func=lambda sym: f"{sym} — {eval_by_sym[sym].get('company', sym)} [{_format_signal_badge(eval_by_sym[sym]['signal_side'])}]",
            key="it_sel_sym",
        )
    with btn_col:
        st.markdown("<div style='height:27px'></div>", unsafe_allow_html=True)
        if st.button("⛶ Open Full Chart", key="it_open_popup_btn", type="primary", use_container_width=True):
            st.session_state["it_popup_symbol"] = sel_sym

    chosen = eval_by_sym[sel_sym]
    c_chart, c_side = st.columns([2.2, 1.0])

    with c_chart:
        with st.container(border=True):
            inline_urls = _chart_app_urls(sel_sym)
            ch_l, ch_b1, ch_b2 = st.columns([2.2, 1.0, 1.0])
            with ch_l:
                st.markdown(f"**{chosen['symbol']}** · {chosen.get('company', sel_sym)} ({_format_signal_badge(chosen['signal_side'])})")
            with ch_b1:
                if st.button("📊 Full Chart ↗", key=f"it_card_pop_{sel_sym}", use_container_width=True):
                    st.session_state["it_popup_symbol"] = sel_sym
            with ch_b2:
                st.link_button("📈 TradingView ↗", inline_urls["tradingview"], use_container_width=True)

            chart_ev = st.plotly_chart(
                _build_live_vwap_orb_fig(chosen, height=410),
                use_container_width=True,
                on_select="rerun",
                selection_mode="points",
                key=f"it_live_plt_{sel_sym}",
            )
            pts = (chart_ev.selection.points or []) if (chart_ev and getattr(chart_ev, "selection", None)) else []
            chart_sig = tuple((p.get("curve_number"), p.get("point_index")) for p in pts)
            if not chart_sig:
                st.session_state["it_chart_last_sig"] = None
            elif chart_sig != st.session_state.get("it_chart_last_sig"):
                st.session_state["it_chart_last_sig"] = chart_sig
                st.session_state["it_popup_symbol"] = sel_sym

    with c_side:
        st.markdown(f"#### **{chosen['symbol']}** — {_format_signal_badge(chosen['signal_side'])}")
        st.caption(f"⏱️ **Signal Time:** `{_format_signal_time(chosen)}` • **Last Bar:** `{chosen.get('bar_time', '—')} IST`")
        st.metric("Entry Price", f"₹{chosen['entry']:,.2f}")
        s1, s2 = st.columns(2)
        s1.metric("Stop Loss", f"₹{chosen['stop']:,.2f}")
        s2.metric("Target (1:2)", f"₹{chosen['target']:,.2f}")
        st.metric("Vol vs 20-Candle Avg", f"{chosen['vol_ratio_20']:.2f}x", delta="Rule: > 1.5x")

        risk_ps = max(0.5, abs(chosen["entry"] - chosen["stop"]))
        qty = max(1, math.floor(2500.0 / risk_ps))
        st.info(
            f"🛡️ **MIS Risk Sizing (Max ₹2,500):**\n\n"
            f"• Qty: **{qty} shares**\n\n"
            f"• Risk: **{format_inr(qty * risk_ps)}** (1:2 R:R)"
        )
        if st.button("🚀 Send to Trade Approvals", key=f"it_prop_{sel_sym}", type="primary", use_container_width=True):
            _push_intraday_proposal(scanner, chosen)

    render_stock_news_hub(
        sel_sym,
        company_name=chosen.get("company", sel_sym),
        key_prefix=f"it_inline_{sel_sym}",
        expanded=True,
    )

    popup_sym = st.session_state.get("it_popup_symbol")
    if popup_sym and popup_sym in all_by_sym:
        _show_intraday_popup_dialog(all_by_sym[popup_sym], scanner, all_results=evals)


def render_intraday_trading_view() -> None:
    """Render the Intraday Trading strategies page with colourful Strategy Selector Boxes."""
    st.title("💹 Intraday Trading")
    st.caption("Structured intraday playbooks, live Nifty 500 NSE scanners & Year-selectable backtests.")

    st.session_state.setdefault("it_strategy_selector", "1. VWAP + Opening Range Breakout")
    active_strategy = st.session_state["it_strategy_selector"]

    st.markdown("#### Select Intraday Strategy")
    r1c1, r1c2 = st.columns(2)
    r2c1, r2c2 = st.columns(2)
    is_vwap = active_strategy == "1. VWAP + Opening Range Breakout"
    is_mom = active_strategy == "2. Momentum Trading"
    is_rev = active_strategy == "3. Reversal Trading (Mean Reversion)"
    is_gap = active_strategy == "4. Gap and Go Strategy"
    is_ema = active_strategy == "5. 9/21 EMA Crossover"

    with r1c1:
        border_1 = "2.5px solid #2563eb; box-shadow: 0 4px 14px rgba(37,99,235,0.18)" if is_vwap else "1.5px solid #93c5fd"
        st.markdown(
            f"<div style='background:linear-gradient(135deg,#eff6ff 0%,#dbeafe 100%); border:{border_1}; "
            f"border-radius:12px; padding:14px 16px; margin-bottom:6px;'>"
            f"<div style='display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px;'>"
            f"<span style='font-size:1.08rem; font-weight:800; color:#1e40af;'>📈 1. VWAP + Opening Range Breakout</span>"
            f"<span style='background:{'#2563eb' if is_vwap else '#64748b'}; color:#fff; padding:2px 9px; border-radius:999px; font-size:0.72rem; font-weight:700;'>"
            f"{'ACTIVE' if is_vwap else 'VWAP · ORB'}</span></div>"
            f"<div style='margin-top:6px; font-size:0.83rem; color:#1e293b;'>"
            f"Trade 5-minute breakouts above/below your custom Opening Range aligned with <b>VWAP</b>, <b>&gt;1.5× Vol</b> &amp; <b>NIFTY Bias</b>."
            f"</div>"
            f"<div style='margin-top:8px; display:flex; gap:6px; flex-wrap:wrap; font-size:0.72rem;'>"
            f"<span style='background:#bfdbfe; color:#1e3a8a; padding:2px 8px; border-radius:6px; font-weight:700;'>5m Candles</span>"
            f"<span style='background:#c7d2fe; color:#312e81; padding:2px 8px; border-radius:6px; font-weight:700;'>Custom ORB Time</span>"
            f"<span style='background:#bbf7d0; color:#14532d; padding:2px 8px; border-radius:6px; font-weight:700;'>1:2 R:R &amp; Backtest</span>"
            f"</div></div>",
            unsafe_allow_html=True,
        )
        if st.button(
            "✅ Active: VWAP + ORB" if is_vwap else "📈 Open VWAP + ORB Strategy",
            key="it_pick_vwap",
            type="primary" if is_vwap else "secondary",
            use_container_width=True,
        ):
            st.session_state["it_strategy_selector"] = "1. VWAP + Opening Range Breakout"
            st.rerun()

    with r1c2:
        border_2 = "2.5px solid #7c3aed; box-shadow: 0 4px 14px rgba(124,58,237,0.18)" if is_mom else "1.5px solid #c4b5fd"
        st.markdown(
            f"<div style='background:linear-gradient(135deg,#faf5ff 0%,#ecfdf5 100%); border:{border_2}; "
            f"border-radius:12px; padding:14px 16px; margin-bottom:6px;'>"
            f"<div style='display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px;'>"
            f"<span style='font-size:1.08rem; font-weight:800; color:#5b21b6;'>🏄 2. Momentum Trading</span>"
            f"<span style='background:{'#7c3aed' if is_mom else '#64748b'}; color:#fff; padding:2px 9px; border-radius:999px; font-size:0.72rem; font-weight:700;'>"
            f"{'ACTIVE' if is_mom else 'RSI · WAVE'}</span></div>"
            f"<div style='margin-top:6px; font-size:0.83rem; color:#1e293b;'>"
            f"Ride strong <b>9:15–10:00 AM</b> waves on news &amp; volume surges with <b>RSI &gt; 60</b>, tight <b>0.5–1% SL</b> &amp; slowdown exit."
            f"</div>"
            f"<div style='margin-top:8px; display:flex; gap:6px; flex-wrap:wrap; font-size:0.72rem;'>"
            f"<span style='background:#e9d5ff; color:#581c87; padding:2px 8px; border-radius:6px; font-weight:700;'>5m / 15m Charts</span>"
            f"<span style='background:#fde68a; color:#78350f; padding:2px 8px; border-radius:6px; font-weight:700;'>Live News Catalysts</span>"
            f"<span style='background:#fecaca; color:#7f1d1d; padding:2px 8px; border-radius:6px; font-weight:700;'>0.5%–1.0% SL</span>"
            f"</div></div>",
            unsafe_allow_html=True,
        )
        if st.button(
            "✅ Active: Momentum Trading" if is_mom else "🏄 Open Momentum Trading Strategy",
            key="it_pick_mom",
            type="primary" if is_mom else "secondary",
            use_container_width=True,
        ):
            st.session_state["it_strategy_selector"] = "2. Momentum Trading"
            st.rerun()

    with r2c1:
        border_3 = "2.5px solid #e11d48; box-shadow: 0 4px 14px rgba(225,29,72,0.18)" if is_rev else "1.5px solid #fda4af"
        st.markdown(
            f"<div style='background:linear-gradient(135deg,#fff7ed 0%,#fff1f2 100%); border:{border_3}; "
            f"border-radius:12px; padding:14px 16px; margin-bottom:6px;'>"
            f"<div style='display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px;'>"
            f"<span style='font-size:1.08rem; font-weight:800; color:#be123c;'>🔄 3. Reversal Trading (Mean Reversion)</span>"
            f"<span style='background:{'#e11d48' if is_rev else '#64748b'}; color:#fff; padding:2px 9px; border-radius:999px; font-size:0.72rem; font-weight:700;'>"
            f"{'ACTIVE' if is_rev else 'VWAP · RSI'}</span></div>"
            f"<div style='margin-top:6px; font-size:0.83rem; color:#1e293b;'>"
            f"Fade extreme <b>RSI &gt; 80 / &lt; 20</b> exhaustion wicks &amp; falling volume back toward <b>VWAP / Opening Price</b>."
            f"</div>"
            f"<div style='margin-top:8px; display:flex; gap:6px; flex-wrap:wrap; font-size:0.72rem;'>"
            f"<span style='background:#fed7aa; color:#9a3412; padding:2px 8px; border-radius:6px; font-weight:700;'>Shooting Star / Doji / Hammer</span>"
            f"<span style='background:#ffe4e6; color:#9f1239; padding:2px 8px; border-radius:6px; font-weight:700;'>Tight SL</span>"
            f"<span style='background:#e9d5ff; color:#581c87; padding:2px 8px; border-radius:6px; font-weight:700;'>VWAP Target</span>"
            f"</div></div>",
            unsafe_allow_html=True,
        )
        if st.button(
            "✅ Active: Reversal Trading" if is_rev else "🔄 Open Reversal Trading",
            key="it_pick_rev",
            type="primary" if is_rev else "secondary",
            use_container_width=True,
        ):
            st.session_state["it_strategy_selector"] = "3. Reversal Trading (Mean Reversion)"
            st.rerun()

    with r2c2:
        border_4 = "2.5px solid #0f766e; box-shadow: 0 4px 14px rgba(15,118,110,0.18)" if is_gap else "1.5px solid #5eead4"
        st.markdown(
            f"<div style='background:linear-gradient(135deg,#f0fdfa 0%,#fef3c7 100%); border:{border_4}; "
            f"border-radius:12px; padding:14px 16px; margin-bottom:6px;'>"
            f"<div style='display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px;'>"
            f"<span style='font-size:1.08rem; font-weight:800; color:#0f766e;'>🚀 4. Gap and Go Strategy</span>"
            f"<span style='background:{'#0f766e' if is_gap else '#64748b'}; color:#fff; padding:2px 9px; border-radius:999px; font-size:0.72rem; font-weight:700;'>"
            f"{'ACTIVE' if is_gap else 'GAP · VOL'}</span></div>"
            f"<div style='margin-top:6px; font-size:0.83rem; color:#1e293b;'>"
            f"Spot strong <b>overnight gaps</b> on news, wait <b>5–15m</b> for the gap to hold, &amp; trade <b>volume continuation</b>."
            f"</div>"
            f"<div style='margin-top:8px; display:flex; gap:6px; flex-wrap:wrap; font-size:0.72rem;'>"
            f"<span style='background:#ccfbf1; color:#115e59; padding:2px 8px; border-radius:6px; font-weight:700;'>5–15m Gap Hold</span>"
            f"<span style='background:#fef08a; color:#854d0e; padding:2px 8px; border-radius:6px; font-weight:700;'>NSE Pre-Market News</span>"
            f"<span style='background:#fecaca; color:#7f1d1d; padding:2px 8px; border-radius:6px; font-weight:700;'>Gap-Fill Exit Alert</span>"
            f"</div></div>",
            unsafe_allow_html=True,
        )
        if st.button(
            "✅ Active: Gap and Go Strategy" if is_gap else "🚀 Open Gap and Go Strategy",
            key="it_pick_gap",
            type="primary" if is_gap else "secondary",
            use_container_width=True,
        ):
            st.session_state["it_strategy_selector"] = "4. Gap and Go Strategy"
            st.rerun()

    border_5 = "2.5px solid #4338ca; box-shadow: 0 4px 14px rgba(67,56,202,0.18)" if is_ema else "1.5px solid #a5b4fc"
    ec1, ec2 = st.columns([2.6, 1.0])
    with ec1:
        st.markdown(
            f"<div style='background:linear-gradient(135deg,#eef2ff 0%,#ecfeff 100%); border:{border_5}; "
            f"border-radius:12px; padding:12px 16px; margin-top:4px;'>"
            f"<div style='display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px;'>"
            f"<span style='font-size:1.08rem; font-weight:800; color:#3730a3;'>⚡ 5. 9/21 EMA Crossover — The Simplest Mechanical System</span>"
            f"<span style='background:{'#4338ca' if is_ema else '#64748b'}; color:#fff; padding:2px 9px; border-radius:999px; font-size:0.72rem; font-weight:700;'>"
            f"{'ACTIVE' if is_ema else '9/21 EMA · ADX>20'}</span></div>"
            f"<div style='margin-top:5px; font-size:0.83rem; color:#1e293b;'>"
            f"Mechanical 5m crossover: <b>9 EMA above/below 21 EMA</b> + candle close confirmation, <b>Swing SL</b>, <b>1.5:1 / Swing Target</b>, and mandatory <b>ADX &gt; 20</b> trend gate."
            f"</div></div>",
            unsafe_allow_html=True,
        )
    with ec2:
        st.write("")
        if st.button(
            "✅ Active: 9/21 EMA Crossover" if is_ema else "⚡ Open 9/21 EMA Crossover",
            key="it_pick_ema",
            type="primary" if is_ema else "secondary",
            use_container_width=True,
        ):
            st.session_state["it_strategy_selector"] = "5. 9/21 EMA Crossover"
            st.rerun()

    st.markdown("---")
    scanner = IntradayScanner(orb_minutes=15, rvol_threshold=1.5, max_risk_per_trade=2500.0)

    if active_strategy == "1. VWAP + Opening Range Breakout":
        _render_vwap_orb_strategy_section(scanner)
    elif active_strategy == "2. Momentum Trading":
        render_momentum_trading_section(
            raw_bundle_loader=_load_raw_intraday_bundle,
            raw_bundle_clearer=_load_raw_intraday_bundle.clear,
            bt_bars_loader=_load_backtest_bars_cached,
            bt_year_configs=_BT_YEAR_CONFIGS,
        )
    elif active_strategy == "3. Reversal Trading (Mean Reversion)":
        render_reversal_trading_section(
            raw_bundle_loader=_load_raw_intraday_bundle,
            raw_bundle_clearer=_load_raw_intraday_bundle.clear,
            bt_bars_loader=_load_backtest_bars_cached,
            bt_year_configs=_BT_YEAR_CONFIGS,
        )
    elif active_strategy == "4. Gap and Go Strategy":
        render_gap_and_go_section(
            raw_bundle_loader=_load_raw_intraday_bundle,
            raw_bundle_clearer=_load_raw_intraday_bundle.clear,
            bt_bars_loader=_load_backtest_bars_cached,
            bt_year_configs=_BT_YEAR_CONFIGS,
        )
    elif active_strategy == "5. 9/21 EMA Crossover":
        render_ema_crossover_section(
            raw_bundle_loader=_load_raw_intraday_bundle,
            raw_bundle_clearer=_load_raw_intraday_bundle.clear,
            bt_bars_loader=_load_backtest_bars_cached,
            bt_year_configs=_BT_YEAR_CONFIGS,
        )


if not os.environ.get("PYTEST_CURRENT_TEST"):
    render_intraday_trading_view()
