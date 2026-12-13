"""
BananaPatterns-Inspired Pattern Screens, Market Breadth, Sector Rotation (RRG),
Compare RS, Historical Backtesting, and Watchlist Dashboard View.
"""
from __future__ import annotations

import json
import math
import time
from datetime import datetime, timedelta
from typing import Any
from urllib.parse import quote

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import streamlit.components.v1 as components

from dashboard.paper_engine import format_inr, get_paper_engine
from dashboard.views.stock_news_links import render_stock_news_hub
from data.live_feed import get_live_daily_history_batch
from data.zerodha_client import DEFAULT_MOCK_PRICES
from strategies.equity.market_strength_engine import GetMarketStrengthEngine, load_nifty500_meta
from strategies.equity.pattern_scanner import (
    PATTERN_UNIVERSE_SECTORS,
    SECTOR_INDICES_MAP,
    MarketBreadthSnapshot,
    PatternPreset,
    PatternScanResult,
    PatternScanner,
    QuadrantState,
    SectorRotationPoint,
    SetupStage,
    load_pattern_nifty500_sectors,
)


PRESET_DESCRIPTIONS: dict[str, str] = {
    PatternPreset.VCP.value: "A tight, quiet coil under a ceiling — contracting volatility & drying volume.",
    PatternPreset.BLUE_SKY.value: "Basing at or near all-time highs — minimal trapped overhead supply.",
    PatternPreset.MULTI_YEAR.value: "Clearing a 52-week+ / multi-year consolidation base above the 200-DMA.",
    PatternPreset.IPO_BASE.value: "Young listing's first proper structural consolidation base.",
    "All Screens": "Full Nifty 500 NSE universe across all technical base presets.",
    "Combine Multiple Screens": "Combine multiple pattern presets (stock must satisfy every selected preset).",
}


def _generate_fallback_daily_history(symbol: str, days: int = 320) -> pd.DataFrame:
    """Deterministic GBM fallback if live Yahoo Finance history is unavailable."""
    base = DEFAULT_MOCK_PRICES.get(symbol, 1500.0)
    seed = abs(hash(symbol)) % 50000
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0006, 0.017, days)
    closes = base * np.exp(np.cumsum(rets))
    closes = closes * (base / closes[-1])
    dates = [datetime.now() - timedelta(days=days - i) for i in range(days)]
    opens = np.roll(closes, 1)
    opens[0] = closes[0] * 0.995
    highs = np.maximum(opens, closes) * (1.0 + rng.uniform(0.002, 0.015, days))
    lows = np.minimum(opens, closes) * (1.0 - rng.uniform(0.002, 0.015, days))
    vols = rng.integers(300_000, 3_500_000, days)
    return pd.DataFrame({
        "timestamp": dates,
        "open": np.round(opens, 2),
        "high": np.round(highs, 2),
        "low": np.round(lows, 2),
        "close": np.round(closes, 2),
        "volume": vols,
    })


@st.cache_resource(ttl=1800, show_spinner=False)
def _get_cached_pattern_bundle() -> dict[str, Any]:
    """Compute and cache the full Nifty 500 Banana Pattern bundle across sessions (30m TTL)."""
    scanner = PatternScanner(max_risk_per_trade=2500.0)
    return _load_pattern_bundle(scanner, force_refresh=False)


def _load_pattern_bundle(
    scanner: PatternScanner,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Fetch 2y daily NSE history for all Nifty 500 stocks, scan patterns, compute breadth & RRG."""
    sector_map = load_pattern_nifty500_sectors()
    universe_syms = list(sector_map.keys())
    sector_syms = list(SECTOR_INDICES_MAP.keys())

    # Reuse the cached/fast Nifty 500 2y universe fetcher
    idx_map, n500_map, is_live_n500 = GetMarketStrengthEngine.fetch_live_histories(
        force_refresh=force_refresh,
        period="2y",
    )
    sec_raw_map, is_live_sec = get_live_daily_history_batch(
        sector_syms,
        period="2y",
        force_refresh=force_refresh,
    )
    is_live = bool(is_live_n500 or is_live_sec)

    stock_history: dict[str, pd.DataFrame] = {}
    for sym in universe_syms:
        df = n500_map.get(sym)
        if df is not None and not df.empty:
            stock_history[sym] = df
        else:
            stock_history[sym] = _generate_fallback_daily_history(sym)

    bench_df = idx_map.get("Nifty 50")
    if bench_df is None or bench_df.empty:
        bench_df = _generate_fallback_daily_history("NIFTY 50")

    sector_history: dict[str, pd.DataFrame] = {}
    for s_sym in sector_syms:
        s_df = sec_raw_map.get(s_sym)
        if s_df is not None and not s_df.empty:
            sector_history[s_sym] = s_df

    results = scanner.scan_universe(stock_history, benchmark_df=bench_df, sector_map=sector_map)
    breadth = scanner.compute_market_breadth(results)
    hist_breadth = scanner.compute_historical_breadth(stock_history, lookback_days=120)
    rotation = scanner.compute_sector_rotation(sector_history, benchmark_df=bench_df)

    return {
        "results": results,
        "breadth": breadth,
        "hist_breadth": hist_breadth,
        "rotation": rotation,
        "stock_history": stock_history,
        "sector_history": sector_history,
        "bench_df": bench_df,
        "is_live": is_live,
        "loaded_at": time.time(),
    }


def _quadrant_badge_html(q: QuadrantState) -> str:
    """Return colored HTML badge for strength quadrant."""
    colors = {
        QuadrantState.POWERING_UP: ("#1b5e20", "#a5d6a7"),
        QuadrantState.COOLING_OFF: ("#e65100", "#ffcc80"),
        QuadrantState.BUILDING: ("#0d47a1", "#90caf9"),
        QuadrantState.LAGGING: ("#b71c1c", "#ef9a9a"),
    }
    bg, fg = colors.get(q, ("#424242", "#e0e0e0"))
    return (
        f"<span style='background:{bg}; color:{fg}; padding:2px 8px; "
        f"border-radius:10px; font-size:0.74rem; font-weight:600;'>{q.value}</span>"
    )


def _format_vol_compact(vol: int) -> str:
    """Format volume concisely (e.g. 1.42M, 428K)."""
    if vol >= 1_000_000:
        return f"{vol / 1_000_000:.2f}M"
    if vol >= 1_000:
        return f"{vol / 1_000:.0f}K"
    return str(vol)


def _ohlc_strip_html(r: PatternScanResult) -> str:
    """Render BananaPatterns-style clean light OHLC + Vol + Rel Vol + RS line."""
    chg_color = "#15803d" if r.change_1d_pct >= 0 else "#dc2626"
    try:
        dt_fmt = pd.Timestamp(r.last_bar_date).strftime("%a, %d/%m/%Y")
    except Exception:
        dt_fmt = r.last_bar_date
    return (
        f"<div style='font-size:0.78rem; color:#475569; margin:2px 0 4px 0; line-height:1.45;'>"
        f"<span style='color:#1e293b; font-weight:600;'>{dt_fmt}</span> &nbsp; "
        f"O <b>{r.last_open:,.2f}</b> &nbsp; H <b>{r.last_high:,.2f}</b> &nbsp; "
        f"L <b>{r.last_low:,.2f}</b> &nbsp; C <b style='color:{chg_color};'>{r.ltp:,.2f} ({r.change_1d_pct:+.2f}%)</b>"
        f"<br/>Vol <b style='color:#0f172a;'>{_format_vol_compact(r.last_volume)}</b> &nbsp; "
        f"Rel vol <b style='color:#0f172a;'>{r.last_rel_vol:.2f}×</b> &nbsp; "
        f"RS <b style='color:#0f172a;'>{int(round(r.rs_rating))}</b>"
        f"</div>"
    )


def _stats_grid_html(r: PatternScanResult) -> str:
    """Render compact 4-column pattern stats strip."""
    piv_color = "#15803d" if r.now_vs_pivot_pct >= 0 else "#b45309"
    atr_color = "#15803d" if r.atr_contraction_ratio <= 0.9 else "#334155"
    return (
        f"<div style='display:grid; grid-template-columns:repeat(4,1fr); gap:6px; margin:6px 0 8px 0;'>"
        f"<div style='background:#f8fafc; border:1px solid #e2e8f0; padding:4px 6px; border-radius:5px; text-align:center;'>"
        f"<div style='font-size:0.66rem; color:#64748b;'>RS RATING</div>"
        f"<div style='font-size:0.9rem; font-weight:700; color:#1d4ed8;'>{int(round(r.rs_rating))}/99</div></div>"
        f"<div style='background:#f8fafc; border:1px solid #e2e8f0; padding:4px 6px; border-radius:5px; text-align:center;'>"
        f"<div style='font-size:0.66rem; color:#64748b;'>VS PIVOT</div>"
        f"<div style='font-size:0.9rem; font-weight:700; color:{piv_color};'>{r.now_vs_pivot_pct:+.1f}%</div></div>"
        f"<div style='background:#f8fafc; border:1px solid #e2e8f0; padding:4px 6px; border-radius:5px; text-align:center;'>"
        f"<div style='font-size:0.66rem; color:#64748b;'>ATR RATIO</div>"
        f"<div style='font-size:0.9rem; font-weight:700; color:{atr_color};'>{r.atr_contraction_ratio:.2f}x</div></div>"
        f"<div style='background:#f8fafc; border:1px solid #e2e8f0; padding:4px 6px; border-radius:5px; text-align:center;'>"
        f"<div style='font-size:0.66rem; color:#64748b;'>BASE DEPTH</div>"
        f"<div style='font-size:0.9rem; font-weight:700; color:#0f172a;'>{r.base_depth_pct:.1f}%</div></div>"
        f"</div>"
    )


def _preset_short_label(presets: list[PatternPreset]) -> str:
    """Format compact BananaPatterns preset code (e.g., VCP+Sky, Sky+MYB)."""
    code_map = {
        PatternPreset.VCP: "VCP",
        PatternPreset.BLUE_SKY: "Sky",
        PatternPreset.MULTI_YEAR: "MYB",
        PatternPreset.IPO_BASE: "IPO",
    }
    codes = [code_map.get(p, p.value) for p in presets[:2]]
    return "+".join(codes) if codes else "VCP"


def _extract_prior_bases(
    sub: pd.DataFrame,
    r: PatternScanResult,
) -> tuple[list[dict[str, Any]], int | None]:
    """
    Identify up to 3 historical consolidation bases (B1, B2, B3...) preceding the active base,
    plus gain % from the earliest prior base pivot.
    """
    n = len(sub)
    if n < 35:
        return [], None

    ts = pd.to_datetime(sub["timestamp"]).reset_index(drop=True)
    highs = sub["high"].to_numpy(dtype=np.float64)
    lows = sub["low"].to_numpy(dtype=np.float64)
    closes = sub["close"].to_numpy(dtype=np.float64)

    active_start_dt = pd.to_datetime(r.base_start_date) if r.base_start_date else ts.iloc[max(0, n - 35)]
    matched_idx = ts[ts >= active_start_dt].index
    pre_end = int(matched_idx[0]) if len(matched_idx) > 0 else max(0, n - 35)
    pre_end = max(0, pre_end - 2)
    if pre_end < 18:
        return [], None

    # Segment pre_end history into non-overlapping swing pause bases
    bases: list[dict[str, Any]] = []
    # Split available pre-base history into up to 3 progressive consolidation zones
    zone_bounds: list[tuple[int, int]] = []
    cursor = 0
    while cursor + 12 < pre_end and len(zone_bounds) < 3:
        best_win: tuple[int, int] | None = None
        for w_start in range(cursor, max(cursor + 1, pre_end - 14), 3):
            w_end = min(pre_end, w_start + 18)
            if w_end - w_start < 10:
                continue
            hi = float(highs[w_start:w_end].max())
            lo = float(lows[w_start:w_end].min())
            depth = ((hi - lo) / max(1e-6, hi)) * 100.0
            # Look for pause followed by advance or steady base under ~26% depth
            after_hi = float(closes[w_end:min(n, w_end + 15)].max()) if w_end < n else float(closes[w_end - 1])
            if depth <= 28.0 and after_hi >= hi * 0.99:
                best_win = (w_start, w_end)
                break
        if best_win is None:
            break
        zone_bounds.append(best_win)
        cursor = best_win[1] + 5

    for idx_b, (b0, b1) in enumerate(zone_bounds, start=1):
        hi_b = float(highs[b0:b1].max())
        lo_b = float(lows[b0:b1].min())
        wks = max(1.0, round((b1 - b0) / 5.0, 1))
        depth_b = round(((hi_b - lo_b) / max(1e-6, hi_b)) * 100.0, 2)
        bo_dt = pd.Timestamp(ts.iloc[min(len(ts) - 1, b1)]).strftime("%d/%m/%Y")
        tag_prefix = "VCP+Sky · " if idx_b == 2 else ("Sky · " if idx_b == 3 else "")
        bases.append({
            "num": idx_b,
            "x0": ts.iloc[b0],
            "x1": ts.iloc[b1 - 1],
            "y0": lo_b,
            "y1": hi_b,
            "age_weeks": wks,
            "depth_pct": depth_b,
            "breakout_date": bo_dt,
            "label": f"{tag_prefix}B{idx_b} · {int(round(wks))}w",
        })

    gain_pct: int | None = None
    if bases:
        gain_pct = int(round(((r.ltp - bases[0]["y1"]) / max(1e-6, bases[0]["y1"])) * 100.0))
    return bases, gain_pct


def _card_footer_badges_html(r: PatternScanResult, earlier_gain: int | None, earliest_num: int = 1) -> str:
    """Render BananaPatterns-style bottom badge strip (squat, failed poke, Earlier bases, Quadrant)."""
    left_badges = ""
    if r.squat_flag:
        left_badges += (
            "<span style='border:1px solid #eab308; background:#fefce8; color:#854d0e; "
            "padding:1px 7px; border-radius:4px; font-size:0.72rem; font-weight:600; margin-right:5px;'>"
            "○ squat</span>"
        )
    if r.failed_poke_flag:
        left_badges += (
            "<span style='border:1px solid #f87171; background:#fef2f2; color:#b91c1c; "
            "padding:1px 7px; border-radius:4px; font-size:0.72rem; font-weight:600;'>"
            "● failed poke</span>"
        )
    if not left_badges:
        left_badges = (
            "<span style='border:1px solid #cbd5e1; background:#f8fafc; color:#475569; "
            "padding:1px 7px; border-radius:4px; font-size:0.72rem;'>Base tight</span>"
        )

    right_bits = ""
    if earlier_gain is not None:
        sign_col = "#15803d" if earlier_gain >= 0 else "#dc2626"
        right_bits += (
            f"<span style='border:1px solid #cbd5e1; background:#f8fafc; color:#334155; "
            f"padding:1px 7px; border-radius:4px; font-size:0.72rem; margin-right:5px;'>"
            f"Earlier bases · B{earliest_num} <b style='color:{sign_col};'>{earlier_gain:+d}%</b></span>"
        )

    q_styles = {
        QuadrantState.POWERING_UP: ("#dcfce7", "#166534"),
        QuadrantState.COOLING_OFF: ("#ffedd5", "#9a3412"),
        QuadrantState.BUILDING: ("#dbeafe", "#1e40af"),
        QuadrantState.LAGGING: ("#fee2e2", "#991b1b"),
    }
    q_bg, q_fg = q_styles.get(r.quadrant, ("#f1f5f9", "#334155"))
    right_bits += (
        f"<span style='background:{q_bg}; color:{q_fg}; padding:2px 8px; "
        f"border-radius:4px; font-size:0.72rem; font-weight:600;'>{r.quadrant.value}</span>"
    )
    return (
        f"<div style='display:flex; justify-content:space-between; align-items:center; "
        f"flex-wrap:wrap; gap:6px; margin:4px 0 8px 0;'>"
        f"<div>{left_badges}</div><div>{right_bits}</div></div>"
    )


def _chart_app_urls(symbol: str) -> dict[str, str]:
    """Build free external charting & NSE research hyperlinks for a symbol."""
    tv_sym = symbol.replace("&", "_").replace("-", "_")
    q_sym = quote(symbol)
    return {
        "tradingview": f"https://www.tradingview.com/chart/?symbol=NSE%3A{quote(tv_sym)}",
        "tradingview_embed_sym": f"NSE:{tv_sym}",
        "yahoo": f"https://finance.yahoo.com/chart/{quote(symbol)}.NS",
        "screener": f"https://www.screener.in/company/{q_sym}/",
        "nse": f"https://www.nseindia.com/get-quotes/equity?symbol={q_sym}",
    }


def _compute_technicals_snapshot(df: pd.DataFrame) -> dict[str, Any]:
    """Compute core technical indicators (RSI14, MACD, EMA21, SMA50, SMA200, BB, ATR14) for a symbol."""
    c = df["close"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)

    # RSI(14) Wilder-style EMA
    delta = c.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, min_periods=5, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, min_periods=5, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    rsi_series = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)
    rsi_val = round(float(rsi_series.iloc[-1]), 1)

    # MACD(12, 26, 9)
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    macd_sig = macd_line.ewm(span=9, adjust=False).mean()
    macd_val = round(float(macd_line.iloc[-1]), 2)
    macd_hist = round(float(macd_line.iloc[-1] - macd_sig.iloc[-1]), 2)

    ema21 = round(float(c.ewm(span=21, adjust=False).mean().iloc[-1]), 2)
    sma50 = round(float(c.rolling(50, min_periods=1).mean().iloc[-1]), 2)
    sma200 = round(float(c.rolling(200, min_periods=1).mean().iloc[-1]), 2)

    bb_mid = c.rolling(20, min_periods=5).mean()
    bb_std = c.rolling(20, min_periods=5).std().fillna(0.0)
    bb_up = round(float((bb_mid + 2.0 * bb_std).iloc[-1]), 2)
    bb_lo = round(float((bb_mid - 2.0 * bb_std).iloc[-1]), 2)

    prev_c = c.shift(1).bfill()
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr14 = round(float(tr.rolling(14, min_periods=3).mean().iloc[-1]), 2)

    rsi_label = "Overbought" if rsi_val >= 70 else ("Oversold" if rsi_val <= 30 else ("Bullish" if rsi_val >= 55 else "Neutral"))
    return {
        "rsi_series": rsi_series,
        "rsi": rsi_val,
        "rsi_label": rsi_label,
        "macd": macd_val,
        "macd_hist": macd_hist,
        "ema21": ema21,
        "sma50": sma50,
        "sma200": sma200,
        "bb_upper": bb_up,
        "bb_lower": bb_lo,
        "atr14": atr14,
    }


def _build_banana_chart(
    df: pd.DataFrame,
    r: PatternScanResult,
    lookback: int = 155,
    height: int = 275,
    show_bases: bool = True,
    show_ma50: bool = True,
    show_ma200: bool = True,
    show_ema21: bool = False,
    show_bb: bool = False,
    show_rsi_panel: bool = False,
    show_rs_line: bool = False,
    bench_df: pd.DataFrame | None = None,
    popup_style: bool = False,
) -> tuple[go.Figure, int | None, int, list[dict[str, Any]]]:
    """
    Build BananaPatterns-style clean light chart:
    - Historical shaded bases (B1, B2, B3...) + active dashed green base box (B_n)
    - Green 'pivot ₹...' pill + horizontal dashed green pivot line
    - Candlesticks + 50 MA (dashed blue), 200 MA (dashed orange), 21 EMA (pink), BB(20,2), RS line, & optional RSI(14) panel
    - Overlaid bottom volume bars with HVY / HVQ spike labels
    - Squat (○ amber) and Failed Poke (● crimson) markers near pivot
    """
    sub = df.tail(lookback).copy().reset_index(drop=True)
    ts = pd.to_datetime(sub["timestamp"])
    prior_bases, earlier_gain = _extract_prior_bases(sub, r)
    active_base_num = len(prior_bases) + 1

    fig = go.Figure()

    # Bollinger Bands (20, 2) shaded envelope
    closes_full = df["close"].astype(float)
    n_sub = len(sub)
    if show_bb:
        bb_mid_s = closes_full.rolling(20, min_periods=5).mean()
        bb_std_s = closes_full.rolling(20, min_periods=5).std().fillna(0.0)
        bb_u = (bb_mid_s + 2.0 * bb_std_s).tail(n_sub).to_numpy(dtype=np.float64)
        bb_l = (bb_mid_s - 2.0 * bb_std_s).tail(n_sub).to_numpy(dtype=np.float64)
        fig.add_trace(
            go.Scatter(
                x=ts, y=bb_u, mode="lines",
                line=dict(color="rgba(14, 165, 233, 0.55)", width=1, dash="dot"),
                name="BB Upper", showlegend=popup_style,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=ts, y=bb_l, mode="lines",
                line=dict(color="rgba(14, 165, 233, 0.55)", width=1, dash="dot"),
                fill="tonexty", fillcolor="rgba(14, 165, 233, 0.06)",
                name="BB Lower", showlegend=popup_style,
            )
        )

    # Candlesticks
    fig.add_trace(
        go.Candlestick(
            x=ts,
            open=sub["open"],
            high=sub["high"],
            low=sub["low"],
            close=sub["close"],
            increasing=dict(line=dict(color="#15803d", width=1), fillcolor="#16a34a"),
            decreasing=dict(line=dict(color="#b91c1c", width=1), fillcolor="#dc2626"),
            name="Price",
            showlegend=False,
        )
    )

    if show_ma50:
        sma50_vals = closes_full.rolling(50, min_periods=1).mean().tail(n_sub).to_numpy(dtype=np.float64)
        fig.add_trace(
            go.Scatter(
                x=ts, y=sma50_vals, mode="lines",
                line=dict(color="#2563eb", width=1.35, dash="dash"),
                name="50 MA", showlegend=popup_style,
            )
        )
        if popup_style and len(sma50_vals) > 0:
            fig.add_annotation(
                xref="paper", yref="y", x=1.005, y=float(sma50_vals[-1]),
                xanchor="left", yanchor="middle", text="<b>MA50</b>",
                bgcolor="#2563eb", font=dict(color="#ffffff", size=9),
                borderpad=2, showarrow=False,
            )

    if show_ma200:
        sma200_vals = closes_full.rolling(200, min_periods=1).mean().tail(n_sub).to_numpy(dtype=np.float64)
        fig.add_trace(
            go.Scatter(
                x=ts, y=sma200_vals, mode="lines",
                line=dict(color="#ea580c", width=1.35, dash="dash"),
                name="200 MA", showlegend=popup_style,
            )
        )
        if popup_style and len(sma200_vals) > 0:
            fig.add_annotation(
                xref="paper", yref="y", x=1.005, y=float(sma200_vals[-1]),
                xanchor="left", yanchor="middle", text="<b>MA200</b>",
                bgcolor="#ea580c", font=dict(color="#ffffff", size=9),
                borderpad=2, showarrow=False,
            )

    if show_ema21:
        ema21_vals = closes_full.ewm(span=21, adjust=False).mean().tail(n_sub).to_numpy(dtype=np.float64)
        fig.add_trace(
            go.Scatter(
                x=ts, y=ema21_vals, mode="lines",
                line=dict(color="#db2777", width=1.2, dash="dot"),
                name="21 EMA", showlegend=popup_style,
            )
        )

    if show_rs_line and bench_df is not None and not bench_df.empty:
        s_idx = sub.assign(_dt=ts).set_index("_dt")["close"]
        b_idx = bench_df.assign(_dt=pd.to_datetime(bench_df["timestamp"])).set_index("_dt")["close"]
        aligned = pd.concat([s_idx.rename("s"), b_idx.rename("b")], axis=1).dropna()
        if not aligned.empty and float(aligned["b"].iloc[0]) > 0:
            rs_norm = (aligned["s"] / aligned["b"]) / max(1e-9, float(aligned["s"].iloc[0] / aligned["b"].iloc[0]))
            # Scale RS line unobtrusively within lower-mid price band so trends align cleanly
            p_lo, p_hi = float(sub["low"].min()), float(sub["high"].max())
            rs_min, rs_max = float(rs_norm.min()), float(rs_norm.max())
            span_rs = max(1e-6, rs_max - rs_min)
            rs_scaled = p_lo + ((rs_norm - rs_min) / span_rs) * max(1.0, (p_hi - p_lo) * 0.85)
            fig.add_trace(
                go.Scatter(
                    x=aligned.index, y=rs_scaled.values, mode="lines",
                    line=dict(color="#7c3aed", width=1.3),
                    name="RS vs Nifty", showlegend=popup_style,
                )
            )

    # Earlier shaded historical bases (B1, B2, B3...) + Active dashed green box
    if show_bases:
        for pb in prior_bases:
            fig.add_shape(
                type="rect",
                x0=pb["x0"], x1=pb["x1"],
                y0=pb["y0"], y1=pb["y1"],
                fillcolor="rgba(148, 163, 184, 0.14)",
                line=dict(color="rgba(148, 163, 184, 0.35)", width=1),
            )
            fig.add_annotation(
                x=pb["x0"] + (pb["x1"] - pb["x0"]) / 2,
                y=pb["y1"],
                text=pb["label"],
                showarrow=False,
                yshift=10,
                font=dict(size=9.5, color="#334155"),
            )

        if r.base_start_date and r.base_end_date and r.base_low > 0:
            x0 = max(pd.to_datetime(r.base_start_date), ts.iloc[0])
            x1 = max(pd.to_datetime(r.base_end_date), x0)
            if ts.iloc[-1] > x1:
                x1 = ts.iloc[-1]
            if x1 > x0:
                fig.add_shape(
                    type="rect",
                    x0=x0, x1=x1,
                    y0=r.base_low, y1=r.pivot_price,
                    fillcolor="rgba(22, 163, 74, 0.06)",
                    line=dict(color="#15803d", width=1.2, dash="dot"),
                )
                preset_code = _preset_short_label(r.preset_matches)
                fig.add_annotation(
                    x=x0,
                    y=r.pivot_price,
                    xanchor="left",
                    yanchor="bottom",
                    yshift=3,
                    text=f"<span style='color:#15803d;'>●</span> <b>{preset_code} · B{active_base_num} · {r.base_age_weeks}w</b>",
                    showarrow=False,
                    font=dict(size=10, color="#1e293b"),
                )

    # Pivot horizontal dashed green line + green 'pivot ₹...' badge
    fig.add_hline(y=r.pivot_price, line_dash="dot", line_color="#15803d", line_width=1.2)
    if popup_style:
        fig.add_annotation(
            xref="paper", yref="y", x=1.005, y=r.pivot_price,
            xanchor="left", yanchor="middle",
            text=f"<b>pivot ₹{r.pivot_price:,.1f}</b>",
            bgcolor="#15803d", font=dict(color="#ffffff", size=9.5),
            borderpad=3, showarrow=False,
        )
        fig.add_annotation(
            xref="paper", yref="y", x=1.005, y=r.ltp,
            xanchor="left", yanchor="middle",
            text=f"<b>{r.ltp:,.2f}</b>",
            bgcolor="#0d9488" if r.change_1d_pct >= 0 else "#dc2626",
            font=dict(color="#ffffff", size=9.5),
            borderpad=2, showarrow=False,
        )
    else:
        fig.add_annotation(
            xref="paper", yref="y",
            x=0.005, y=r.pivot_price,
            xanchor="left", yanchor="bottom",
            yshift=3,
            text=f"<b>pivot ₹{r.pivot_price:,.1f}</b>",
            bgcolor="#15803d",
            font=dict(color="#ffffff", size=9.5),
            borderpad=3,
            showarrow=False,
        )

    # Candle markers for Squat (○ amber) & Failed Poke (● crimson) near pivot
    if r.pivot_price > 0 and len(sub) >= 5:
        h_arr = sub["high"].to_numpy(dtype=np.float64)
        c_arr = sub["close"].to_numpy(dtype=np.float64)
        squat_x, squat_y = [], []
        fail_x, fail_y = [], []
        start_chk = max(1, len(sub) - 45)
        for k in range(start_chk, len(sub)):
            if h_arr[k] > r.pivot_price * 0.997 and c_arr[k] <= r.pivot_price:
                squat_x.append(ts.iloc[k])
                squat_y.append(h_arr[k] * 1.018)
            elif k > start_chk and c_arr[k - 1] > r.pivot_price * 0.985 and c_arr[k] < c_arr[k - 1] * 0.985 and c_arr[k] < r.pivot_price:
                fail_x.append(ts.iloc[k])
                fail_y.append(h_arr[k] * 1.018)
        if squat_x:
            fig.add_trace(
                go.Scatter(
                    x=squat_x[-4:], y=squat_y[-4:], mode="markers",
                    marker=dict(symbol="circle-open", size=7, color="#d97706", line=dict(width=1.8)),
                    name="Squat", showlegend=False, hoverinfo="skip",
                )
            )
        if fail_x:
            fig.add_trace(
                go.Scatter(
                    x=fail_x[-4:], y=fail_y[-4:], mode="markers",
                    marker=dict(symbol="circle", size=6, color="#dc2626"),
                    name="Failed poke", showlegend=False, hoverinfo="skip",
                )
            )

    # Bottom-overlaid Volume bars + HVY / HVQ tags
    vols = sub["volume"].to_numpy(dtype=np.float64)
    opens = sub["open"].to_numpy(dtype=np.float64)
    closes = sub["close"].to_numpy(dtype=np.float64)
    max_v = float(vols.max()) if len(vols) > 0 and float(vols.max()) > 0 else 1.0
    v_cols = [
        "rgba(22, 163, 74, 0.42)" if c >= o else "rgba(220, 38, 38, 0.36)"
        for o, c in zip(opens, closes)
    ]
    fig.add_trace(
        go.Bar(
            x=ts, y=vols,
            yaxis="y2",
            marker=dict(color=v_cols),
            name="Volume",
            showlegend=False,
        )
    )

    med_v = pd.Series(vols).rolling(20, min_periods=5).median().bfill().to_numpy(dtype=np.float64)
    spike_candidates = [
        (idx_v, float(vols[idx_v]))
        for idx_v in range(len(vols))
        if med_v[idx_v] > 0 and vols[idx_v] >= med_v[idx_v] * 1.8
    ]
    # Keep top 3 spaced volume spikes for crisp HVY / HVQ callouts
    chosen_spikes: list[tuple[int, float]] = []
    for idx_s, val_s in sorted(spike_candidates, key=lambda t: t[1], reverse=True):
        if all(abs(idx_s - c_idx) >= 7 for c_idx, _ in chosen_spikes):
            chosen_spikes.append((idx_s, val_s))
        if len(chosen_spikes) == 3:
            break
    if chosen_spikes:
        max_spike_idx = max(chosen_spikes, key=lambda t: t[1])[0]
        for idx_s, val_s in chosen_spikes:
            lbl = "HVQ" if idx_s == max_spike_idx else "HVY"
            fig.add_annotation(
                x=ts.iloc[idx_s], y=val_s,
                xref="x", yref="y2",
                text=f"<b>{lbl}</b>",
                showarrow=False,
                yshift=8,
                font=dict(size=8.5, color="#334155"),
            )

    p_min = float(sub["low"].min())
    p_max = max(float(sub["high"].max()), r.pivot_price)
    pad = max(1e-2, (p_max - p_min) * 0.14)

    y_domain = [0.25, 1.0] if show_rsi_panel else [0.0, 1.0]
    margin_r = 74 if popup_style else 42

    layout_kwargs: dict[str, Any] = dict(
        height=height + (70 if show_rsi_panel else 0),
        margin=dict(l=8, r=margin_r, t=18, b=22),
        template="plotly_white",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        xaxis_rangeslider_visible=False,
        xaxis=dict(
            showgrid=True, gridcolor="#f1f5f9",
            tickformat="%d/%m/%y", tickfont=dict(size=9.5, color="#64748b"),
        ),
        yaxis=dict(
            side="right",
            domain=y_domain,
            range=[p_min - pad * 1.8, p_max + pad],
            showgrid=True, gridcolor="#f1f5f9",
            tickfont=dict(size=9.5, color="#64748b"),
        ),
        yaxis2=dict(
            overlaying="y",
            side="left",
            range=[0, max_v * 4.6],
            showgrid=False,
            showticklabels=False,
            zeroline=False,
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
    )

    if show_rsi_panel:
        tech_snap = _compute_technicals_snapshot(df)
        rsi_tail = tech_snap["rsi_series"].tail(n_sub).to_numpy(dtype=np.float64)
        fig.add_trace(
            go.Scatter(
                x=ts, y=rsi_tail, mode="lines", yaxis="y3",
                line=dict(color="#7c3aed", width=1.4),
                name=f"RSI(14) {tech_snap['rsi']:.1f}",
                showlegend=popup_style,
            )
        )
        # 70 / 30 guide bands inside RSI panel
        fig.add_trace(
            go.Scatter(
                x=[ts.iloc[0], ts.iloc[-1]], y=[70.0, 70.0], mode="lines", yaxis="y3",
                line=dict(color="rgba(220,38,38,0.45)", width=1, dash="dot"),
                showlegend=False, hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[ts.iloc[0], ts.iloc[-1]], y=[30.0, 30.0], mode="lines", yaxis="y3",
                line=dict(color="rgba(22,163,74,0.45)", width=1, dash="dot"),
                showlegend=False, hoverinfo="skip",
            )
        )
        layout_kwargs["yaxis3"] = dict(
            side="right",
            domain=[0.0, 0.19],
            range=[5, 95],
            tickvals=[30, 50, 70],
            showgrid=True,
            gridcolor="#f1f5f9",
            tickfont=dict(size=8.5, color="#64748b"),
            title=dict(text="RSI", font=dict(size=9, color="#7c3aed")),
        )

    fig.update_layout(**layout_kwargs)
    return fig, earlier_gain, active_base_num, prior_bases


def _render_card_chart(
    df: pd.DataFrame,
    r: PatternScanResult,
    show_technicals: bool = True,
) -> tuple[go.Figure, int | None, int]:
    """Render BananaPatterns card chart with optional 50/200-MA technical overlays."""
    fig, earlier_gain, active_base_num, _ = _build_banana_chart(
        df,
        r,
        lookback=155,
        height=275,
        show_bases=True,
        show_ma50=show_technicals,
        show_ma200=show_technicals,
        popup_style=False,
    )
    return fig, earlier_gain, active_base_num


def _render_deep_chart(df: pd.DataFrame, res: PatternScanResult) -> go.Figure:
    """Render full 180-day BananaPatterns chart with 50/200 SMA, multi-bases, pivot pill, and HVY/HVQ."""
    fig, _, _, _ = _build_banana_chart(
        df,
        res,
        lookback=180,
        height=440,
        show_bases=True,
        show_ma50=True,
        show_ma200=True,
        show_rsi_panel=True,
        popup_style=True,
    )
    fig.update_layout(
        title=dict(
            text=f"{res.symbol} Daily Structure & Technicals — {res.primary_preset.value} ({res.stage.value})",
            font=dict(size=14, color="#0f172a"),
        ),
        margin=dict(l=12, r=76, t=44, b=28),
    )
    return fig


def _clear_bp_popup() -> None:
    """Reset active Banana Pattern popup symbol on modal dismiss."""
    st.session_state["bp_popup_symbol"] = None


def _render_lightweight_original_chart(df: pd.DataFrame, r: PatternScanResult, height: int = 470) -> None:
    """
    Render TradingView Lightweight Charts (official open-source canvas library)
    fed with live 2Y NSE OHLCV + 50 MA + 200 MA + 21 EMA + Pivot line.
    Works for all 501 NSE Nifty 500 stocks without TradingView embed restrictions.
    """
    work = df.copy()
    work["_dt"] = pd.to_datetime(work["timestamp"]).dt.strftime("%Y-%m-%d")
    work = work.drop_duplicates(subset=["_dt"], keep="last").sort_values("_dt").reset_index(drop=True)

    c_s = work["close"].astype(float)
    sma50_s = c_s.rolling(50, min_periods=1).mean()
    sma200_s = c_s.rolling(200, min_periods=1).mean()
    ema21_s = c_s.ewm(span=21, adjust=False).mean()

    candles = []
    vols = []
    ma50_pts = []
    ma200_pts = []
    ema21_pts = []
    for idx_i, row in work.iterrows():
        t_str = str(row["_dt"])
        o = float(row["open"])
        h = float(row["high"])
        l = float(row["low"])
        c = float(row["close"])
        v = float(row["volume"])
        candles.append({"time": t_str, "open": round(o, 2), "high": round(h, 2), "low": round(l, 2), "close": round(c, 2)})
        vols.append({"time": t_str, "value": v, "color": "rgba(22,163,74,0.45)" if c >= o else "rgba(220,38,38,0.40)"})
        ma50_pts.append({"time": t_str, "value": round(float(sma50_s.iloc[idx_i]), 2)})
        ma200_pts.append({"time": t_str, "value": round(float(sma200_s.iloc[idx_i]), 2)})
        ema21_pts.append({"time": t_str, "value": round(float(ema21_s.iloc[idx_i]), 2)})

    html_code = f"""
    <div style="position:relative; width:100%; height:{height}px; border:1px solid #e2e8f0; border-radius:8px; overflow:hidden; background:#ffffff;">
      <div id="lw_legend" style="position:absolute; top:8px; left:12px; z-index:10; font-family:system-ui,sans-serif; font-size:12px; color:#0f172a; background:rgba(255,255,255,0.88); padding:3px 8px; border-radius:4px; pointer-events:none;">
        <b>{r.symbol} · 1D (NSE)</b> &nbsp; Move cursor over candles for OHLCV &nbsp;|&nbsp; <span style="color:#2563eb;">50 MA</span> · <span style="color:#ea580c;">200 MA</span> · <span style="color:#db2777;">21 EMA</span> · <span style="color:#15803d;">Pivot ₹{r.pivot_price:,.2f}</span>
      </div>
      <div id="lw_chart_box" style="width:100%; height:{height}px;"></div>
    </div>
    <script src="https://unpkg.com/lightweight-charts@4.2.1/dist/lightweight-charts.standalone.production.js"></script>
    <script>
      (function() {{
        const box = document.getElementById("lw_chart_box");
        const legend = document.getElementById("lw_legend");
        if (typeof LightweightCharts === "undefined") {{
          box.innerHTML = "<div style='padding:30px; text-align:center; color:#475569; font-family:sans-serif;'>Unable to load chart script. Click <b>TradingView</b> or <b>Yahoo Chart</b> button above to view full screen.</div>";
          return;
        }}
        const chart = LightweightCharts.createChart(box, {{
          width: box.clientWidth || 1100,
          height: {height},
          layout: {{ background: {{ color: "#ffffff" }}, textColor: "#334155" }},
          grid: {{ vertLines: {{ color: "#f1f5f9" }}, horzLines: {{ color: "#f1f5f9" }} }},
          crosshair: {{ mode: LightweightCharts.CrosshairMode.Normal }},
          rightPriceScale: {{ borderColor: "#cbd5e1" }},
          timeScale: {{ borderColor: "#cbd5e1", timeVisible: true }},
        }});
        const candleSeries = chart.addCandlestickSeries({{
          upColor: "#16a34a", downColor: "#dc2626", borderVisible: false,
          wickUpColor: "#15803d", wickDownColor: "#b91c1c"
        }});
        const candleData = {json.dumps(candles)};
        candleSeries.setData(candleData);
        candleSeries.createPriceLine({{
          price: {float(r.pivot_price)},
          color: "#15803d",
          lineWidth: 1,
          lineStyle: LightweightCharts.LineStyle.Dashed,
          axisLabelVisible: true,
          title: "pivot ₹{r.pivot_price:,.1f}"
        }});

        const volSeries = chart.addHistogramSeries({{
          priceFormat: {{ type: "volume" }},
          priceScaleId: "vol"
        }});
        chart.priceScale("vol").applyOptions({{ scaleMargins: {{ top: 0.80, bottom: 0.0 }} }});
        volSeries.setData({json.dumps(vols)});

        const s50 = chart.addLineSeries({{ color: "#2563eb", lineWidth: 1.5, priceLineVisible: false }});
        s50.setData({json.dumps(ma50_pts)});
        const s200 = chart.addLineSeries({{ color: "#ea580c", lineWidth: 1.5, priceLineVisible: false }});
        s200.setData({json.dumps(ma200_pts)});
        const e21 = chart.addLineSeries({{ color: "#db2777", lineWidth: 1.2, lineStyle: LightweightCharts.LineStyle.Dotted, priceLineVisible: false }});
        e21.setData({json.dumps(ema21_pts)});

        if (candleData.length > 130) {{
          chart.timeScale().setVisibleLogicalRange({{ from: candleData.length - 135, to: candleData.length + 3 }});
        }} else {{
          chart.timeScale().fitContent();
        }}

        chart.subscribeCrosshairMove(param => {{
          if (!param || !param.time) return;
          const bar = param.seriesData.get(candleSeries);
          const vbar = param.seriesData.get(volSeries);
          if (bar) {{
            const chg = ((bar.close - bar.open) / Math.max(1e-6, bar.open) * 100).toFixed(2);
            const col = bar.close >= bar.open ? "#15803d" : "#dc2626";
            const volStr = vbar ? (" Vol " + Math.round(vbar.value).toLocaleString()) : "";
            legend.innerHTML = "<b>{r.symbol}</b> (" + param.time + ") &nbsp; O <b>" + bar.open + "</b> H <b>" + bar.high + "</b> L <b>" + bar.low + "</b> C <b style='color:" + col + ";'>" + bar.close + " (" + (chg >= 0 ? "+" : "") + chg + "%)</b>" + volStr + " &nbsp;|&nbsp; <span style='color:#2563eb;'>50MA</span> · <span style='color:#ea580c;'>200MA</span> · <span style='color:#db2777;'>21EMA</span>";
          }}
        }});

        new ResizeObserver(() => {{
          chart.applyOptions({{ width: box.clientWidth }});
        }}).observe(box);
      }})();
    </script>
    """
    components.html(html_code, height=height + 10)


@st.dialog("🍌 Banana Pattern — Stock Chart & Technical Analytics", width="large", on_dismiss=_clear_bp_popup)
def _show_banana_popup_dialog(
    r: PatternScanResult,
    comp_name: str,
    df: pd.DataFrame,
    bench_df: pd.DataFrame,
    all_results: list[PatternScanResult],
    stock_history: dict[str, pd.DataFrame],
    scanner: PatternScanner,
    n500_meta: dict[str, tuple[str, str]],
) -> None:
    """
    BananaPatterns-style full stock modal popup:
    - Company header, NSE badge, sector pill, Watchlist, LTP & Propose Trade
    - Direct free-app links (TradingView, Yahoo Finance, Screener.in, NSE India)
    - Switch between 'Pattern Chart + Technicals' and 'Original Live Chart (TradingView)'
    - Technical indicators strip (RSI14, MACD, EMA21, SMA50, SMA200, BB, ATR14) & toggles
    - Base characteristics matrix, Stock measures, Sector Peers, & Stock backtest
    """
    urls = _chart_app_urls(r.symbol)
    tech = _compute_technicals_snapshot(df)

    hdr_l, hdr_r = st.columns([2.6, 1.4])
    chg_col = "#15803d" if r.change_1d_pct >= 0 else "#dc2626"
    with hdr_l:
        st.markdown(
            f"<div style='display:flex; align-items:center; gap:8px; flex-wrap:wrap;'>"
            f"<span style='font-size:1.35rem; font-weight:800; color:#0f172a;'>{comp_name}</span>"
            f"<span style='color:#64748b; font-size:0.9rem; font-weight:600;'>{r.symbol}</span>"
            f"<span style='background:#15803d; color:#fff; padding:1px 6px; border-radius:4px; font-size:0.7rem; font-weight:700;'>NSE</span>"
            f"</div>"
            f"<div style='margin-top:3px; font-size:0.82rem; color:#15803d;'>"
            f"<u>{r.sector}</u> &nbsp;·&nbsp; <b style='color:#0f172a;'>₹{r.ltp:,.2f}</b> "
            f"<span style='color:{chg_col}; font-weight:700;'>({r.change_1d_pct:+.2f}%)</span> "
            f"<span style='color:#64748b;'>· as of {r.last_bar_date}</span>"
            f"</div>",
            unsafe_allow_html=True,
        )
    with hdr_r:
        act1, act2 = st.columns(2)
        with act1:
            is_watched = r.symbol in st.session_state["pattern_watchlist"]
            if st.button("★ Watched" if is_watched else "☆ Watch", key=f"dlg_wl_{r.symbol}", use_container_width=True):
                if is_watched:
                    st.session_state["pattern_watchlist"].discard(r.symbol)
                else:
                    st.session_state["pattern_watchlist"].add(r.symbol)
                st.rerun(scope="fragment")
        with act2:
            if st.button("🚀 Propose", key=f"dlg_prop_{r.symbol}", type="primary", use_container_width=True):
                _push_proposal_to_gate(scanner, r)

    # Chart Engine Switcher + Direct Free App Links
    eng_c, l1, l2, l3, l4 = st.columns([2.2, 0.9, 0.9, 0.9, 0.8])
    with eng_c:
        chart_engine = st.radio(
            "Chart Mode",
            options=["🍌 Pattern + Technicals", "📈 Original Chart (Interactive)"],
            horizontal=True,
            label_visibility="collapsed",
            key=f"dlg_chart_eng_{r.symbol}",
        )
    with l1:
        st.link_button("📈 TradingView", urls["tradingview"], use_container_width=True)
    with l2:
        st.link_button("📊 Yahoo Chart", urls["yahoo"], use_container_width=True)
    with l3:
        st.link_button("📋 Screener", urls["screener"], use_container_width=True)
    with l4:
        st.link_button("🏛️ NSE", urls["nse"], use_container_width=True)

    # Technical Summary Strip
    macd_col = "#15803d" if tech["macd_hist"] >= 0 else "#dc2626"
    rsi_col = "#dc2626" if tech["rsi"] >= 70 else ("#15803d" if tech["rsi"] >= 55 else "#475569")
    st.markdown(
        f"<div style='background:#f8fafc; border:1px solid #e2e8f0; border-radius:6px; padding:5px 10px; "
        f"margin:4px 0 6px 0; font-size:0.78rem; color:#334155; display:flex; flex-wrap:wrap; gap:12px;'>"
        f"<span>RSI(14): <b style='color:{rsi_col};'>{tech['rsi']:.1f} ({tech['rsi_label']})</b></span>"
        f"<span>MACD: <b style='color:{macd_col};'>{tech['macd']:+.2f}</b></span>"
        f"<span>EMA21: <b>₹{tech['ema21']:,.1f}</b></span>"
        f"<span>SMA50: <b>₹{tech['sma50']:,.1f}</b></span>"
        f"<span>SMA200: <b>₹{tech['sma200']:,.1f}</b></span>"
        f"<span>BB(20,2): <b>₹{tech['bb_lower']:,.0f}–₹{tech['bb_upper']:,.0f}</b></span>"
        f"<span>ATR(14): <b>₹{tech['atr14']:,.1f}</b></span>"
        f"</div>",
        unsafe_allow_html=True,
    )

    if chart_engine == "📈 Original Chart (Interactive)":
        st.caption(f"Interactive TradingView-style zoomable canvas for **NSE:{r.symbol}** (or click **📈 TradingView** / **📊 Yahoo Chart** above to open in full browser app).")
        _render_lightweight_original_chart(df, r, height=470)
        # Keep prior_bases & active_base_num available for tabs below
        _, earlier_gain, active_base_num, prior_bases = _build_banana_chart(
            df, r, lookback=130, height=200, show_bases=True, popup_style=True
        )
    else:
        # Timeframe strip & Bases toggle
        tf_col, base_col = st.columns([3.5, 1.0])
        tf_map = {"1M": 22, "3M": 63, "6M": 130, "12M": 252, "18M": 378, "2Y": 504, "Max": len(df)}
        with tf_col:
            tf_pick = st.radio(
                "Timeframe",
                options=list(tf_map.keys()),
                index=2,
                horizontal=True,
                label_visibility="collapsed",
                key=f"dlg_tf_{r.symbol}",
            )
        with base_col:
            show_bases = st.toggle("Bases", value=True, key=f"dlg_bases_{r.symbol}")

        ma50_key = f"dlg_ma50_{r.symbol}"
        ma200_key = f"dlg_ma200_{r.symbol}"
        ema21_key = f"dlg_ema21_{r.symbol}"
        bb_key = f"dlg_bb_{r.symbol}"
        rsi_key = f"dlg_rsi_{r.symbol}"
        rs_key = f"dlg_rs_{r.symbol}"
        st.session_state.setdefault(ma50_key, True)
        st.session_state.setdefault(ma200_key, True)
        st.session_state.setdefault(ema21_key, False)
        st.session_state.setdefault(bb_key, False)
        st.session_state.setdefault(rsi_key, True)
        st.session_state.setdefault(rs_key, False)

        st.markdown(_ohlc_strip_html(r), unsafe_allow_html=True)

        lookback_bars = tf_map.get(tf_pick, 130)
        pop_fig, earlier_gain, active_base_num, prior_bases = _build_banana_chart(
            df,
            r,
            lookback=lookback_bars,
            height=385,
            show_bases=show_bases,
            show_ma50=bool(st.session_state[ma50_key]),
            show_ma200=bool(st.session_state[ma200_key]),
            show_ema21=bool(st.session_state[ema21_key]),
            show_bb=bool(st.session_state[bb_key]),
            show_rsi_panel=bool(st.session_state[rsi_key]),
            show_rs_line=bool(st.session_state[rs_key]),
            bench_df=bench_df,
            popup_style=True,
        )
        st.plotly_chart(pop_fig, use_container_width=True, key=f"dlg_plt_{r.symbol}_{tf_pick}")

        c_t1, c_t2, c_t3, c_t4, c_t5, c_t6 = st.columns(6)
        c_t1.checkbox("50 · MA", key=ma50_key)
        c_t2.checkbox("200 · MA", key=ma200_key)
        c_t3.checkbox("21 · EMA", key=ema21_key)
        c_t4.checkbox("BB (20,2)", key=bb_key)
        c_t5.checkbox("RSI (14)", key=rsi_key)
        c_t6.checkbox("RS rating", key=rs_key)

    st.markdown(_card_footer_badges_html(r, earlier_gain), unsafe_allow_html=True)

    # Bottom Modal Tabs: Base characteristics | Stock measures | Peers | Stock backtest | News Links
    dt_bases, dt_measures, dt_peers, dt_bt, dt_news = st.tabs([
        "Base characteristics",
        "Stock measures",
        "Peers",
        "Stock backtest",
        "📰 News Links",
    ])

    with dt_bases:
        st.caption("Live and forming bases, and breakouts across the displayed chart window")
        all_base_entries = list(prior_bases) + [{
            "num": active_base_num,
            "y1": r.pivot_price,
            "y0": r.base_low,
            "age_weeks": float(r.base_age_weeks),
            "depth_pct": r.base_depth_pct,
            "breakout_date": r.breakout_date or "still forming",
            "is_active": True,
        }]
        # Order newest base -> oldest base (Base N, Base N-1, ..., Base 1)
        ordered_bases = list(reversed(all_base_entries))
        col_names = [
            f"Base {b['num']} (Active)" if b.get("is_active") else f"Base {b['num']}"
            for b in ordered_bases
        ]
        matrix = {
            "Metric": ["Pivot (₹)", "Breakout date", "Base age", "Base max depth", "Base low (₹)"],
        }
        for cname, b in zip(col_names, ordered_bases):
            matrix[cname] = [
                f"₹{b['y1']:,.2f}",
                str(b["breakout_date"]),
                f"{b['age_weeks']:.1f} wk" if isinstance(b["age_weeks"], float) else f"{b['age_weeks']} wk",
                f"{b['depth_pct']:.2f}%",
                f"₹{b['y0']:,.2f}",
            ]
        st.dataframe(pd.DataFrame(matrix), use_container_width=True, hide_index=True)

    with dt_measures:
        m_a, m_b, m_c, m_d = st.columns(4)
        m_a.metric("RS Rating", f"{int(round(r.rs_rating))}/99", delta=r.quadrant.value)
        m_b.metric("vs 50-SMA", f"{r.price_vs_50ma_pct:+.1f}%", delta=f"200-SMA {r.price_vs_200ma_pct:+.1f}%")
        m_c.metric("From 52W High", f"{r.from_52w_high_pct:+.1f}%", delta=f"1M {r.change_1m_pct:+.1f}%")
        m_d.metric("ATR Ratio", f"{r.atr_contraction_ratio:.2f}x", delta=f"Dry-Up {r.volume_dry_up_ratio:.2f}x")
        _render_sizing_box(scanner, r, key_prefix=f"dlg_size_{r.symbol}")

    with dt_peers:
        peers = [p for p in all_results if p.sector == r.sector and p.symbol != r.symbol][:15]
        if not peers:
            st.info(f"No other Nifty 500 constituents in {r.sector}.")
        else:
            peer_df = pd.DataFrame([
                {
                    "Symbol": p.symbol,
                    "Company": n500_meta.get(p.symbol, (p.symbol, p.sector))[0],
                    "LTP (₹)": round(p.ltp, 2),
                    "1D %": f"{p.change_1d_pct:+.2f}%",
                    "RS": int(round(p.rs_rating)),
                    "Stage": p.stage.value,
                    "Pivot (₹)": round(p.pivot_price, 2),
                    "vs Pivot": f"{p.now_vs_pivot_pct:+.1f}%",
                    "Base": f"{p.base_age_weeks}w ({p.base_depth_pct:.0f}%)",
                }
                for p in peers
            ])
            st.dataframe(peer_df, use_container_width=True, hide_index=True)

    with dt_bt:
        bt_rep = scanner.backtest_pattern_breakouts(stock_history, target_symbol=r.symbol)
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Trades (2Y)", bt_rep.total_trades)
        b2.metric("Win Rate", f"{bt_rep.win_rate_pct:.1f}%")
        b3.metric("Avg Return", f"{bt_rep.avg_return_pct:+.2f}%")
        b4.metric("Cumulative", f"{bt_rep.cumulative_return_pct:+.1f}%")
        if bt_rep.trades:
            st.dataframe(
                pd.DataFrame([
                    {
                        "Entry Date": t.entry_date,
                        "Exit Date": t.exit_date,
                        "Entry (₹)": round(t.entry_price, 2),
                        "Exit (₹)": round(t.exit_price, 2),
                        "Return %": f"{t.return_pct:+.2f}%",
                        "Days": t.holding_days,
                        "Exit Reason": t.exit_reason,
                    }
                    for t in bt_rep.trades[:20]
                ]),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.caption("No completed historical pivot breakout signals in the 2-year sample for this stock.")

    with dt_news:
        render_stock_news_hub(r.symbol, company_name=comp_name, key_prefix=f"bp_dlg_{r.symbol}", expanded=True)


def _render_sizing_box(scanner: PatternScanner, sel_res: PatternScanResult, key_prefix: str) -> None:
    """Render unclipped setup metrics, risk sizing, and Trade Approvals CTA."""
    st.markdown(f"#### **{sel_res.symbol}** — `{sel_res.stage.value}`")
    st.caption(f"Presets: {', '.join(p.value for p in sel_res.preset_matches)} • {sel_res.quadrant.value}")
    st.markdown(
        f"<div style='display:grid; grid-template-columns:repeat(3,1fr); gap:8px; margin:8px 0 12px 0;'>"
        f"<div style='background:rgba(255,255,255,0.03); padding:8px; border-radius:6px;'>"
        f"<div style='font-size:0.7rem; color:#888;'>ENTRY</div>"
        f"<div style='font-size:1.05rem; font-weight:700;'>₹{sel_res.suggested_entry:,.2f}</div></div>"
        f"<div style='background:rgba(255,255,255,0.03); padding:8px; border-radius:6px;'>"
        f"<div style='font-size:0.7rem; color:#888;'>STOP LOSS</div>"
        f"<div style='font-size:1.05rem; font-weight:700; color:#ef5350;'>₹{sel_res.suggested_stop:,.2f}</div></div>"
        f"<div style='background:rgba(255,255,255,0.03); padding:8px; border-radius:6px;'>"
        f"<div style='font-size:0.7rem; color:#888;'>TARGET (2.5R)</div>"
        f"<div style='font-size:1.05rem; font-weight:700; color:#4caf50;'>₹{sel_res.suggested_target:,.2f}</div></div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    risk_ps = max(1.0, abs(sel_res.suggested_entry - sel_res.suggested_stop))
    qty = max(1, math.floor(2500.0 / risk_ps))
    st.info(
        f"🛡️ **Position Sizing (Max ₹2,500 Risk):**\n\n"
        f"• Quantity: **{qty} shares**\n\n"
        f"• Planned Risk: **{format_inr(qty * risk_ps)}**\n\n"
        f"• Base: **{sel_res.base_age_weeks}w** (Depth {sel_res.base_depth_pct:.1f}%) • Product: **CNC**"
    )
    if st.button("🚀 Push to Trade Approvals Gate", key=f"{key_prefix}_{sel_res.symbol}", type="primary", use_container_width=True):
        _push_proposal_to_gate(scanner, sel_res)


def _push_proposal_to_gate(scanner: PatternScanner, res: PatternScanResult) -> None:
    """Create a TradeProposal and insert it into PaperTradingEngine queue."""
    engine = get_paper_engine()
    if any(p.symbol == res.symbol for p in engine.proposals):
        st.warning(f"A proposal for {res.symbol} is already active in Trade Approvals.")
        return
    proposal = scanner.generate_pattern_proposal(res)
    engine.proposals.insert(0, proposal)
    engine.system_status.pending_approvals = len(engine.proposals)
    st.success(f"Sent {res.symbol} ({res.primary_preset.value}) to Trade Approvals Gate!")
    st.toast(f"Proposal for {res.symbol} added to Trade Approvals!", icon="🛡️")


def render_pattern_screens_view() -> None:
    """Render the Banana Pattern (Nifty 500) & Market Intelligence dashboard page."""
    st.title("🍌 Banana Pattern — Nifty 500 Screener")
    st.caption(
        "All Nifty 500 stocks scanned across **VCP**, **Blue Sky**, **Multi-Year Breakouts**, & "
        "**IPO Base** with 4-stage lifecycle tracking, **Sector RRG**, **Compare RS**, **Backtester**, and **Watchlist**."
    )

    scanner = PatternScanner(max_risk_per_trade=2500.0)

    if "pattern_watchlist" not in st.session_state:
        st.session_state["pattern_watchlist"] = {"BHARTIARTL", "SBIN", "BEL"}
    if "pattern_selected_stage" not in st.session_state:
        st.session_state["pattern_selected_stage"] = "All Stages"

    with st.spinner("Scanning Nifty 500 daily NSE histories & pattern bases..."):
        bundle = _get_cached_pattern_bundle()
    if len(bundle.get("results", [])) < 100:
        _get_cached_pattern_bundle.clear()
        bundle = _load_pattern_bundle(scanner, force_refresh=False)

    results: list[PatternScanResult] = bundle["results"]
    breadth: MarketBreadthSnapshot = bundle["breadth"]
    hist_breadth: pd.DataFrame = bundle["hist_breadth"]
    rotation: list[SectorRotationPoint] = bundle["rotation"]
    stock_history: dict[str, pd.DataFrame] = bundle["stock_history"]
    sector_history: dict[str, pd.DataFrame] = bundle["sector_history"]
    bench_df: pd.DataFrame = bundle["bench_df"]
    is_live: bool = bundle["is_live"]

    c_status, c_refresh = st.columns([4, 1])
    with c_status:
        last_dt = results[0].last_bar_date if results else "Latest Close"
        if is_live:
            st.caption(f"🟢 **Live NSE Daily History Connected** • **{len(results)} Nifty 500 Stocks Scanned** • Last Close: `{last_dt}`")
        else:
            st.caption(f"🟡 **Fallback Baseline Mode** • {len(results)} Nifty 500 Stocks Scanned (Yahoo offline)")
    with c_refresh:
        if st.button("🔄 Rescan Patterns", use_container_width=True):
            with st.spinner("Refreshing 2-year Nifty 500 daily histories..."):
                _get_cached_pattern_bundle.clear()
                GetMarketStrengthEngine.fetch_live_histories(force_refresh=True, period="2y")
                st.rerun()

    wl_label = f"⭐ My Watchlist ({len(st.session_state['pattern_watchlist'])})"
    section_opts = [
        "🍌 Banana Pattern",
        "🌐 Market Breadth & Sector RRG",
        "📈 Compare Returns & RS",
        "⏮️ Screen & Stock Backtester",
        wl_label,
    ]
    active_bp_tab = st.radio(
        "Section",
        options=section_opts,
        horizontal=True,
        label_visibility="collapsed",
        key="bp_active_section",
    )
    st.markdown("---")

    # ═════════════════════════════════════════════════════════════
    # TAB 1: Banana Pattern (All Nifty 500 Stocks)
    # ═════════════════════════════════════════════════════════════
    if active_bp_tab == "🍌 Banana Pattern":
        c_pre, c_combo = st.columns([2, 2.5])
        with c_pre:
            preset_mode = st.selectbox(
                "Active Screen Preset:",
                options=[
                    "All Screens",
                    PatternPreset.VCP.value,
                    PatternPreset.BLUE_SKY.value,
                    PatternPreset.MULTI_YEAR.value,
                    PatternPreset.IPO_BASE.value,
                    "Combine Multiple Screens",
                ],
                index=0,
            )
        with c_combo:
            combined_presets: list[str] = []
            if preset_mode == "Combine Multiple Screens":
                combined_presets = st.multiselect(
                    "Combine Presets (must match all ticked):",
                    options=[p.value for p in PatternPreset],
                    default=[PatternPreset.VCP.value, PatternPreset.BLUE_SKY.value],
                )
            else:
                st.markdown(
                    f"<div style='padding-top:30px; color:#9e9e9e; font-size:0.88rem;'>"
                    f"📌 <i>{PRESET_DESCRIPTIONS.get(preset_mode, '')}</i>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

        screen_pool = results
        if preset_mode in [p.value for p in PatternPreset]:
            target_p = PatternPreset(preset_mode)
            screen_pool = [r for r in results if target_p in r.preset_matches]
        elif preset_mode == "Combine Multiple Screens" and combined_presets:
            needed = {PatternPreset(p) for p in combined_presets}
            screen_pool = [r for r in results if needed.issubset(set(r.preset_matches))]

        # 4 Clickable Lifecycle Stage Cards + All Stages
        stage_counts = {s: sum(1 for r in screen_pool if r.stage == s) for s in SetupStage}
        active_stage = st.session_state["pattern_selected_stage"]

        sc0, sc1, sc2, sc3, sc4 = st.columns([0.85, 1, 1, 1, 1])
        with sc0:
            if st.button(
                f"All Stages\n({len(screen_pool)})",
                type="primary" if active_stage == "All Stages" else "secondary",
                use_container_width=True,
            ):
                st.session_state["pattern_selected_stage"] = "All Stages"
                st.rerun()
        with sc1:
            if st.button(
                f"1. Forming\n({stage_counts[SetupStage.FORMING]})",
                help="Pausing in a tight range under pivot",
                type="primary" if active_stage == SetupStage.FORMING.value else "secondary",
                use_container_width=True,
            ):
                st.session_state["pattern_selected_stage"] = SetupStage.FORMING.value
                st.rerun()
        with sc2:
            if st.button(
                f"2. Fresh Breakouts\n({stage_counts[SetupStage.FRESH_BREAKOUT]})",
                help="Cleared pivot in last 5 sessions",
                type="primary" if active_stage == SetupStage.FRESH_BREAKOUT.value else "secondary",
                use_container_width=True,
            ):
                st.session_state["pattern_selected_stage"] = SetupStage.FRESH_BREAKOUT.value
                st.rerun()
        with sc3:
            if st.button(
                f"3. Climbing\n({stage_counts[SetupStage.CLIMBING]})",
                help="Earlier breakout holding gains",
                type="primary" if active_stage == SetupStage.CLIMBING.value else "secondary",
                use_container_width=True,
            ):
                st.session_state["pattern_selected_stage"] = SetupStage.CLIMBING.value
                st.rerun()
        with sc4:
            if st.button(
                f"4. Played Out\n({stage_counts[SetupStage.PLAYED_OUT]})",
                help="Extended or failed pivot",
                type="primary" if active_stage == SetupStage.PLAYED_OUT.value else "secondary",
                use_container_width=True,
            ):
                st.session_state["pattern_selected_stage"] = SetupStage.PLAYED_OUT.value
                st.rerun()

        # What Changed Since Last Close Feed
        recent_moves = [r for r in results if r.days_since_breakout is not None and r.days_since_breakout <= 5]
        squats = [r for r in results if r.squat_flag]
        with st.expander(f"⚡ What Changed Since Last Close — {len(recent_moves)} Fresh Breakouts • {len(squats)} Squat Tests", expanded=False):
            if not recent_moves and not squats:
                st.caption("No fresh 5-day breakouts or pivot squats detected in the current universe.")
            else:
                for rm in recent_moves[:8]:
                    st.markdown(
                        f"- 🚀 **{rm.symbol}** cleared pivot **₹{rm.pivot_price:,.2f}** on `{rm.breakout_date}` "
                        f"({rm.breakout_rel_vol:.1f}x vol, RS {rm.rs_rating:.0f}) — Now `{rm.now_vs_pivot_pct:+.1f}%`"
                    )
                for sq in squats[:6]:
                    st.markdown(
                        f"- ○ **{sq.symbol}** had an intraday **squat** above pivot ₹{sq.pivot_price:,.2f} (closed at ₹{sq.ltp:,.2f})"
                    )

        # Filter, Sort, View (Cards | List | Split) & Show Numbers Bar
        f1, f2, f3, f4, f5 = st.columns([1.3, 1.2, 1.2, 1.3, 1.2])
        with f1:
            search_q = st.text_input("Find a stock", placeholder="e.g. HAL, SBIN, BEL")
        with f2:
            all_sectors = ["All Sectors"] + sorted({r.sector for r in screen_pool})
            sector_filter = st.selectbox("Industry / Sector", options=all_sectors)
        with f3:
            quad_filter = st.selectbox("Quadrant", options=["All Quadrants"] + [q.value for q in QuadrantState])
        with f4:
            sort_by = st.selectbox(
                "Sort by",
                options=[
                    "RS Rating",
                    "Now vs Pivot (%)",
                    "Tightening (ATR Ratio)",
                    "Volume Dry-Up",
                    "Breakout Rel Vol",
                    "1-Day Gain (%)",
                    "1-Month Gain (%)",
                ],
            )
        with f5:
            view_mode = st.radio("View", options=["Cards", "List", "Split"], horizontal=True, index=0)

        # Breakout Day Filter + Show Numbers + Page Size + CSV Export
        tb1, tb2, tb3, tb4 = st.columns([1.4, 1.1, 1.0, 1.2])
        with tb1:
            bo_dates = sorted({r.breakout_date for r in screen_pool if r.breakout_date and r.days_since_breakout is not None and r.days_since_breakout <= 5}, reverse=True)
            bo_day_filter = st.selectbox(
                "Breakout Day Filter",
                options=["All Days"] + bo_dates,
                disabled=(active_stage not in ("All Stages", SetupStage.FRESH_BREAKOUT.value) or not bo_dates),
            )
        with tb2:
            show_numbers = st.checkbox("Show OHLC & Numbers", value=True)
            show_card_techs = st.checkbox("Show 50/200 MA Technicals", value=True)
        with tb3:
            per_page = st.selectbox("Show per view", options=["12", "24", "All"], index=0)

        with st.expander("⚙️ Advanced Pattern Criteria Filters", expanded=False):
            af1, af2 = st.columns(2)
            with af1:
                min_rs = st.slider("Minimum RS Rating", min_value=1, max_value=95, value=1)
            with af2:
                max_depth = st.slider("Max Base Depth (%)", min_value=5, max_value=100, value=100)

        # Apply filters
        filtered = screen_pool
        if active_stage != "All Stages":
            filtered = [r for r in filtered if r.stage.value == active_stage]
        if bo_day_filter != "All Days":
            filtered = [r for r in filtered if r.breakout_date == bo_day_filter]
        if search_q.strip():
            q_up = search_q.strip().upper()
            filtered = [r for r in filtered if q_up in r.symbol or q_up in r.sector.upper()]
        if sector_filter != "All Sectors":
            filtered = [r for r in filtered if r.sector == sector_filter]
        if quad_filter != "All Quadrants":
            filtered = [r for r in filtered if r.quadrant.value == quad_filter]
        filtered = [r for r in filtered if r.rs_rating >= min_rs and r.base_depth_pct <= max_depth]

        # Sort
        if sort_by == "RS Rating":
            filtered.sort(key=lambda r: r.rs_rating, reverse=True)
        elif sort_by == "Now vs Pivot (%)":
            filtered.sort(key=lambda r: r.now_vs_pivot_pct, reverse=True)
        elif sort_by == "Tightening (ATR Ratio)":
            filtered.sort(key=lambda r: r.atr_contraction_ratio)
        elif sort_by == "Volume Dry-Up":
            filtered.sort(key=lambda r: r.volume_dry_up_ratio)
        elif sort_by == "Breakout Rel Vol":
            filtered.sort(key=lambda r: r.breakout_rel_vol, reverse=True)
        elif sort_by == "1-Day Gain (%)":
            filtered.sort(key=lambda r: r.change_1d_pct, reverse=True)
        elif sort_by == "1-Month Gain (%)":
            filtered.sort(key=lambda r: r.change_1m_pct, reverse=True)

        export_df = pd.DataFrame([
            {
                "Symbol": r.symbol,
                "Stage": r.stage.value,
                "Presets": ", ".join(p.value for p in r.preset_matches),
                "Sector": r.sector,
                "LTP": r.ltp,
                "1D %": r.change_1d_pct,
                "RS Rating": int(round(r.rs_rating)),
                "Pivot": r.pivot_price,
                "vs Pivot %": r.now_vs_pivot_pct,
                "Base Weeks": r.base_age_weeks,
                "Depth %": r.base_depth_pct,
                "ATR Ratio": r.atr_contraction_ratio,
                "Rel Vol": r.breakout_rel_vol,
                "Quadrant": r.quadrant.value,
                "Squat": r.squat_flag,
            }
            for r in filtered
        ])

        with tb4:
            st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
            if not export_df.empty:
                st.download_button(
                    "⬇️ Download CSV",
                    data=export_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"pattern_screen_{preset_mode.lower().replace(' ', '_')}.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

        st.markdown(f"**Showing {len(filtered)} stocks** *(Stage: `{active_stage}`)*")

        if not filtered:
            st.info("No stocks matched the selected screen/stage/filters. Try switching stages or adjusting sliders.")
        elif view_mode == "List":
            list_rows = [
                {
                    "#": idx + 1,
                    "Symbol": r.symbol,
                    "Stage": r.stage.value,
                    "Presets": ", ".join(p.value for p in r.preset_matches),
                    "Sector": r.sector,
                    "LTP": f"₹{r.ltp:,.2f}",
                    "1D %": f"{r.change_1d_pct:+.2f}%",
                    "RS": int(round(r.rs_rating)),
                    "Pivot": f"₹{r.pivot_price:,.2f}",
                    "vs Pivot": f"{r.now_vs_pivot_pct:+.1f}%",
                    "Base": f"{r.base_age_weeks}w ({r.base_depth_pct:.0f}%)",
                    "ATR Ratio": f"{r.atr_contraction_ratio:.2f}x",
                    "Rel Vol": f"{r.breakout_rel_vol:.1f}x",
                    "Quadrant": r.quadrant.value,
                    "Flags": ("○ squat " if r.squat_flag else "") + ("● failed poke" if r.failed_poke_flag else "") or "—",
                }
                for idx, r in enumerate(filtered)
            ]
            st.caption("💡 Tick any row's left checkbox to **pop up its Original Chart & Base Characteristics** (or pick from Deep-Dive below).")
            tbl_ev = st.dataframe(
                pd.DataFrame(list_rows),
                use_container_width=True,
                height=360,
                hide_index=True,
                on_select="rerun",
                selection_mode="single-row",
                key="bp_list_tbl",
            )
            sel_row_idx = int(tbl_ev.selection.rows[0]) if (tbl_ev and getattr(tbl_ev, "selection", None) and tbl_ev.selection.rows) else None
            if sel_row_idx is None:
                st.session_state["bp_list_last_row"] = None
            elif 0 <= sel_row_idx < len(filtered) and sel_row_idx != st.session_state.get("bp_list_last_row"):
                st.session_state["bp_list_last_row"] = sel_row_idx
                chosen_sym_row = filtered[sel_row_idx].symbol
                st.session_state["pattern_deep_select"] = chosen_sym_row
                st.session_state["bp_popup_symbol"] = chosen_sym_row

        elif view_mode == "Split":
            # BananaPatterns Split View: Left selector, Right interactive chart & sizing
            left_col, right_col = st.columns([1.15, 1.85])
            sym_lookup = {r.symbol: r for r in filtered}
            with left_col:
                split_sel = st.selectbox(
                    "Select stock to inspect:",
                    options=[r.symbol for r in filtered],
                    format_func=lambda sym: (
                        f"{sym}  •  ₹{sym_lookup[sym].ltp:,.2f} "
                        f"({sym_lookup[sym].change_1d_pct:+.1f}%)  •  "
                        f"RS {int(round(sym_lookup[sym].rs_rating))} "
                        f"[{sym_lookup[sym].stage.value}]"
                    ),
                )
                sel_res = sym_lookup[split_sel]
                st.caption(f"**Sector:** {sel_res.sector} · **Base:** {sel_res.base_age_weeks}w ({sel_res.base_depth_pct:.1f}%) · **ATR:** {sel_res.atr_contraction_ratio:.2f}x")
            with right_col:
                if show_numbers:
                    st.markdown(_ohlc_strip_html(sel_res), unsafe_allow_html=True)
                st.plotly_chart(_render_deep_chart(stock_history[split_sel], sel_res), use_container_width=True)
                _render_sizing_box(scanner, sel_res, key_prefix="split_prop")

        else:
            # Cards View (BananaPatterns 2-column visual multi-base cards with pagination across Nifty 500)
            n500_meta = load_nifty500_meta()
            if per_page == "All":
                show_cards = filtered
            else:
                page_size = int(per_page)
                total_pages = max(1, math.ceil(len(filtered) / page_size))
                pg_col1, pg_col2 = st.columns([1.2, 3.2])
                with pg_col1:
                    page_num = int(
                        st.number_input(
                            f"Card Page (1–{total_pages})",
                            min_value=1,
                            max_value=total_pages,
                            value=1,
                            step=1,
                            key="bp_card_page",
                        )
                    )
                with pg_col2:
                    st.caption(f"Showing cards **{(page_num - 1) * page_size + 1}–{min(page_num * page_size, len(filtered))}** of **{len(filtered)}** Nifty 500 stocks (switch `View` to **List** for all {len(filtered)} in one table).")
                start_idx = (page_num - 1) * page_size
                show_cards = filtered[start_idx : start_idx + page_size]

            for i in range(0, len(show_cards), 2):
                cols = st.columns(2)
                for col_idx in range(2):
                    if i + col_idx >= len(show_cards):
                        break
                    r = show_cards[i + col_idx]
                    with cols[col_idx]:
                        with st.container(border=True):
                            mini_fig, earlier_gain, active_base_num = _render_card_chart(
                                stock_history[r.symbol], r, show_technicals=show_card_techs
                            )
                            comp_name = n500_meta.get(r.symbol, (r.symbol, r.sector))[0]
                            card_urls = _chart_app_urls(r.symbol)
                            pct_color = "#15803d" if r.change_1d_pct >= 0 else "#dc2626"

                            hdr_c1, hdr_c2 = st.columns([3.3, 1.2])
                            with hdr_c1:
                                st.markdown(
                                    f"<div style='font-size:0.73rem; color:#64748b;'>{r.stage.value} B{active_base_num}</div>"
                                    f"<div style='margin-top:1px;'>"
                                    f"<b style='font-size:1.05rem; color:#0f172a;'>{comp_name}</b> "
                                    f"<span style='color:#64748b; font-size:0.78rem; margin-left:3px;'>{r.symbol}</span>"
                                    f"</div>",
                                    unsafe_allow_html=True,
                                )
                            with hdr_c2:
                                if st.button("📊 Chart ↗", key=f"pop_top_{r.symbol}", use_container_width=True):
                                    st.session_state["bp_popup_symbol"] = r.symbol
                                    st.rerun()

                            st.markdown(
                                f"<div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:2px;'>"
                                f"<span style='font-size:0.76rem; color:#15803d; text-decoration:underline;'>{r.sector}</span>"
                                f"<span style='white-space:nowrap;'><b style='color:#0f172a;'>₹{r.ltp:,.2f}</b> "
                                f"<span style='color:{pct_color}; font-size:0.84rem; font-weight:600;'>({r.change_1d_pct:+.2f}%)</span></span>"
                                f"</div>",
                                unsafe_allow_html=True,
                            )

                            if show_numbers:
                                st.markdown(_ohlc_strip_html(r), unsafe_allow_html=True)

                            st.plotly_chart(mini_fig, use_container_width=True, key=f"mini_{r.symbol}")
                            st.markdown(_card_footer_badges_html(r, earlier_gain), unsafe_allow_html=True)

                            if show_numbers:
                                st.markdown(_stats_grid_html(r), unsafe_allow_html=True)

                            b0, b_tv, b1, b2 = st.columns([1.05, 1.05, 0.9, 1.05])
                            with b0:
                                if st.button("🔍 Base Data", key=f"pop_btn_{r.symbol}", use_container_width=True):
                                    st.session_state["bp_popup_symbol"] = r.symbol
                                    st.rerun()
                            with b_tv:
                                st.link_button("📈 Tech Chart", card_urls["tradingview"], use_container_width=True)
                            with b1:
                                is_watched = r.symbol in st.session_state["pattern_watchlist"]
                                label = "★ Watched" if is_watched else "☆ Watch"
                                if st.button(label, key=f"wl_{r.symbol}", use_container_width=True):
                                    if is_watched:
                                        st.session_state["pattern_watchlist"].discard(r.symbol)
                                    else:
                                        st.session_state["pattern_watchlist"].add(r.symbol)
                                    st.rerun()
                            with b2:
                                if st.button("🚀 Propose", key=f"prop_{r.symbol}", type="primary", use_container_width=True):
                                    _push_proposal_to_gate(scanner, r)

        # Deep-Dive Inspector (shown below Cards / List view)
        if filtered and view_mode != "Split":
            st.markdown("---")
            st.markdown("### 🔎 Pattern Deep-Dive & Approval Gate")
            dd_c1, dd_c2 = st.columns([3.2, 1.1])
            with dd_c1:
                sel_sym = st.selectbox(
                    "Select stock for full 180-day base chart & proposal sizing:",
                    options=[r.symbol for r in filtered],
                    key="pattern_deep_select",
                )
            with dd_c2:
                st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
                if st.button("📊 Open Full Popup ↗", key="dd_open_popup", type="primary", use_container_width=True):
                    st.session_state["bp_popup_symbol"] = sel_sym
                    st.rerun()
            sel_res = next(r for r in filtered if r.symbol == sel_sym)
            c_left, c_right = st.columns([2.2, 1.1])
            with c_left:
                if show_numbers:
                    st.markdown(_ohlc_strip_html(sel_res), unsafe_allow_html=True)
                st.plotly_chart(_render_deep_chart(stock_history[sel_sym], sel_res), use_container_width=True)
            with c_right:
                _render_sizing_box(scanner, sel_res, key_prefix="deep_prop")

        # Launch Original BananaPatterns Popup Modal if a stock was clicked
        popup_sym = st.session_state.get("bp_popup_symbol")
        if popup_sym:
            pop_row = next((x for x in results if x.symbol == popup_sym), None)
            if pop_row is not None and pop_row.symbol in stock_history:
                pop_meta = load_nifty500_meta()
                pop_comp = pop_meta.get(pop_row.symbol, (pop_row.symbol, pop_row.sector))[0]
                _show_banana_popup_dialog(
                    pop_row,
                    pop_comp,
                    stock_history[pop_row.symbol],
                    bench_df,
                    results,
                    stock_history,
                    scanner,
                    pop_meta,
                )

    # ═════════════════════════════════════════════════════════════
    # TAB 2: Market Breadth & Sector Rotation (RRG)
    # ═════════════════════════════════════════════════════════════
    elif active_bp_tab == "🌐 Market Breadth & Sector RRG":
        st.markdown("### 📈 Market Health & Breadth")
        mb1, mb2, mb3, mb4 = st.columns(4)
        mb1.metric("Above 50-Day MA", f"{breadth.pct_above_50ma:.1f}%", delta=f"{breadth.universe_size} leaders")
        mb2.metric("Above 200-Day MA", f"{breadth.pct_above_200ma:.1f}%", delta="Long-term trend")
        mb3.metric("Within 15% of 52W High", f"{breadth.pct_near_52w_high:.1f}%", delta="Leadership breadth")
        mb4.metric("Advances / Declines", f"{breadth.advances} / {breadth.declines}", delta=f"{breadth.powering_up_count} Powering up")

        if not hist_breadth.empty:
            fig_br = go.Figure()
            fig_br.add_trace(go.Scatter(
                x=hist_breadth["date"], y=hist_breadth["pct_above_50ma"],
                mode="lines", name="% Above 50-MA", line=dict(color="#42a5f5", width=2),
            ))
            fig_br.add_trace(go.Scatter(
                x=hist_breadth["date"], y=hist_breadth["pct_above_200ma"],
                mode="lines", name="% Above 200-MA", line=dict(color="#4caf50", width=2),
            ))
            fig_br.add_hline(y=50.0, line_dash="dot", line_color="#888")
            fig_br.update_layout(
                title="120-Session Historical Breadth (% of Leaders Above Key Moving Averages)",
                yaxis_title="% of Universe",
                yaxis=dict(range=[0, 105]),
                height=300,
                template="plotly_dark",
                margin=dict(l=10, r=10, t=35, b=10),
            )
            st.plotly_chart(fig_br, use_container_width=True)

        st.markdown("---")
        st.markdown("### 🔄 Sector Rotation — Relative Rotation Graph (RRG vs NIFTY 50)")

        if not rotation:
            st.info("Live NSE sectoral index data is unavailable right now.")
        else:
            rrg_col, tbl_col = st.columns([1.5, 1.2])
            with rrg_col:
                fig_rrg = go.Figure()
                quad_colors = {
                    QuadrantState.POWERING_UP: "#4caf50",
                    QuadrantState.COOLING_OFF: "#ff9800",
                    QuadrantState.BUILDING: "#42a5f5",
                    QuadrantState.LAGGING: "#ef5350",
                }
                for pt in rotation:
                    fig_rrg.add_trace(go.Scatter(
                        x=[pt.rs_ratio],
                        y=[pt.rs_momentum],
                        mode="markers+text",
                        text=[pt.sector_name],
                        textposition="top center",
                        marker=dict(size=14, color=quad_colors.get(pt.quadrant, "#ffffff")),
                        name=pt.sector_name,
                        showlegend=False,
                    ))

                fig_rrg.add_vline(x=100.0, line_dash="dash", line_color="#757575")
                fig_rrg.add_hline(y=100.0, line_dash="dash", line_color="#757575")
                fig_rrg.add_annotation(x=104, y=103, text="POWERING UP (Leading)", showarrow=False, font=dict(color="#81c784"))
                fig_rrg.add_annotation(x=104, y=97, text="COOLING OFF (Weakening)", showarrow=False, font=dict(color="#ffb74d"))
                fig_rrg.add_annotation(x=96, y=103, text="BUILDING (Improving)", showarrow=False, font=dict(color="#64b5f6"))
                fig_rrg.add_annotation(x=96, y=97, text="LAGGING", showarrow=False, font=dict(color="#e57373"))

                fig_rrg.update_layout(
                    title="NSE Sectoral Indices Relative Rotation Graph",
                    xaxis_title="RS-Ratio (Relative Trend vs NIFTY 50)",
                    yaxis_title="RS-Momentum (Rate of Change)",
                    height=440,
                    template="plotly_dark",
                )
                st.plotly_chart(fig_rrg, use_container_width=True)

            with tbl_col:
                rot_rows = [
                    {
                        "Sector": p.sector_name,
                        "Quadrant": p.quadrant.value,
                        "RS-Ratio": f"{p.rs_ratio:.1f}",
                        "RS-Mom": f"{p.rs_momentum:.1f}",
                        "1M %": f"{p.return_1m_pct:+.1f}%",
                        "3M %": f"{p.return_3m_pct:+.1f}%",
                    }
                    for p in sorted(rotation, key=lambda x: x.rs_ratio, reverse=True)
                ]
                st.dataframe(pd.DataFrame(rot_rows), use_container_width=True, hide_index=True)

    # ═════════════════════════════════════════════════════════════
    # TAB 3: Compare Returns & RS (BananaPatterns Compare Tool)
    # ═════════════════════════════════════════════════════════════
    elif active_bp_tab == "📈 Compare Returns & RS":
        st.markdown("### 📈 Compare Returns & Relative Strength (Stocks, Sectors & NIFTY 50)")
        cmp_options = sorted(stock_history.keys()) + sorted(sector_history.keys())
        default_cmp = [s for s in ["HAL", "SBIN", "BHARTIARTL", "NIFTY BANK"] if s in cmp_options]
        c_sel, c_win = st.columns([3, 1])
        with c_sel:
            cmp_picks = st.multiselect("Select Stocks / Sectors to compare vs NIFTY 50:", options=cmp_options, default=default_cmp)
        with c_win:
            cmp_days = st.selectbox("Lookback Period", options=[63, 126, 252, 500], index=2, format_func=lambda d: f"{d} Trading Days")

        if cmp_picks:
            fig_cmp = go.Figure()
            fig_rs = go.Figure()
            b_sub = bench_df.tail(cmp_days).copy()
            b_base = float(b_sub["close"].iloc[0])
            b_ret = ((b_sub["close"] / b_base) - 1.0) * 100.0
            fig_cmp.add_trace(go.Scatter(
                x=b_sub["timestamp"], y=b_ret, mode="lines", name="NIFTY 50 (Benchmark)",
                line=dict(color="#ffffff", width=2, dash="dot"),
            ))

            b_series = b_sub.set_index("timestamp")["close"]
            for sym in cmp_picks:
                src_df = stock_history.get(sym) if sym in stock_history else sector_history.get(sym)
                if src_df is None or src_df.empty:
                    continue
                s_sub = src_df.tail(cmp_days).copy()
                s_base = float(s_sub["close"].iloc[0])
                s_ret = ((s_sub["close"] / s_base) - 1.0) * 100.0
                fig_cmp.add_trace(go.Scatter(x=s_sub["timestamp"], y=s_ret, mode="lines", name=sym))

                aligned = pd.concat([s_sub.set_index("timestamp")["close"].rename("s"), b_series.rename("b")], axis=1).dropna()
                if not aligned.empty:
                    rs_line = (aligned["s"] / aligned["b"]) / (aligned["s"].iloc[0] / aligned["b"].iloc[0]) * 100.0
                    fig_rs.add_trace(go.Scatter(x=aligned.index, y=rs_line, mode="lines", name=f"{sym} RS"))

            fig_cmp.update_layout(title="Normalized Cumulative Returns (%)", yaxis_title="Return (%)", height=360, template="plotly_dark")
            fig_rs.add_hline(y=100.0, line_dash="dot", line_color="#888")
            fig_rs.update_layout(title="Relative Strength Line vs NIFTY 50 (Indexed = 100)", yaxis_title="RS Index", height=320, template="plotly_dark")
            st.plotly_chart(fig_cmp, use_container_width=True)
            st.plotly_chart(fig_rs, use_container_width=True)
        else:
            st.info("Select one or more stocks/sectors above to compare returns and relative strength.")

    # ═════════════════════════════════════════════════════════════
    # TAB 4: Historical Pattern & Stock Backtester
    # ═════════════════════════════════════════════════════════════
    elif active_bp_tab == "⏮️ Screen & Stock Backtester":
        st.markdown("### ⏮️ Historical Pattern Breakout Backtester")
        st.markdown("Replay consolidation-pivot breakouts across 2 years of daily NSE bars to inspect win rates, equity curve, drawdowns, and historical breakouts.")

        bc1, bc2, bc3, bc4 = st.columns(4)
        with bc1:
            bt_scope = st.selectbox("Backtest Scope", options=["Entire Screener Universe"] + sorted(stock_history.keys()))
        with bc2:
            bt_stop = st.slider("Hard Stop Loss (%)", min_value=3.0, max_value=15.0, value=7.0, step=0.5)
        with bc3:
            bt_tgt = st.slider("Take Profit Target (%)", min_value=10.0, max_value=45.0, value=22.0, step=1.0)
        with bc4:
            bt_rvol = st.slider("Min Breakout Rel Vol", min_value=1.0, max_value=3.0, value=1.2, step=0.1)

        target_sym = None if bt_scope == "Entire Screener Universe" else bt_scope
        summary = scanner.backtest_pattern_breakouts(
            stock_history,
            target_symbol=target_sym,
            stop_loss_pct=bt_stop,
            take_profit_pct=bt_tgt,
            min_rel_vol=bt_rvol,
        )

        bm1, bm2, bm3, bm4, bm5 = st.columns(5)
        bm1.metric("Breakout Trades", summary.total_trades)
        bm2.metric("Win Rate", f"{summary.win_rate_pct:.1f}%")
        bm3.metric("Avg Trade Return", f"{summary.avg_return_pct:+.2f}%")
        bm4.metric("Profit Factor", f"{summary.profit_factor:.2f}")
        bm5.metric("Max Drawdown", f"-{summary.max_drawdown_pct:.2f}%")

        if summary.equity_curve:
            eq_df = pd.DataFrame(summary.equity_curve)
            fig_eq = go.Figure()
            fig_eq.add_trace(go.Scatter(
                x=eq_df["trade_num"],
                y=eq_df["equity"],
                mode="lines",
                fill="tozeroy",
                line=dict(color="#4caf50", width=2),
                name="Compounded Equity (Base 100)",
            ))
            fig_eq.update_layout(
                title=f"Simulated Breakout Equity Curve ({bt_scope}) — Cumulative: {summary.cumulative_return_pct:+.1f}%",
                xaxis_title="Closed Trade #",
                yaxis_title="Portfolio Equity Index",
                height=300,
                template="plotly_dark",
                margin=dict(l=10, r=10, t=35, b=10),
            )
            st.plotly_chart(fig_eq, use_container_width=True)

        if summary.trades:
            bt_rows = [
                {
                    "Symbol": t.symbol,
                    "Entry Date": t.entry_date,
                    "Exit Date": t.exit_date,
                    "Entry (₹)": f"₹{t.entry_price:,.2f}",
                    "Exit (₹)": f"₹{t.exit_price:,.2f}",
                    "Return %": f"{t.return_pct:+.2f}%",
                    "Days": t.holding_days,
                    "Exit Reason": t.exit_reason,
                }
                for t in summary.trades[:100]
            ]
            st.dataframe(pd.DataFrame(bt_rows), use_container_width=True, hide_index=True)
        else:
            st.info("No historical breakout trades met these strict criteria in the 2-year sample.")

    # ═════════════════════════════════════════════════════════════
    # TAB 5: My Watchlist
    # ═════════════════════════════════════════════════════════════
    elif active_bp_tab == wl_label:
        st.markdown("### ⭐ My Pattern Watchlist")
        watched = sorted(st.session_state["pattern_watchlist"])
        wl_results = [r for r in results if r.symbol in watched]

        add_sym = st.selectbox(
            "Add a stock to watchlist:",
            options=[r.symbol for r in results if r.symbol not in watched],
            index=None,
            placeholder="Pick a symbol to watch...",
        )
        if add_sym:
            st.session_state["pattern_watchlist"].add(add_sym)
            st.rerun()

        if not wl_results:
            st.info("Your watchlist is empty. Star stocks on the Banana Pattern tab or add one above.")
        else:
            wl_rows = [
                {
                    "Symbol": r.symbol,
                    "Stage": r.stage.value,
                    "Preset": r.primary_preset.value,
                    "LTP": f"₹{r.ltp:,.2f}",
                    "1D %": f"{r.change_1d_pct:+.2f}%",
                    "RS": int(round(r.rs_rating)),
                    "Pivot": f"₹{r.pivot_price:,.2f}",
                    "vs Pivot": f"{r.now_vs_pivot_pct:+.1f}%",
                    "Quadrant": r.quadrant.value,
                }
                for r in wl_results
            ]
            st.dataframe(pd.DataFrame(wl_rows), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    render_pattern_screens_view()
else:
    render_pattern_screens_view()
