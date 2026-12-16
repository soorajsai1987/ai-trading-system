"""
Swing Trading View — 20 EMA Pullback Strategy (NSE Daily Charts · 2–10 Trading Days).

Implements:
- Complete interactive playbook & visual guide (20/50/200 EMA, Stage 1 Pullback,
  Stage 2 Hammer / Bullish Engulfing / Strong Bullish Candle, Swing SL & 1:2 R:R)
- Live Position Sizing Calculator: Qty = (Capital * Risk%) / (Entry - Stop-Loss)
- Two-Stage Daily Nifty 500 Scanner (Stage 1 Pullback Shortlist + Stage 2 Buy Signals)
  with Excel/CSV shortlist download, interactive charts, Lightweight Charts popup modal,
  13-site Stock News Hub (check results/announcements), and CNC Trade Approval submission
- Multi-Year Historical Swing Backtester (2021–2026 & 5-Year).
"""
from __future__ import annotations

import importlib
import json
import os
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import streamlit.components.v1 as components

from dashboard.paper_engine import format_inr, get_paper_engine
from dashboard.views.momentum_trading_panel import _mom_chart_urls
from dashboard.views.stock_news_links import render_stock_news_hub
from data.live_feed import get_live_daily_history_batch
from data.zerodha_client import DEFAULT_MOCK_PRICES
import strategies.equity.swing_pullback_scanner as _swing_mod

if (
    not hasattr(_swing_mod, "SwingPullbackScanner")
    or not hasattr(_swing_mod.SwingPullbackScanner, "evaluate_stock_pullback")
    or not getattr(_swing_mod.SwingPullbackScanner, "_SUPPORTS_RSI_MOMENTUM", False)
    or not getattr(_swing_mod.SwingPullbackScanner, "_SUPPORTS_MACD_CROSSOVER", False)
):
    _swing_mod = importlib.reload(_swing_mod)
    _reloaded_sw = True
else:
    _reloaded_sw = False

import dashboard.views.rsi_momentum_panel as _rsi_panel_mod
if _reloaded_sw or getattr(_rsi_panel_mod, "_RSI_SWING_PANEL_VERSION", 0) < 3 or not hasattr(_rsi_panel_mod, "export_swing_excel_bytes"):
    _rsi_panel_mod = importlib.reload(_rsi_panel_mod)
render_rsi_momentum_section = _rsi_panel_mod.render_rsi_momentum_section
render_combined_swing_section = _rsi_panel_mod.render_combined_swing_section
export_swing_excel_bytes = _rsi_panel_mod.export_swing_excel_bytes

import dashboard.views.macd_crossover_panel as _macd_panel_mod
if _reloaded_sw or getattr(_macd_panel_mod, "_MACD_SWING_PANEL_VERSION", 0) < 2 or not hasattr(_macd_panel_mod, "render_macd_crossover_section"):
    _macd_panel_mod = importlib.reload(_macd_panel_mod)
render_macd_crossover_section = _macd_panel_mod.render_macd_crossover_section

PullbackBacktestSummary = _swing_mod.PullbackBacktestSummary
SwingPullbackScanner = _swing_mod.SwingPullbackScanner
load_swing_nifty500_meta = _swing_mod.load_swing_nifty500_meta


_SWING_BT_YEARS: dict[str, tuple[int | None, str, str, bool]] = {
    "2026 (Current Year · Daily)": (2026, "1y", "1Y Daily Bars (2026)", False),
    "2025 (Full Year · Daily)": (2025, "2y", "2Y Daily Bars (2025)", False),
    "2024 (Full Year · Daily)": (2024, "5y", "5Y Daily Bars (2024)", False),
    "2023 (Full Year · Daily)": (2023, "5y", "5Y Daily Bars (2023)", False),
    "2022 (Full Year · Daily)": (2022, "5y", "5Y Daily Bars (2022)", False),
    "2021 (Full Year · Daily)": (2021, "5y", "5Y Daily Bars (2021)", False),
    "5-Year Combined (2021–2026)": (None, "5y", "5Y Multi-Year Daily History", True),
}


def _generate_synthetic_daily_bars(symbol: str, base_price: float = 500.0, num_days: int = 180) -> pd.DataFrame:
    """Deterministic daily OHLCV fallback when offline/testing."""
    seed = sum(ord(ch) for ch in symbol) % 10000
    rng = np.random.default_rng(seed)
    start_dt = datetime(2026, 6, 1)
    dates = [start_dt + timedelta(days=int(i * 1.4)) for i in range(num_days)]

    drift = np.linspace(0.0, 0.28, num_days)
    noise = rng.normal(0.0, 0.012, num_days).cumsum() * 0.25
    closes = base_price * (1.0 + drift + noise)
    # Textbook pullback near the end so offline previews are informative
    if num_days >= 12:
        closes[-7:-2] = closes[-8] * np.array([1.015, 1.004, 0.992, 0.985, 0.981])
        closes[-1] = closes[-2] * 1.018

    opens = np.roll(closes, 1)
    opens[0] = closes[0] * 0.995
    highs = np.maximum(opens, closes) * (1.0 + rng.uniform(0.004, 0.015, num_days))
    lows = np.minimum(opens, closes) * (1.0 - rng.uniform(0.004, 0.015, num_days))
    vols = rng.integers(150000, 750000, num_days)
    return pd.DataFrame({
        "timestamp": pd.to_datetime(dates),
        "open": np.round(opens, 2),
        "high": np.round(highs, 2),
        "low": np.round(lows, 2),
        "close": np.round(closes, 2),
        "volume": vols,
    })


def _style_pullback_status(val: Any) -> str:
    s = str(val or "")
    if "BUY TRIGGER" in s:
        return "background-color: #dcfce7; color: #166534; font-weight: 700;"
    if "CAUTION" in s:
        return "background-color: #ffedd5; color: #9a3412; font-weight: 700;"
    if "PULLBACK" in s:
        return "background-color: #fef9c3; color: #854d0e; font-weight: 700;"
    if "UPTREND" in s:
        return "background-color: #e0f2fe; color: #075985; font-weight: 700;"
    return "color: #64748b;"


def _build_pullback_textbook_diagram() -> go.Figure:
    """Build interactive textbook diagram: ₹480->₹530->₹500 pullback to 20 EMA, Reversal Entry ₹509, SL ₹494, 2R ₹539."""
    days = ["D1", "D2", "D3", "D4", "D5", "D6", "D7", "D8 (Rev)", "D9", "D10", "D11", "D12", "D13"]
    opens =  [478, 488, 502, 518, 528, 518, 508, 497, 509, 516, 524, 533, 540]
    closes = [486, 500, 516, 530, 520, 510, 503, 507, 516, 524, 532, 540, 546]
    highs =  [488, 502, 519, 532, 529, 520, 510, 508, 518, 526, 535, 542, 548]
    lows =   [476, 486, 500, 516, 516, 506, 498, 495, 506, 514, 522, 531, 538]
    ema20 =  [472, 477, 483, 490, 494, 497, 499, 500, 503, 506, 510, 514, 518]
    ema50 =  [456, 459, 462, 465, 467, 469, 470, 471, 473, 475, 477, 480, 482]
    vols =   [420, 510, 590, 620, 310, 250, 210, 610, 540, 490, 470, 530, 480]

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05, row_heights=[0.72, 0.28])
    fig.add_trace(
        go.Candlestick(
            x=days, open=opens, high=highs, low=lows, close=closes,
            increasing=dict(line=dict(color="#15803d"), fillcolor="#16a34a"),
            decreasing=dict(line=dict(color="#b91c1c"), fillcolor="#dc2626"),
            showlegend=False,
        ),
        row=1, col=1,
    )
    fig.add_trace(go.Scatter(x=days, y=ema20, mode="lines", line=dict(color="#0284c7", width=2.4), name="20 EMA (Dynamic Support)"), row=1, col=1)
    fig.add_trace(go.Scatter(x=days, y=ema50, mode="lines", line=dict(color="#f97316", width=2, dash="dash"), name="50 EMA (Trend)"), row=1, col=1)

    fig.add_hline(y=509, line_dash="dot", line_color="#1d4ed8", annotation_text="Entry ₹509 (Above Rev High)", row=1, col=1)
    fig.add_hline(y=494, line_dash="dot", line_color="#dc2626", annotation_text="Swing SL ₹494", row=1, col=1)
    fig.add_hline(y=524, line_dash="dot", line_color="#10b981", annotation_text="1:1 ₹524", row=1, col=1)
    fig.add_hline(y=539, line_dash="dot", line_color="#15803d", annotation_text="2R Target ₹539", row=1, col=1)

    fig.add_annotation(x="D8 (Rev)", y=495, text="<b>Pullback + Reversal @ 20 EMA</b>", showarrow=True, arrowhead=2, ay=26, bgcolor="#0284c7", font=dict(color="#fff", size=9.5), row=1, col=1)
    fig.add_annotation(x="D12", y=540, text="<b>2R Target Hit</b>", showarrow=True, arrowhead=2, ay=-22, bgcolor="#15803d", font=dict(color="#fff", size=9.5), row=1, col=1)

    vcols = ["#f59e0b" if i in (4, 5, 6) else ("#16a34a" if i == 7 else "rgba(100,116,139,0.45)") for i in range(len(vols))]
    fig.add_trace(go.Bar(x=days, y=vols, marker=dict(color=vcols), showlegend=False), row=2, col=1)
    fig.update_layout(
        title=dict(text="Textbook 20 EMA Pullback: Low-Vol Correction -> Reversal @ 20 EMA -> 2R Target", font=dict(size=12, color="#0f172a")),
        height=370, margin=dict(l=8, r=12, t=38, b=16), template="plotly_white",
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
    )
    return fig


def _build_reversal_patterns_diagram() -> go.Figure:
    """Visual guide of the 3 bullish reversal candles at the 20 EMA: Hammer, Bullish Engulfing, Strong Bullish."""
    x_lbl = ["Prior", "A. Hammer", "Gap", "Prev Red", "B. Engulfing", "Gap2", "C. Strong Bullish"]
    opens =  [506, 502, None, 506, 496, None, 499]
    closes = [503, 504, None, 497, 509, None, 511]
    highs =  [508, 505, None, 508, 510, None, 512]
    lows =   [501, 493, None, 496, 495, None, 498]

    fig = go.Figure()
    for i, lbl in enumerate(x_lbl):
        if opens[i] is None:
            continue
        col = "#16a34a" if closes[i] >= opens[i] else "#dc2626"
        fig.add_trace(
            go.Candlestick(
                x=[lbl], open=[opens[i]], high=[highs[i]], low=[lows[i]], close=[closes[i]],
                increasing=dict(line=dict(color="#15803d"), fillcolor=col),
                decreasing=dict(line=dict(color="#b91c1c"), fillcolor=col),
                showlegend=False,
            )
        )
    fig.add_hline(y=498, line_dash="dash", line_color="#0284c7", annotation_text="20 EMA Support (~₹498–500)")
    fig.add_annotation(x="A. Hammer", y=493, text="<b>Long Lower Wick</b>", showarrow=True, ay=22, bgcolor="#0284c7", font=dict(color="#fff", size=9))
    fig.add_annotation(x="B. Engulfing", y=510, text="<b>Engulfs Prior Red</b>", showarrow=True, ay=-22, bgcolor="#15803d", font=dict(color="#fff", size=9))
    fig.add_annotation(x="C. Strong Bullish", y=512, text="<b>Closes Near High</b>", showarrow=True, ay=-22, bgcolor="#0f766e", font=dict(color="#fff", size=9))
    fig.update_layout(
        title=dict(text="Stage 2 Confirmation: 3 Bullish Reversal Candles at 20 EMA", font=dict(size=12, color="#0f172a")),
        height=370, margin=dict(l=8, r=12, t=38, b=16), template="plotly_white",
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", xaxis_rangeslider_visible=False,
    )
    return fig


def _build_swing_daily_fig(chosen: dict[str, Any], height: int = 470, lookback: int = 90) -> go.Figure:
    """Build daily interactive candlestick chart with 20/50/200 EMA, Entry/SL/1R/2R/3R, Volume & RSI(14)."""
    sub = chosen["df"].tail(lookback).copy()
    x_vals = pd.to_datetime(sub["timestamp"])

    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.035, row_heights=[0.56, 0.22, 0.22])
    fig.add_trace(
        go.Candlestick(
            x=x_vals, open=sub["open"], high=sub["high"], low=sub["low"], close=sub["close"],
            increasing=dict(line=dict(color="#15803d"), fillcolor="#16a34a"),
            decreasing=dict(line=dict(color="#b91c1c"), fillcolor="#dc2626"),
            name="Daily Price", showlegend=False,
        ),
        row=1, col=1,
    )
    fig.add_trace(go.Scatter(x=x_vals, y=sub["ema20"], mode="lines", line=dict(color="#0284c7", width=2.2), name="20 EMA"), row=1, col=1)
    fig.add_trace(go.Scatter(x=x_vals, y=sub["ema50"], mode="lines", line=dict(color="#f97316", width=1.8), name="50 EMA"), row=1, col=1)
    fig.add_trace(go.Scatter(x=x_vals, y=sub["ema200"], mode="lines", line=dict(color="#7c3aed", width=1.5, dash="dot"), name="200 EMA"), row=1, col=1)

    fig.add_hline(y=chosen["entry"], line_dash="dot", line_color="#1d4ed8", annotation_text=f"Entry ₹{chosen['entry']:,.2f}", row=1, col=1)
    fig.add_hline(y=chosen["stop_loss"], line_dash="dot", line_color="#dc2626", annotation_text=f"Swing SL ₹{chosen['stop_loss']:,.2f}", row=1, col=1)
    fig.add_hline(y=chosen["target_primary"], line_dash="dot", line_color="#15803d", annotation_text=f"{chosen['target_note']} ₹{chosen['target_primary']:,.2f}", row=1, col=1)

    if chosen["is_reversal"] and not sub.empty:
        fig.add_annotation(
            x=x_vals.iloc[-1], y=chosen["low"], text=f"<b>{chosen['pattern']} @ 20 EMA</b>",
            showarrow=True, arrowhead=2, ay=24, bgcolor="#0284c7", font=dict(color="#fff", size=9.5), row=1, col=1,
        )

    vcols = ["rgba(22,163,74,0.50)" if c >= o else "rgba(220,38,38,0.42)" for o, c in zip(sub["open"], sub["close"])]
    fig.add_trace(go.Bar(x=x_vals, y=sub["volume"], marker=dict(color=vcols), showlegend=False), row=2, col=1)
    fig.add_trace(go.Scatter(x=x_vals, y=sub["rsi14"], mode="lines", line=dict(color="#0f766e", width=1.8), name="RSI(14)"), row=3, col=1)
    fig.add_hline(y=65, line_dash="dot", line_color="#f59e0b", row=3, col=1)
    fig.add_hline(y=50, line_dash="dot", line_color="#64748b", row=3, col=1)
    fig.update_yaxes(title_text="RSI", range=[20, 85], row=3, col=1)

    fig.update_layout(
        title=f"{chosen['symbol']} ({chosen['signal_status']}) — Daily 20/50/200 EMA Pullback + RSI(14)",
        height=height, margin=dict(l=8, r=12, t=38, b=16), template="plotly_white",
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
    )
    return fig


def _render_swing_lightweight_chart(chosen: dict[str, Any], height: int = 500) -> None:
    """Interactive TradingView Lightweight Charts daily canvas with 20 EMA, 50 EMA & Entry/SL/2R price lines."""
    sub = chosen["df"].tail(180).copy().reset_index(drop=True)
    candles, e20_pts, e50_pts, vol_pts = [], [], [], []
    for _, row in sub.iterrows():
        d_str = pd.Timestamp(row["timestamp"]).strftime("%Y-%m-%d")
        o, h, l, c = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
        candles.append({"time": d_str, "open": round(o, 2), "high": round(h, 2), "low": round(l, 2), "close": round(c, 2)})
        e20_pts.append({"time": d_str, "value": round(float(row["ema20"]), 2)})
        e50_pts.append({"time": d_str, "value": round(float(row["ema50"]), 2)})
        vol_pts.append({"time": d_str, "value": float(row["volume"]), "color": "rgba(22,163,74,0.45)" if c >= o else "rgba(220,38,38,0.45)"})

    markers = []
    if chosen["is_reversal"] and candles:
        markers.append({
            "time": candles[-1]["time"],
            "position": "belowBar",
            "color": "#0284c7",
            "shape": "arrowUp",
            "text": chosen["pattern"],
        })

    cid = f"swing_lwc_{chosen['symbol'].replace('&', '_')}"
    html = f"""
    <div id="{cid}" style="width:100%; height:{height}px; border:1px solid #e2e8f0; border-radius:8px; overflow:hidden; background:#ffffff;"></div>
    <script src="https://unpkg.com/lightweight-charts@4.2.1/dist/lightweight-charts.standalone.production.js"></script>
    <script>
      (function() {{
        const el = document.getElementById('{cid}');
        if (!el || typeof LightweightCharts === 'undefined') return;
        const chart = LightweightCharts.createChart(el, {{
          width: el.clientWidth, height: {height},
          layout: {{ background: {{ color: '#ffffff' }}, textColor: '#1e293b' }},
          grid: {{ vertLines: {{ color: '#f1f5f9' }}, horzLines: {{ color: '#f1f5f9' }} }},
          rightPriceScale: {{ borderColor: '#cbd5e1' }},
          timeScale: {{ borderColor: '#cbd5e1' }},
        }});
        const cs = chart.addCandlestickSeries({{
          upColor: '#16a34a', downColor: '#dc2626',
          borderUpColor: '#15803d', borderDownColor: '#b91c1c',
          wickUpColor: '#15803d', wickDownColor: '#b91c1c',
        }});
        cs.setData({json.dumps(candles)});
        cs.setMarkers({json.dumps(markers)});
        cs.createPriceLine({{ price: {float(chosen['entry'])}, color: '#1d4ed8', lineWidth: 2, lineStyle: 2, title: 'Entry' }});
        cs.createPriceLine({{ price: {float(chosen['stop_loss'])}, color: '#dc2626', lineWidth: 2, lineStyle: 2, title: 'Swing SL' }});
        cs.createPriceLine({{ price: {float(chosen['target_primary'])}, color: '#16a34a', lineWidth: 2, lineStyle: 2, title: '{chosen["target_note"]}' }});
        const l20 = chart.addLineSeries({{ color: '#0284c7', lineWidth: 2, title: '20 EMA' }});
        l20.setData({json.dumps(e20_pts)});
        const l50 = chart.addLineSeries({{ color: '#f97316', lineWidth: 2, title: '50 EMA' }});
        l50.setData({json.dumps(e50_pts)});
        const vol = chart.addHistogramSeries({{ priceFormat: {{ type: 'volume' }}, priceScaleId: '' }});
        vol.priceScale().applyOptions({{ scaleMargins: {{ top: 0.78, bottom: 0 }} }});
        vol.setData({json.dumps(vol_pts)});
        chart.timeScale().fitContent();
        new ResizeObserver(() => chart.applyOptions({{ width: el.clientWidth }})).observe(el);
      }})();
    </script>
    """
    components.html(html, height=height + 10)


@st.cache_resource(ttl=900, show_spinner=False)
def _load_swing_daily_bundle() -> dict[str, Any]:
    """Fetch & cache daily NSE bars for NIFTY 50 + Nifty 500 universe."""
    return _fetch_swing_daily_bundle(force_refresh=False)


def _fetch_swing_daily_bundle(force_refresh: bool = False) -> dict[str, Any]:
    meta = load_swing_nifty500_meta()
    syms = list(meta.keys())
    all_syms = ["NIFTY 50"] + syms
    hist_map, is_live = get_live_daily_history_batch(all_syms, period="1y", force_refresh=force_refresh)

    nifty_df = hist_map.get("NIFTY 50")
    if nifty_df is None or len(nifty_df) < 55:
        nifty_df = _generate_synthetic_daily_bars("NIFTY 50", base_price=24500.0, num_days=180)

    stock_frames: dict[str, tuple[pd.DataFrame, bool]] = {}
    live_count = 0
    for s in syms:
        df_s = hist_map.get(s)
        has_live = df_s is not None and len(df_s) >= 55
        if has_live:
            live_count += 1
        else:
            df_s = _generate_synthetic_daily_bars(s, base_price=DEFAULT_MOCK_PRICES.get(s, 650.0), num_days=180)
        stock_frames[s] = (df_s, has_live)

    return {
        "meta": meta,
        "syms": syms,
        "nifty_df": nifty_df,
        "stock_frames": stock_frames,
        "is_live": is_live,
        "live_count": live_count,
        "total_universe": len(syms),
        "refreshed_at": datetime.now().strftime("%d %b %Y %H:%M"),
    }


@st.cache_resource(ttl=1800, show_spinner=False)
def _load_swing_backtest_bars(syms_key: tuple[str, ...], period_str: str) -> tuple[dict[str, pd.DataFrame], bool]:
    return get_live_daily_history_batch(list(syms_key), period=period_str, force_refresh=False)


def _evaluate_swing_universe(
    bundle: dict[str, Any],
    rsi_min: float,
    rsi_max: float,
    max_dist_pct: float,
    capital: float,
    risk_pct: float,
    rr_ratio: float,
) -> dict[str, Any]:
    """Run Stage 1 + Stage 2 evaluation across all Nifty 500 daily charts."""
    scanner = SwingPullbackScanner()
    meta = bundle["meta"]
    nifty_df = bundle["nifty_df"]
    nifty_trend = scanner.assess_nifty_market_trend(nifty_df)

    evals: list[dict[str, Any]] = []
    for sym in bundle["syms"]:
        df_s, has_live = bundle["stock_frames"][sym]
        ev = scanner.evaluate_stock_pullback(
            symbol=sym,
            df=df_s,
            nifty_df=nifty_df,
            rsi_min=rsi_min,
            rsi_max=rsi_max,
            max_dist_ema20_pct=max_dist_pct,
            capital=capital,
            risk_pct=risk_pct,
            rr_ratio=rr_ratio,
        )
        if ev is not None:
            comp_name, sector = meta[sym]
            ev["company"] = comp_name
            ev["sector"] = sector
            ev["is_live"] = has_live
            evals.append(ev)

    priority = {"🟢 BUY TRIGGER": 0, "⚠️ TRIGGER (CAUTION)": 1, "🟡 STAGE 1 PULLBACK": 2, "🔵 UPTREND WATCH": 3, "⚪ NEUTRAL / AVOID": 4}
    evals.sort(key=lambda r: (priority.get(r["signal_status"], 5), -r["score"], abs(r["dist_ema20_pct"])))
    return {
        "evals": evals,
        "by_sym": {e["symbol"]: e for e in evals},
        "nifty_trend": nifty_trend,
        "is_live": bundle["is_live"],
        "total_universe": bundle["total_universe"],
        "refreshed_at": bundle["refreshed_at"],
    }


def _push_swing_proposal(chosen: dict[str, Any]) -> None:
    engine = get_paper_engine()
    sym = chosen["symbol"]
    if any(p.symbol == sym for p in engine.proposals):
        st.warning(f"A proposal for **{sym}** is already active in Trade Approvals.")
        return
    prop = SwingPullbackScanner.create_cnc_proposal(chosen)
    engine.proposals.insert(0, prop)
    engine.system_status.pending_approvals = len(engine.proposals)
    st.success(f"Sent **{sym} (BUY {chosen['qty']} CNC)** 20 EMA Pullback proposal to **Trade Approvals**!")
    st.toast(f"{sym} added to Trade Approvals!", icon="🌊")


def _clear_swing_popup() -> None:
    st.session_state["swing_popup_symbol"] = None


@st.dialog("🌊 20 EMA Pullback — Daily Chart, News & Position Plan", width="large", on_dismiss=_clear_swing_popup)
def _show_swing_popup_dialog(chosen: dict[str, Any]) -> None:
    st.markdown("<style>div[role='dialog'] { max-width: 94vw !important; width: 94vw !important; }</style>", unsafe_allow_html=True)
    sym = chosen["symbol"]
    comp = chosen.get("company", sym)
    sector = chosen.get("sector", "Nifty 500")

    st.markdown(
        f"<div style='background:linear-gradient(90deg,#ecfeff 0%,#eff6ff 100%); border:1.5px solid #38bdf8; border-radius:10px; padding:10px 14px; margin-bottom:10px;'>"
        f"<div style='display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;'>"
        f"<div><span style='font-size:1.25rem; font-weight:800; color:#0f172a;'>{comp}</span> "
        f"<span style='font-size:0.95rem; font-weight:700; color:#0369a1;'>{sym} · NSE Daily</span></div>"
        f"<div><span style='background:#0284c7; color:#fff; padding:4px 10px; border-radius:999px; font-weight:700; font-size:0.82rem;'>"
        f"{chosen['signal_status']} · {chosen['pattern']}</span></div></div>"
        f"<div style='margin-top:6px; font-size:0.85rem; color:#334155;'>"
        f"{sector} · Close: <b>₹{chosen['ltp']:,.2f}</b> ({chosen['day_pct']:+.2f}%) · "
        f"20 EMA: <b>₹{chosen['ema20']:,.2f}</b> · 50 EMA: <b>₹{chosen['ema50']:,.2f}</b> · "
        f"RSI(14): <b>{chosen['rsi14']:.1f}</b> · Hold: <b>2–10 Trading Days</b>"
        f"</div></div>",
        unsafe_allow_html=True,
    )

    if chosen["avoid_reasons"]:
        st.warning("⚠️ **Avoid / Caution Flags:** " + " · ".join(chosen["avoid_reasons"]))

    urls = _mom_chart_urls(sym)
    lk1, lk2, lk3, lk4 = st.columns(4)
    lk1.link_button("📈 TradingView", urls["tradingview"], use_container_width=True)
    lk2.link_button("📊 Yahoo Chart", urls["yahoo"], use_container_width=True)
    lk3.link_button("📋 Screener", urls["screener"], use_container_width=True)
    lk4.link_button("🏛️ NSE Quote", urls["nse"], use_container_width=True)

    t_pl, t_tv = st.tabs(["📊 Daily 20/50/200 EMA Chart", "📈 Original Chart (Interactive)"])
    with t_pl:
        st.plotly_chart(_build_swing_daily_fig(chosen, height=470), use_container_width=True, key=f"swing_pop_pl_{sym}")
    with t_tv:
        _render_swing_lightweight_chart(chosen, height=480)

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Confirmation Entry", f"₹{chosen['entry']:,.2f}")
    k2.metric("Swing Stop-Loss", f"₹{chosen['stop_loss']:,.2f}", delta=f"-₹{chosen['risk_per_share']:,.2f}/sh")
    k3.metric("1:1 Target", f"₹{chosen['target_1r']:,.2f}")
    k4.metric("1:2 Target", f"₹{chosen['target_2r']:,.2f}")
    k5.metric("1:3 Target", f"₹{chosen['target_3r']:,.2f}")
    k6.metric("CNC Qty", f"{chosen['qty']} sh", delta=f"Risk {format_inr(chosen['planned_loss'], decimals=0)}")

    if st.button("🚀 Send CNC Swing Proposal to Trade Approvals", key=f"swing_pop_prop_{sym}", type="primary", use_container_width=True):
        _push_swing_proposal(chosen)

    render_stock_news_hub(
        sym,
        company_name=comp,
        key_prefix=f"swing_dlg_{sym}",
        expanded=True,
        context_note=f"Avoid buying right before imminent results/announcements — inspect **{sym}** news across all portals:",
    )


def render_swing_trading_view() -> None:
    """Render the dedicated Swing Trading page with strategy selector (20 EMA Pullback, RSI Momentum, MACD Crossover, Combined Ranking)."""
    st.title("🌊 Swing Trading — NSE Delivery Setups (2–10 Days)")
    st.caption("Select a swing strategy below: 20 EMA Pullback, RSI Momentum (RSI > 50), MACD Crossover (12/26/9), or Combined 3-Strategy Ranking + Excel Report.")

    st.session_state.setdefault("sw_strategy_selector", "1. 20 EMA Pullback Strategy")
    active_swing = st.session_state["sw_strategy_selector"]

    st.markdown("#### Select Swing Strategy")
    sc1, sc2, sc3, sc4 = st.columns(4)
    is_pb = active_swing == "1. 20 EMA Pullback Strategy"
    is_rsi = active_swing == "2. RSI Momentum Strategy"
    is_macd = active_swing == "3. MACD Crossover Strategy"
    is_comb = active_swing in ("3. Combined Signal (Pullback + RSI > 50)", "4. Combined Ranking (All 3 + Excel)")

    with sc1:
        b1 = "2.5px solid #0284c7; box-shadow: 0 4px 14px rgba(2,132,199,0.18)" if is_pb else "1.5px solid #7dd3fc"
        st.markdown(
            f"<div style='background:linear-gradient(135deg,#ecfeff 0%,#eff6ff 100%); border:{b1}; border-radius:12px; padding:12px 14px; margin-bottom:6px;'>"
            f"<div style='display:flex; justify-content:space-between; align-items:center;'>"
            f"<span style='font-size:1.00rem; font-weight:800; color:#0369a1;'>🌊 1. 20 EMA Pullback</span>"
            f"<span style='background:{'#0284c7' if is_pb else '#64748b'}; color:#fff; padding:2px 8px; border-radius:999px; font-size:0.68rem; font-weight:700;'>"
            f"{'ACTIVE' if is_pb else 'PULLBACK'}</span></div>"
            f"<div style='margin-top:5px; font-size:0.79rem; color:#1e293b;'>Buy corrections to the <b>20 EMA</b> with Hammer / Engulfing reversal candle.</div></div>",
            unsafe_allow_html=True,
        )
        if st.button("✅ Active: 20 EMA Pullback" if is_pb else "🌊 Open 20 EMA Pullback", key="sw_pick_pb", type="primary" if is_pb else "secondary", use_container_width=True):
            st.session_state["sw_strategy_selector"] = "1. 20 EMA Pullback Strategy"
            st.rerun()

    with sc2:
        b2 = "2.5px solid #059669; box-shadow: 0 4px 14px rgba(5,150,105,0.18)" if is_rsi else "1.5px solid #6ee7b7"
        st.markdown(
            f"<div style='background:linear-gradient(135deg,#ecfdf5 0%,#eef2ff 100%); border:{b2}; border-radius:12px; padding:12px 14px; margin-bottom:6px;'>"
            f"<div style='display:flex; justify-content:space-between; align-items:center;'>"
            f"<span style='font-size:1.00rem; font-weight:800; color:#065f46;'>📈 2. RSI Momentum</span>"
            f"<span style='background:{'#059669' if is_rsi else '#64748b'}; color:#fff; padding:2px 8px; border-radius:999px; font-size:0.68rem; font-weight:700;'>"
            f"{'ACTIVE' if is_rsi else 'RSI > 50'}</span></div>"
            f"<div style='margin-top:5px; font-size:0.79rem; color:#1e293b;'>Catch improving momentum as <b>RSI(14) crosses above 50</b> in an uptrend.</div></div>",
            unsafe_allow_html=True,
        )
        if st.button("✅ Active: RSI Momentum" if is_rsi else "📈 Open RSI Momentum", key="sw_pick_rsi", type="primary" if is_rsi else "secondary", use_container_width=True):
            st.session_state["sw_strategy_selector"] = "2. RSI Momentum Strategy"
            st.rerun()

    with sc3:
        b3m = "2.5px solid #4f46e5; box-shadow: 0 4px 14px rgba(79,70,229,0.18)" if is_macd else "1.5px solid #a5b4fc"
        st.markdown(
            f"<div style='background:linear-gradient(135deg,#eef2ff 0%,#ecfeff 100%); border:{b3m}; border-radius:12px; padding:12px 14px; margin-bottom:6px;'>"
            f"<div style='display:flex; justify-content:space-between; align-items:center;'>"
            f"<span style='font-size:1.00rem; font-weight:800; color:#3730a3;'>📉 3. MACD Crossover</span>"
            f"<span style='background:{'#4f46e5' if is_macd else '#64748b'}; color:#fff; padding:2px 8px; border-radius:999px; font-size:0.68rem; font-weight:700;'>"
            f"{'ACTIVE' if is_macd else '12/26/9'}</span></div>"
            f"<div style='margin-top:5px; font-size:0.79rem; color:#1e293b;'>Bullish <b>MACD &gt; Signal</b> above rising 50 EMA (Type 1 &amp; Type 2 + Excel).</div></div>",
            unsafe_allow_html=True,
        )
        if st.button("✅ Active: MACD Crossover" if is_macd else "📉 Open MACD Crossover", key="sw_pick_macd", type="primary" if is_macd else "secondary", use_container_width=True):
            st.session_state["sw_strategy_selector"] = "3. MACD Crossover Strategy"
            st.rerun()

    with sc4:
        b4 = "2.5px solid #ea580c; box-shadow: 0 4px 14px rgba(234,88,12,0.18)" if is_comb else "1.5px solid #fdba74"
        st.markdown(
            f"<div style='background:linear-gradient(135deg,#fff7ed 0%,#dcfce7 100%); border:{b4}; border-radius:12px; padding:12px 14px; margin-bottom:6px;'>"
            f"<div style='display:flex; justify-content:space-between; align-items:center;'>"
            f"<span style='font-size:1.00rem; font-weight:800; color:#9a3412;'>🔥 4. Combined Ranking</span>"
            f"<span style='background:{'#ea580c' if is_comb else '#64748b'}; color:#fff; padding:2px 8px; border-radius:999px; font-size:0.68rem; font-weight:700;'>"
            f"{'ACTIVE' if is_comb else 'ALL 3 + XLS'}</span></div>"
            f"<div style='margin-top:5px; font-size:0.79rem; color:#1e293b;'>Rank <b>Pullback + RSI + MACD</b> side-by-side &amp; download Excel workbook.</div></div>",
            unsafe_allow_html=True,
        )
        if st.button("✅ Active: Combined Ranking" if is_comb else "🔥 Open Combined Ranking", key="sw_pick_comb", type="primary" if is_comb else "secondary", use_container_width=True):
            st.session_state["sw_strategy_selector"] = "4. Combined Ranking (All 3 + Excel)"
            st.rerun()

    with st.container(border=True):
        c1, c2, c3, c4, c5 = st.columns([1.0, 0.9, 1.0, 1.0, 0.9])
        with c1:
            capital = float(st.number_input("Trading Capital (₹)", min_value=10000, max_value=10000000, value=200000, step=25000, key="sw_cap"))
        with c2:
            risk_pct = float(st.slider("Risk per Trade (%)", min_value=0.25, max_value=2.0, value=0.50, step=0.25, key="sw_risk_pct"))
        with c3:
            rsi_band = st.slider("Healthy RSI(14) Zone", min_value=40, max_value=75, value=(50, 65), step=1, key="sw_rsi_band")
        with c4:
            max_dist = float(st.slider("Max Pullback Dist to 20 EMA (%)", min_value=1.0, max_value=5.0, value=2.5, step=0.5, key="sw_dist"))
        with c5:
            rr_tgt = float(st.slider("Target R:R", min_value=1.5, max_value=3.0, value=2.0, step=0.5, key="sw_rr"))

    if is_rsi:
        render_rsi_momentum_section(
            bundle_loader=_load_swing_daily_bundle,
            bundle_clearer=_load_swing_daily_bundle.clear,
            bt_bars_loader=_load_swing_backtest_bars,
            bt_years_map=_SWING_BT_YEARS,
            synthetic_fallback_fn=_generate_synthetic_daily_bars,
            proposal_pusher=_push_swing_proposal,
            capital=capital,
            risk_pct=risk_pct,
            rr_tgt=rr_tgt,
        )
        return

    if is_macd:
        render_macd_crossover_section(
            bundle_loader=_load_swing_daily_bundle,
            bundle_clearer=_load_swing_daily_bundle.clear,
            bt_bars_loader=_load_swing_backtest_bars,
            bt_years_map=_SWING_BT_YEARS,
            synthetic_fallback_fn=_generate_synthetic_daily_bars,
            proposal_pusher=_push_swing_proposal,
            capital=capital,
            risk_pct=risk_pct,
            rr_tgt=rr_tgt,
        )
        return

    if is_comb:
        render_combined_swing_section(
            bundle_loader=_load_swing_daily_bundle,
            bundle_clearer=_load_swing_daily_bundle.clear,
            bt_bars_loader=_load_swing_backtest_bars,
            bt_years_map=_SWING_BT_YEARS,
            synthetic_fallback_fn=_generate_synthetic_daily_bars,
            proposal_pusher=_push_swing_proposal,
            capital=capital,
            risk_pct=risk_pct,
            rsi_band=rsi_band,
            max_dist=max_dist,
            rr_tgt=rr_tgt,
        )
        return

    tab_guide, tab_scan, tab_bt = st.tabs([
        "📘 Strategy Playbook, Diagrams & Sizing Calculator",
        "🔍 2-Stage Daily Nifty 500 Scanner",
        "⏮️ 20 EMA Pullback Backtest (2021–2026)",
    ])

    with tab_guide:
        st.markdown(
            "<div style='background:linear-gradient(135deg,#ecfeff 0%,#eff6ff 100%); border:1.5px solid #38bdf8; border-radius:12px; padding:14px 18px; margin-bottom:12px;'>"
            "<div style='display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;'>"
            "<span style='font-size:1.15rem; font-weight:800; color:#0369a1;'>1. What is the 20 EMA Pullback Strategy?</span>"
            "<span style='background:#0284c7; color:#fff; padding:3px 10px; border-radius:999px; font-size:0.78rem; font-weight:700;'>"
            "Daily Chart · Dynamic Support · Hold 2–10 Trading Days</span></div>"
            "<div style='margin-top:8px; font-size:0.90rem; color:#1e293b;'>"
            "• <b>20 EMA (Short-term momentum)</b>: last 20 trading days weighted toward recent prices — acts as <b>dynamic support</b> in strong uptrends.<br>"
            "• <b>50 EMA (Medium-term trend)</b> &amp; <b>200 EMA (Long-term trend)</b>: filter out weak/downtrending stocks.<br>"
            "• Instead of chasing extended rallies, wait for a healthy pullback toward the 20 EMA and enter only when buyers confirm."
            "</div></div>",
            unsafe_allow_html=True,
        )

        st.markdown("### 2. Step-by-Step Rules (Conditions 1 to 6)")
        s1, s2, s3, s4 = st.columns(4)
        with s1:
            st.markdown(
                "<div style='background:#eff6ff; border:1px solid #93c5fd; border-radius:10px; padding:12px; height:100%;'>"
                "<div style='font-weight:700; color:#1d4ed8;'>1️⃣ Established Uptrend</div>"
                "<div style='font-size:0.84rem; color:#334155; margin-top:4px;'>"
                "• Price <b>&gt; 20 EMA &gt; 50 EMA</b><br>• <b>50 EMA rising</b><br>• <b>RSI(14): 50–70</b> (50–65 best)<br>"
                "<i>Ex: Price ₹520, 20 EMA ₹500, 50 EMA ₹470, RSI 62 → wait for ₹500 pullback.</i>"
                "</div></div>",
                unsafe_allow_html=True,
            )
        with s2:
            st.markdown(
                "<div style='background:#f0fdfa; border:1px solid #5eead4; border-radius:10px; padding:12px; height:100%;'>"
                "<div style='font-weight:700; color:#0f766e;'>2️⃣ Wait for 2–5D Pullback</div>"
                "<div style='font-size:0.84rem; color:#334155; margin-top:4px;'>"
                "Temporary drop toward 20 EMA (<i>₹480 → ₹530 → ₹520 → ₹510 → ₹503</i>) with <b>lower volume</b>. Never buy blindly on first touch."
                "</div></div>",
                unsafe_allow_html=True,
            )
        with s3:
            st.markdown(
                "<div style='background:#fefce8; border:1px solid #fde047; border-radius:10px; padding:12px; height:100%;'>"
                "<div style='font-weight:700; color:#a16207;'>3️⃣ Bullish Reversal Candle</div>"
                "<div style='font-size:0.84rem; color:#334155; margin-top:4px;'>"
                "• <b>Hammer</b> (long lower shadow)<br>• <b>Bullish Engulfing</b><br>• <b>Strong Bullish Candle</b> near 20 EMA + above-average volume."
                "</div></div>",
                unsafe_allow_html=True,
            )
        with s4:
            st.markdown(
                "<div style='background:#f0fdf4; border:1px solid #86efac; border-radius:10px; padding:12px; height:100%;'>"
                "<div style='font-weight:700; color:#15803d;'>4️⃣ Entry, Swing SL & 2R</div>"
                "<div style='font-size:0.84rem; color:#334155; margin-top:4px;'>"
                "• <b>Entry</b> above reversal high (<i>₹509</i>)<br>• <b>SL</b> below swing low (<i>₹494</i>)<br>• <b>Target</b>: <b>1:2 (₹539)</b> or prev swing high; skip large gap-ups."
                "</div></div>",
                unsafe_allow_html=True,
            )

        d1, d2 = st.columns(2)
        with d1:
            st.plotly_chart(_build_pullback_textbook_diagram(), use_container_width=True, key="sw_diag_tb")
        with d2:
            st.plotly_chart(_build_reversal_patterns_diagram(), use_container_width=True, key="sw_diag_pat")

        st.markdown("### 3. Position Sizing Calculator (`Quantity = (Capital × Risk %) / (Entry − Stop-Loss)`)")
        with st.container(border=True):
            pc1, pc2, pc3, pc4 = st.columns(4)
            with pc1:
                calc_cap = float(st.number_input("Capital (₹)", min_value=10000.0, value=capital, step=25000.0, key="sw_calc_cap"))
            with pc2:
                calc_rpct = float(st.number_input("Risk %", min_value=0.1, max_value=5.0, value=risk_pct, step=0.25, key="sw_calc_rpct"))
            with pc3:
                calc_ent = float(st.number_input("Planned Entry (₹)", min_value=1.0, value=509.0, step=1.0, key="sw_calc_ent"))
            with pc4:
                calc_sl = float(st.number_input("Swing Stop-Loss (₹)", min_value=0.5, value=494.0, step=1.0, key="sw_calc_sl"))

            sz = SwingPullbackScanner.calculate_position_size(calc_cap, calc_rpct, calc_ent, calc_sl)
            rps = sz["risk_per_share"]
            m1, m2, m3, m4, m5, m6 = st.columns(6)
            m1.metric("Max Risk Budget", format_inr(sz["risk_budget"], decimals=0))
            m2.metric("Risk / Share", f"₹{rps:,.2f}")
            m3.metric("Quantity (Shares)", f"{sz['qty']} sh")
            m4.metric("Investment", format_inr(sz["investment"], decimals=0))
            m5.metric("Max Planned Loss", format_inr(sz["planned_loss"], decimals=0))
            m6.metric("2R Target & Profit", f"₹{calc_ent + 2 * rps:,.2f}", delta=f"+{format_inr(sz['qty'] * 2 * rps, decimals=0)}")

        f_col, a_col = st.columns(2)
        with f_col:
            st.markdown("### 4. Accuracy Filters & Recommended Backtest Rules")
            st.dataframe(
                pd.DataFrame([
                    {"Parameter": "Chart & Trend", "Rule": "Daily · 20 EMA > 50 EMA · Testing 20 EMA"},
                    {"Parameter": "RSI(14)", "Rule": "50–65 (not overbought > 70)"},
                    {"Parameter": "Pullback", "Rule": "2–5 candles on lower volume"},
                    {"Parameter": "Reversal & Vol", "Rule": "Bullish Engulfing / Hammer / Strong Candle + Vol ≥ 20D Avg"},
                    {"Parameter": "Entry & Stop-Loss", "Rule": "Above reversal candle high · Below swing low"},
                    {"Parameter": "Target, Risk & Hold", "Rule": "2R (or prev swing high) · 0.5% risk · Max 10 trading days"},
                ]),
                use_container_width=True,
                hide_index=True,
            )
        with a_col:
            st.markdown(
                "<div style='background:#fef2f2; border:1.5px solid #fca5a5; border-radius:10px; padding:14px; margin-top:24px;'>"
                "<div style='font-weight:800; color:#b91c1c; font-size:1.0rem;'>⛔ Avoid Buying When:</div>"
                "<div style='margin-top:8px; font-size:0.88rem; color:#1e293b;'>"
                "• <b>NIFTY</b> is experiencing a strong sell-off.<br>"
                "• The stock has <b>broken below its 50 EMA</b>.<br>"
                "• The pullback has <b>unusually high selling volume</b>.<br>"
                "• <b>Results or major corporate announcements</b> are imminent (check News Links tab).<br>"
                "• <b>Overhead resistance</b> is too close to allow a 2R move."
                "</div></div>",
                unsafe_allow_html=True,
            )

    with tab_scan:
        hc1, hc2 = st.columns([3.0, 1.0])
        with hc1:
            if "swing_eval_bundle" not in st.session_state:
                with st.spinner("Running 2-Stage Daily 20 EMA Pullback Scan across Nifty 500..."):
                    raw_b = _load_swing_daily_bundle()
                    st.session_state["swing_eval_bundle"] = _evaluate_swing_universe(
                        raw_b, rsi_band[0], rsi_band[1], max_dist, capital, risk_pct, rr_tgt
                    )
            s_bundle = st.session_state["swing_eval_bundle"]
            mode_dot = "🟢 Live NSE Daily Bars" if s_bundle["is_live"] else "🟡 Offline Baseline Daily Bars"
            st.caption(f"{mode_dot} • Refreshed: **{s_bundle['refreshed_at']}** • Parameters: `RSI {rsi_band[0]}–{rsi_band[1]}` · `Risk {risk_pct:.2f}%` of `{format_inr(capital, decimals=0)}`")
        with hc2:
            if st.button("🔄 Refresh / Apply Rules", key="sw_refresh_btn", use_container_width=True):
                _load_swing_daily_bundle.clear()
                raw_b = _load_swing_daily_bundle()
                st.session_state["swing_eval_bundle"] = _evaluate_swing_universe(
                    raw_b, rsi_band[0], rsi_band[1], max_dist, capital, risk_pct, rr_tgt
                )
                st.rerun()

        nt = s_bundle["nifty_trend"]
        if nt["selloff"]:
            st.error(f"🔴 **Market Filter — NIFTY 50 Sell-Off Warning:** NIFTY {nt['close']:,.2f} ({nt['day_pct']:+.2f}%) vs 20 EMA {nt['ema20']:,.2f}. Avoid aggressive pullback buys!")
        elif nt["is_bullish"]:
            st.success(f"🟢 **Market Filter — NIFTY 50 Bullish:** NIFTY {nt['close']:,.2f} ({nt['day_pct']:+.2f}%) above 20 EMA {nt['ema20']:,.2f} & 50 EMA {nt['ema50']:,.2f}.")
        else:
            st.warning(f"🟡 **Market Filter — NIFTY 50 Sideways:** NIFTY {nt['close']:,.2f} ({nt['day_pct']:+.2f}%). Be selective and enforce Stage 2 volume.")

        evals = s_bundle["evals"]
        by_sym = s_bundle["by_sym"]
        triggers = [e for e in evals if e["signal_status"] == "🟢 BUY TRIGGER"]
        stage1_pbs = [e for e in evals if "STAGE 1" in e["signal_status"]]
        cautions = [e for e in evals if "CAUTION" in e["signal_status"]]

        sk1, sk2, sk3, sk4, sk5 = st.columns(5)
        sk1.metric("Nifty 500 Scanned", f"{len(evals)}/{s_bundle['total_universe']}")
        sk2.metric("🟢 Stage 2 Buy Triggers", len(triggers))
        sk3.metric("🟡 Stage 1 Pullbacks", len(stage1_pbs))
        sk4.metric("⚠️ Trigger (Caution)", len(cautions))
        sk5.metric("Stage 1+2 Shortlist", len(triggers) + len(stage1_pbs) + len(cautions))

        fc1, fc2, fc3 = st.columns([1.3, 1.1, 1.4])
        with fc1:
            st_flt = st.selectbox(
                "Stage / Pattern Filter",
                ["All Nifty 500", "Stage 2: 🟢 BUY TRIGGER Only", "Stage 1 + Stage 2 Shortlist", "Hammer", "Bullish Engulfing", "Strong Bullish Candle"],
                index=0,
                key="sw_status_flt",
            )
        with fc2:
            secs = ["All Sectors"] + sorted({e["sector"] for e in evals if e.get("sector")})
            sec_flt = st.selectbox("Sector", secs, key="sw_sec_flt")
        with fc3:
            q_flt = st.text_input("Search Symbol or Company", placeholder="e.g. HDFCBANK, TITAN, TRENT...", key="sw_search").strip().upper()

        filtered = []
        for e in evals:
            if st_flt == "Stage 2: 🟢 BUY TRIGGER Only" and e["signal_status"] != "🟢 BUY TRIGGER":
                continue
            elif st_flt == "Stage 1 + Stage 2 Shortlist" and e["signal_status"] not in ("🟢 BUY TRIGGER", "⚠️ TRIGGER (CAUTION)", "🟡 STAGE 1 PULLBACK"):
                continue
            elif st_flt in ("Hammer", "Bullish Engulfing", "Strong Bullish Candle") and e["pattern"] != st_flt:
                continue
            if sec_flt != "All Sectors" and e["sector"] != sec_flt:
                continue
            if q_flt and q_flt not in e["symbol"] and q_flt not in e["company"].upper():
                continue
            filtered.append(e)

        shortlist_rows = [
            {
                "Symbol": ev["symbol"],
                "Company": ev["company"],
                "Sector": ev["sector"],
                "Status": ev["signal_status"],
                "Score": ev["score"],
                "Pattern": ev["pattern"],
                "Close (₹)": ev["ltp"],
                "20 EMA (₹)": ev["ema20"],
                "50 EMA (₹)": ev["ema50"],
                "Dist 20EMA": f"{ev['dist_ema20_pct']:+.2f}%",
                "RSI(14)": ev["rsi14"],
                "PB Days": ev["pullback_bars"],
                "Rev Vol": f"{ev['rev_vol_ratio']:.2f}×",
                "RS vs Nifty": f"{ev['rel_strength_pct']:+.1f}%",
                "Entry (₹)": ev["entry"],
                "Swing SL (₹)": ev["stop_loss"],
                "2R Target (₹)": ev["target_2r"],
                "Qty": ev["qty"],
                "Risk (₹)": ev["planned_loss"],
            }
            for ev in filtered
        ]

        st.caption(f"Showing **{len(filtered)}** of **{len(evals)}** Nifty 500 stocks · Click a row or use selector below to inspect chart & news")
        if shortlist_rows:
            dl_df = pd.DataFrame(shortlist_rows)
            styled = dl_df.style.map(_style_pullback_status, subset=["Status"])
            tbl_ev = st.dataframe(
                styled,
                use_container_width=True,
                hide_index=True,
                height=420,
                on_select="rerun",
                selection_mode="single-row",
                key="swing_scanner_grid",
            )
            sel_r = tbl_ev.selection.get("rows", []) if tbl_ev else []
            if sel_r and 0 <= sel_r[0] < len(filtered):
                c_sym = filtered[sel_r[0]]["symbol"]
                if st.session_state.get("_sw_last_row") != c_sym:
                    st.session_state["_sw_last_row"] = c_sym
                    st.session_state["swing_selected_symbol"] = c_sym
                    st.session_state["swing_popup_symbol"] = c_sym

            dl_c1, dl_c2, _ = st.columns([1.2, 1.2, 1.8])
            dl_c1.download_button(
                "📊 Download Excel Shortlist (.xlsx)",
                data=export_swing_excel_bytes({"20EMA_Pullback_Shortlist": dl_df}),
                file_name=f"swing_20ema_pullback_shortlist_{datetime.now().strftime('%Y%m%d')}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key="sw_shortlist_xlsx",
                use_container_width=True,
            )
            dl_c2.download_button(
                "⬇️ Download CSV",
                data=dl_df.to_csv(index=False).encode("utf-8"),
                file_name=f"swing_20ema_pullback_shortlist_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv",
                key="sw_shortlist_dl",
                use_container_width=True,
            )

        pick_pool = [e["symbol"] for e in (filtered if filtered else evals)]
        if pick_pool:
            st.markdown("---")
            st.markdown("### Inspect Daily 20/50/200 EMA Chart, Position Size & News")
            if st.session_state.get("swing_selected_symbol") not in by_sym:
                st.session_state["swing_selected_symbol"] = pick_pool[0]

            ic1, ic2, ic3 = st.columns([1.8, 1.1, 1.1])
            with ic1:
                chosen_sym = st.selectbox(
                    "Select Nifty 500 Stock",
                    pick_pool,
                    index=pick_pool.index(st.session_state["swing_selected_symbol"]) if st.session_state["swing_selected_symbol"] in pick_pool else 0,
                    format_func=lambda s: f"{s} ({by_sym[s]['signal_status']} · {by_sym[s]['pattern']} · Score {by_sym[s]['score']})",
                    key="swing_picker",
                )
                st.session_state["swing_selected_symbol"] = chosen_sym
            chosen = by_sym[chosen_sym]
            with ic2:
                st.write("")
                if st.button("🖥️ View Full Chart & Rules Popup", key="sw_open_pop", type="primary", use_container_width=True):
                    st.session_state["swing_popup_symbol"] = chosen_sym
            with ic3:
                st.write("")
                if st.button("🚀 Send CNC to Trade Approvals", key=f"sw_prop_{chosen_sym}", use_container_width=True):
                    _push_swing_proposal(chosen)

            c_ch, c_pl = st.columns([2.2, 1.0])
            with c_ch:
                st.plotly_chart(_build_swing_daily_fig(chosen, height=450), use_container_width=True, key=f"sw_inline_plt_{chosen_sym}")
            with c_pl:
                st.markdown(f"#### **{chosen['symbol']}** — {chosen['signal_status']}")
                st.caption(f"🕯️ **{chosen['pattern']}** • RSI(14): `{chosen['rsi14']:.1f}` • PB: `{chosen['pullback_bars']}D`")
                st.metric("Buy Above (Entry)", f"₹{chosen['entry']:,.2f}")
                s1, s2 = st.columns(2)
                s1.metric("Swing SL", f"₹{chosen['stop_loss']:,.2f}")
                s2.metric(chosen["target_note"], f"₹{chosen['target_primary']:,.2f}")
                st.info(
                    f"🧮 **Position Sizing ({risk_pct:.2f}% Risk on {format_inr(capital, decimals=0)}):**\n\n"
                    f"• Qty: **{chosen['qty']} CNC shares**\n\n"
                    f"• Investment: **{format_inr(chosen['investment'], decimals=0)}**\n\n"
                    f"• Max Loss: **{format_inr(chosen['planned_loss'], decimals=0)}** (`1:1 ₹{chosen['target_1r']:,.1f}` · `1:2 ₹{chosen['target_2r']:,.1f}` · `1:3 ₹{chosen['target_3r']:,.1f}`)"
                )
                chk = chosen["checks"]
                st.caption(
                    f"Uptrend 20>50: {'✅' if chk['uptrend_20_50'] else '⬜'} · "
                    f"Near 20 EMA: {'✅' if chk['near_20ema'] else '⬜'} · "
                    f"Low-Vol PB: {'✅' if chk['pb_vol_low'] else '⬜'} · "
                    f"Reversal Candle: {'✅' if chk['bull_reversal'] else '⬜'}"
                )

            render_stock_news_hub(
                chosen_sym,
                company_name=chosen.get("company", chosen_sym),
                key_prefix=f"sw_inline_{chosen_sym}",
                expanded=True,
                context_note=f"Check results / announcements before placing swing order for **{chosen_sym}**:",
            )

        pop_sym = st.session_state.get("swing_popup_symbol")
        if pop_sym and pop_sym in by_sym:
            _show_swing_popup_dialog(by_sym[pop_sym])

    with tab_bt:
        st.markdown("### ⏮️ 20 EMA Pullback Strategy Backtest (Daily Charts · 2–10 Trading Days)")
        st.caption("Tests Stage 1 + Stage 2 rules with next-day confirmation entry above reversal high, swing-low SL, 2R target & 10-day max hold.")

        meta_map = load_swing_nifty500_meta()
        b1, b2, b3, b4, b5 = st.columns([1.4, 1.3, 0.9, 1.0, 1.0])
        with b1:
            yr_opt = st.selectbox("Select Year / Period", list(_SWING_BT_YEARS.keys()), index=0, key="sw_bt_yr")
        with b2:
            un_opt = st.selectbox(
                "Stock Universe",
                ["Top 25 Nifty 500 Leaders", "Top 50 Nifty 500", "Top 100 Nifty 500", "Top 250 Nifty 500", "All 500 Nifty Stocks"],
                index=0,
                key="sw_bt_univ",
            )
        with b3:
            max_hold = int(st.slider("Max Hold (Days)", min_value=5, max_value=15, value=10, step=1, key="sw_bt_hold"))
        with b4:
            req_vol = st.checkbox("Require Vol ≥ 20D Avg", value=False, key="sw_bt_vol")
        with b5:
            skip_gaps = st.checkbox("Skip Large Gap-Ups", value=True, key="sw_bt_gap")

        yr_val, period_str, res_desc, by_year = _SWING_BT_YEARS[yr_opt]
        top_n = 25 if "25 " in un_opt else (50 if "50 " in un_opt else (100 if "100 " in un_opt else (250 if "250 " in un_opt else 501)))
        bt_syms = list(meta_map.keys())[:top_n]
        scanner = SwingPullbackScanner()

        if st.button("🚀 Run 20 EMA Pullback Backtest", key="sw_bt_run", type="primary"):
            with st.spinner(f"Backtesting 20 EMA Pullback across {len(bt_syms)} NSE stocks ({yr_opt})..."):
                bars_hist, _ = _load_swing_backtest_bars(tuple(bt_syms), period_str)
                all_trades = []
                for sym in bt_syms:
                    sdf = bars_hist.get(sym)
                    if sdf is None or len(sdf) < 60:
                        sdf = _generate_synthetic_daily_bars(sym, base_price=DEFAULT_MOCK_PRICES.get(sym, 650.0), num_days=250)
                    tr = scanner.backtest_symbol_pullback(
                        symbol=sym,
                        df=sdf,
                        year=yr_val,
                        rsi_min=rsi_band[0],
                        rsi_max=rsi_band[1],
                        max_dist_ema20_pct=max_dist,
                        capital=capital,
                        risk_pct=risk_pct,
                        rr_ratio=rr_tgt,
                        max_hold_days=max_hold,
                        require_rev_vol=req_vol,
                        skip_gap_ups=skip_gaps,
                    )
                    all_trades.extend(tr)

                st.session_state["sw_bt_summary"] = scanner.aggregate_backtest(
                    trades=all_trades,
                    year_label=yr_opt,
                    rules_label=f"RSI {rsi_band[0]}–{rsi_band[1]} | 1:{rr_tgt:g}R | Hold≤{max_hold}D | Risk {risk_pct:.2f}%",
                    universe_label=f"{un_opt} ({len(bt_syms)} stocks)",
                    stocks_tested=len(bt_syms),
                    group_by_year=by_year,
                )

        ssum: PullbackBacktestSummary | None = st.session_state.get("sw_bt_summary")
        if ssum is None:
            st.info("👆 Select your **Year**, **Universe**, and click **🚀 Run 20 EMA Pullback Backtest** to evaluate performance.")
            return

        if ssum.total_trades == 0:
            st.warning("No matching 20 EMA Pullback trades triggered for those filters. Try widening RSI/distance sliders and re-running.")
            return

        mk1, mk2, mk3, mk4, mk5, mk6 = st.columns(6)
        mk1.metric("Total Swing Trades", ssum.total_trades)
        mk2.metric("Win Rate", f"{ssum.win_rate_pct:.1f}%")
        mk3.metric("Profit Factor", f"{ssum.profit_factor:.2f}")
        mk4.metric("Net P&L (₹)", format_inr(ssum.total_pnl_inr))
        mk5.metric("Avg R / Hold", f"{ssum.avg_r_multiple:+.2f}R", delta=f"{ssum.avg_holding_days:.1f} days")
        mk6.metric("Max Drawdown", format_inr(-ssum.max_drawdown_inr))

        eq_df = pd.DataFrame(ssum.equity_curve)
        if not eq_df.empty:
            fig_eq = go.Figure(
                go.Scatter(
                    x=eq_df["date"], y=eq_df["cum_pnl_inr"], mode="lines+markers", fill="tozeroy",
                    line=dict(color="#0284c7" if ssum.total_pnl_inr >= 0 else "#dc2626", width=2.2),
                    fillcolor="rgba(2,132,199,0.12)" if ssum.total_pnl_inr >= 0 else "rgba(220,38,38,0.12)",
                    name="Cumulative P&L (₹)",
                )
            )
            fig_eq.add_hline(y=0, line_dash="dot", line_color="#94a3b8")
            fig_eq.update_layout(title=f"20 EMA Pullback Swing Equity Curve (₹) — {ssum.year_label}", height=320, margin=dict(l=8, r=12, t=36, b=16), template="plotly_white")
            st.plotly_chart(fig_eq, use_container_width=True, key="sw_bt_eq_plt")

        pc1, pc2 = st.columns(2)
        with pc1:
            st.markdown("#### 📅 Period Breakdown")
            st.dataframe(pd.DataFrame(ssum.period_breakdown), use_container_width=True, hide_index=True, height=260)
        with pc2:
            st.markdown("#### 🏆 Stock Leaderboard")
            st.dataframe(pd.DataFrame(ssum.stock_leaderboard), use_container_width=True, hide_index=True, height=260)

        log_df = pd.DataFrame([
            {
                "Symbol": t.symbol, "Entry Date": t.entry_date, "Exit Date": t.exit_date,
                "Pattern": t.pattern, "Entry (₹)": t.entry_price, "SL (₹)": t.stop_loss,
                "Target (₹)": t.target_price, "Exit (₹)": t.exit_price, "Qty": t.qty,
                "Hold (D)": t.holding_days, "Exit Reason": t.exit_reason,
                "P&L (₹)": t.pnl_inr, "R": f"{t.r_multiple:+.2f}R",
            }
            for t in ssum.trades
        ])
        st.dataframe(log_df, use_container_width=True, hide_index=True, height=340)
        st.download_button(
            "⬇️ Download 20 EMA Pullback Backtest CSV",
            data=log_df.to_csv(index=False).encode("utf-8"),
            file_name=f"swing_20ema_backtest_{period_str}.csv",
            mime="text/csv",
            key="sw_bt_csv_dl",
        )


if not os.environ.get("PYTEST_CURRENT_TEST"):
    render_swing_trading_view()
