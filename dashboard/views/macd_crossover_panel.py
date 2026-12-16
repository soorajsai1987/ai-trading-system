"""
MACD Crossover Strategy (12, 26, 9) UI Panel — NSE Daily Swing Trading (2–10 Days).

Includes:
- Complete interactive guide & diagrams (12/26/9 EMA, Signal Line, Histogram, Zero Line)
- Type 1 (Below Zero) vs Type 2 (Above Zero) education + SAIL-style Position Sizing Calculator
- Daily Nifty 500 MACD Crossover Scanner (BUY SIGNAL / BUY WATCH / REJECT)
- Multi-sheet Excel (.xlsx) & CSV report generator
- Full interactive Plotly (Price + 20/50 EMA + Vol + MACD) + TradingView Lightweight Canvas + Popup Modal
- Independent MACD Backtester with Type 1 vs Type 2 & 3-Strategy Comparison.
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from dashboard.paper_engine import format_inr
from dashboard.views.momentum_trading_panel import _mom_chart_urls
from dashboard.views.rsi_momentum_panel import (
    _SWING_TF_BARS,
    _render_backtest_eval_section,
    _render_swing_lwc_chart,
    _style_rsi_signal,
    export_swing_excel_bytes,
)
from dashboard.views.stock_news_links import render_stock_news_hub
import strategies.equity.swing_pullback_scanner as _swing_mod

SwingPullbackScanner = _swing_mod.SwingPullbackScanner

_MACD_SWING_PANEL_VERSION = 2


def _style_macd_cell(val: Any) -> str:
    txt = str(val)
    if "BUY SIGNAL" in txt or "Strong" in txt or "Triple Confluence" in txt:
        return "background-color: #dcfce7; color: #166534; font-weight: 700"
    if "BUY WATCH" in txt or "Good" in txt or "Above Zero" in txt or "Dual Confluence" in txt:
        return "background-color: #fef9c3; color: #854d0e; font-weight: 700"
    if "REJECT" in txt or "Weak" in txt:
        return "background-color: #f1f5f9; color: #475569"
    return _style_rsi_signal(val)


def _build_macd_textbook_diagram() -> go.Figure:
    """Visual diagram: Rising 50 EMA trend filter + MACD(12,26,9) Bullish Crossover + 2R SAIL example."""
    days = [f"D{i}" for i in range(1, 21)]
    px = [482, 485, 488, 492, 496, 494, 491, 488, 485, 486, 489, 493, 498, 503, 509, 516, 524, 532, 540, 548]
    ema50 = [476 + i * 0.9 for i in range(20)]
    macd_l = [-4.2, -3.9, -3.6, -3.3, -2.9, -3.1, -3.4, -3.6, -3.5, -2.8, -2.1, -1.5, -0.6, 0.4, 1.3, 2.2, 3.0, 3.6, 4.1, 4.5]
    sig_l = [-3.0, -3.1, -3.1, -3.0, -2.8, -2.7, -2.6, -2.5, -2.3, -2.2, -2.0, -1.9, -1.6, -1.1, -0.6, 0.0, 0.7, 1.3, 1.9, 2.5]
    hist = [round(m - s, 2) for m, s in zip(macd_l, sig_l)]

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.07, row_heights=[0.56, 0.44])
    fig.add_trace(go.Scatter(x=days, y=px, mode="lines+markers", line=dict(color="#0f172a", width=2.5), name="Close Price (₹)"), row=1, col=1)
    fig.add_trace(go.Scatter(x=days, y=ema50, mode="lines", line=dict(color="#f97316", width=2.2, dash="dot"), name="Rising 50 EMA (Filter)"), row=1, col=1)

    fig.add_hline(y=504, line_dash="dash", line_color="#1d4ed8", annotation_text="Entry ₹504 (Break Cross High ₹503)", row=1, col=1)
    fig.add_hline(y=483, line_dash="dash", line_color="#dc2626", annotation_text="Stop-Loss ₹483 (< Swing Low ₹485)", row=1, col=1)
    fig.add_hline(y=546, line_dash="dash", line_color="#15803d", annotation_text="2R Target ₹546 (Risk ₹21 -> +₹42)", row=1, col=1)
    fig.add_annotation(x="D12", y=493, text="MACD Cross Candle", showarrow=True, arrowhead=2, ay=-36, bgcolor="#fef9c3", font=dict(size=10, color="#854d0e"), row=1, col=1)

    hcols = ["rgba(22,163,74,0.60)" if h >= 0 else "rgba(220,38,38,0.48)" for h in hist]
    fig.add_trace(go.Bar(x=days, y=hist, marker=dict(color=hcols), name="Histogram"), row=2, col=1)
    fig.add_trace(go.Scatter(x=days, y=macd_l, mode="lines", line=dict(color="#2563eb", width=2.4), name="MACD Line (12-26)"), row=2, col=1)
    fig.add_trace(go.Scatter(x=days, y=sig_l, mode="lines", line=dict(color="#ea580c", width=2.0), name="Signal Line (9 EMA)"), row=2, col=1)
    fig.add_hline(y=0, line_dash="dot", line_color="#475569", annotation_text="Zero Line (Below=Type 1 | Above=Type 2)", row=2, col=1)

    fig.update_layout(
        title="MACD Crossover Playbook: Wait for Close Above Signal + Price > Rising 50 EMA -> Break High Entry",
        height=440, margin=dict(l=12, r=14, t=42, b=16), template="plotly_white",
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
    )
    return fig


def _build_live_macd_fig(chosen: dict[str, Any], height: int = 490, lookback: int = 130) -> go.Figure:
    """Build 3-panel Plotly chart: Daily Price + 20/50 EMA + Levels, Volume, and MACD(12,26,9) + Signal + Histogram."""
    sub = chosen["df"].tail(lookback).copy()
    x_vals = pd.to_datetime(sub["timestamp"])

    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.035, row_heights=[0.52, 0.16, 0.32])
    fig.add_trace(
        go.Candlestick(
            x=x_vals, open=sub["open"], high=sub["high"], low=sub["low"], close=sub["close"],
            increasing=dict(line=dict(color="#15803d"), fillcolor="#16a34a"),
            decreasing=dict(line=dict(color="#b91c1c"), fillcolor="#dc2626"),
            showlegend=False,
        ),
        row=1, col=1,
    )
    fig.add_trace(go.Scatter(x=x_vals, y=sub["ema20"], mode="lines", line=dict(color="#0284c7", width=2.0), name="20 EMA"), row=1, col=1)
    fig.add_trace(go.Scatter(x=x_vals, y=sub["ema50"], mode="lines", line=dict(color="#f97316", width=2.2), name="50 EMA (Filter)"), row=1, col=1)

    fig.add_hline(y=chosen["entry"], line_dash="dot", line_color="#1d4ed8", annotation_text=f"Trigger ₹{chosen['entry']:,.2f}", row=1, col=1)
    fig.add_hline(y=chosen["stop_loss"], line_dash="dot", line_color="#dc2626", annotation_text=f"Swing SL ₹{chosen['stop_loss']:,.2f}", row=1, col=1)
    fig.add_hline(y=chosen["target_2r"], line_dash="dot", line_color="#15803d", annotation_text=f"2R ₹{chosen['target_2r']:,.2f}", row=1, col=1)

    vcols = ["rgba(22,163,74,0.50)" if c >= o else "rgba(220,38,38,0.42)" for o, c in zip(sub["open"], sub["close"])]
    fig.add_trace(go.Bar(x=x_vals, y=sub["volume"], marker=dict(color=vcols), showlegend=False), row=2, col=1)

    hvals = sub["macd_hist"].astype(float)
    hcols = ["rgba(22,163,74,0.62)" if h >= 0 else "rgba(220,38,38,0.52)" for h in hvals]
    fig.add_trace(go.Bar(x=x_vals, y=hvals, marker=dict(color=hcols), name="Histogram"), row=3, col=1)
    fig.add_trace(go.Scatter(x=x_vals, y=sub["macd_line"], mode="lines", line=dict(color="#2563eb", width=2.2), name="MACD(12,26)"), row=3, col=1)
    fig.add_trace(go.Scatter(x=x_vals, y=sub["macd_signal"], mode="lines", line=dict(color="#ea580c", width=1.8), name="Signal(9)"), row=3, col=1)
    fig.add_hline(y=0.0, line_dash="dash", line_color="#475569", annotation_text="Zero Line", row=3, col=1)
    fig.update_yaxes(title_text="MACD", row=3, col=1)

    lbl = chosen.get("signal_label") or chosen.get("combined_status", "")
    fig.update_layout(
        title=(
            f"{chosen['symbol']} ({lbl}) — MACD {chosen['macd_line']:+.2f} vs Signal {chosen['macd_signal']:+.2f} "
            f"| Hist {chosen['macd_hist']:+.2f} | 50 EMA ₹{chosen['ema50']:,.2f}"
        ),
        height=height, margin=dict(l=8, r=12, t=38, b=16), template="plotly_white",
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
    )
    return fig


@st.dialog("📈 Full Stock Chart, MACD Signals & All News Links", width="large")
def _show_macd_full_chart_dialog(
    chosen: dict[str, Any],
    proposal_pusher: Callable[[dict[str, Any]], None],
    popup_state_key: str,
) -> None:
    """Modal popup showing full Plotly MACD(12,26,9) + 50 EMA chart, Interactive TradingView Canvas & 13 News links."""
    st.markdown("<style>div[role='dialog'] { max-width: 94vw !important; width: 94vw !important; }</style>", unsafe_allow_html=True)
    sym = chosen["symbol"]
    comp = chosen.get("company", sym)
    sector = chosen.get("sector", "Nifty 500")
    badge = chosen.get("signal_label", "")

    st.markdown(
        f"<div style='background:linear-gradient(90deg,#eef2ff 0%,#ecfeff 100%); border:1.5px solid #6366f1; border-radius:10px; padding:10px 14px; margin-bottom:10px;'>"
        f"<div style='display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;'>"
        f"<div><span style='font-size:1.25rem; font-weight:800; color:#0f172a;'>{comp}</span> "
        f"<span style='font-size:0.95rem; font-weight:700; color:#4338ca;'>{sym} · NSE Daily MACD</span></div>"
        f"<div><span style='background:#4f46e5; color:#fff; padding:4px 10px; border-radius:999px; font-weight:700; font-size:0.82rem;'>"
        f"{badge} · {chosen.get('crossover_type', '')}</span></div></div>"
        f"<div style='margin-top:6px; font-size:0.85rem; color:#334155;'>"
        f"{sector} · Close: <b>₹{chosen['ltp']:,.2f}</b> ({chosen['day_pct']:+.2f}%) · "
        f"50 EMA: <b>₹{chosen['ema50']:,.2f}</b> · MACD: <b>{chosen['macd_line']:+.2f}</b> / Signal: <b>{chosen['macd_signal']:+.2f}</b> · "
        f"RSI(14): <b>{chosen['rsi14']:.1f}</b> · Vol: <b>{chosen['vol_ratio']:.2f}×</b>"
        f"</div></div>",
        unsafe_allow_html=True,
    )

    urls = _mom_chart_urls(sym)
    lk1, lk2, lk3, lk4 = st.columns(4)
    lk1.link_button("📈 TradingView", urls["tradingview"], use_container_width=True)
    lk2.link_button("📊 Yahoo Chart", urls["yahoo"], use_container_width=True)
    lk3.link_button("📋 Screener", urls["screener"], use_container_width=True)
    lk4.link_button("🏛️ NSE Quote", urls["nse"], use_container_width=True)

    tf_lbl = st.radio("Chart Timeframe Window", list(_SWING_TF_BARS.keys()), index=1, horizontal=True, key=f"{popup_state_key}_tf_{sym}")
    lb = _SWING_TF_BARS[tf_lbl]

    t_pl, t_tv = st.tabs(["📊 Daily MACD(12,26,9) + 50 EMA Full Chart", "📈 Original Full Chart (Interactive)"])
    with t_pl:
        st.plotly_chart(_build_live_macd_fig(chosen, height=500, lookback=lb), use_container_width=True, key=f"{popup_state_key}_plt_{sym}_{lb}")
    with t_tv:
        _render_swing_lwc_chart(chosen, height=500, lookback=max(lb, 180), uid=popup_state_key)

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Buy Trigger", f"₹{chosen['entry']:,.2f}")
    k2.metric("Swing SL", f"₹{chosen['stop_loss']:,.2f}")
    k3.metric("2R Target", f"₹{chosen['target_2r']:,.2f}")
    k4.metric("CNC Qty", f"{chosen['qty']} sh")
    k5.metric("Planned Risk", format_inr(chosen["planned_loss"], decimals=0))

    b1, b2 = st.columns([2.2, 1.0])
    with b1:
        if st.button("🚀 Send CNC MACD Setup to Trade Approvals", key=f"{popup_state_key}_prop_{sym}", type="primary", use_container_width=True):
            proposal_pusher(chosen)
    with b2:
        if st.button("✖ Close", key=f"{popup_state_key}_close_{sym}", use_container_width=True):
            st.session_state.pop(popup_state_key, None)
            st.rerun()

    render_stock_news_hub(sym, company_name=comp, key_prefix=f"{popup_state_key}_news_{sym}", expanded=True)


def _render_inline_macd_inspector(
    by_sym: dict[str, dict[str, Any]],
    pool: list[str],
    proposal_pusher: Callable[[dict[str, Any]], None],
) -> None:
    """Inline full-chart MACD inspector, TradingView canvas switcher, rule checklist & popup trigger."""
    pick_key = "macd_pick_sym"
    popup_key = "macd_popup_symbol"
    st.markdown("#### 📊 Inspect Stock Full MACD Chart, Rule Checklist & All News Links")

    cur_pick = st.session_state.get(pick_key, pool[0])
    if cur_pick not in by_sym:
        cur_pick = pool[0]

    sel_sym = st.selectbox("Select Stock to Inspect Full Chart", pool, index=pool.index(cur_pick), key="macd_sel_box")
    st.session_state[pick_key] = sel_sym
    chosen = by_sym[sel_sym]

    ca, cb, cc = st.columns([1.8, 1.4, 1.1])
    with ca:
        mode = st.radio(
            "Chart Engine",
            ["📊 Full Daily Chart (Price + 50 EMA + MACD 12/26/9)", "📈 Interactive TradingView Canvas"],
            horizontal=True,
            key="macd_chart_engine",
        )
    with cb:
        tf_lbl = st.radio("Timeframe", list(_SWING_TF_BARS.keys()), index=1, horizontal=True, key="macd_tf_inline")
    with cc:
        st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
        if st.button("🖥️ Open Full Chart & News Popup", key="macd_open_popup_btn", type="primary", use_container_width=True):
            st.session_state[popup_key] = sel_sym

    lb = _SWING_TF_BARS[tf_lbl]
    if "Interactive TradingView" in mode:
        _render_swing_lwc_chart(chosen, height=490, lookback=max(lb, 180), uid="macd_inline")
    else:
        st.plotly_chart(_build_live_macd_fig(chosen, height=490, lookback=lb), use_container_width=True, key=f"macd_fig_{sel_sym}_{lb}")

    chk = chosen["checks"]
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("MACD Cross", "✅ Yes" if chk["macd_crossed_signal"] else "No", delta=chosen["crossover_type"])
    c2.metric("Close > 50 EMA", "✅ Yes" if chk["close_gt_50ema"] else "❌ Below", delta=f"50E ₹{chosen['ema50']:,.0f}")
    c3.metric("50 EMA Trend", "✅ Rising" if chk["ema50_rising"] else "Flat/Down")
    c4.metric("RSI (50–70)", f"{chosen['rsi14']:.1f}", delta="✅ Valid" if chk["rsi_50_70"] else "Out of zone")
    c5.metric("Trigger / SL", f"₹{chosen['entry']:,.2f}", delta=f"SL ₹{chosen['stop_loss']:,.2f}")
    c6.metric("2R / Qty", f"₹{chosen['target_2r']:,.2f}", delta=f"{chosen['qty']} sh (₹{chosen['planned_loss']:,.0f})")

    if chosen["avoid_reasons"]:
        st.warning("Avoid / Filter Warnings: " + " · ".join(chosen["avoid_reasons"]))

    b1, b2 = st.columns([2.0, 1.0])
    with b1:
        if st.button("🚀 Send CNC MACD Setup to Trade Approvals", key=f"macd_prop_{sel_sym}", use_container_width=True):
            proposal_pusher(chosen)
    with b2:
        st.link_button("📈 Open on TradingView ↗", _mom_chart_urls(sel_sym)["tradingview"], use_container_width=True)

    render_stock_news_hub(sel_sym, company_name=chosen.get("company", sel_sym), key_prefix=f"macd_news_{sel_sym}", expanded=False)

    pop_sym = st.session_state.get(popup_key)
    if pop_sym and pop_sym in by_sym:
        _show_macd_full_chart_dialog(by_sym[pop_sym], proposal_pusher=proposal_pusher, popup_state_key=popup_key)


def render_macd_crossover_section(
    bundle_loader: Callable[[], dict[str, Any]],
    bundle_clearer: Callable[[], None],
    bt_bars_loader: Callable[[tuple[str, ...], str], tuple[dict[str, pd.DataFrame], bool]],
    bt_years_map: dict[str, tuple[int | None, str, str, bool]],
    synthetic_fallback_fn: Callable[[str, float, int], pd.DataFrame],
    proposal_pusher: Callable[[dict[str, Any]], None],
    capital: float,
    risk_pct: float,
    rr_tgt: float,
) -> None:
    """Render Strategy 3: Complete MACD Crossover Strategy (12, 26, 9) Playbook, Scanner, Excel Report & Backtest."""
    st.markdown(
        "<div style='background:linear-gradient(135deg,#eef2ff 0%,#ecfeff 100%); border:1.5px solid #6366f1; border-radius:12px; padding:14px 18px; margin-bottom:12px;'>"
        "<div style='display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;'>"
        "<span style='font-size:1.15rem; font-weight:800; color:#3730a3;'>📉 Strategy 3: MACD Crossover Strategy (12, 26, 9 · NSE Daily)</span>"
        "<span style='background:#4f46e5; color:#fff; padding:3px 10px; border-radius:999px; font-size:0.78rem; font-weight:700;'>"
        "Daily Chart · Rising 50 EMA Filter · Hold 2–10 Trading Days</span></div>"
        "<div style='margin-top:8px; font-size:0.90rem; color:#1e293b;'>"
        "1) Wait for a confirmed daily close where <b>MACD Line (12-26 EMA)</b> crosses above <b>Signal Line (9 EMA)</b>. "
        "2) Confirm <b>Closing Price &gt; Rising 50 EMA</b>, <b>RSI 50–70</b>, &amp; <b>Volume &gt; 20D Avg</b>. "
        "3) Enter on breakout above crossover candle high, SL below swing low, target <b>2R</b> (test Type 1 Below-Zero vs Type 2 Above-Zero independently)."
        "</div></div>",
        unsafe_allow_html=True,
    )

    tab_guide, tab_scan, tab_bt = st.tabs([
        "📘 MACD Guide, Zero Line & Sizing",
        "🔍 Daily Nifty 500 MACD Scanner & Excel",
        "⏮️ MACD Backtest (Type 1 vs Type 2 & 3-Strategy Compare)",
    ])

    with tab_guide:
        g1, g2, g3 = st.columns(3)
        with g1:
            st.markdown(
                "<div style='background:#eff6ff; border-left:4px solid #2563eb; border-radius:8px; padding:12px;'>"
                "<b style='color:#1e40af;'>1. Standard MACD Settings (12, 26, 9)</b><br><br>"
                "• <b>MACD Line</b>: 12 EMA − 26 EMA<br>"
                "• <b>Signal Line</b>: 9 EMA of MACD Line<br>"
                "• <b>Histogram</b>: MACD − Signal (rising bars = strengthening momentum)<br>"
                "• <b>Bullish Cross</b>: MACD crosses above Signal at daily close</div>",
                unsafe_allow_html=True,
            )
        with g2:
            st.markdown(
                "<div style='background:#ecfdf5; border-left:4px solid #059669; border-radius:8px; padding:12px;'>"
                "<b style='color:#065f46;'>2. Type 1 vs Type 2 (Zero Line)</b><br><br>"
                "• <b>🌟 Type 2 (Above Zero)</b>: Momentum already positive; conservative, higher quality when price > rising 50 EMA.<br>"
                "• <b>✅ Type 1 (Below Zero)</b>: Early reversal recovery; only valid if price > 50 EMA (avoid downtrends!).<br>"
                "• Use Backtest tab to compare both independently!</div>",
                unsafe_allow_html=True,
            )
        with g3:
            st.markdown(
                "<div style='background:#fffbeb; border-left:4px solid #d97706; border-radius:8px; padding:12px;'>"
                "<b style='color:#92400e;'>3. Three-Step Confirmation &amp; Rules</b><br><br>"
                "• <b>Step 1</b>: Wait for daily close confirming MACD > Signal.<br>"
                "• <b>Step 2</b>: Confirm Close &gt; Rising 50 EMA, RSI 50–70, Vol &gt; 20D Avg.<br>"
                "• <b>Step 3</b>: Buy only above crossover candle high (→ <b>BUY SIGNAL</b> vs <b>BUY WATCH</b>).</div>",
                unsafe_allow_html=True,
            )

        st.plotly_chart(_build_macd_textbook_diagram(), use_container_width=True, key="macd_textbook_fig")

        st.markdown("#### 🧮 Section 8 Position Sizing Calculator (SAIL-style Example: Entry ₹504 · Swing Low ₹485 · SL ₹483)")
        ps1, ps2, ps3 = st.columns(3)
        ex_entry = float(ps1.number_input("Entry Trigger (> Cross High)", value=504.0, step=1.0, key="macd_ex_ent"))
        ex_sl = float(ps2.number_input("Stop-Loss (< Swing Low + Buffer)", value=483.0, step=1.0, key="macd_ex_sl"))
        ex_rr = float(ps3.number_input("Reward Ratio (R)", value=float(rr_tgt), step=0.5, key="macd_ex_rr"))
        sz = SwingPullbackScanner.calculate_position_size(capital=capital, risk_pct=risk_pct, entry_price=ex_entry, stop_loss=ex_sl)
        ex_tgt = round(ex_entry + ex_rr * sz["risk_per_share"], 2)
        ex_prof = round(sz["qty"] * (ex_tgt - ex_entry), 2)

        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Risk Budget", format_inr(sz["risk_budget"], decimals=0), delta=f"{risk_pct:g}% of {format_inr(capital, decimals=0)}")
        m2.metric("Risk / Share (1R)", f"₹{sz['risk_per_share']:,.2f}")
        m3.metric("Quantity", f"{sz['qty']} shares")
        m4.metric("Investment", format_inr(sz["investment"], decimals=0))
        m5.metric("Planned Loss", format_inr(sz["planned_loss"], decimals=0))
        m6.metric(f"Target ({ex_rr:g}R)", f"₹{ex_tgt:,.2f}", delta=f"+{format_inr(ex_prof, decimals=0)}")

        st.markdown("#### 📊 Section 12 Comparing All 3 Independent Swing Strategies + Common Mistakes")
        comp_df = pd.DataFrame([
            {"Feature": "Main Signal", "20 EMA Pullback": "Pullback to 20 EMA support + reversal", "RSI Momentum": "RSI(14) crosses above 50", "MACD Crossover": "MACD(12,26) crosses above Signal(9)"},
            {"Feature": "Entry Timing", "20 EMA Pullback": "Reversal candle breakout", "RSI Momentum": "Momentum recovery candle high", "MACD Crossover": "Crossover candle high breakout"},
            {"Feature": "Trend Filter", "20 EMA Pullback": "20 EMA > 50 EMA (rising)", "RSI Momentum": "Close > 20 EMA > Rising 50 EMA", "MACD Crossover": "Close > Rising 50 EMA (20 EMA > 50 pref)"},
            {"Feature": "Signal Speed", "20 EMA Pullback": "Relatively Early", "RSI Momentum": "Moderate", "MACD Crossover": "Often Slower (lagging EMA diff)"},
            {"Feature": "Main Weakness", "20 EMA Pullback": "Failed 20 EMA support", "RSI Momentum": "Sideways RSI chop", "MACD Crossover": "Late signal on fast spikes"},
        ])
        st.dataframe(comp_df, use_container_width=True, hide_index=True)
        st.warning(
            "**Avoid Common Mistakes**: Never buy intraday before daily close confirmation; never buy below a falling 50 EMA; "
            "avoid extended candles or nearby major resistance (<1.5R headroom); always apply Swing Low SL and Position Sizing."
        )

    with tab_scan:
        rc1, rc2, rc3, rc4 = st.columns([1.4, 1.3, 1.0, 0.9])
        zero_opt = rc1.selectbox(
            "Zero-Line Filter",
            ["All Crossovers (Type 1 & Type 2)", "Type 2: Above Zero Only (Strong)", "Type 1: Below Zero Only (Recovery)"],
            key="macd_zero_opt",
        )
        rsi_rng = rc2.slider("MACD RSI Filter Band", 40, 80, (50, 70), key="macd_rsi_rng")
        req_vol = rc3.checkbox("Require Vol ≥ 20D Avg", value=False, key="macd_req_vol")
        if rc4.button("🔄 Refresh Nifty 500", key="macd_ref_btn", use_container_width=True):
            bundle_clearer()
            st.session_state.pop("macd_eval_bundle", None)
            st.rerun()

        only_above_zero = "Above Zero" in zero_opt
        only_below_zero = "Below Zero" in zero_opt
        cache_sig = (only_above_zero, only_below_zero, rsi_rng, req_vol, capital, risk_pct, rr_tgt)
        if st.session_state.get("macd_eval_cfg") != cache_sig or "macd_eval_bundle" not in st.session_state:
            with st.spinner("Scanning Nifty 500 daily candles for MACD(12,26,9) Crossovers..."):
                raw_b = bundle_loader()
                scanner = SwingPullbackScanner()
                meta = raw_b["meta"]
                nifty_df = raw_b["nifty_df"]
                evals: list[dict[str, Any]] = []
                for sym in raw_b["syms"]:
                    df_s, _ = raw_b["stock_frames"][sym]
                    ev = scanner.evaluate_macd_crossover(
                        sym, df_s, nifty_df=nifty_df, require_above_zero=only_above_zero,
                        rsi_min=float(rsi_rng[0]), rsi_max=float(rsi_rng[1]),
                        require_vol_confirm=req_vol, capital=capital, risk_pct=risk_pct, rr_ratio=rr_tgt,
                    )
                    if ev:
                        ev["company"], ev["sector"] = meta[sym]
                        if only_below_zero and ev["crossover_above_zero"]:
                            ev = {**ev, "signal_label": "⚪ REJECT", "avoid_reasons": ev["avoid_reasons"] + ["Type 1 (<0) filter active"]}
                        evals.append(ev)
                evals.sort(
                    key=lambda r: (
                        r["signal_label"] == "🟢 BUY SIGNAL",
                        r["signal_label"] == "🟡 BUY WATCH",
                        r["crossover_above_zero"],
                        r["score"],
                    ),
                    reverse=True,
                )
                st.session_state["macd_eval_bundle"] = {"evals": evals, "by_sym": {e["symbol"]: e for e in evals}, "total": raw_b["total_universe"]}
                st.session_state["macd_eval_cfg"] = cache_sig

        mb = st.session_state["macd_eval_bundle"]
        evals = mb["evals"]
        by_sym = mb["by_sym"]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Nifty 500 Scanned", f"{len(evals)}/{mb['total']}")
        k2.metric("🟢 BUY SIGNAL (Triggered)", sum(1 for e in evals if e["signal_label"] == "🟢 BUY SIGNAL"))
        k3.metric("🟡 BUY WATCH (Cross Confirmed)", sum(1 for e in evals if e["signal_label"] == "🟡 BUY WATCH"))
        k4.metric("🌟 Strong (Above Zero > 50E)", sum(1 for e in evals if "Strong" in e["setup_quality"]))

        flt_opt = st.selectbox(
            "Filter MACD Scanner Table",
            [
                "All Nifty 500",
                "Active Only (BUY SIGNAL + BUY WATCH)",
                "🟢 BUY SIGNAL Only",
                "🟡 BUY WATCH Only",
                "🌟 Strong Quality (Above Zero)",
                "✅ Good Quality (> 50 EMA)",
                "⚪ REJECT",
            ],
            key="macd_flt_opt",
        )
        flt = [
            e for e in evals
            if (flt_opt != "Active Only (BUY SIGNAL + BUY WATCH)" or e["signal_label"] in ("🟢 BUY SIGNAL", "🟡 BUY WATCH"))
            and (flt_opt != "🟢 BUY SIGNAL Only" or e["signal_label"] == "🟢 BUY SIGNAL")
            and (flt_opt != "🟡 BUY WATCH Only" or e["signal_label"] == "🟡 BUY WATCH")
            and (flt_opt != "🌟 Strong Quality (Above Zero)" or "Strong" in e["setup_quality"])
            and (flt_opt != "✅ Good Quality (> 50 EMA)" or "Good" in e["setup_quality"])
            and (flt_opt != "⚪ REJECT" or e["signal_label"] == "⚪ REJECT")
        ]

        if flt:
            def _to_row(e: dict[str, Any]) -> dict[str, Any]:
                return {
                    "Symbol": e["symbol"], "Company": e["company"], "Sector": e["sector"],
                    "Signal": e["signal_label"], "Crossover Type": e["crossover_type"], "Quality": e["setup_quality"],
                    "Close (₹)": e["ltp"], "50 EMA (₹)": e["ema50"], "MACD": e["macd_line"],
                    "Signal Line": e["macd_signal"], "Hist": e["macd_hist"], "RSI(14)": e["rsi14"],
                    "Vol (vs 20D)": f"{e['vol_ratio']:.2f}×", "Entry (₹)": e["entry"],
                    "SL (₹)": e["stop_loss"], "2R Target (₹)": e["target_2r"], "Qty": e["qty"],
                    "Score": e["score"], "Warnings": "; ".join(e["avoid_reasons"]) or "Clean",
                }

            full_df = pd.DataFrame([_to_row(e) for e in evals])
            view_df = pd.DataFrame([_to_row(e) for e in flt])
            act_df = full_df[full_df["Signal"].isin(["🟢 BUY SIGNAL", "🟡 BUY WATCH"])]

            dl1, dl2, _ = st.columns([1.2, 1.0, 2.0])
            xlsx_data = export_swing_excel_bytes({
                "BUY_Signals_&_Watch": act_df if not act_df.empty else full_df.head(25),
                "Top_25_Ranked": full_df.head(25),
                "All_Nifty_500_MACD": full_df,
            })
            dl1.download_button(
                "📊 Download MACD Excel Report (.xlsx)",
                data=xlsx_data,
                file_name="nifty500_macd_crossover_report.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key="macd_dl_xlsx",
                use_container_width=True,
            )
            dl2.download_button(
                "📥 Download CSV",
                data=view_df.to_csv(index=False).encode("utf-8"),
                file_name="nifty500_macd_crossover.csv",
                mime="text/csv",
                key="macd_dl_csv",
                use_container_width=True,
            )

            tbl_m = st.dataframe(
                view_df.style.map(_style_macd_cell, subset=["Signal", "Crossover Type", "Quality"]),
                use_container_width=True,
                hide_index=True,
                height=410,
                on_select="rerun",
                selection_mode="single-row",
                key="macd_scanner_grid",
            )
            sel_m = tbl_m.selection.get("rows", []) if tbl_m else []
            if sel_m and 0 <= sel_m[0] < len(flt):
                picked_sym = flt[sel_m[0]]["symbol"]
                if st.session_state.get("_macd_last_row") != picked_sym:
                    st.session_state["_macd_last_row"] = picked_sym
                    st.session_state["macd_pick_sym"] = picked_sym
                    st.session_state["macd_popup_symbol"] = picked_sym
        else:
            st.info("No stocks matched the current filter. Switch filter to 'All Nifty 500' or relax RSI/Volume filters to inspect setups.")

        pool = [e["symbol"] for e in (flt if flt else evals)]
        if pool:
            _render_inline_macd_inspector(by_sym=by_sym, pool=pool, proposal_pusher=proposal_pusher)

    with tab_bt:
        st.markdown("### ⏮️ MACD Crossover Backtest (Test Type 1 vs Type 2 & Compare All 3 Swing Strategies)")
        meta_map = load_swing_meta()
        b1, b2, b3, b4 = st.columns([1.3, 1.2, 0.9, 1.1])
        yr_opt = b1.selectbox("Select Year / Multi-Year", list(bt_years_map.keys()), index=len(bt_years_map) - 1, key="macd_bt_yr")
        un_opt = b2.selectbox("Stock Universe", ["Top 25 Nifty 500 Leaders", "Top 50 Nifty 500"], index=0, key="macd_bt_univ")
        hold_d = int(b3.slider("Max Hold (Days)", 5, 15, 10, key="macd_bt_hold"))
        zero_mode = b4.selectbox("Crossover Mode", ["ALL (Both)", "Type 1: Below Zero", "Type 2: Above Zero"], key="macd_bt_zmode")

        yr_val, period_str, _, by_year = bt_years_map[yr_opt]
        bt_syms = list(meta_map.keys())[: (25 if "25 " in un_opt else 50)]
        scanner = SwingPullbackScanner()

        c_run1, c_run2 = st.columns(2)
        if c_run1.button("🚀 Run MACD Crossover Backtest", key="macd_bt_run", type="primary", use_container_width=True):
            zf = "TYPE1_BELOW_ZERO" if "Type 1" in zero_mode else ("TYPE2_ABOVE_ZERO" if "Type 2" in zero_mode else "ALL")
            with st.spinner(f"Backtesting MACD Crossover ({zero_mode}) across {len(bt_syms)} NSE stocks ({yr_opt})..."):
                bars_hist, _ = bt_bars_loader(tuple(["NIFTY 50"] + bt_syms), period_str)
                nifty_h = bars_hist.get("NIFTY 50")
                all_tr = []
                for sym in bt_syms:
                    sdf = bars_hist.get(sym)
                    if sdf is None or len(sdf) < 60:
                        sdf = synthetic_fallback_fn(sym, 650.0, 400)
                    all_tr.extend(
                        scanner.backtest_symbol_macd_crossover(
                            sym, sdf, nifty_df=nifty_h, year=yr_val, zero_filter=zf,
                            require_vol=False, capital=capital, risk_pct=risk_pct, rr_ratio=rr_tgt, max_hold_days=hold_d,
                        )
                    )
                st.session_state["macd_bt_summary"] = scanner.aggregate_backtest(
                    all_tr, yr_opt, f"MACD(12,26,9) {zero_mode} | >50 EMA | Hold≤{hold_d}D",
                    f"{un_opt} ({len(bt_syms)})", len(bt_syms), group_by_year=by_year,
                )

        if c_run2.button("⚖️ Compare Type 1 vs Type 2 & All 3 Strategies", key="macd_cmp_run", use_container_width=True):
            with st.spinner(f"Comparing Type 1, Type 2, 20 EMA Pullback & RSI Momentum across {len(bt_syms)} stocks..."):
                bars_hist, _ = bt_bars_loader(tuple(["NIFTY 50"] + bt_syms), period_str)
                nifty_h = bars_hist.get("NIFTY 50")
                t_pb, t_rsi, t_m1, t_m2, t_ma = [], [], [], [], []
                for sym in bt_syms:
                    sdf = bars_hist.get(sym)
                    if sdf is None or len(sdf) < 60:
                        sdf = synthetic_fallback_fn(sym, 650.0, 400)
                    t_pb.extend(scanner.backtest_symbol_pullback(sym, sdf, year=yr_val, capital=capital, risk_pct=risk_pct, rr_ratio=rr_tgt, max_hold_days=hold_d))
                    t_rsi.extend(scanner.backtest_symbol_rsi_momentum(sym, sdf, nifty_df=nifty_h, year=yr_val, require_vol=False, capital=capital, risk_pct=risk_pct, rr_ratio=rr_tgt, max_hold_days=hold_d))
                    t_m1.extend(scanner.backtest_symbol_macd_crossover(sym, sdf, nifty_df=nifty_h, year=yr_val, zero_filter="TYPE1_BELOW_ZERO", require_vol=False, capital=capital, risk_pct=risk_pct, rr_ratio=rr_tgt, max_hold_days=hold_d))
                    t_m2.extend(scanner.backtest_symbol_macd_crossover(sym, sdf, nifty_df=nifty_h, year=yr_val, zero_filter="TYPE2_ABOVE_ZERO", require_vol=False, capital=capital, risk_pct=risk_pct, rr_ratio=rr_tgt, max_hold_days=hold_d))
                    t_ma.extend(scanner.backtest_symbol_macd_crossover(sym, sdf, nifty_df=nifty_h, year=yr_val, zero_filter="ALL", require_vol=False, capital=capital, risk_pct=risk_pct, rr_ratio=rr_tgt, max_hold_days=hold_d))
                rows_cmp = []
                for label, trs in [
                    ("1. 20 EMA Pullback", t_pb),
                    ("2. RSI Momentum (RSI > 50)", t_rsi),
                    ("3A. MACD Type 1 (Below Zero)", t_m1),
                    ("3B. MACD Type 2 (Above Zero)", t_m2),
                    ("3. MACD Crossover (All)", t_ma),
                ]:
                    ag = scanner.aggregate_backtest(trs, yr_opt, label, un_opt, len(bt_syms))
                    rows_cmp.append({
                        "Strategy": label,
                        "Trades": ag.total_trades,
                        "Win Rate %": ag.win_rate_pct,
                        "Profit Factor": ag.profit_factor,
                        "Total PnL (₹)": ag.total_pnl_inr,
                        "Max DD (₹)": ag.max_drawdown_inr,
                        "Avg Win (₹)": ag.avg_win_inr,
                        "Avg Loss (₹)": ag.avg_loss_inr,
                        "Trades/Month": ag.trades_per_month,
                    })
                st.session_state["macd_cmp_df"] = pd.DataFrame(rows_cmp)

        if "macd_cmp_df" in st.session_state:
            st.markdown("#### ⚖️ Independent Strategy & Type 1 vs Type 2 Historical Benchmark")
            st.dataframe(st.session_state["macd_cmp_df"], use_container_width=True, hide_index=True)

        if "macd_bt_summary" in st.session_state:
            _render_backtest_eval_section(st.session_state["macd_bt_summary"], key_prefix="macd_bt")
        else:
            st.info("👆 Click **🚀 Run MACD Crossover Backtest** or **⚖️ Compare Type 1 vs Type 2 & All 3 Strategies** above.")


def load_swing_meta() -> dict[str, tuple[str, str]]:
    """Load Nifty 500 symbol metadata via SwingPullbackScanner helper."""
    return _swing_mod.load_swing_nifty500_meta()
