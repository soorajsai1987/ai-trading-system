"""
RSI Momentum Strategy & Combined (20 EMA Pullback + RSI > 50) Panel for Swing Trading.

Implements:
- Complete RSI(14) Momentum Strategy guide (0-100 bands, RSI crossing above 50 recovery,
  price action confirmation: Bullish Engulfing / Hammer / Resistance Breakout)
- Interactive textbook diagram (EMUDHRA-style ₹480->₹500, RSI 47->56, Entry ₹503, SL ₹469, 2R ₹571)
  & Position Sizing Calculator (Capital ₹2L, Risk 0.5% -> 29 shares)
- Daily Nifty 500 Scanner using BUY WATCH (CONFIRMED) / BUY WATCH / REJECT labels + CSV/Excel export
- 3–5 Year Backtest evaluating Win Rate, Avg Win, Avg Loss, Profit Factor, Max DD, Trades/Month,
  and Bullish / Sideways / Bearish Market Regime breakdown
- Combined Signal View combining 20 EMA Pullback + RSI > 50 Crossovers across Nifty 500.
"""
from __future__ import annotations

import importlib
import io
import json
from datetime import datetime
from typing import Any, Callable

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import streamlit.components.v1 as components

from dashboard.paper_engine import format_inr, get_paper_engine
from dashboard.views.momentum_trading_panel import _mom_chart_urls
from dashboard.views.stock_news_links import render_stock_news_hub
import strategies.equity.swing_pullback_scanner as _swing_mod

if (
    not hasattr(_swing_mod, "SwingPullbackScanner")
    or not getattr(_swing_mod.SwingPullbackScanner, "_SUPPORTS_RSI_MOMENTUM", False)
    or not hasattr(_swing_mod.SwingPullbackScanner, "evaluate_rsi_momentum")
):
    _swing_mod = importlib.reload(_swing_mod)

PullbackBacktestSummary = _swing_mod.PullbackBacktestSummary
SwingPullbackScanner = _swing_mod.SwingPullbackScanner
load_swing_nifty500_meta = _swing_mod.load_swing_nifty500_meta

_RSI_SWING_PANEL_VERSION = 3


def export_swing_excel_bytes(sheets: dict[str, pd.DataFrame]) -> bytes:
    """Build a formatted multi-sheet Excel (.xlsx) workbook with auto-sized columns."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for name, df in sheets.items():
            safe_name = str(name)[:31] or "Sheet1"
            out_df = df if df is not None and not df.empty else pd.DataFrame([{"Status": "No rows matched"}])
            out_df.to_excel(writer, sheet_name=safe_name, index=False)
            ws = writer.sheets[safe_name]
            for col_cells in ws.columns:
                max_len = max((len(str(c.value or "")) for c in col_cells), default=10)
                col_letter = col_cells[0].column_letter
                ws.column_dimensions[col_letter].width = min(max(max_len + 3, 12), 40)
    return buf.getvalue()


_SWING_TF_BARS: dict[str, int] = {
    "3M (63D)": 63,
    "6M (130D)": 130,
    "1Y (250D)": 250,
    "Max": 5000,
}


def _style_rsi_signal(val: Any) -> str:
    s = str(val or "")
    if "Triple Confluence" in s or "COMBINED" in s or "BUY WATCH (CONFIRMED)" in s or "BUY TRIGGER" in s or "BUY SIGNAL" in s:
        return "background-color: #dcfce7; color: #166534; font-weight: 700;"
    if "Dual Confluence" in s or "BUY WATCH" in s or "PULLBACK" in s or "RSI MOMENTUM" in s or "MACD" in s:
        return "background-color: #fef9c3; color: #854d0e; font-weight: 700;"
    if "REJECT" in s or "AVOID" in s or "0/3" in s:
        return "background-color: #f1f5f9; color: #64748b; font-weight: 600;"
    return ""


def _build_rsi_textbook_diagram() -> go.Figure:
    """Build EMUDHRA-style RSI>50 crossover textbook diagram (₹480->₹500, RSI 47->56, Entry ₹503, SL ₹469, 2R ₹571)."""
    days = ["Mon", "Tue", "Wed", "Thu", "Fri (Cross)", "D6", "D7", "D8", "D9", "D10", "D11"]
    opens =  [495, 488, 481, 478, 482, 502, 514, 526, 540, 554, 566]
    closes = [488, 481, 478, 480, 500, 514, 526, 540, 554, 568, 573]
    highs =  [497, 490, 484, 483, 502, 516, 529, 542, 556, 572, 576]
    lows =   [486, 477, 472, 470, 479, 500, 512, 524, 538, 552, 564]
    ema20 =  [478, 477, 475, 474, 475, 479, 483, 488, 494, 501, 508]
    ema50 =  [446, 447, 448, 449, 450, 452, 454, 457, 460, 463, 467]
    rsi_v =  [ 42,  39,  43,  47,  56,  60,  63,  66,  69,  71,  72]

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05, row_heights=[0.66, 0.34])
    fig.add_trace(
        go.Candlestick(
            x=days, open=opens, high=highs, low=lows, close=closes,
            increasing=dict(line=dict(color="#15803d"), fillcolor="#16a34a"),
            decreasing=dict(line=dict(color="#b91c1c"), fillcolor="#dc2626"),
            showlegend=False,
        ),
        row=1, col=1,
    )
    fig.add_trace(go.Scatter(x=days, y=ema20, mode="lines", line=dict(color="#0284c7", width=2.2), name="20 EMA (₹475)"), row=1, col=1)
    fig.add_trace(go.Scatter(x=days, y=ema50, mode="lines", line=dict(color="#f97316", width=2, dash="dash"), name="50 EMA (₹450)"), row=1, col=1)
    fig.add_hline(y=503, line_dash="dot", line_color="#1d4ed8", annotation_text="Entry Trigger ₹503", row=1, col=1)
    fig.add_hline(y=469, line_dash="dot", line_color="#dc2626", annotation_text="Swing SL ₹469", row=1, col=1)
    fig.add_hline(y=571, line_dash="dot", line_color="#15803d", annotation_text="2R Target ₹571", row=1, col=1)

    fig.add_annotation(x="Fri (Cross)", y=502, text="<b>RSI 47→56 Cross (BUY WATCH)</b>", showarrow=True, arrowhead=2, ay=-26, bgcolor="#059669", font=dict(color="#fff", size=9.5), row=1, col=1)
    fig.add_annotation(x="D10", y=572, text="<b>2R Target ₹571 Hit</b>", showarrow=True, arrowhead=2, ay=-22, bgcolor="#15803d", font=dict(color="#fff", size=9.5), row=1, col=1)

    fig.add_trace(go.Scatter(x=days, y=rsi_v, mode="lines+markers", line=dict(color="#7c3aed", width=2.2), marker=dict(size=5), name="RSI(14)"), row=2, col=1)
    fig.add_hline(y=50, line_dash="dash", line_color="#059669", annotation_text="RSI 50 Line", row=2, col=1)
    fig.add_hrect(y0=40, y1=50, fillcolor="rgba(245,158,11,0.10)", line_width=0, row=2, col=1)
    fig.update_yaxes(title_text="RSI(14)", range=[25, 80], row=2, col=1)
    fig.update_layout(
        title=dict(text="RSI>50 Recovery Example (₹480→₹500 · RSI 47→56 · Entry ₹503 · SL ₹469 · 2R ₹571)", font=dict(size=12, color="#0f172a")),
        height=370, margin=dict(l=8, r=12, t=38, b=16), template="plotly_white",
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
    )
    return fig


def _build_live_rsi_fig(chosen: dict[str, Any], height: int = 460, lookback: int = 90) -> go.Figure:
    """Build interactive daily chart showing Price, 20/50 EMA, Levels, Volume, RSI(14) and MACD when present."""
    sub = chosen["df"].tail(lookback).copy()
    x_vals = pd.to_datetime(sub["timestamp"])
    has_macd_sub = "macd_line" in sub.columns and "macd_signal" in sub.columns and "sig_macd_crossover" in chosen

    if has_macd_sub:
        fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=[0.44, 0.14, 0.21, 0.21])
    else:
        fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.035, row_heights=[0.55, 0.20, 0.25])

    fig.add_trace(
        go.Candlestick(
            x=x_vals, open=sub["open"], high=sub["high"], low=sub["low"], close=sub["close"],
            increasing=dict(line=dict(color="#15803d"), fillcolor="#16a34a"),
            decreasing=dict(line=dict(color="#b91c1c"), fillcolor="#dc2626"),
            showlegend=False,
        ),
        row=1, col=1,
    )
    fig.add_trace(go.Scatter(x=x_vals, y=sub["ema20"], mode="lines", line=dict(color="#0284c7", width=2.2), name="20 EMA"), row=1, col=1)
    fig.add_trace(go.Scatter(x=x_vals, y=sub["ema50"], mode="lines", line=dict(color="#f97316", width=1.8), name="50 EMA"), row=1, col=1)

    fig.add_hline(y=chosen["entry"], line_dash="dot", line_color="#1d4ed8", annotation_text=f"Trigger ₹{chosen['entry']:,.2f}", row=1, col=1)
    fig.add_hline(y=chosen["stop_loss"], line_dash="dot", line_color="#dc2626", annotation_text=f"Swing SL ₹{chosen['stop_loss']:,.2f}", row=1, col=1)
    fig.add_hline(y=chosen["target_2r"], line_dash="dot", line_color="#15803d", annotation_text=f"2R ₹{chosen['target_2r']:,.2f}", row=1, col=1)

    vcols = ["rgba(22,163,74,0.50)" if c >= o else "rgba(220,38,38,0.42)" for o, c in zip(sub["open"], sub["close"])]
    fig.add_trace(go.Bar(x=x_vals, y=sub["volume"], marker=dict(color=vcols), showlegend=False), row=2, col=1)
    fig.add_trace(go.Scatter(x=x_vals, y=sub["rsi14"], mode="lines", line=dict(color="#7c3aed", width=2.0), name="RSI(14)"), row=3, col=1)
    fig.add_hline(y=50, line_dash="dash", line_color="#059669", annotation_text="RSI 50 Cross", row=3, col=1)
    fig.add_hline(y=70, line_dash="dot", line_color="#f59e0b", row=3, col=1)
    fig.update_yaxes(title_text="RSI", range=[20, 85], row=3, col=1)

    if has_macd_sub:
        hvals = sub["macd_hist"].astype(float)
        hcols = ["rgba(22,163,74,0.60)" if h >= 0 else "rgba(220,38,38,0.50)" for h in hvals]
        fig.add_trace(go.Bar(x=x_vals, y=hvals, marker=dict(color=hcols), name="MACD Hist"), row=4, col=1)
        fig.add_trace(go.Scatter(x=x_vals, y=sub["macd_line"], mode="lines", line=dict(color="#2563eb", width=2.0), name="MACD(12,26)"), row=4, col=1)
        fig.add_trace(go.Scatter(x=x_vals, y=sub["macd_signal"], mode="lines", line=dict(color="#ea580c", width=1.6), name="Signal(9)"), row=4, col=1)
        fig.add_hline(y=0.0, line_dash="dash", line_color="#475569", row=4, col=1)
        fig.update_yaxes(title_text="MACD", row=4, col=1)

    lbl = chosen.get("signal_label") or chosen.get("combined_status", "")
    fig.update_layout(
        title=f"{chosen['symbol']} ({lbl}) — Daily RSI(14)={chosen['rsi14']:.1f} (Prev {chosen['rsi_prev']:.1f}) + 20/50 EMA",
        height=height if not has_macd_sub else max(height, 540),
        margin=dict(l=8, r=12, t=38, b=16), template="plotly_white",
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
    )
    return fig


def _render_swing_lwc_chart(chosen: dict[str, Any], height: int = 500, lookback: int = 250, uid: str = "sw") -> None:
    """Interactive TradingView Lightweight Charts full daily canvas with 20 EMA, 50 EMA & Entry/SL/Target."""
    sub = chosen["df"].tail(lookback).copy().reset_index(drop=True)
    candles, e20_pts, e50_pts, vol_pts = [], [], [], []
    for _, row in sub.iterrows():
        d_str = pd.Timestamp(row["timestamp"]).strftime("%Y-%m-%d")
        o, h, l, c = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
        candles.append({"time": d_str, "open": round(o, 2), "high": round(h, 2), "low": round(l, 2), "close": round(c, 2)})
        e20_pts.append({"time": d_str, "value": round(float(row["ema20"]), 2)})
        e50_pts.append({"time": d_str, "value": round(float(row["ema50"]), 2)})
        vol_pts.append({"time": d_str, "value": float(row["volume"]), "color": "rgba(22,163,74,0.45)" if c >= o else "rgba(220,38,38,0.45)"})

    markers = []
    has_sig = bool(chosen.get("is_reversal") or chosen.get("has_price_action") or chosen.get("has_pb") or chosen.get("has_rsi"))
    if has_sig and candles:
        markers.append({
            "time": candles[-1]["time"],
            "position": "belowBar",
            "color": "#059669",
            "shape": "arrowUp",
            "text": str(chosen.get("pattern") or "Setup"),
        })

    cid = f"sw_lwc_{uid}_{chosen['symbol'].replace('&', '_')}_{lookback}"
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
        cs.createPriceLine({{ price: {float(chosen.get('target_primary', chosen['target_2r']))}, color: '#16a34a', lineWidth: 2, lineStyle: 2, title: '{chosen.get("target_note", "2R Target")}' }});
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


@st.dialog("📈 Full Stock Chart, Signals & All News Links", width="large")
def _show_swing_full_chart_dialog(
    chosen: dict[str, Any],
    proposal_pusher: Callable[[dict[str, Any]], None],
    popup_state_key: str,
) -> None:
    """Full-width modal popup showing interactive daily chart, TradingView canvas, RSI/EMAs, plan & 13 news portals."""
    st.markdown("<style>div[role='dialog'] { max-width: 94vw !important; width: 94vw !important; }</style>", unsafe_allow_html=True)
    sym = chosen["symbol"]
    comp = chosen.get("company", sym)
    sector = chosen.get("sector", "Nifty 500")
    badge = chosen.get("signal_label") or chosen.get("combined_status") or chosen.get("signal_status", "")

    st.markdown(
        f"<div style='background:linear-gradient(90deg,#ecfdf5 0%,#eef2ff 100%); border:1.5px solid #34d399; border-radius:10px; padding:10px 14px; margin-bottom:10px;'>"
        f"<div style='display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;'>"
        f"<div><span style='font-size:1.25rem; font-weight:800; color:#0f172a;'>{comp}</span> "
        f"<span style='font-size:0.95rem; font-weight:700; color:#065f46;'>{sym} · NSE Daily</span></div>"
        f"<div><span style='background:#059669; color:#fff; padding:4px 10px; border-radius:999px; font-weight:700; font-size:0.82rem;'>"
        f"{badge} · {chosen.get('pattern', '')}</span></div></div>"
        f"<div style='margin-top:6px; font-size:0.85rem; color:#334155;'>"
        f"{sector} · Close: <b>₹{chosen['ltp']:,.2f}</b> ({chosen['day_pct']:+.2f}%) · "
        f"20 EMA: <b>₹{chosen['ema20']:,.2f}</b> · 50 EMA: <b>₹{chosen['ema50']:,.2f}</b> · "
        f"RSI(14): <b>{chosen['rsi_prev']:.1f} → {chosen['rsi14']:.1f}</b> · Vol: <b>{chosen['vol_ratio']:.2f}×</b>"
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

    t_pl, t_tv = st.tabs(["📊 Daily RSI + 20/50 EMA Full Chart", "📈 Original Full Chart (Interactive)"])
    with t_pl:
        st.plotly_chart(_build_live_rsi_fig(chosen, height=480, lookback=lb), use_container_width=True, key=f"{popup_state_key}_plt_{sym}_{lb}")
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
        if st.button("🚀 Send CNC Setup to Trade Approvals", key=f"{popup_state_key}_prop_{sym}", type="primary", use_container_width=True):
            proposal_pusher(chosen)
    with b2:
        if st.button("✖ Close", key=f"{popup_state_key}_close_{sym}", use_container_width=True):
            st.session_state.pop(popup_state_key, None)
            st.rerun()

    render_stock_news_hub(sym, company_name=comp, key_prefix=f"{popup_state_key}_news_{sym}", expanded=True)


def _render_inline_swing_inspector(
    by_sym: dict[str, dict[str, Any]],
    pool: list[str],
    prefix: str,
    proposal_pusher: Callable[[dict[str, Any]], None],
    proposal_btn_label: str,
) -> None:
    """Shared interactive Full Chart & News Inspector for RSI Momentum and Combined views."""
    st.markdown("---")
    st.markdown("### Inspect Stock Full Chart, Plan & All News Links")
    sel_key = f"{prefix}_pick_sym"
    pop_key = f"{prefix}_popup_symbol"
    if st.session_state.get(sel_key) not in by_sym:
        st.session_state[sel_key] = pool[0]

    ic1, ic2, ic3 = st.columns([1.8, 1.1, 1.1])
    with ic1:
        sel_sym = st.selectbox(
            "Select Stock to View Full Chart:",
            pool,
            index=pool.index(st.session_state[sel_key]) if st.session_state[sel_key] in pool else 0,
            format_func=lambda s: f"{s} — {by_sym[s].get('company', s)} [{by_sym[s].get('signal_label') or by_sym[s].get('combined_status', '')}]",
            key=sel_key,
        )
    ch = by_sym[sel_sym]
    with ic2:
        st.write("")
        if st.button("🖥️ Open Full Chart & News Popup", key=f"{prefix}_open_pop", type="primary", use_container_width=True):
            st.session_state[pop_key] = sel_sym
    with ic3:
        st.write("")
        if st.button(proposal_btn_label, key=f"{prefix}_prop_{sel_sym}", use_container_width=True):
            proposal_pusher(ch)

    m_col, w_col = st.columns([1.5, 1.6])
    with m_col:
        chart_mode = st.radio(
            "Chart Engine",
            ["📊 Full Daily Chart (20/50 EMA + RSI)", "📈 Interactive TradingView Canvas"],
            horizontal=True,
            label_visibility="collapsed",
            key=f"{prefix}_c_mode_{sel_sym}",
        )
    with w_col:
        tf_pick = st.radio(
            "Timeframe",
            list(_SWING_TF_BARS.keys()),
            index=1,
            horizontal=True,
            label_visibility="collapsed",
            key=f"{prefix}_c_tf_{sel_sym}",
        )
    lb = _SWING_TF_BARS[tf_pick]

    c_left, c_right = st.columns([2.25, 0.95])
    with c_left:
        if chart_mode == "📈 Interactive TradingView Canvas":
            _render_swing_lwc_chart(ch, height=470, lookback=max(lb, 180), uid=f"{prefix}_in")
        else:
            st.plotly_chart(_build_live_rsi_fig(ch, height=470, lookback=lb), use_container_width=True, key=f"{prefix}_plt_{sel_sym}_{lb}")
    with c_right:
        badge = ch.get("signal_label") or ch.get("combined_status", "")
        st.markdown(f"#### **{sel_sym}** — {badge}")
        st.caption(f"RSI: `{ch['rsi_prev']:.1f} → {ch['rsi14']:.1f}` · Vol: `{ch['vol_ratio']:.2f}×`")
        st.metric("Buy Trigger (Above High)", f"₹{ch['entry']:,.2f}")
        st.metric("Swing Low SL", f"₹{ch['stop_loss']:,.2f}")
        st.metric("2R Target", f"₹{ch['target_2r']:,.2f}")
        st.info(f"Qty: **{ch['qty']} CNC** · Planned Loss: **{format_inr(ch['planned_loss'], decimals=0)}**")
        urls = _mom_chart_urls(sel_sym)
        st.link_button("📈 Open on TradingView ↗", urls["tradingview"], use_container_width=True)

    render_stock_news_hub(sel_sym, company_name=ch.get("company", sel_sym), key_prefix=f"{prefix}_news_{sel_sym}", expanded=True)

    pop_sym = st.session_state.get(pop_key)
    if pop_sym and pop_sym in by_sym:
        _show_swing_full_chart_dialog(by_sym[pop_sym], proposal_pusher=proposal_pusher, popup_state_key=pop_key)


def _render_backtest_eval_section(sum_obj: PullbackBacktestSummary, key_prefix: str) -> None:
    """Render complete 3-5Y strategy evaluation metrics including Avg Win/Loss, Trades/Month & Market Regimes."""
    if sum_obj.total_trades == 0:
        st.warning("No matching swing trades triggered for those filters. Try widening Year/Period or disabling strict volume filters.")
        return

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Total Trades", sum_obj.total_trades, delta=f"{sum_obj.trades_per_month:.1f} / month")
    k2.metric("Win Rate", f"{sum_obj.win_rate_pct:.1f}%", delta=f"Avg Hold {sum_obj.avg_holding_days:.1f}D")
    k3.metric("Profit Factor", f"{sum_obj.profit_factor:.2f}", delta=f"{sum_obj.avg_r_multiple:+.2f}R avg")
    k4.metric("Net P&L (₹)", format_inr(sum_obj.total_pnl_inr))
    k5.metric("Avg Win / Loss", f"₹{sum_obj.avg_win_inr:,.0f}", delta=f"-₹{sum_obj.avg_loss_inr:,.0f} avg loss")
    k6.metric("Max Drawdown", format_inr(-sum_obj.max_drawdown_inr))

    eq_df = pd.DataFrame(sum_obj.equity_curve)
    if not eq_df.empty:
        fig_eq = go.Figure(
            go.Scatter(
                x=eq_df["date"], y=eq_df["cum_pnl_inr"], mode="lines+markers", fill="tozeroy",
                line=dict(color="#059669" if sum_obj.total_pnl_inr >= 0 else "#dc2626", width=2.2),
                fillcolor="rgba(5,150,105,0.12)" if sum_obj.total_pnl_inr >= 0 else "rgba(220,38,38,0.12)",
                name="Cumulative P&L (₹)",
            )
        )
        fig_eq.add_hline(y=0, line_dash="dot", line_color="#94a3b8")
        fig_eq.update_layout(title=f"Swing Equity Curve (₹) — {sum_obj.year_label}", height=310, margin=dict(l=8, r=12, t=36, b=16), template="plotly_white")
        st.plotly_chart(fig_eq, use_container_width=True, key=f"{key_prefix}_eq_plt")

    if sum_obj.regime_breakdown:
        st.markdown("#### 🌦️ Performance Across Market Conditions (Bullish vs Sideways vs Bearish NIFTY)")
        st.dataframe(pd.DataFrame(sum_obj.regime_breakdown), use_container_width=True, hide_index=True)

    pc1, pc2 = st.columns(2)
    with pc1:
        st.markdown("#### 📅 Period Breakdown")
        st.dataframe(pd.DataFrame(sum_obj.period_breakdown), use_container_width=True, hide_index=True, height=250)
    with pc2:
        st.markdown("#### 🏆 Stock Leaderboard")
        st.dataframe(pd.DataFrame(sum_obj.stock_leaderboard), use_container_width=True, hide_index=True, height=250)

    log_df = pd.DataFrame([
        {
            "Symbol": t.symbol, "Entry Date": t.entry_date, "Exit Date": t.exit_date,
            "Signal / Pattern": t.pattern, "Market": getattr(t, "market_regime", "Bullish"),
            "Entry (₹)": t.entry_price, "SL (₹)": t.stop_loss, "Target (₹)": t.target_price,
            "Exit (₹)": t.exit_price, "Qty": t.qty, "Hold (D)": t.holding_days,
            "Exit Reason": t.exit_reason, "P&L (₹)": t.pnl_inr, "R": f"{t.r_multiple:+.2f}R",
        }
        for t in sum_obj.trades
    ])
    st.dataframe(log_df, use_container_width=True, hide_index=True, height=320)
    st.download_button(
        "⬇️ Download Backtest Report CSV",
        data=log_df.to_csv(index=False).encode("utf-8"),
        file_name=f"{key_prefix}_backtest_{datetime.now().strftime('%Y%m%d')}.csv",
        mime="text/csv",
        key=f"{key_prefix}_csv_dl",
    )


def render_rsi_momentum_section(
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
    """Render Strategy 2 under Swing Trading: RSI Momentum Strategy (RSI > 50 Cross)."""
    st.markdown(
        "<div style='background:linear-gradient(135deg,#ecfdf5 0%,#eef2ff 100%); border:1.5px solid #34d399; border-radius:12px; padding:14px 18px; margin-bottom:12px;'>"
        "<div style='display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;'>"
        "<span style='font-size:1.15rem; font-weight:800; color:#065f46;'>📈 RSI Momentum Strategy — Complete Swing Guide</span>"
        "<span style='background:#059669; color:#fff; padding:3px 10px; border-radius:999px; font-size:0.78rem; font-weight:700;'>"
        "RSI(14) &gt; 50 Cross · 20/50 EMA · Price Action · 2–10 Days</span></div>"
        "<div style='margin-top:8px; font-size:0.90rem; color:#1e293b;'>"
        "Instead of buying simply because a stock has fallen, wait for evidence that <b>buyers are regaining control</b>: "
        "<b>RSI(14) crossing above 50</b> after a pullback in an established <b>20 EMA &gt; 50 EMA</b> uptrend, confirmed by price action &amp; volume."
        "</div></div>",
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        c1, c2, c3 = st.columns([1.0, 1.0, 1.0])
        with c1:
            rsi_cross = float(st.slider("RSI Momentum Crossover Level", min_value=45.0, max_value=60.0, value=50.0, step=1.0, key="rm_cross_lvl"))
        with c2:
            req_vol = st.checkbox("Require Volume > 20-Day Avg", value=True, key="rm_req_vol")
        with c3:
            st.caption("Confirmation Rule: Keep setups as **BUY WATCH** until price breaks above signal candle high.")

    tab_guide, tab_scan, tab_bt = st.tabs([
        "📘 RSI Guide, Comparison & Sizing Calculator",
        "🔍 Daily Nifty 500 RSI Scanner (BUY WATCH / REJECT)",
        "⏮️ 3–5Y RSI Evaluation & Market Regimes",
    ])

    with tab_guide:
        g1, g2 = st.columns([1.0, 1.2])
        with g1:
            st.markdown("#### 1. What is RSI(14) & What Crossing 50 Means")
            st.dataframe(
                pd.DataFrame([
                    {"RSI Range": "0–30", "Interpretation": "Weak momentum / traditionally oversold"},
                    {"RSI Range": "30–40", "Interpretation": "Weak momentum"},
                    {"RSI Range": "40–50", "Interpretation": "Recovering — watch for >50 cross"},
                    {"RSI Range": "50–60", "Interpretation": "Positive momentum (Entry zone)"},
                    {"RSI Range": "60–70", "Interpretation": "Strong bullish momentum"},
                    {"RSI Range": "Above 70", "Interpretation": "Very strong momentum (can stay >70 in strong trends)"},
                ]),
                use_container_width=True,
                hide_index=True,
            )
            st.caption("Central sequence: Mon `38 (Weak)` → Tue `42` → Wed `46` → Thu `49` → **Fri `53 (Bullish Momentum Cross)`**.")
        with g2:
            st.plotly_chart(_build_rsi_textbook_diagram(), use_container_width=True, key="rm_diag_tb")

        st.markdown("#### 2. Filters 1–3 & RSI Momentum Position Sizing Calculator (`₹2,00,000` Example)")
        with st.container(border=True):
            pc1, pc2, pc3, pc4 = st.columns(4)
            with pc1:
                rm_cap = float(st.number_input("Capital (₹)", min_value=10000.0, value=capital, step=25000.0, key="rm_c_cap"))
            with pc2:
                rm_rpct = float(st.number_input("Risk %", min_value=0.1, max_value=5.0, value=risk_pct, step=0.25, key="rm_c_rpct"))
            with pc3:
                rm_ent = float(st.number_input("Entry Trigger (₹)", min_value=1.0, value=503.0, step=1.0, key="rm_c_ent"))
            with pc4:
                rm_sl = float(st.number_input("Swing Stop-Loss (₹)", min_value=0.5, value=469.0, step=1.0, key="rm_c_sl"))
            sz = SwingPullbackScanner.calculate_position_size(rm_cap, rm_rpct, rm_ent, rm_sl)
            rps = sz["risk_per_share"]
            m1, m2, m3, m4, m5, m6 = st.columns(6)
            m1.metric("Max Planned Risk", format_inr(sz["risk_budget"], decimals=0))
            m2.metric("Risk / Share", f"₹{rps:,.2f}")
            m3.metric("Quantity", f"{sz['qty']} sh")
            m4.metric("Investment", format_inr(sz["investment"], decimals=0))
            m5.metric("Planned Loss", format_inr(sz["planned_loss"], decimals=0))
            m6.metric("2R Target & Profit", f"₹{rm_ent + 2 * rps:,.2f}", delta=f"+{format_inr(sz['qty'] * 2 * rps, decimals=0)}")

        c_cmp, c_av = st.columns(2)
        with c_cmp:
            st.markdown("#### 3. RSI Momentum vs 20 EMA Pullback")
            st.dataframe(
                pd.DataFrame([
                    {"Feature": "Main signal", "RSI Momentum": "RSI crosses above 50", "20 EMA Pullback": "Price approaches 20 EMA"},
                    {"Feature": "Main objective", "RSI Momentum": "Catch improving momentum", "20 EMA Pullback": "Buy temporary corrections"},
                    {"Feature": "Entry", "RSI Momentum": "Momentum confirmation (>candle high)", "20 EMA Pullback": "Bullish reversal candle"},
                    {"Feature": "False signals", "RSI Momentum": "Sideways RSI chops", "20 EMA Pullback": "Failed EMA support"},
                    {"Feature": "Holding period", "RSI Momentum": "2–10 days", "20 EMA Pullback": "3–15 days"},
                ]),
                use_container_width=True,
                hide_index=True,
            )
            st.info("💡 **Edge Note:** Even a **45% win rate** is profitable with a genuine **2:1** average reward-to-risk ratio before costs.")
        with c_av:
            st.markdown("#### 4. When to Avoid / Reject Setups")
            st.dataframe(
                pd.DataFrame([
                    {"Situation": "RSI crosses 50 below 50 EMA", "Decision": "REJECT / Avoid"},
                    {"Situation": "RSI repeatedly crosses 50 sideways", "Decision": "REJECT (Choppy)"},
                    {"Situation": "Weak volume & no price confirmation", "Decision": "Wait"},
                    {"Situation": "Price extended far above 20 EMA", "Decision": "Avoid chasing"},
                    {"Situation": "Major resistance immediately above", "Decision": "Avoid"},
                ]),
                use_container_width=True,
                hide_index=True,
            )

    with tab_scan:
        hc1, hc2 = st.columns([3.0, 1.0])
        with hc1:
            if "rm_eval_bundle" not in st.session_state:
                with st.spinner("Scanning Nifty 500 daily RSI > 50 crossovers & volume confirmation..."):
                    raw_b = bundle_loader()
                    scanner = SwingPullbackScanner()
                    meta = raw_b["meta"]
                    nifty_df = raw_b["nifty_df"]
                    evals = []
                    for sym in raw_b["syms"]:
                        df_s, _ = raw_b["stock_frames"][sym]
                        ev = scanner.evaluate_rsi_momentum(
                            sym, df_s, nifty_df=nifty_df, rsi_cross_level=rsi_cross,
                            require_vol_confirm=req_vol, capital=capital, risk_pct=risk_pct, rr_ratio=rr_tgt,
                        )
                        if ev:
                            ev["company"], ev["sector"] = meta[sym]
                            evals.append(ev)
                    ord_map = {"🟢 BUY WATCH (CONFIRMED)": 0, "🟡 BUY WATCH": 1, "⚪ REJECT": 2}
                    evals.sort(key=lambda r: (ord_map.get(r["signal_label"], 3), -r["score"], -r["vol_ratio"]))
                    st.session_state["rm_eval_bundle"] = {"evals": evals, "by_sym": {e["symbol"]: e for e in evals}, "is_live": raw_b["is_live"], "total": raw_b["total_universe"], "refreshed": raw_b["refreshed_at"]}
            rm_b = st.session_state["rm_eval_bundle"]
            st.caption(f"{'🟢 Live NSE Daily Bars' if rm_b['is_live'] else '🟡 Baseline Daily Bars'} • Refreshed: **{rm_b['refreshed']}** • Signals stay `BUY WATCH` until breaking above candle high")
        with hc2:
            if st.button("🔄 Refresh RSI Scan", key="rm_refresh_btn", use_container_width=True):
                st.session_state.pop("rm_eval_bundle", None)
                bundle_clearer()
                st.rerun()

        evals = rm_b["evals"]
        by_sym = rm_b["by_sym"]
        conf_list = [e for e in evals if "CONFIRMED" in e["signal_label"]]
        watch_list = [e for e in evals if e["signal_label"] == "🟡 BUY WATCH"]
        rej_list = [e for e in evals if e["signal_label"] == "⚪ REJECT"]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Nifty 500 Scanned", f"{len(evals)}/{rm_b['total']}")
        k2.metric("🟢 BUY WATCH (CONFIRMED)", len(conf_list))
        k3.metric("🟡 BUY WATCH", len(watch_list))
        k4.metric("⚪ REJECT", len(rej_list))

        fc1, fc2 = st.columns([1.3, 1.5])
        with fc1:
            rm_flt = st.selectbox("Signal Filter", ["All Nifty 500", "All BUY WATCH Only", "BUY WATCH (CONFIRMED) Only", "REJECT Only"], key="rm_sig_flt")
        with fc2:
            rm_q = st.text_input("Search Symbol or Company", placeholder="e.g. EMUDHRA, TCS, BEL...", key="rm_search").strip().upper()

        filtered = [
            e for e in evals
            if (rm_flt != "All BUY WATCH Only" or "BUY WATCH" in e["signal_label"])
            and (rm_flt != "BUY WATCH (CONFIRMED) Only" or "CONFIRMED" in e["signal_label"])
            and (rm_flt != "REJECT Only" or e["signal_label"] == "⚪ REJECT")
            and (not rm_q or rm_q in e["symbol"] or rm_q in e["company"].upper())
        ]

        if filtered:
            rep_df = pd.DataFrame([
                {
                    "Stock": e["symbol"], "Company": e["company"], "Signal": e["signal_label"],
                    "Prev RSI": e["rsi_prev"], "RSI(14)": e["rsi14"], "RSI Band": e["rsi_band"],
                    "Close (₹)": e["ltp"], "20 EMA": e["ema20"], "50 EMA": e["ema50"],
                    "Vol (vs 20D)": f"{e['vol_ratio']:.2f}×", "Pattern": e["pattern"],
                    "Entry Trigger (₹)": e["entry"], "Swing SL (₹)": e["stop_loss"],
                    "2R Target (₹)": e["target_2r"], "Qty": e["qty"], "Avoid / Note": ", ".join(e["avoid_reasons"]) or "Clean",
                }
                for e in filtered
            ])
            tbl_rm = st.dataframe(
                rep_df.style.map(_style_rsi_signal, subset=["Signal"]),
                use_container_width=True,
                hide_index=True,
                height=400,
                on_select="rerun",
                selection_mode="single-row",
                key="rm_scanner_grid",
            )
            sel_r = tbl_rm.selection.get("rows", []) if tbl_rm else []
            if sel_r and 0 <= sel_r[0] < len(filtered):
                c_sym = filtered[sel_r[0]]["symbol"]
                if st.session_state.get("_rm_last_row") != c_sym:
                    st.session_state["_rm_last_row"] = c_sym
                    st.session_state["rm_pick_sym"] = c_sym
                    st.session_state["rm_popup_symbol"] = c_sym
            st.download_button(
                "⬇️ Download RSI Scanner Report (Excel CSV)",
                data=rep_df.to_csv(index=False).encode("utf-8"),
                file_name=f"rsi_momentum_scanner_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv",
                key="rm_csv_dl",
            )

        pool = [e["symbol"] for e in (filtered if filtered else evals)]
        if pool:
            _render_inline_swing_inspector(
                by_sym=by_sym,
                pool=pool,
                prefix="rm",
                proposal_pusher=proposal_pusher,
                proposal_btn_label="🚀 Send CNC BUY WATCH",
            )

    with tab_bt:
        st.markdown("### ⏮️ RSI Momentum Backtest (3–5 Year Historical Evaluation & Market Regimes)")
        meta_map = load_swing_nifty500_meta()
        b1, b2, b3, b4 = st.columns([1.4, 1.3, 1.0, 1.0])
        yr_opt = b1.selectbox("Select Year / Multi-Year", list(bt_years_map.keys()), index=len(bt_years_map) - 1, key="rm_bt_yr")
        un_opt = b2.selectbox("Stock Universe", ["Top 25 Nifty 500 Leaders", "Top 50 Nifty 500", "Top 100 Nifty 500"], index=0, key="rm_bt_univ")
        hold_d = int(b3.slider("Max Hold (Days)", 5, 15, 10, key="rm_bt_hold"))
        bt_vol = b4.checkbox("Require Vol ≥ 20D Avg", value=True, key="rm_bt_vol")

        yr_val, period_str, res_desc, by_year = bt_years_map[yr_opt]
        top_n = 25 if "25 " in un_opt else (50 if "50 " in un_opt else 100)
        bt_syms = list(meta_map.keys())[:top_n]
        scanner = SwingPullbackScanner()

        if st.button("🚀 Run 3–5Y RSI Momentum Backtest", key="rm_bt_run", type="primary"):
            with st.spinner(f"Backtesting RSI > {rsi_cross:.0f} across {len(bt_syms)} NSE stocks ({yr_opt})..."):
                bars_hist, _ = bt_bars_loader(tuple(["NIFTY 50"] + bt_syms), period_str)
                nifty_h = bars_hist.get("NIFTY 50")
                all_tr = []
                for sym in bt_syms:
                    sdf = bars_hist.get(sym)
                    if sdf is None or len(sdf) < 60:
                        sdf = synthetic_fallback_fn(sym, 650.0, 400)
                    all_tr.extend(
                        scanner.backtest_symbol_rsi_momentum(
                            sym, sdf, nifty_df=nifty_h, year=yr_val, rsi_cross_level=rsi_cross,
                            require_vol=bt_vol, mode="RSI_MOMENTUM", capital=capital, risk_pct=risk_pct,
                            rr_ratio=rr_tgt, max_hold_days=hold_d,
                        )
                    )
                st.session_state["rm_bt_summary"] = scanner.aggregate_backtest(
                    all_tr, yr_opt, f"RSI>{rsi_cross:.0f} | Vol={'ON' if bt_vol else 'OFF'} | Hold≤{hold_d}D",
                    f"{un_opt} ({len(bt_syms)})", len(bt_syms), group_by_year=by_year,
                )

        if "rm_bt_summary" in st.session_state:
            _render_backtest_eval_section(st.session_state["rm_bt_summary"], key_prefix="rm_bt")
        else:
            st.info("👆 Click **🚀 Run 3–5Y RSI Momentum Backtest** above to evaluate Win Rate, Avg Win/Loss, Trades/Month & Market Regimes.")


def render_combined_swing_section(
    bundle_loader: Callable[[], dict[str, Any]],
    bundle_clearer: Callable[[], None],
    bt_bars_loader: Callable[[tuple[str, ...], str], tuple[dict[str, pd.DataFrame], bool]],
    bt_years_map: dict[str, tuple[int | None, str, str, bool]],
    synthetic_fallback_fn: Callable[[str, float, int], pd.DataFrame],
    proposal_pusher: Callable[[dict[str, Any]], None],
    capital: float,
    risk_pct: float,
    rsi_band: tuple[int, int],
    max_dist: float,
    rr_tgt: float,
) -> None:
    """Render Strategy 4: Combined 3-Strategy Ranking (20 EMA Pullback + RSI Momentum + MACD Crossover + Excel Report)."""
    st.markdown(
        "<div style='background:linear-gradient(135deg,#fff7ed 0%,#dcfce7 100%); border:1.5px solid #fb923c; border-radius:12px; padding:14px 18px; margin-bottom:12px;'>"
        "<div style='display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;'>"
        "<span style='font-size:1.15rem; font-weight:800; color:#9a3412;'>🔥 Combined 3-Strategy Ranking — 20 EMA Pullback + RSI &gt; 50 + MACD Crossover</span>"
        "<span style='background:#ea580c; color:#fff; padding:3px 10px; border-radius:999px; font-size:0.78rem; font-weight:700;'>"
        "3 Independent Scanners · Ranked Confluence · Multi-Sheet Excel</span></div>"
        "<div style='margin-top:8px; font-size:0.90rem; color:#1e293b;'>"
        "Avoid requiring all three triggers at once—instead monitor all 3 strategies side by side across Nifty 500 daily charts: "
        "(1) <b>20 EMA Pullback</b>, (2) <b>RSI &gt; 50 Momentum</b>, (3) <b>MACD (12,26,9) Crossover</b>, plus <b>Dual/Triple Confluence</b> ranking &amp; Excel workbook export."
        "</div></div>",
        unsafe_allow_html=True,
    )

    tab_scan, tab_bt = st.tabs(["🔥 Live 3-Strategy Ranking & Excel", "⏮️ Combined Confluence Backtest (2021–2026)"])

    with tab_scan:
        comb_cfg = (rsi_band, max_dist, capital, risk_pct, rr_tgt)
        if st.session_state.get("comb_eval_cfg") != comb_cfg or "comb_eval_bundle" not in st.session_state:
            with st.spinner("Scanning Nifty 500 across 20 EMA Pullback, RSI > 50 & MACD Crossover..."):
                raw_b = bundle_loader()
                scanner = SwingPullbackScanner()
                meta = raw_b["meta"]
                nifty_df = raw_b["nifty_df"]
                evals = []
                for sym in raw_b["syms"]:
                    df_s, _ = raw_b["stock_frames"][sym]
                    ev = scanner.evaluate_combined_signals(
                        sym, df_s, nifty_df=nifty_df, rsi_min=rsi_band[0], rsi_max=rsi_band[1],
                        max_dist_ema20_pct=max_dist, capital=capital, risk_pct=risk_pct, rr_ratio=rr_tgt,
                    )
                    if ev:
                        ev["company"], ev["sector"] = meta[sym]
                        evals.append(ev)
                evals.sort(key=lambda r: (r["signal_count"], r["is_combined"], r["score"]), reverse=True)
                st.session_state["comb_eval_bundle"] = {"evals": evals, "by_sym": {e["symbol"]: e for e in evals}, "total": raw_b["total_universe"]}
                st.session_state["comb_eval_cfg"] = comb_cfg
        cb = st.session_state["comb_eval_bundle"]
        evals = cb["evals"]
        by_sym = cb["by_sym"]

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Nifty 500 Scanned", f"{len(evals)}/{cb['total']}")
        k2.metric("🔥 Combined (2–3 Signals)", sum(1 for e in evals if e["is_combined"]))
        k3.metric("🌊 20 EMA Pullback", sum(1 for e in evals if e["has_pb"]))
        k4.metric("📈 RSI > 50 Momentum", sum(1 for e in evals if e["has_rsi"]))
        k5.metric("📉 MACD Crossover", sum(1 for e in evals if e.get("has_macd")))

        sig_opt = st.selectbox(
            "Filter Signal Group",
            [
                "All Nifty 500",
                "🔥 Combined Only (2+ Signals)",
                "👑 3/3 Triple Confluence Only",
                "Any Active Signal (1+)",
                "🌊 20 EMA Pullback Only",
                "📈 RSI Momentum Only",
                "📉 MACD Crossover Only",
            ],
            key="comb_flt",
        )
        flt = [
            e for e in evals
            if (sig_opt != "🔥 Combined Only (2+ Signals)" or e["is_combined"])
            and (sig_opt != "👑 3/3 Triple Confluence Only" or e.get("signal_count", 0) >= 3)
            and (sig_opt != "Any Active Signal (1+)" or e.get("signal_count", 0) >= 1)
            and (sig_opt != "🌊 20 EMA Pullback Only" or e["has_pb"])
            and (sig_opt != "📈 RSI Momentum Only" or e["has_rsi"])
            and (sig_opt != "📉 MACD Crossover Only" or e.get("has_macd"))
        ]

        if flt:
            def _to_comb_row(e: dict[str, Any]) -> dict[str, Any]:
                return {
                    "Symbol": e["symbol"], "Company": e["company"], "Confluence": e.get("confluence_tier", e["combined_status"]),
                    "20 EMA Pullback": e["sig_ema20_pullback"], "RSI Momentum": e["sig_rsi_momentum"],
                    "MACD Crossover": e.get("sig_macd_crossover", "⚪ REJECT"),
                    "Close (₹)": e["ltp"], "50 EMA": e["ema50"],
                    "Curr RSI": e["rsi14"], "MACD": e.get("macd_line", 0.0), "Vol (vs 20D)": f"{e['vol_ratio']:.2f}×",
                    "Entry (₹)": e["entry"], "SL (₹)": e["stop_loss"], "2R Target (₹)": e["target_2r"], "Qty": e["qty"], "Score": e["score"],
                }

            all_cdf = pd.DataFrame([_to_comb_row(e) for e in evals])
            cdf = pd.DataFrame([_to_comb_row(e) for e in flt])

            dl1, dl2, _ = st.columns([1.3, 1.0, 1.9])
            xlsx_comb = export_swing_excel_bytes({
                "Top_Ranked_Opportunities": all_cdf[all_cdf["Confluence"] != "0/3 No Trigger"].head(50)
                if not all_cdf[all_cdf["Confluence"] != "0/3 No Trigger"].empty
                else all_cdf.head(30),
                "Combined_Confluence": all_cdf[all_cdf["Confluence"].str.contains("Triple|Dual", na=False)],
                "20EMA_Pullback": all_cdf[all_cdf["20 EMA Pullback"].str.contains("BUY|STAGE|TRIGGER", na=False)],
                "RSI_Momentum": all_cdf[all_cdf["RSI Momentum"].str.contains("BUY WATCH", na=False)],
                "MACD_Crossover": all_cdf[all_cdf["MACD Crossover"].str.contains("BUY SIGNAL|BUY WATCH", na=False)],
                "All_Nifty_500_Ranked": all_cdf,
            })
            dl1.download_button(
                "📊 Download 3-Strategy Excel Report (.xlsx)",
                data=xlsx_comb,
                file_name="nifty500_swing_3strategy_report.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key="comb_dl_xlsx",
                use_container_width=True,
            )
            dl2.download_button(
                "📥 Download CSV",
                data=cdf.to_csv(index=False).encode("utf-8"),
                file_name="nifty500_swing_combined_ranking.csv",
                mime="text/csv",
                key="comb_dl_csv",
                use_container_width=True,
            )

            tbl_cb = st.dataframe(
                cdf.style.map(_style_rsi_signal, subset=["Confluence", "20 EMA Pullback", "RSI Momentum", "MACD Crossover"]),
                use_container_width=True,
                hide_index=True,
                height=400,
                on_select="rerun",
                selection_mode="single-row",
                key="comb_scanner_grid",
            )
            sel_c = tbl_cb.selection.get("rows", []) if tbl_cb else []
            if sel_c and 0 <= sel_c[0] < len(flt):
                c_sym = flt[sel_c[0]]["symbol"]
                if st.session_state.get("_comb_last_row") != c_sym:
                    st.session_state["_comb_last_row"] = c_sym
                    st.session_state["comb_pick_sym"] = c_sym
                    st.session_state["comb_popup_symbol"] = c_sym

        pool = [e["symbol"] for e in (flt if flt else evals)]
        if pool:
            _render_inline_swing_inspector(
                by_sym=by_sym,
                pool=pool,
                prefix="comb",
                proposal_pusher=proposal_pusher,
                proposal_btn_label="🚀 Send Combined CNC Setup",
            )

    with tab_bt:
        st.markdown("### ⏮️ Backtest: Combined (20 EMA Pullback + RSI > 50 Together)")
        meta_map = load_swing_nifty500_meta()
        b1, b2, b3 = st.columns([1.4, 1.3, 1.0])
        yr_opt = b1.selectbox("Select Year / Multi-Year", list(bt_years_map.keys()), index=len(bt_years_map) - 1, key="comb_bt_yr")
        un_opt = b2.selectbox("Stock Universe", ["Top 25 Nifty 500 Leaders", "Top 50 Nifty 500"], index=0, key="comb_bt_univ")
        hold_d = int(b3.slider("Max Hold (Days)", 5, 15, 10, key="comb_bt_hold"))

        yr_val, period_str, _, by_year = bt_years_map[yr_opt]
        bt_syms = list(meta_map.keys())[: (25 if "25 " in un_opt else 50)]
        scanner = SwingPullbackScanner()

        if st.button("🚀 Run Combined Strategy Backtest", key="comb_bt_run", type="primary"):
            with st.spinner(f"Backtesting Combined Signals across {len(bt_syms)} NSE stocks ({yr_opt})..."):
                bars_hist, _ = bt_bars_loader(tuple(["NIFTY 50"] + bt_syms), period_str)
                nifty_h = bars_hist.get("NIFTY 50")
                all_tr = []
                for sym in bt_syms:
                    sdf = bars_hist.get(sym)
                    if sdf is None or len(sdf) < 60:
                        sdf = synthetic_fallback_fn(sym, 650.0, 400)
                    all_tr.extend(
                        scanner.backtest_symbol_rsi_momentum(
                            sym, sdf, nifty_df=nifty_h, year=yr_val, mode="COMBINED",
                            capital=capital, risk_pct=risk_pct, rr_ratio=rr_tgt, max_hold_days=hold_d,
                        )
                    )
                st.session_state["comb_bt_summary"] = scanner.aggregate_backtest(
                    all_tr, yr_opt, f"Combined Pullback+RSI>50 | Hold≤{hold_d}D",
                    f"{un_opt} ({len(bt_syms)})", len(bt_syms), group_by_year=by_year,
                )

        if "comb_bt_summary" in st.session_state:
            _render_backtest_eval_section(st.session_state["comb_bt_summary"], key_prefix="comb_bt")
        else:
            st.info("👆 Click **🚀 Run Combined Strategy Backtest** above to evaluate Combined Signals across regimes.")
