"""
Gap and Go Strategy Panel for Intraday Trading.

Implements Strategy 4: Gap and Go:
- Pre-market news / NSE announcements & gap-up / gap-down scanning vs previous day close
- First 5–15 minute opening wait window to confirm the gap holds (no immediate fill)
- Strong volume confirmation (>= 1.5x 20-bar average) + continuation above/below opening range
- Quick gap-fail exit warning if price falls back toward prior day close
- Interactive 5m Plotly & Lightweight Charts modal, Pre-Market News check, and Year-selectable Backtest.
"""
from __future__ import annotations

import importlib
import json
import math
from datetime import datetime, timedelta
from typing import Any, Callable

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import streamlit.components.v1 as components

from core.models import TradeDirection
from dashboard.paper_engine import format_inr, get_paper_engine
from dashboard.views.momentum_trading_panel import (
    _fetch_stock_news_headlines,
    _mom_chart_urls,
    _mom_signal_badge,
    _mom_style_signal,
)
import strategies.equity.intraday_scanner as _intra_mod

if (
    not getattr(_intra_mod.IntradayScanner, "_SUPPORTS_GAP_AND_GO", False)
    or not hasattr(_intra_mod.IntradayScanner, "evaluate_gap_and_go_rules")
):
    _intra_mod = importlib.reload(_intra_mod)

IntradayBacktestSummary = _intra_mod.IntradayBacktestSummary
IntradayScanResult = _intra_mod.IntradayScanResult
IntradayScanner = _intra_mod.IntradayScanner
IntradaySignalType = _intra_mod.IntradaySignalType
load_intraday_nifty500_meta = _intra_mod.load_intraday_nifty500_meta

_GAP_PANEL_VERSION = 3


def _unpack_meta(meta_val: Any, sym: str) -> tuple[str, str]:
    """Unpack Nifty 500 metadata whether stored as (company_name, sector) tuple or dict."""
    if isinstance(meta_val, (tuple, list)) and len(meta_val) >= 2:
        return str(meta_val[0]), str(meta_val[1])
    if isinstance(meta_val, dict):
        return str(meta_val.get("company_name", sym)), str(meta_val.get("sector", "Nifty 500"))
    return sym, "Nifty 500"


def _build_gap_diagram(is_gap_up: bool, wait_minutes: int = 15, max_sl_pct: float = 1.0) -> go.Figure:
    """Build illustrative 5-minute Gap and Go continuation diagram (Gap Up HDFC example & Gap Down short)."""
    start_dt = datetime(2026, 12, 10, 9, 15)
    labels = [(start_dt + timedelta(minutes=5 * i)).strftime("%H:%M") for i in range(13)]
    wait_bars = max(1, min(3, wait_minutes // 5))

    if is_gap_up:
        prev_close = 1700.0
        opens =  [1740, 1742, 1743, 1744, 1746, 1751, 1756, 1759, 1763, 1766, 1768, 1769, 1770]
        closes = [1742, 1743, 1745, 1746, 1751, 1756, 1759, 1763, 1766, 1768, 1769, 1770, 1771]
        highs =  [1744, 1744, 1745, 1747, 1752, 1757, 1761, 1764, 1767, 1770, 1771, 1772, 1773]
        lows =   [1738, 1740, 1741, 1743, 1745, 1750, 1754, 1758, 1761, 1764, 1766, 1767, 1768]
        vwap =   [1741, 1742, 1743, 1744, 1746, 1749, 1752, 1755, 1758, 1761, 1763, 1765, 1766]
        vols =   [  92,   65,   60,   98,   85,   74,   66,   62,   55,   50,   44,   40,   38]
        bo_idx = max(wait_bars, 3)
        entry_p = closes[bo_idx]
        stop_p = round(max(min(lows[:wait_bars]), entry_p * (1.0 - max_sl_pct / 100.0)), 2)
        tgt_p = 1770.0
        title = f"Gap Up & Go BUY (HDFC ₹1,700 -> ₹1,740 Open -> Holds {wait_minutes}m -> ₹1,770)"
    else:
        prev_close = 1740.0
        opens =  [1700, 1698, 1696, 1695, 1691, 1686, 1682, 1679, 1675, 1672, 1670, 1669, 1668]
        closes = [1698, 1696, 1695, 1691, 1686, 1682, 1679, 1675, 1672, 1670, 1669, 1668, 1667]
        highs =  [1702, 1700, 1698, 1696, 1692, 1688, 1684, 1680, 1677, 1674, 1672, 1671, 1670]
        lows =   [1696, 1695, 1694, 1690, 1685, 1680, 1677, 1673, 1670, 1668, 1667, 1666, 1665]
        vwap =   [1699, 1698, 1697, 1695, 1692, 1689, 1686, 1683, 1680, 1677, 1675, 1673, 1672]
        vols =   [  90,   64,   58,   96,   82,   72,   65,   60,   54,   48,   42,   39,   36]
        bo_idx = max(wait_bars, 3)
        entry_p = closes[bo_idx]
        stop_p = round(min(max(highs[:wait_bars]), entry_p * (1.0 + max_sl_pct / 100.0)), 2)
        tgt_p = 1668.0
        title = f"Gap Down & Go SHORT: Gap Down -> Holds {wait_minutes}m Below Prev Close -> Break Low"

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05, row_heights=[0.70, 0.30])
    fig.add_trace(
        go.Candlestick(
            x=labels, open=opens, high=highs, low=lows, close=closes,
            increasing=dict(line=dict(color="#15803d"), fillcolor="#16a34a"),
            decreasing=dict(line=dict(color="#b91c1c"), fillcolor="#dc2626"),
            showlegend=False,
        ),
        row=1, col=1,
    )
    fig.add_trace(go.Scatter(x=labels, y=vwap, mode="lines", line=dict(color="#0284c7", width=2), name="VWAP"), row=1, col=1)
    fig.add_hline(y=prev_close, line_dash="dash", line_color="#64748b", annotation_text=f"Prev Close ₹{prev_close:,.0f}", row=1, col=1)
    fig.add_hrect(
        y0=min(prev_close, opens[0]), y1=max(prev_close, opens[0]),
        fillcolor="rgba(245,158,11,0.12)" if is_gap_up else "rgba(225,29,72,0.10)",
        line_width=0, row=1, col=1,
    )
    fig.add_vrect(
        x0=-0.45, x1=wait_bars - 0.55,
        fillcolor="rgba(14,165,233,0.10)", line_dash="dot", line_color="#0284c7", row=1, col=1,
    )
    fig.add_hline(y=stop_p, line_dash="dot", line_color="#ef4444", annotation_text="Quick Exit SL", row=1, col=1)
    fig.add_hline(y=tgt_p, line_dash="dot", line_color="#16a34a", annotation_text=f"Target ₹{tgt_p:,.0f}", row=1, col=1)
    fig.add_annotation(
        x=labels[bo_idx], y=entry_p,
        text="<b>BUY Continuation</b>" if is_gap_up else "<b>SHORT Continuation</b>",
        showarrow=True, arrowhead=2, ay=-24 if is_gap_up else 24,
        bgcolor="#15803d" if is_gap_up else "#dc2626", font=dict(color="#fff", size=9.5), row=1, col=1,
    )

    v_cols = ["#f59e0b" if i in (0, bo_idx) else "rgba(100,116,139,0.45)" for i in range(len(vols))]
    fig.add_trace(go.Bar(x=labels, y=vols, marker=dict(color=v_cols), showlegend=False), row=2, col=1)
    fig.update_layout(
        title=dict(text=title, font=dict(size=12, color="#0f172a")),
        height=345, margin=dict(l=8, r=12, t=36, b=14), template="plotly_white",
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", xaxis_rangeslider_visible=False, showlegend=False,
    )
    return fig


def _build_live_gap_fig(chosen: dict[str, Any], height: int = 430) -> go.Figure:
    """Build interactive live 5m Gap and Go chart with Prev Close, Gap Zone, Wait Window, VWAP & Volume."""
    tdf = chosen["today_df"]
    vws = chosen["vwap_series"]
    x_vals = tdf["timestamp"]

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=[0.72, 0.28])
    fig.add_trace(
        go.Candlestick(
            x=x_vals, open=tdf["open"], high=tdf["high"], low=tdf["low"], close=tdf["close"],
            increasing=dict(line=dict(color="#15803d"), fillcolor="#16a34a"),
            decreasing=dict(line=dict(color="#b91c1c"), fillcolor="#dc2626"),
            name="5m Price", showlegend=False,
        ),
        row=1, col=1,
    )
    fig.add_trace(go.Scatter(x=x_vals, y=vws, mode="lines", line=dict(color="#0284c7", width=2), name="VWAP"), row=1, col=1)

    prev_c = chosen["prev_close"]
    open_p = chosen["open_price"]
    fig.add_hline(y=prev_c, line_dash="dash", line_color="#64748b", annotation_text=f"Prev Close ₹{prev_c:,.2f}", row=1, col=1)
    fig.add_hline(y=open_p, line_dash="dot", line_color="#d97706", annotation_text=f"Open ₹{open_p:,.2f} ({chosen['gap_pct']:+.2f}%)", row=1, col=1)

    if chosen["wait_high"] > 0 and chosen["wait_low"] > 0:
        fig.add_hline(y=chosen["wait_high"], line_dash="dot", line_color="#0f766e", annotation_text=f"Wait High ₹{chosen['wait_high']:,.2f}", row=1, col=1)
        fig.add_hline(y=chosen["wait_low"], line_dash="dot", line_color="#be123c", annotation_text=f"Wait Low ₹{chosen['wait_low']:,.2f}", row=1, col=1)

    w_end_i = min(len(x_vals) - 1, chosen.get("wait_end_idx", 0))
    if len(x_vals) >= 2:
        fig.add_vrect(
            x0=x_vals.iloc[0], x1=x_vals.iloc[w_end_i],
            fillcolor="rgba(14,165,233,0.10)", line_width=0, row=1, col=1,
        )

    fig.add_hline(y=chosen["stop"], line_dash="dot", line_color="#ef4444", annotation_text=f"Quick SL ₹{chosen['stop']:,.2f}", row=1, col=1)
    fig.add_hline(y=chosen["target"], line_dash="dot", line_color="#16a34a", annotation_text=f"Target ₹{chosen['target']:,.2f}", row=1, col=1)

    sig = chosen["signal_side"]
    if sig in ("BUY", "SELL") and not tdf.empty:
        is_buy = sig == "BUY"
        s_idx = chosen.get("signal_bar_idx")
        ann_x = x_vals.iloc[s_idx] if (s_idx is not None and 0 <= s_idx < len(tdf)) else x_vals.iloc[-1]
        ann_y = float(tdf["close"].iloc[s_idx]) if (s_idx is not None and 0 <= s_idx < len(tdf)) else chosen["ltp"]
        s_tm = f" {chosen['signal_time']}" if chosen.get("signal_time") else ""
        fig.add_annotation(
            x=ann_x, y=ann_y, text=f"<b>GAP {sig}{s_tm} @ ₹{ann_y:,.2f}</b>",
            showarrow=True, arrowhead=2, ay=-26 if is_buy else 26,
            bgcolor="#15803d" if is_buy else "#dc2626", font=dict(color="#fff", size=10), row=1, col=1,
        )

    vcols = ["rgba(22,163,74,0.45)" if c >= o else "rgba(220,38,38,0.40)" for o, c in zip(tdf["open"], tdf["close"])]
    fig.add_trace(go.Bar(x=x_vals, y=tdf["volume"], marker=dict(color=vcols), showlegend=False), row=2, col=1)
    fig.update_layout(
        title=f"{chosen['symbol']} ({_mom_signal_badge(sig)}) — 5m Gap & Go ({chosen['gap_pct']:+.2f}% Gap · Wait 09:15–{chosen['wait_end']})",
        height=height, margin=dict(l=8, r=12, t=38, b=16), template="plotly_white",
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
    )
    return fig


def _render_gap_lightweight_chart(chosen: dict[str, Any], height: int = 500) -> None:
    """Render TradingView Lightweight Charts 5m Gap & Go canvas with Prev Close, Wait Range & VWAP."""
    tdf = chosen["today_df"].copy().reset_index(drop=True)
    vws = chosen["vwap_series"].reset_index(drop=True)
    candles, vwap_pts, vol_pts = [], [], []
    for idx, row in tdf.iterrows():
        ts_val = pd.Timestamp(row["timestamp"])
        epoch_sec = int(ts_val.timestamp()) + 19800
        o, h, l, c = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
        v = float(row["volume"])
        candles.append({"time": epoch_sec, "open": round(o, 2), "high": round(h, 2), "low": round(l, 2), "close": round(c, 2)})
        vwap_pts.append({"time": epoch_sec, "value": round(float(vws.iloc[idx]), 2)})
        vol_pts.append({"time": epoch_sec, "value": v, "color": "rgba(22,163,74,0.45)" if c >= o else "rgba(220,38,38,0.45)"})

    markers = []
    if chosen.get("signal_side") in ("BUY", "SELL") and chosen.get("signal_bar_idx") is not None:
        s_i = chosen["signal_bar_idx"]
        if 0 <= s_i < len(candles):
            is_buy = chosen["signal_side"] == "BUY"
            markers.append({
                "time": candles[s_i]["time"],
                "position": "belowBar" if is_buy else "aboveBar",
                "color": "#15803d" if is_buy else "#dc2626",
                "shape": "arrowUp" if is_buy else "arrowDown",
                "text": f"GAP {chosen['signal_side']} {chosen.get('signal_time', '')}",
            })

    cid = f"gap_lwc_{chosen['symbol'].replace('&', '_')}_{chosen.get('wait_end', '0930').replace(':', '')}"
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
          timeScale: {{ borderColor: '#cbd5e1', timeVisible: true, secondsVisible: false }},
        }});
        const cs = chart.addCandlestickSeries({{
          upColor: '#16a34a', downColor: '#dc2626',
          borderUpColor: '#15803d', borderDownColor: '#b91c1c',
          wickUpColor: '#15803d', wickDownColor: '#b91c1c',
        }});
        cs.setData({json.dumps(candles)});
        cs.setMarkers({json.dumps(markers)});
        cs.createPriceLine({{ price: {float(chosen['prev_close'])}, color: '#64748b', lineWidth: 2, lineStyle: 2, title: 'Prev Close {chosen["gap_pct"]:+.2f}%' }});
        cs.createPriceLine({{ price: {float(chosen['wait_high'])}, color: '#0f766e', lineWidth: 1, lineStyle: 2, title: 'Wait High' }});
        cs.createPriceLine({{ price: {float(chosen['wait_low'])}, color: '#be123c', lineWidth: 1, lineStyle: 2, title: 'Wait Low' }});
        cs.createPriceLine({{ price: {float(chosen['stop'])}, color: '#ef4444', lineWidth: 1, lineStyle: 1, title: 'Quick SL' }});
        cs.createPriceLine({{ price: {float(chosen['target'])}, color: '#16a34a', lineWidth: 1, lineStyle: 1, title: 'Target' }});
        const vLine = chart.addLineSeries({{ color: '#0284c7', lineWidth: 2, title: 'VWAP' }});
        vLine.setData({json.dumps(vwap_pts)});
        const vol = chart.addHistogramSeries({{ priceFormat: {{ type: 'volume' }}, priceScaleId: '' }});
        vol.priceScale().applyOptions({{ scaleMargins: {{ top: 0.78, bottom: 0 }} }});
        vol.setData({json.dumps(vol_pts)});
        chart.timeScale().fitContent();
        new ResizeObserver(() => chart.applyOptions({{ width: el.clientWidth }})).observe(el);
      }})();
    </script>
    """
    components.html(html, height=height + 10)


def _push_gap_proposal(scanner: IntradayScanner, chosen: dict[str, Any]) -> None:
    """Create a Gap and Go proposal and queue into Paper Engine Trade Approvals."""
    sym = chosen["symbol"]
    engine = get_paper_engine()
    if any(p.symbol == sym for p in engine.proposals):
        st.warning(f"A proposal for {sym} is already active in Trade Approvals.")
        return

    side = chosen["signal_side"]
    is_short = "SELL" in side or "SHORT" in side
    direction = TradeDirection.SELL if is_short else TradeDirection.BUY
    entry = float(chosen["entry"])
    stop = float(chosen["stop"])
    target = float(chosen["target"])
    risk_ps = max(0.5, abs(entry - stop))

    tdf = chosen["today_df"]
    cand = IntradayScanResult(
        symbol=sym,
        ltp=float(chosen["ltp"]),
        vwap=float(chosen["vwap"]),
        change_pct=float(chosen["gap_pct"]),
        rvol=float(chosen["vol_ratio_20"]),
        orb_high=float(chosen["wait_high"]),
        orb_low=float(chosen["wait_low"]),
        day_high=round(float(tdf["high"].max()), 2) if not tdf.empty else float(chosen["ltp"]),
        day_low=round(float(tdf["low"].min()), 2) if not tdf.empty else float(chosen["ltp"]),
        signal_type=IntradaySignalType.ORB_BEARISH_BREAKOUT if is_short else IntradaySignalType.ORB_BULLISH_BREAKOUT,
        direction=direction,
        quality_score=84.0 if side in ("BUY", "SELL") else 65.0,
        suggested_entry=entry,
        suggested_stop=stop,
        suggested_target=target,
        risk_reward_ratio=float(chosen["rr_ratio"]),
        atr=round(max(0.5, risk_ps), 2),
        description=(
            f"Gap & Go {side}: {chosen['gap_pct']:+.2f}% vs Prev Close ₹{chosen['prev_close']:,.2f} | "
            f"Wait 09:15–{chosen['wait_end']} | Vol {chosen['vol_ratio_20']:.2f}x | R:R 1:{chosen['rr_ratio']:.1f}"
        ),
    )
    prop = scanner.generate_intraday_proposal(cand)
    engine.proposals.insert(0, prop)
    engine.system_status.pending_approvals = len(engine.proposals)
    st.success(f"Sent **{sym} ({direction.value})** Gap & Go MIS proposal to **Trade Approvals**!")
    st.toast(f"{sym} added to Trade Approvals!", icon="🚀")


@st.dialog("🚀 Gap and Go — Original Chart, Pre-Market News & Checklist", width="large")
def _show_gap_popup_dialog(chosen: dict[str, Any], scanner: IntradayScanner) -> None:
    """Modal popup with interactive 5m chart, Lightweight Charts canvas, NSE/Yahoo news & trade approval."""
    sym = chosen["symbol"]
    meta_map = load_intraday_nifty500_meta()
    co_name, sector = _unpack_meta(meta_map.get(sym), sym)
    sig = chosen["signal_side"]
    sig_time = f"{chosen['signal_time']} IST" if chosen.get("signal_time") and sig in ("BUY", "SELL") else f"Watch ({chosen.get('bar_time', '—')})"

    st.markdown(
        f"<div style='background:linear-gradient(90deg,#f0fdfa 0%,#fef3c7 100%); border:1.5px solid #99f6e4; border-radius:10px; padding:10px 14px; margin-bottom:10px;'>"
        f"<div style='display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;'>"
        f"<div><span style='font-size:1.25rem; font-weight:800; color:#0f172a;'>{co_name}</span> "
        f"<span style='font-size:0.95rem; font-weight:700; color:#0f766e;'>{sym} · NSE</span></div>"
        f"<div><span style='background:#0f766e; color:#fff; padding:4px 10px; border-radius:999px; font-weight:700; font-size:0.82rem;'>"
        f"{_mom_signal_badge(sig)} · {sig_time}</span></div></div>"
        f"<div style='margin-top:6px; font-size:0.86rem; color:#334155;'>"
        f"{sector} · Prev Close: <b>₹{chosen['prev_close']:,.2f}</b> · Open: <b>₹{chosen['open_price']:,.2f}</b> "
        f"(Gap: <b>{chosen['gap_pct']:+.2f}% / ₹{chosen['gap_inr']:+,.2f}</b>) · LTP: <b>₹{chosen['ltp']:,.2f}</b> · "
        f"Vol: <b>{chosen['vol_ratio_20']:.2f}×</b>"
        f"</div></div>",
        unsafe_allow_html=True,
    )

    if chosen["gap_filled"] or chosen["gap_reversing"]:
        st.error("⚠️ **Gap Fill / Reversal Warning**: Price is slipping back toward the previous close or below Open & VWAP. Exit quickly or avoid chasing!")

    ch1, ch2, ch3, ch4 = st.columns(4)
    cdict = chosen["checks"]
    ch1.metric("Significant Gap", "✅ Pass" if cdict["significant_gap"] else "⏳ Small Gap", delta=f"{chosen['gap_pct']:+.2f}%")
    ch2.metric(f"First {chosen['wait_minutes']}m Hold", "✅ Held" if cdict["gap_held"] else "⚠️ Filled/Slipped")
    ch3.metric("Breakout Past Wait Range", "✅ Yes" if cdict["wait_breakout"] else "⏳ Inside")
    ch4.metric("Strong Volume", "✅ Yes" if cdict["volume_strong"] else "⏳ Low Vol", delta=f"{chosen['vol_ratio_20']:.2f}×")

    urls = _mom_chart_urls(sym)
    lk1, lk2, lk3, lk4 = st.columns(4)
    lk1.link_button("📈 TradingView", urls["tradingview"], use_container_width=True)
    lk2.link_button("📊 Yahoo Chart", urls["yahoo"], use_container_width=True)
    lk3.link_button("🏛️ NSE Quote", urls["nse"], use_container_width=True)
    lk4.link_button("📰 Google News", f"https://news.google.com/search?q={sym}%20NSE%20results%20announcement", use_container_width=True)

    tab_pl, tab_tv, tab_nw = st.tabs(["📊 5m Gap & Go Chart", "📈 Original Chart (Interactive)", "📰 Pre-Market & Results News"])
    with tab_pl:
        st.plotly_chart(_build_live_gap_fig(chosen, height=450), use_container_width=True, key=f"gap_pop_pl_{sym}")
    with tab_tv:
        _render_gap_lightweight_chart(chosen, height=480)
    with tab_nw:
        headlines = _fetch_stock_news_headlines(sym)
        if headlines:
            for item in headlines:
                t_str = item["time"] or "Recent"
                st.markdown(f"- **[{item['title']}]({item['link']})** — *{item['publisher']}* ({t_str})")
        else:
            st.info(f"No live Yahoo Finance headline cached for **{sym}**. Click **Google News** or **NSE Quote** above to verify earnings / announcements.")

    risk_ps = max(0.5, abs(chosen["entry"] - chosen["stop"]))
    qty = max(1, math.floor(scanner.max_risk_per_trade / risk_ps))
    a1, a2, a3 = st.columns([2.2, 1.3, 1.0])
    with a1:
        st.success(
            f"**Plan ({sig})**: Entry **₹{chosen['entry']:,.2f}** · Quick Exit SL **₹{chosen['stop']:,.2f}** · "
            f"Target **₹{chosen['target']:,.2f}** · Qty **{qty}** (Risk ₹{qty * risk_ps:,.0f} · R:R `1:{chosen['rr_ratio']:.1f}`)"
        )
    with a2:
        if st.button("🚀 Send to Trade Approvals", key=f"gap_pop_prop_{sym}", type="primary", use_container_width=True):
            _push_gap_proposal(scanner, chosen)
    with a3:
        if st.button("✖ Close", key=f"gap_pop_close_{sym}", use_container_width=True):
            st.session_state.pop("gap_popup_symbol", None)
            st.rerun()


def _evaluate_gap_universe(
    raw_bundle: dict[str, Any],
    wait_minutes: int,
    min_gap_pct: float,
    rvol_threshold: float,
    max_sl_pct: float,
) -> dict[str, Any]:
    """Evaluate all fetched Nifty 500 5m sessions under Gap and Go rules."""
    nifty500_meta = raw_bundle["nifty500_meta"]
    nifty500_syms = raw_bundle["nifty500_syms"]
    stock_frames = raw_bundle["stock_frames"]
    scanner = IntradayScanner(orb_minutes=wait_minutes, rvol_threshold=rvol_threshold, max_risk_per_trade=2500.0)

    evals: list[dict[str, Any]] = []
    for sym in nifty500_syms:
        if sym == "^NSEI":
            continue
        df, has_live = stock_frames[sym]
        ev = scanner.evaluate_gap_and_go_rules(
            symbol=sym,
            df=df,
            wait_minutes=wait_minutes,
            min_gap_pct=min_gap_pct,
            rvol_threshold=rvol_threshold,
            max_sl_pct=max_sl_pct,
        )
        if ev is not None:
            comp_name, sector = _unpack_meta(nifty500_meta.get(sym), sym)
            ev["company_name"] = comp_name
            ev["sector"] = sector
            ev["is_live_bar"] = has_live
            evals.append(ev)

    priority_ord = {"BUY": 0, "SELL": 1, "WATCH (LONG)": 2, "WATCH (SHORT)": 3}
    evals.sort(key=lambda r: (priority_ord.get(r["signal_side"], 4), -abs(r["gap_pct"]), -r["vol_ratio_20"]))

    last_bar_date = evals[0].get("bar_date", "") if evals else ""
    last_bar_time = evals[0].get("bar_time", "—") if evals else "—"
    return {
        "evals": evals,
        "by_sym": {r["symbol"]: r for r in evals},
        "is_live": raw_bundle["is_live"],
        "universe_count": raw_bundle["total_universe"],
        "last_bar_date": last_bar_date,
        "last_bar_time": last_bar_time,
        "refreshed_at": raw_bundle["refreshed_at"],
    }


def render_gap_and_go_section(
    raw_bundle_loader: Callable[[], dict[str, Any]],
    raw_bundle_clearer: Callable[[], None],
    bt_bars_loader: Callable[[tuple[str, ...], str, str], tuple[dict[str, pd.DataFrame], bool]],
    bt_year_configs: dict[str, tuple[int | None, str, str, str, bool]],
) -> None:
    """Render Strategy 4: Gap and Go playbook, diagrams, Live Nifty 500 Gap Scanner & Year Backtest."""
    st.markdown(
        "<div style='background:linear-gradient(135deg,#f0fdfa 0%,#fef3c7 100%); border:1.5px solid #5eead4; border-radius:12px; padding:14px 18px; margin-bottom:12px;'>"
        "<div style='display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;'>"
        "<span style='font-size:1.18rem; font-weight:800; color:#0f766e;'>🚀 Strategy 4: Gap and Go Strategy</span>"
        "<span style='background:#0f766e; color:#fff; padding:3px 10px; border-radius:999px; font-size:0.78rem; font-weight:700;'>"
        "Overnight Gap · First 5–15m Hold · Strong Volume Continuation</span></div>"
        "<div style='margin-top:8px; font-size:0.92rem; color:#1e293b;'>"
        "<b>What is it?</b> Sometimes a stock opens significantly higher or lower than yesterday’s closing price — this is called a <b>“gap.”</b> "
        "The Gap and Go strategy bets that the stock will continue moving in the direction of the gap once the initial opening turbulence settles."
        "</div></div>",
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([1.2, 1.0, 1.0, 1.0])
        with c1:
            wait_opt = st.radio(
                "Opening Wait Window",
                ["5m (09:15–09:20)", "10m (09:15–09:25)", "15m (09:15–09:30)"],
                index=2,
                horizontal=True,
                key="gap_wait_opt",
            )
            wait_mins = int(wait_opt.split("m")[0])
        with c2:
            min_gap_pct = st.slider("Minimum Gap vs Prev Close (%)", min_value=0.5, max_value=5.0, value=1.5, step=0.25, key="gap_min_pct")
        with c3:
            rvol_thresh = st.slider("Volume Surge (× 20-Avg)", min_value=1.2, max_value=3.0, value=1.5, step=0.1, key="gap_rvol_sl")
        with c4:
            max_sl_pct = st.slider("Quick Exit SL Cap (%)", min_value=0.5, max_value=2.0, value=1.0, step=0.1, key="gap_sl_cap")

    scanner = IntradayScanner(orb_minutes=wait_mins, rvol_threshold=rvol_thresh, max_risk_per_trade=2500.0)
    tab_live, tab_bt = st.tabs(["🔍 Live Nifty 500 Gap & Go Scanner & Playbook", "⏮️ Gap & Go Backtest (Select Year)"])

    with tab_live:
        st.markdown("### 1. How It Works in Practice")
        s1, s2, s3, s4 = st.columns(4)
        with s1:
            st.markdown(
                "<div style='background:#f0fdfa; border:1px solid #99f6e4; border-radius:10px; padding:12px; height:100%;'>"
                "<div style='font-weight:700; color:#0f766e;'>1️⃣ Pre-Market Scan</div>"
                "<div style='font-size:0.86rem; color:#334155; margin-top:4px;'>"
                "Before market opens, scan for stocks likely to <b>gap up or gap down</b> based on pre-market news &amp; announcements."
                "</div></div>",
                unsafe_allow_html=True,
            )
        with s2:
            st.markdown(
                "<div style='background:#eff6ff; border:1px solid #bfdbfe; border-radius:10px; padding:12px; height:100%;'>"
                "<div style='font-weight:700; color:#1d4ed8;'>2️⃣ Wait 5–15 Minutes</div>"
                "<div style='font-size:0.86rem; color:#334155; margin-top:4px;'>"
                "When market opens at 9:15 AM, wait the first <b>5–15 minutes</b> to verify the <b>gap holds</b> without filling."
                "</div></div>",
                unsafe_allow_html=True,
            )
        with s3:
            st.markdown(
                "<div style='background:#f0fdf4; border:1px solid #bbf7d0; border-radius:10px; padding:12px; height:100%;'>"
                "<div style='font-weight:700; color:#15803d;'>3️⃣ Gap Up → BUY</div>"
                "<div style='font-size:0.86rem; color:#334155; margin-top:4px;'>"
                "If the stock <b>gaps up and keeps going</b> above the opening wait high on strong volume → <b>BUY</b>."
                "</div></div>",
                unsafe_allow_html=True,
            )
        with s4:
            st.markdown(
                "<div style='background:#fef2f2; border:1px solid #fecaca; border-radius:10px; padding:12px; height:100%;'>"
                "<div style='font-weight:700; color:#dc2626;'>4️⃣ Gap Down → SHORT</div>"
                "<div style='font-size:0.86rem; color:#334155; margin-top:4px;'>"
                "If the stock <b>gaps down and keeps falling</b> below the opening wait low on strong volume → <b>SHORT SELL</b>."
                "</div></div>",
                unsafe_allow_html=True,
            )

        st.markdown(
            "<div style='background:#fffbeb; border:1px solid #fde68a; border-radius:10px; padding:12px 16px; margin:12px 0; font-size:0.89rem; color:#1e293b;'>"
            "<b>📊 Example (HDFC Bank):</b> HDFC Bank closes at <b>₹1,700</b>. Next morning, strong results are announced. It opens at <b>₹1,740</b> — "
            "a gap up of <b>₹40</b>. In the first 15 minutes, it moves to <b>₹1,745</b>. A Gap and Go trader buys here, targeting <b>₹1,760–₹1,770</b>."
            "</div>",
            unsafe_allow_html=True,
        )

        d1, d2 = st.columns(2)
        with d1:
            st.plotly_chart(_build_gap_diagram(is_gap_up=True, wait_minutes=wait_mins, max_sl_pct=max_sl_pct), use_container_width=True, key="gap_diag_buy")
        with d2:
            st.plotly_chart(_build_gap_diagram(is_gap_up=False, wait_minutes=wait_mins, max_sl_pct=max_sl_pct), use_container_width=True, key="gap_diag_sell")

        t1, t2 = st.columns(2)
        with t1:
            st.markdown(
                "<div style='background:#f0fdfa; border:1px solid #99f6e4; border-radius:10px; padding:12px 14px; font-size:0.88rem;'>"
                "<b style='color:#0f766e;'>🛠️ Tools to Use:</b><br>"
                "• <b>Pre-market scanner</b> — check NSE announcements &amp; earnings calendars<br>"
                "• <b>5-minute charts</b> — watch the first candle &amp; 5–15m hold zone<br>"
                "• <b>Volume</b> — gap must have strong volume (&ge;1.5×) to be reliable</div>",
                unsafe_allow_html=True,
            )
        with t2:
            st.markdown(
                "<div style='background:#fef2f2; border:1px solid #fecaca; border-radius:10px; padding:12px 14px; font-size:0.88rem;'>"
                "<b style='color:#dc2626;'>⚠️ Risk Warning (Gap Fill):</b><br>"
                "Gaps sometimes <b>fill</b> (reverse back to previous day’s close). If the stock gaps up but starts falling below VWAP/Open, "
                "<b>exit quickly</b>. The first 15 minutes can be very tricky.</div>",
                unsafe_allow_html=True,
            )

        st.markdown("---")
        st.markdown(f"### 2. Live Nifty 500 Gap & Go Scanner (5m Candles · ≥{min_gap_pct:.2f}% Gap · Wait 09:15–09:{15 + wait_mins:02d})")

        hc1, hc2, hc3, hc4 = st.columns([2.2, 1.0, 1.0, 1.0])
        with hc1:
            if "gap_bundle" not in st.session_state:
                with st.spinner("Scanning Nifty 500 overnight gaps & first 15m continuation..."):
                    raw_b = raw_bundle_loader()
                    st.session_state["gap_bundle"] = _evaluate_gap_universe(raw_b, wait_mins, min_gap_pct, rvol_thresh, max_sl_pct)
            bundle = st.session_state["gap_bundle"]
            mode_dot = "🟢 Live NSE Intraday Data" if bundle["is_live"] else "🟡 Simulated Fallback Bars"
            st.caption(f"{mode_dot} • Last Bar: **{bundle['last_bar_date']} {bundle['last_bar_time']} IST** • Refreshed: **{bundle['refreshed_at']}**")
        with hc2:
            st.link_button("🏛️ NSE Announcements", "https://www.nseindia.com/companies-listing/corporate-filings-announcements", use_container_width=True)
        with hc3:
            st.link_button("📅 Earnings Calendar", "https://www.nseindia.com/companies-listing/corporate-filings-event-calendar", use_container_width=True)
        with hc4:
            if st.button("🔄 Refresh Gap Scan", key="gap_refresh_btn", use_container_width=True):
                raw_bundle_clearer()
                with st.spinner("Refreshing Nifty 500 5-minute data..."):
                    raw_b = raw_bundle_loader()
                    st.session_state["gap_bundle"] = _evaluate_gap_universe(raw_b, wait_mins, min_gap_pct, rvol_thresh, max_sl_pct)
                st.rerun()

        if st.button("⚙️ Apply Gap / Wait / Volume Filters", key="gap_apply_btn"):
            raw_b = raw_bundle_loader()
            st.session_state["gap_bundle"] = _evaluate_gap_universe(raw_b, wait_mins, min_gap_pct, rvol_thresh, max_sl_pct)
            st.rerun()

        evals = bundle["evals"]
        by_sym = bundle["by_sym"]
        buy_sigs = [e for e in evals if e["signal_side"] == "BUY"]
        sell_sigs = [e for e in evals if e["signal_side"] == "SELL"]
        big_gaps = [e for e in evals if abs(e["gap_pct"]) >= min_gap_pct]
        fill_warns = [e for e in evals if e["gap_filled"] or e["gap_reversing"]]

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Nifty 500 Scanned", f"{len(evals)}/{bundle['universe_count']}")
        k2.metric("🟢 Gap-Up BUY", len(buy_sigs))
        k3.metric("🔴 Gap-Down SELL", len(sell_sigs))
        k4.metric(f"Gaps ≥ {min_gap_pct:.1f}%", len(big_gaps))
        k5.metric("⚠️ Gap-Fill Warnings", len(fill_warns))

        top_setups = buy_sigs[:3] + sell_sigs[:3]
        if not top_setups:
            top_setups = evals[:6]
        if top_setups:
            st.caption("⚡ **Top Overnight Gap Setups** — click to open the Original 5m Chart & Pre-Market News popup:")
            bcols = st.columns(len(top_setups))
            for col_b, q_ev in zip(bcols, top_setups):
                q_sym = q_ev["symbol"]
                with col_b:
                    if st.button(f"{_mom_signal_badge(q_ev['signal_side']).split()[0]} {q_sym} ({q_ev['gap_pct']:+.1f}%)", key=f"gap_q_{q_sym}", use_container_width=True):
                        st.session_state["gap_selected_symbol"] = q_sym
                        st.session_state["gap_popup_symbol"] = q_sym

        fc1, fc2, fc3 = st.columns([1.2, 1.2, 1.5])
        with fc1:
            sig_filter = st.selectbox(
                "Signal Filter",
                ["All Nifty 500", "Confirmed BUY / SELL Signals Only", "BUY Signals Only", "SELL Signals Only", f"Gaps >= {min_gap_pct:.1f}% Only", "Gap-Fill Warnings"],
                index=0,
                key="gap_sig_filter",
            )
        with fc2:
            sectors = ["All Sectors"] + sorted({e["sector"] for e in evals if e.get("sector")})
            sec_filter = st.selectbox("Sector", sectors, key="gap_sec_filter")
        with fc3:
            search_q = st.text_input("Search Symbol or Company", placeholder="e.g. HDFCBANK, SBIN, INFOSYS...", key="gap_search_q").strip().upper()

        filtered = []
        for e in evals:
            if sig_filter == "Confirmed BUY / SELL Signals Only" and e["signal_side"] not in ("BUY", "SELL"):
                continue
            elif sig_filter == "BUY Signals Only" and e["signal_side"] != "BUY":
                continue
            elif sig_filter == "SELL Signals Only" and e["signal_side"] != "SELL":
                continue
            elif sig_filter.startswith("Gaps >=") and abs(e["gap_pct"]) < min_gap_pct:
                continue
            elif sig_filter == "Gap-Fill Warnings" and not (e["gap_filled"] or e["gap_reversing"]):
                continue
            if sec_filter != "All Sectors" and e.get("sector") != sec_filter:
                continue
            if search_q and search_q not in e["symbol"] and search_q not in e.get("company_name", "").upper():
                continue
            filtered.append(e)

        st.caption(f"Showing **{len(filtered)}** of **{len(evals)}** Nifty 500 stocks · Sorted by Gap Continuation Signals & Gap %")

        if filtered:
            rows_tbl = [
                {
                    "Symbol": ev["symbol"],
                    "Company": ev["company_name"],
                    "Sector": ev["sector"],
                    "Signal": _mom_signal_badge(ev["signal_side"]),
                    "Time (IST)": f"{ev['signal_time']} IST" if (ev.get("signal_time") and ev["signal_side"] in ("BUY", "SELL")) else f"Watch ({ev.get('bar_time', '—')})",
                    "Prev Close (₹)": ev["prev_close"],
                    "Open (₹)": ev["open_price"],
                    "Gap %": f"{ev['gap_pct']:+.2f}%",
                    "LTP (₹)": ev["ltp"],
                    "VWAP (₹)": ev["vwap"],
                    f"Wait {wait_mins}m Range": f"₹{ev['wait_low']:,.1f} – ₹{ev['wait_high']:,.1f}",
                    "Vol (vs 20-Avg)": f"{ev['vol_ratio_20']:.2f}×",
                    "Gap Held?": "✅" if ev["checks"]["gap_held"] else "⬜",
                    "Gap Fill Risk": "⚠️ Fill/Slip" if (ev["gap_filled"] or ev["gap_reversing"]) else "🟢 Clean",
                    "Entry (₹)": ev["entry"],
                    "Quick SL (₹)": ev["stop"],
                    "Target (₹)": ev["target"],
                }
                for ev in filtered
            ]
            styled = pd.DataFrame(rows_tbl).style.map(_mom_style_signal, subset=["Signal"])
            table_ev = st.dataframe(
                styled,
                use_container_width=True,
                hide_index=True,
                height=420,
                on_select="rerun",
                selection_mode="single-row",
                key="gap_scanner_grid",
            )
            sel_rows = table_ev.selection.get("rows", []) if table_ev else []
            if sel_rows and 0 <= sel_rows[0] < len(filtered):
                clicked_sym = filtered[sel_rows[0]]["symbol"]
                if st.session_state.get("_gap_last_row") != clicked_sym:
                    st.session_state["_gap_last_row"] = clicked_sym
                    st.session_state["gap_selected_symbol"] = clicked_sym
                    st.session_state["gap_popup_symbol"] = clicked_sym

        all_syms = [e["symbol"] for e in (filtered if filtered else evals)]
        if all_syms:
            st.markdown("---")
            st.markdown("### 3. Inspect Stock Chart, Pre-Market News & Gap Rules")
            if st.session_state.get("gap_selected_symbol") not in by_sym:
                st.session_state["gap_selected_symbol"] = all_syms[0]

            ic1, ic2, ic3 = st.columns([1.8, 1.1, 1.1])
            with ic1:
                chosen_sym = st.selectbox(
                    "Select Nifty 500 Stock",
                    all_syms,
                    index=all_syms.index(st.session_state["gap_selected_symbol"]) if st.session_state["gap_selected_symbol"] in all_syms else 0,
                    format_func=lambda s: f"{s} ({by_sym[s]['gap_pct']:+.2f}% Gap · {_mom_signal_badge(by_sym[s]['signal_side'])})",
                    key="gap_inspect_picker",
                )
                st.session_state["gap_selected_symbol"] = chosen_sym
            chosen = by_sym[chosen_sym]
            with ic2:
                st.write("")
                if st.button("🖥️ View Full Chart & Rules Popup", key="gap_open_pop_btn", type="primary", use_container_width=True):
                    st.session_state["gap_popup_symbol"] = chosen_sym
            with ic3:
                st.write("")
                if st.button("🚀 Send to Trade Approvals", key=f"gap_send_prop_{chosen_sym}", use_container_width=True):
                    _push_gap_proposal(scanner, chosen)

            st.plotly_chart(_build_live_gap_fig(chosen, height=430), use_container_width=True, key=f"gap_inline_plt_{chosen_sym}")
            with st.expander(f"📰 {chosen_sym} Pre-Market & Earnings News Check (Yahoo Finance)", expanded=True):
                headlines = _fetch_stock_news_headlines(chosen_sym)[:4]
                if headlines:
                    for item in headlines:
                        st.markdown(f"- **[{item['title']}]({item['link']})** — *{item['publisher']}*")
                else:
                    st.caption(f"No live Yahoo Finance headline returned for **{chosen_sym}**. Check **NSE Announcements** above during pre-market (08:45–09:15 IST).")

        popup_sym = st.session_state.get("gap_popup_symbol")
        if popup_sym and popup_sym in by_sym:
            _show_gap_popup_dialog(by_sym[popup_sym], scanner)

    with tab_bt:
        st.markdown(f"### ⏮️ Gap & Go Backtest (Wait {wait_mins}m · Gap ≥ {min_gap_pct:.2f}% · Vol ≥ {rvol_thresh:.1f}×)")
        st.caption("Simulates overnight gaps that hold the first 5–15 minutes and break out on volume across your chosen Year.")

        meta_map = load_intraday_nifty500_meta()
        b1, b2, b3, b4, b5 = st.columns([1.4, 1.3, 0.9, 1.2, 0.9])
        with b1:
            yr_opt = st.selectbox("Select Year / Period", list(bt_year_configs.keys()), index=0, key="gap_bt_year")
        with b2:
            un_opt = st.selectbox(
                "Stock Universe",
                ["Top 25 Nifty 500 Leaders", "Top 50 Nifty 500", "Top 100 Nifty 500", "Top 250 Nifty 500", "All 500 Nifty Stocks"],
                index=0,
                key="gap_bt_univ",
            )
        with b3:
            dir_opt = st.selectbox("Direction", ["BOTH", "BUY", "SELL"], index=0, key="gap_bt_dir")
        with b4:
            exit_gap_fail = st.checkbox("Quick Exit on Gap Fail", value=True, key="gap_bt_fail_exit")
        with b5:
            risk_inr = float(st.number_input("Risk / Trade (₹)", min_value=500, max_value=50000, value=2500, step=500, key="gap_bt_risk"))

        yr_val, range_str, interval_str, res_desc, by_year = bt_year_configs[yr_opt]
        top_n = 25 if "25 " in un_opt else (50 if "50 " in un_opt else (100 if "100 " in un_opt else (250 if "250 " in un_opt else 501)))
        bt_syms = list(meta_map.keys())[:top_n]

        run_col, info_col = st.columns([1.2, 3.0])
        with run_col:
            run_clicked = st.button("🚀 Run Gap & Go Backtest", key="gap_bt_run", type="primary", use_container_width=True)
        with info_col:
            st.caption(f"Mode: **{res_desc}** • Quick Gap-Fail Exit: **{'ON' if exit_gap_fail else 'OFF'}** • Risk: **₹{risk_inr:,.0f}/trade**")

        if run_clicked:
            with st.spinner(f"Backtesting Gap & Go across {len(bt_syms)} stocks for {yr_opt}..."):
                bars_hist, _ = bt_bars_loader(tuple(bt_syms), range_str, interval_str)
                all_trades = []
                for sym in bt_syms:
                    sdf = bars_hist.get(sym)
                    if sdf is None or sdf.empty:
                        continue
                    tr = scanner.backtest_symbol_gap_and_go(
                        symbol=sym,
                        df=sdf,
                        year=yr_val,
                        wait_minutes=wait_mins,
                        min_gap_pct=min_gap_pct,
                        rvol_threshold=rvol_thresh,
                        max_sl_pct=max_sl_pct,
                        rr_ratio=2.0,
                        exit_on_gap_fail=exit_gap_fail,
                        risk_per_trade=risk_inr,
                        direction_filter=dir_opt,
                    )
                    all_trades.extend(tr)

                st.session_state["gap_bt_summary"] = scanner.aggregate_backtest(
                    trades=all_trades,
                    year_label=yr_opt,
                    data_resolution=res_desc,
                    orb_window=f"Gap ≥{min_gap_pct:.2f}% | Wait {wait_mins}m | Vol ≥{rvol_thresh:.1f}×",
                    universe_label=f"{un_opt} ({len(bt_syms)} stocks)",
                    stocks_tested=len(bt_syms),
                    group_by_year=by_year,
                )

        gsum: IntradayBacktestSummary | None = st.session_state.get("gap_bt_summary")
        if gsum is None:
            st.info("👆 Select your **Year**, **Universe**, and click **🚀 Run Gap & Go Backtest** to see historical performance.")
            return

        if gsum.total_trades == 0:
            st.warning("No matching Gap & Go trades triggered for that gap % / volume threshold. Try lowering Min Gap % (e.g. 1.0%) and re-running.")
            return

        gk1, gk2, gk3, gk4, gk5, gk6 = st.columns(6)
        gk1.metric("Total Trades", gsum.total_trades, delta=f"BUY {gsum.buy_trades} | SELL {gsum.sell_trades}")
        gk2.metric("Win Rate", f"{gsum.win_rate_pct:.1f}%", delta=f"BUY {gsum.buy_win_rate_pct:.0f}% / SELL {gsum.sell_win_rate_pct:.0f}%")
        gk3.metric("Profit Factor", f"{gsum.profit_factor:.2f}")
        gk4.metric("Net P&L (₹)", format_inr(gsum.total_pnl_inr))
        gk5.metric("Avg R-Multiple", f"{gsum.avg_r_multiple:+.2f}R")
        gk6.metric("Max Drawdown", format_inr(-gsum.max_drawdown_inr))

        eq_df = pd.DataFrame(gsum.equity_curve)
        if not eq_df.empty:
            fig_eq = go.Figure(
                go.Scatter(
                    x=eq_df["date"], y=eq_df["cum_pnl_inr"], mode="lines+markers", fill="tozeroy",
                    line=dict(color="#0f766e" if gsum.total_pnl_inr >= 0 else "#dc2626", width=2.2),
                    fillcolor="rgba(15,118,110,0.12)" if gsum.total_pnl_inr >= 0 else "rgba(220,38,38,0.12)",
                    name="Cumulative P&L (₹)",
                )
            )
            fig_eq.add_hline(y=0, line_dash="dot", line_color="#94a3b8")
            fig_eq.update_layout(title=f"Gap & Go Equity Curve (₹) — {gsum.year_label}", height=320, margin=dict(l=8, r=12, t=36, b=16), template="plotly_white")
            st.plotly_chart(fig_eq, use_container_width=True, key="gap_bt_eq_plt")

        pc1, pc2 = st.columns(2)
        with pc1:
            st.markdown("#### 📅 Period Breakdown")
            st.dataframe(pd.DataFrame(gsum.period_breakdown), use_container_width=True, hide_index=True, height=260)
        with pc2:
            st.markdown("#### 🏆 Stock Leaderboard")
            st.dataframe(pd.DataFrame(gsum.stock_leaderboard), use_container_width=True, hide_index=True, height=260)

        log_df = pd.DataFrame([
            {
                "Symbol": t.symbol, "Date": t.trade_date, "Direction": _mom_signal_badge(t.direction),
                "Signal Time": t.signal_time, "Exit Time": t.exit_time,
                "Entry (₹)": t.entry_price, "SL (₹)": t.stop_loss, "Target (₹)": t.target_price,
                "Exit (₹)": t.exit_price, "Qty": t.qty, "Exit Reason": t.exit_reason,
                "P&L (₹)": t.pnl_inr, "R": f"{t.r_multiple:+.2f}R",
            }
            for t in gsum.trades
        ])
        st.dataframe(log_df, use_container_width=True, hide_index=True, height=340)
        st.download_button(
            "⬇️ Download Gap & Go Backtest CSV",
            data=log_df.to_csv(index=False).encode("utf-8"),
            file_name=f"gap_and_go_backtest_{range_str}_{wait_mins}m.csv",
            mime="text/csv",
            key="gap_bt_csv_dl",
        )
