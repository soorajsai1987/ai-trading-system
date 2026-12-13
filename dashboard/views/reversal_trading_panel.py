"""
Reversal Trading (Mean Reversion) Panel for Intraday Trading.

Implements counter-trend mean reversion:
- Sharp intraday extension & exhaustion signs (long wicks, RSI > 80 / < 20, falling volume)
- Candlestick reversal patterns (Shooting Star, Hammer, Doji, Engulfing)
- Tight Stop-Loss & VWAP / Opening Price pullback targets
- Live Nifty 500 5m/15m scanner, News Verification popup, Full Chart modal & Year-selectable backtest.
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
    not getattr(_intra_mod.IntradayScanner, "_SUPPORTS_REVERSAL_TRADING", False)
    or not hasattr(_intra_mod.IntradayScanner, "evaluate_reversal_rules")
):
    _intra_mod = importlib.reload(_intra_mod)

IntradayBacktestSummary = _intra_mod.IntradayBacktestSummary
IntradayScanResult = _intra_mod.IntradayScanResult
IntradayScanner = _intra_mod.IntradayScanner
IntradaySignalType = _intra_mod.IntradaySignalType
load_intraday_nifty500_meta = _intra_mod.load_intraday_nifty500_meta

_REVERSAL_PANEL_VERSION = 1


def _build_reversal_diagram(is_overbought_short: bool, sl_pct: float = 0.60, rsi_ob: float = 80.0, rsi_os: float = 20.0) -> go.Figure:
    """Build illustrative Reversal Trading diagram showing spike, exhaustion wick/RSI, falling volume & VWAP return."""
    start_dt = datetime(2026, 12, 9, 9, 15)
    labels = [(start_dt + timedelta(minutes=5 * i)).strftime("%H:%M") for i in range(13)]

    if is_overbought_short:
        opens =  [500, 505, 512, 518, 522, 521, 517, 513, 509, 506, 504, 502, 501]
        closes = [505, 512, 518, 522, 520, 517, 513, 509, 506, 504, 502, 501, 500]
        highs =  [506, 513, 519, 523, 527, 521, 518, 514, 510, 507, 505, 503, 502]
        lows =   [499, 504, 511, 517, 519, 516, 512, 508, 505, 503, 501, 500, 499]
        vwap =   [502, 506, 510, 513, 514, 514, 513, 511, 509, 507, 505, 503, 502]
        vols =   [ 70,  85,  90,  62,  35,  30,  28,  25,  24,  22,  21,  20,  19]
        rsi_v =  [ 62,  71,  78,  84,  85,  76,  67,  58,  51,  46,  43,  40,  38]
        ex_idx, tgt_idx = 4, 11
        entry_p = closes[ex_idx]
        stop_p = round(entry_p * (1.0 + sl_pct / 100.0), 2)
        title = f"Overbought Reversal SHORT: Spike + Shooting Star + RSI>{rsi_ob:.0f} -> Pullback to VWAP/Open"
    else:
        opens =  [520, 514, 507, 501, 498, 500, 504, 508, 512, 515, 517, 519, 520]
        closes = [514, 507, 501, 498, 500, 504, 508, 512, 515, 517, 519, 520, 521]
        highs =  [521, 515, 508, 502, 501, 505, 509, 513, 516, 518, 520, 521, 522]
        lows =   [513, 506, 500, 497, 493, 499, 503, 507, 511, 514, 516, 518, 519]
        vwap =   [517, 513, 509, 506, 505, 505, 506, 508, 510, 512, 514, 516, 518]
        vols =   [ 72,  86,  88,  60,  34,  29,  27,  24,  22,  21,  20,  19,  18]
        rsi_v =  [ 38,  29,  22,  17,  16,  25,  34,  43,  50,  55,  58,  61,  63]
        ex_idx, tgt_idx = 4, 11
        entry_p = closes[ex_idx]
        stop_p = round(entry_p * (1.0 - sl_pct / 100.0), 2)
        title = f"Oversold Reversal BUY: Drop + Hammer Wick + RSI<{rsi_os:.0f} -> Bounce to VWAP/Open"

    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=[0.56, 0.22, 0.22])
    fig.add_trace(
        go.Candlestick(
            x=labels, open=opens, high=highs, low=lows, close=closes,
            increasing=dict(line=dict(color="#15803d"), fillcolor="#16a34a"),
            decreasing=dict(line=dict(color="#b91c1c"), fillcolor="#dc2626"),
            showlegend=False,
        ),
        row=1, col=1,
    )
    fig.add_trace(go.Scatter(x=labels, y=vwap, mode="lines", line=dict(color="#7c3aed", width=2), name="VWAP Target"), row=1, col=1)
    fig.add_hline(y=opens[0], line_dash="dash", line_color="#0284c7", annotation_text=f"Open ₹{opens[0]:.0f}", row=1, col=1)
    fig.add_hline(y=stop_p, line_dash="dot", line_color="#ef4444", annotation_text=f"Tight SL ({sl_pct:.2f}%)", row=1, col=1)
    fig.add_annotation(
        x=labels[ex_idx], y=entry_p,
        text="<b>Exhaustion Short</b>" if is_overbought_short else "<b>Exhaustion Buy</b>",
        showarrow=True, arrowhead=2, ay=-24 if is_overbought_short else 24,
        bgcolor="#dc2626" if is_overbought_short else "#15803d", font=dict(color="#fff", size=9.5), row=1, col=1,
    )
    fig.add_annotation(
        x=labels[tgt_idx], y=closes[tgt_idx], text="<b>VWAP / Open Exit</b>", showarrow=True, arrowhead=2,
        ay=22 if is_overbought_short else -22, bgcolor="#7c3aed", font=dict(color="#fff", size=9.5), row=1, col=1,
    )

    v_cols = ["#f59e0b" if i == ex_idx else "rgba(100,116,139,0.45)" for i in range(len(vols))]
    fig.add_trace(go.Bar(x=labels, y=vols, marker=dict(color=v_cols), showlegend=False), row=2, col=1)
    fig.add_trace(go.Scatter(x=labels, y=rsi_v, mode="lines+markers", line=dict(color="#ea580c", width=1.8), marker=dict(size=4), name="RSI(14)"), row=3, col=1)
    fig.add_hline(y=rsi_ob if is_overbought_short else rsi_os, line_dash="dot", line_color="#dc2626" if is_overbought_short else "#16a34a", row=3, col=1)
    fig.update_yaxes(range=[5, 95], row=3, col=1)
    fig.update_layout(
        title=dict(text=title, font=dict(size=12, color="#0f172a")),
        height=355, margin=dict(l=8, r=12, t=36, b=14), template="plotly_white",
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", xaxis_rangeslider_visible=False, showlegend=False,
    )
    return fig


def _build_live_reversal_fig(chosen: dict[str, Any], height: int = 440, rsi_ob: float = 80.0, rsi_os: float = 20.0) -> go.Figure:
    """Build interactive live Reversal chart with Candlesticks, VWAP mean line, Open price, Volume & RSI(14)."""
    tdf = chosen["today_df"]
    vws = chosen["vwap_series"]
    rsi_s = chosen["rsi_series"]
    x_vals = tdf["timestamp"]

    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.035, row_heights=[0.56, 0.22, 0.22])
    fig.add_trace(
        go.Candlestick(
            x=x_vals, open=tdf["open"], high=tdf["high"], low=tdf["low"], close=tdf["close"],
            increasing=dict(line=dict(color="#15803d"), fillcolor="#16a34a"),
            decreasing=dict(line=dict(color="#b91c1c"), fillcolor="#dc2626"),
            name=f"{chosen['timeframe']} Price", showlegend=False,
        ),
        row=1, col=1,
    )
    fig.add_trace(go.Scatter(x=x_vals, y=vws, mode="lines", line=dict(color="#7c3aed", width=2), name="VWAP Mean Target"), row=1, col=1)
    fig.add_hline(y=chosen["open_price"], line_dash="dash", line_color="#0284c7", annotation_text=f"Open ₹{chosen['open_price']:,.2f}", row=1, col=1)
    fig.add_hline(y=chosen["stop"], line_dash="dot", line_color="#ef4444", annotation_text=f"Tight SL ₹{chosen['stop']:,.2f}", row=1, col=1)
    fig.add_hline(y=chosen["target"], line_dash="dot", line_color="#15803d", annotation_text=f"Mean Target ₹{chosen['target']:,.2f}", row=1, col=1)

    sig = chosen["signal_side"]
    if sig in ("BUY", "SELL") and not tdf.empty:
        is_buy = sig == "BUY"
        s_idx = chosen.get("signal_bar_idx")
        ann_x = x_vals.iloc[s_idx] if (s_idx is not None and 0 <= s_idx < len(tdf)) else x_vals.iloc[-1]
        ann_y = float(tdf["close"].iloc[s_idx]) if (s_idx is not None and 0 <= s_idx < len(tdf)) else chosen["ltp"]
        s_tm = f" {chosen['signal_time']}" if chosen.get("signal_time") else ""
        fig.add_annotation(
            x=ann_x, y=ann_y, text=f"<b>REVERSAL {sig}{s_tm} @ ₹{ann_y:,.2f}</b>",
            showarrow=True, arrowhead=2, ay=26 if is_buy else -26,
            bgcolor="#15803d" if is_buy else "#dc2626", font=dict(color="#fff", size=10), row=1, col=1,
        )

    vcols = ["rgba(22,163,74,0.45)" if c >= o else "rgba(220,38,38,0.40)" for o, c in zip(tdf["open"], tdf["close"])]
    fig.add_trace(go.Bar(x=x_vals, y=tdf["volume"], marker=dict(color=vcols), showlegend=False), row=2, col=1)

    fig.add_trace(go.Scatter(x=x_vals, y=rsi_s, mode="lines", line=dict(color="#ea580c", width=1.8), name="RSI(14)"), row=3, col=1)
    fig.add_hline(y=rsi_ob, line_dash="dot", line_color="#dc2626", annotation_text=f"OB {rsi_ob:.0f}", row=3, col=1)
    fig.add_hline(y=rsi_os, line_dash="dot", line_color="#16a34a", annotation_text=f"OS {rsi_os:.0f}", row=3, col=1)
    fig.update_yaxes(title_text="RSI", range=[5, 95], row=3, col=1)

    fig.update_layout(
        title=f"{chosen['symbol']} ({_mom_signal_badge(sig)}) — {chosen['timeframe']} Mean Reversion + VWAP + RSI(14)",
        height=height, margin=dict(l=8, r=12, t=38, b=16), template="plotly_white",
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
    )
    return fig


def _render_reversal_lightweight_chart(chosen: dict[str, Any], height: int = 520) -> None:
    """Render TradingView Lightweight Charts 5m/15m mean-reversion canvas with VWAP & Open Price."""
    tdf = chosen["today_df"].copy().reset_index(drop=True)
    vws = chosen["vwap_series"]
    epoch = pd.Timestamp("1970-01-01")
    candles, vols, vwap_pts, seen = [], [], [], set()
    for idx_i, row in tdf.iterrows():
        ts_val = int((pd.Timestamp(row["timestamp"]) - epoch).total_seconds())
        if ts_val in seen:
            continue
        seen.add(ts_val)
        o, h, l, c, v = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"]), float(row["volume"])
        candles.append({"time": ts_val, "open": round(o, 2), "high": round(h, 2), "low": round(l, 2), "close": round(c, 2)})
        vols.append({"time": ts_val, "value": v, "color": "rgba(22,163,74,0.45)" if c >= o else "rgba(220,38,38,0.40)"})
        vwap_pts.append({"time": ts_val, "value": round(float(vws.iloc[idx_i]) if idx_i < len(vws) else c, 2)})

    sym = chosen["symbol"]
    html_code = f"""
    <div style="position:relative; width:100%; height:{height}px; border:1px solid #e2e8f0; border-radius:8px; overflow:hidden; background:#ffffff;">
      <div id="rev_lw_legend" style="position:absolute; top:8px; left:12px; z-index:10; font-family:system-ui,sans-serif; font-size:12px; color:#0f172a; background:rgba(255,255,255,0.92); padding:4px 10px; border-radius:4px; pointer-events:none;">
        <b>{sym} · {chosen['timeframe']} Reversal (NSE)</b> &nbsp;|&nbsp; RSI(14): <b>{chosen['rsi14']:.1f}</b> · Pattern: <b>{chosen['candle_pattern']}</b> · <span style="color:#7c3aed;">VWAP ₹{chosen['vwap']:,.1f}</span>
      </div>
      <div id="rev_lw_box" style="width:100%; height:{height}px;"></div>
    </div>
    <script src="https://unpkg.com/lightweight-charts@4.2.1/dist/lightweight-charts.standalone.production.js"></script>
    <script>
      (function() {{
        const box = document.getElementById("rev_lw_box");
        const legend = document.getElementById("rev_lw_legend");
        if (typeof LightweightCharts === "undefined") {{
          box.innerHTML = "<div style='padding:30px; text-align:center; color:#475569; font-family:sans-serif;'>Unable to load chart script. Click <b>TradingView</b> button above.</div>";
          return;
        }}
        const chart = LightweightCharts.createChart(box, {{
          width: box.clientWidth || 1200, height: {height},
          layout: {{ background: {{ color: "#ffffff" }}, textColor: "#334155" }},
          grid: {{ vertLines: {{ color: "#f1f5f9" }}, horzLines: {{ color: "#f1f5f9" }} }},
          crosshair: {{ mode: LightweightCharts.CrosshairMode.Normal }},
          rightPriceScale: {{ borderColor: "#cbd5e1" }},
          timeScale: {{ borderColor: "#cbd5e1", timeVisible: true, secondsVisible: false }},
        }});
        const cSeries = chart.addCandlestickSeries({{
          upColor: "#16a34a", downColor: "#dc2626", borderVisible: false, wickUpColor: "#15803d", wickDownColor: "#b91c1c"
        }});
        cSeries.setData({json.dumps(candles)});
        cSeries.createPriceLine({{ price: {float(chosen['open_price'])}, color: "#0284c7", lineWidth: 1, lineStyle: LightweightCharts.LineStyle.Dashed, axisLabelVisible: true, title: "Open" }});
        cSeries.createPriceLine({{ price: {float(chosen['stop'])}, color: "#ef4444", lineWidth: 1, lineStyle: LightweightCharts.LineStyle.Dotted, axisLabelVisible: true, title: "Tight SL" }});
        cSeries.createPriceLine({{ price: {float(chosen['target'])}, color: "#15803d", lineWidth: 1, lineStyle: LightweightCharts.LineStyle.Dotted, axisLabelVisible: true, title: "Mean Tgt" }});
        const vwSeries = chart.addLineSeries({{ color: "#7c3aed", lineWidth: 2, priceLineVisible: false }});
        vwSeries.setData({json.dumps(vwap_pts)});
        const vSeries = chart.addHistogramSeries({{ priceFormat: {{ type: "volume" }}, priceScaleId: "vol" }});
        chart.priceScale("vol").applyOptions({{ scaleMargins: {{ top: 0.80, bottom: 0.0 }} }});
        vSeries.setData({json.dumps(vols)});
        chart.timeScale().fitContent();
        chart.subscribeCrosshairMove(param => {{
          if (!param || !param.time) return;
          const bar = param.seriesData.get(cSeries);
          if (bar) {{
            const dt = new Date(param.time * 1000).toISOString().slice(0, 16).replace("T", " ");
            const col = bar.close >= bar.open ? "#15803d" : "#dc2626";
            legend.innerHTML = "<b>{sym}</b> " + dt + " &nbsp; O <b>" + bar.open + "</b> H <b>" + bar.high + "</b> L <b>" + bar.low + "</b> C <b style='color:" + col + ";'>" + bar.close + "</b>";
          }}
        }});
        new ResizeObserver(() => {{ chart.applyOptions({{ width: box.clientWidth }}); }}).observe(box);
      }})();
    </script>
    """
    components.html(html_code, height=height + 10)


def _push_reversal_proposal(scanner: IntradayScanner, chosen: dict[str, Any]) -> None:
    """Push a Reversal Mean-Reversion setup into Trade Approvals."""
    sym = chosen["symbol"]
    engine = get_paper_engine()
    if any(p.symbol == sym for p in engine.proposals):
        st.warning(f"A proposal for {sym} is already active in Trade Approvals.")
        return

    is_short = chosen["signal_side"].startswith("SELL") or chosen["signal_side"].endswith("(SHORT)")
    sig_res = IntradayScanResult(
        symbol=sym,
        ltp=chosen["ltp"],
        vwap=chosen["vwap"],
        change_pct=chosen["day_change_pct"],
        rvol=chosen["vol_fade_ratio"],
        orb_high=max(chosen["ltp"], chosen["vwap"]),
        orb_low=min(chosen["ltp"], chosen["vwap"]),
        day_high=float(chosen["today_df"]["high"].max()),
        day_low=float(chosen["today_df"]["low"].min()),
        signal_type=IntradaySignalType.VWAP_BEARISH_CROSS if is_short else IntradaySignalType.VWAP_BULLISH_CROSS,
        direction=TradeDirection.SELL if is_short else TradeDirection.BUY,
        quality_score=84.0 if chosen["signal_side"] in ("BUY", "SELL") else 68.0,
        suggested_entry=chosen["entry"],
        suggested_stop=chosen["stop"],
        suggested_target=chosen["target"],
        risk_reward_ratio=chosen["rr_ratio"],
        atr=max(1.0, abs(chosen["entry"] - chosen["stop"])),
        description=(
            f"Reversal Mean-Reversion ({chosen['timeframe']}, {chosen['signal_side']}): RSI(14)={chosen['rsi14']:.1f}, "
            f"Pattern={chosen['candle_pattern']}, Dist from VWAP={chosen['dist_vwap_pct']:+.2f}%, Target VWAP/Open."
        ),
    )
    prop = scanner.generate_intraday_proposal(sig_res)
    engine.proposals.insert(0, prop)
    engine.system_status.pending_approvals = len(engine.proposals)
    st.success(f"Sent {sym} Reversal MIS proposal to Trade Approvals!")
    st.toast(f"{sym} added to Trade Approvals!", icon="🔄")


def _clear_rev_popup() -> None:
    st.session_state["rev_popup_symbol"] = None


@st.dialog("🔄 Reversal Chart, Candle Patterns & News Check", width="large", on_dismiss=_clear_rev_popup)
def _show_reversal_popup_dialog(chosen: dict[str, Any], scanner: IntradayScanner, rsi_ob: float, rsi_os: float) -> None:
    """Wide modal dialog for Reversal Trading with exhaustion signals, VWAP mean target & news verification."""
    st.markdown("<style>div[role='dialog'] { max-width: 94vw !important; width: 94vw !important; }</style>", unsafe_allow_html=True)
    sym = chosen["symbol"]
    comp = chosen.get("company", sym)
    sector = chosen.get("sector", "NSE Equities")
    sig = chosen["signal_side"]
    urls = _mom_chart_urls(sym)
    sig_time = f"{chosen['signal_time']} IST" if chosen.get("signal_time") and sig in ("BUY", "SELL") else f"Watch ({chosen.get('bar_time', '—')})"

    if sig == "SELL":
        sig_bg, sig_fg, sig_txt = "#fee2e2", "#991b1b", "🔴 OVERBOUGHT REVERSAL (SELL)"
    elif sig == "BUY":
        sig_bg, sig_fg, sig_txt = "#dcfce7", "#166534", "🟢 OVERSOLD REVERSAL (BUY)"
    else:
        sig_bg, sig_fg, sig_txt = "#fef3c7", "#92400e", f"🟡 {sig}"

    hdr_l, hdr_r = st.columns([2.8, 1.2])
    with hdr_l:
        st.markdown(
            f"<div style='display:flex; align-items:center; gap:8px; flex-wrap:wrap;'>"
            f"<span style='font-size:1.35rem; font-weight:800; color:#0f172a;'>{comp}</span>"
            f"<span style='color:#64748b; font-size:0.9rem; font-weight:600;'>{sym}</span>"
            f"<span style='background:#ea580c; color:#fff; padding:1px 6px; border-radius:4px; font-size:0.7rem; font-weight:700;'>NSE COUNTER-TREND</span>"
            f"<span style='background:{sig_bg}; color:{sig_fg}; padding:2px 10px; border-radius:999px; font-size:0.8rem; font-weight:700;'>{sig_txt}</span>"
            f"</div>"
            f"<div style='margin-top:4px; font-size:0.84rem; color:#334155;'>"
            f"{sector} · LTP: <b>₹{chosen['ltp']:,.2f}</b> ({chosen['day_change_pct']:+.2f}%) · VWAP Mean: <b>₹{chosen['vwap']:,.2f}</b> ({chosen['dist_vwap_pct']:+.2f}%) · Time: <b>{sig_time}</b>"
            f"</div>",
            unsafe_allow_html=True,
        )
    with hdr_r:
        if st.button("🚀 Send to Trade Approvals", key=f"rev_dlg_prop_{sym}", type="primary", use_container_width=True):
            _push_reversal_proposal(scanner, chosen)

    eng_c, l1, l2, l3, l4 = st.columns([2.4, 0.85, 0.85, 0.8, 0.7])
    with eng_c:
        mode = st.radio(
            "Chart Engine",
            options=["📊 Mean-Reversion Chart (VWAP + RSI)", "📈 Original Chart (Interactive)"],
            horizontal=True,
            label_visibility="collapsed",
            key=f"rev_dlg_mode_{sym}",
        )
    with l1:
        st.link_button("📈 TradingView", urls["tradingview"], use_container_width=True)
    with l2:
        st.link_button("📊 Yahoo Chart", urls["yahoo"], use_container_width=True)
    with l3:
        st.link_button("📋 Screener", urls["screener"], use_container_width=True)
    with l4:
        st.link_button("🏛️ NSE", urls["nse"], use_container_width=True)

    st.markdown(
        f"<div style='background:#fff7ed; border:1px solid #fdba74; border-radius:6px; padding:6px 10px; margin:4px 0 8px 0; font-size:0.8rem; color:#334155; display:flex; flex-wrap:wrap; gap:14px;'>"
        f"<span>RSI(14): <b>{chosen['rsi14']:.1f}</b> (OB &ge;{rsi_ob:.0f} / OS &le;{rsi_os:.0f})</span>"
        f"<span>Candle Pattern: <b>{chosen['candle_pattern']}</b></span>"
        f"<span>Vol Fade: <b>{chosen['vol_fade_ratio']:.2f}× peak ({'✅ Falling' if chosen['vol_falling'] else 'Steady'})</b></span>"
        f"<span>Open Price: <b>₹{chosen['open_price']:,.2f}</b></span>"
        f"<span>Tight SL Cap: <b>{chosen['max_sl_pct']:.2f}%</b></span>"
        f"</div>",
        unsafe_allow_html=True,
    )

    if mode == "📈 Original Chart (Interactive)":
        _render_reversal_lightweight_chart(chosen, height=520)
    else:
        st.plotly_chart(_build_live_reversal_fig(chosen, height=520, rsi_ob=rsi_ob, rsi_os=rsi_os), use_container_width=True, key=f"rev_dlg_plt_{sym}")

    risk_ps = max(0.5, abs(chosen["entry"] - chosen["stop"]))
    qty = max(1, math.floor(2500.0 / risk_ps))
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Counter-Trend Entry", f"₹{chosen['entry']:,.2f}")
    k2.metric("Tight Stop Loss", f"₹{chosen['stop']:,.2f}")
    k3.metric("Mean Target (VWAP/Open)", f"₹{chosen['target']:,.2f}")
    k4.metric("MIS Qty (₹2.5K Risk)", f"{qty} shares")
    k5.metric("R:R Ratio", f"1:{chosen['rr_ratio']:.1f}")

    with st.expander("📰 News Sanity Check (Verify NO Major News Before Counter-Trend Short/Buy)", expanded=True):
        news_items = _fetch_stock_news_headlines(sym)
        if not news_items:
            st.success(f"No major recent Yahoo Finance headline found for `{sym}` — consistent with an unconfirmed technical spike.")
        else:
            st.warning("Caution: major news/results can sustain strong momentum and cause reversals to fail:")
            for ni in news_items:
                link_part = f"[{ni['title']}]({ni['link']})" if ni["link"] else ni["title"]
                st.markdown(f"- {link_part} — *{ni['publisher']}* ({ni['time']})")


def _evaluate_reversal_universe(
    raw_bundle: dict[str, Any],
    timeframe: str,
    rsi_ob: float,
    rsi_os: float,
    max_sl_pct: float,
    sharp_move_pct: float,
) -> dict[str, Any]:
    """Run Reversal Mean-Reversion evaluation across cached Nifty 500 bars."""
    scanner = IntradayScanner(orb_minutes=15, rvol_threshold=1.5, max_risk_per_trade=2500.0)
    nifty500_meta = raw_bundle["nifty500_meta"]
    nifty500_syms = raw_bundle["nifty500_syms"]
    stock_frames = raw_bundle["stock_frames"]

    evals: list[dict[str, Any]] = []
    for sym in nifty500_syms:
        comp_name, sector = nifty500_meta[sym]
        df, has_live = stock_frames[sym]
        ev = scanner.evaluate_reversal_rules(
            symbol=sym,
            df=df,
            timeframe=timeframe,
            rsi_overbought=rsi_ob,
            rsi_oversold=rsi_os,
            max_sl_pct=max_sl_pct,
            sharp_move_pct=sharp_move_pct,
        )
        if ev:
            ev["company"] = comp_name
            ev["sector"] = sector
            ev["is_live_bar"] = has_live
            evals.append(ev)

    evals.sort(key=lambda x: (x["signal_side"] in ("BUY", "SELL"), abs(x["rsi14"] - 50.0), abs(x["dist_vwap_pct"])), reverse=True)
    last_bar_date = evals[0].get("bar_date", "") if evals else ""
    last_bar_time = evals[0].get("bar_time", "—") if evals else "—"
    return {
        "evals": evals,
        "total_universe": raw_bundle["total_universe"],
        "live_stock_count": raw_bundle["live_stock_count"],
        "is_live": raw_bundle["is_live"],
        "last_bar_date": last_bar_date,
        "last_bar_time": last_bar_time,
        "refreshed_at": raw_bundle["refreshed_at"],
    }


def render_reversal_trading_section(
    raw_bundle_loader: Callable[[], dict[str, Any]],
    raw_bundle_clearer: Callable[[], None],
    bt_bars_loader: Callable[[tuple[str, ...], str, str], tuple[dict[str, pd.DataFrame], bool]],
    bt_year_configs: dict[str, tuple[int | None, str, str, str, bool]],
) -> None:
    """Render Strategy #3: Reversal Trading (Mean Reversion) playbook, live Nifty 500 scanner & backtest."""
    st.markdown(
        "<div style='background:linear-gradient(135deg,#fff7ed 0%,#fef2f2 100%); border:2px solid #ea580c; "
        "border-radius:12px; padding:14px 18px; margin-bottom:12px;'>"
        "<div style='display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:8px;'>"
        "<span style='font-size:1.35rem; font-weight:800; color:#9a3412;'>🔄 Strategy 3: Reversal Trading (Mean Reversion)</span>"
        "<span style='background:#ea580c; color:#fff; padding:3px 10px; border-radius:999px; font-size:0.75rem; font-weight:700;'>"
        "Counter-Trend · RSI &gt; 80 / &lt; 20 · VWAP Mean Target · Tight SL</span></div>"
        "<div style='margin-top:8px; font-size:0.92rem; color:#1e293b; line-height:1.5;'>"
        "<b>What is it?</b> What goes up too fast, often comes back down – and vice versa. "
        "Reversal trading identifies when a stock has moved <b>too far in one direction</b> and bets on a snap-back toward the mean (VWAP / Open). "
        "Because this goes <b>against the current trend</b>, it requires strict exhaustion confirmation and a tight stop-loss."
        "</div></div>",
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        rc1, rc2, rc3, rc4 = st.columns([1.1, 1.3, 1.3, 1.3])
        with rc1:
            rev_tf = st.radio("Chart Timeframe", options=["5m", "15m"], horizontal=True, key="rev_tf_radio")
        with rc2:
            rsi_ob = float(st.slider("Overbought RSI (Sell ≥)", min_value=70, max_value=90, value=80, step=1, key="rev_rsi_ob"))
        with rc3:
            rsi_os = float(st.slider("Oversold RSI (Buy ≤)", min_value=10, max_value=30, value=20, step=1, key="rev_rsi_os"))
        with rc4:
            max_sl_pct = float(st.slider("Tight Stop-Loss Cap (%)", min_value=0.30, max_value=1.00, value=0.60, step=0.05, key="rev_sl_cap"))

    tab_live, tab_bt = st.tabs([
        "🔄 Live Nifty 500 Reversal Scanner & Rules",
        "⏮️ Reversal Backtest (Select Year)",
    ])

    scanner = IntradayScanner(orb_minutes=15, rvol_threshold=1.5, max_risk_per_trade=2500.0)

    with tab_live:
        st.markdown("### 1. How It Works in Practice")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(
                "<div style='background:linear-gradient(135deg,#fff7ed,#ffedd5); border:1.5px solid #f97316; border-radius:10px; padding:12px; min-height:115px;'>"
                "<div style='font-weight:800; color:#c2410c; font-size:0.95rem;'>1️⃣ Sharp Overextended Move</div>"
                "<div style='color:#1e293b; font-size:0.84rem; margin-top:6px;'>Look for stocks that made a <b>very sharp move</b> — up or down — and are showing signs of exhaustion.</div>"
                "</div>",
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f"<div style='background:linear-gradient(135deg,#fdf2f8,#fce7f3); border:1.5px solid #ec4899; border-radius:10px; padding:12px; min-height:115px;'>"
                f"<div style='font-weight:800; color:#be185d; font-size:0.95rem;'>2️⃣ Exhaustion Signs</div>"
                f"<div style='color:#1e293b; font-size:0.84rem; margin-top:6px;'><b>Long wicks</b>, <b>RSI &gt; {rsi_ob:.0f}</b> (overbought) or <b>RSI &lt; {rsi_os:.0f}</b> (oversold), and <b>falling volume</b> after a big move.</div>"
                f"</div>",
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                f"<div style='background:linear-gradient(135deg,#f0fdf4,#dcfce7); border:1.5px solid #22c55e; border-radius:10px; padding:12px; min-height:115px;'>"
                f"<div style='font-weight:800; color:#15803d; font-size:0.95rem;'>3️⃣ Counter-Trend Entry + Tight SL</div>"
                f"<div style='color:#1e293b; font-size:0.84rem; margin-top:6px;'>Enter in the <b>opposite direction</b> with a tight stop-loss (<code>{max_sl_pct:.2f}%</code> cap) targeting <b>VWAP / Opening Price</b>.</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        st.markdown(
            "<div style='background:linear-gradient(90deg,#fffbeb 0%,#fff7ed 60%,#fef2f2 100%); border-left:5px solid #ea580c; border:1.5px solid #fb923c; "
            "border-radius:10px; padding:11px 16px; margin-bottom:10px; color:#7c2d12; font-size:0.9rem;'>"
            "📊 <b>Example (Mid-Cap Pharma):</b> A mid-cap pharma stock shoots up <b>4%</b> in the first 15 minutes on <b>no major news</b>. "
            "<b>RSI hits 85</b> with a long upper wick on falling volume. A reversal trader shorts the stock expecting a pullback, targeting a return to the <b>opening price / VWAP</b>."
            "</div>",
            unsafe_allow_html=True,
        )

        dc1, dc2 = st.columns(2)
        with dc1:
            st.plotly_chart(_build_reversal_diagram(is_overbought_short=True, sl_pct=max_sl_pct, rsi_ob=rsi_ob, rsi_os=rsi_os), use_container_width=True, key="rev_diag_ob")
        with dc2:
            st.plotly_chart(_build_reversal_diagram(is_overbought_short=False, sl_pct=max_sl_pct, rsi_ob=rsi_ob, rsi_os=rsi_os), use_container_width=True, key="rev_diag_os")

        tc1, rc_box = st.columns([1.4, 1.0])
        tc1.markdown(
            f"<div style='background:linear-gradient(135deg,#f5f3ff,#ede9fe); border:1.5px solid #8b5cf6; border-radius:10px; padding:12px 15px; color:#4c1d95; font-size:0.88rem;'>"
            f"<b>🛠️ Tools to Use:</b><br>"
            f"• <b>RSI (14):</b> Above <b>75–80</b> = Overbought (active ≥<b>{rsi_ob:.0f}</b>); below <b>20–25</b> = Oversold (active ≤<b>{rsi_os:.0f}</b>).<br>"
            f"• <b>Candlestick Patterns:</b> Shooting Star, Doji, Hammer, Bearish/Bullish Engulfing.<br>"
            f"• <b>VWAP:</b> Price snapping back to <b>VWAP</b> is the primary mean-reversion target."
            f"</div>",
            unsafe_allow_html=True,
        )
        rc_box.markdown(
            f"<div style='background:linear-gradient(135deg,#fef2f2,#fee2e2); border:1.5px solid #ef4444; border-radius:10px; padding:12px 15px; color:#7f1d1d; font-size:0.88rem;'>"
            f"<b>⚠️ Counter-Trend Risk:</b><br>"
            f"Reversals can fail quickly if underlying momentum is very strong (or news-driven). "
            f"Always keep your stop-loss tight (capped at <b>{max_sl_pct:.2f}%</b>)."
            f"</div>",
            unsafe_allow_html=True,
        )

        st.markdown("---")
        st.markdown(f"### 🔍 Live Nifty 500 Reversal Scanner (`{rev_tf}` Candles • RSI ≥ {rsi_ob:.0f} / ≤ {rsi_os:.0f} + Patterns + VWAP)")

        hl, hr = st.columns([3.8, 1.1])
        with st.spinner(f"Scanning Nifty 500 on {rev_tf} candles for overbought/oversold exhaustion..."):
            raw_bundle = raw_bundle_loader()
            rev_bundle = _evaluate_reversal_universe(
                raw_bundle,
                timeframe=rev_tf,
                rsi_ob=rsi_ob,
                rsi_os=rsi_os,
                max_sl_pct=max_sl_pct,
                sharp_move_pct=1.5,
            )

        with hl:
            mode_dot = f"🟢 Live NSE {rev_tf} Data ({rev_bundle['live_stock_count']}/{rev_bundle['total_universe']} Nifty 500 stocks)" if rev_bundle["is_live"] else "🟡 Baseline Fallback Mode"
            st.caption(f"{mode_dot} • Last Bar: **{rev_bundle['last_bar_date']} {rev_bundle['last_bar_time']} IST** • Refreshed: **{rev_bundle['refreshed_at']}**")
        with hr:
            if st.button("🔄 Refresh Reversal", key="rev_refresh_btn", use_container_width=True):
                raw_bundle_clearer()
                st.rerun()

        evals = rev_bundle["evals"]
        if not evals:
            st.info("No intraday bars available yet for Reversal scan.")
            return

        st.session_state.setdefault("rev_popup_symbol", None)
        st.session_state.setdefault("rev_tbl_last_row", None)

        all_by_sym = {e["symbol"]: e for e in evals}
        sell_list = [e for e in evals if e["signal_side"] == "SELL"]
        buy_list = [e for e in evals if e["signal_side"] == "BUY"]
        ext_rsi_cnt = sum(1 for e in evals if e["rsi14"] >= rsi_ob or e["rsi14"] <= rsi_os)
        pat_cnt = sum(1 for e in evals if e["candle_pattern"] != "None")

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Nifty 500 Scanned", len(evals))
        k2.metric("🔴 Overbought SELL", len(sell_list))
        k3.metric("🟢 Oversold BUY", len(buy_list))
        k4.metric(f"🔥 Extreme RSI (≥{rsi_ob:.0f}/≤{rsi_os:.0f})", ext_rsi_cnt)
        k5.metric("🕯️ Reversal Candles", pat_cnt)

        if sell_list or buy_list:
            q_items = sell_list[:4] + buy_list[:4]
            st.caption("⚡ **Quick Exhaustion Setups (Click to open Reversal Chart + News Check):**")
            q_cols = st.columns(min(8, max(1, len(q_items))))
            for idx, q_ev in enumerate(q_items[:8]):
                q_sym = q_ev["symbol"]
                q_tag = "🔴 SELL" if q_ev["signal_side"] == "SELL" else "🟢 BUY"
                q_tm = f" ({q_ev['signal_time']})" if q_ev.get("signal_time") else ""
                with q_cols[idx]:
                    if st.button(f"{q_tag} · {q_sym}{q_tm}", key=f"rev_qbtn_{q_sym}", use_container_width=True):
                        st.session_state["rev_popup_symbol"] = q_sym

        f1, f2, f3 = st.columns([1.4, 1.4, 1.8])
        with f1:
            r_sig_filter = st.selectbox(
                "Signal Filter",
                options=["All Nifty 500", "SELL / BUY Reversals", "SELL", "BUY", "Extreme RSI Only", "Candle Patterns Only"],
                key="rev_sig_filter",
            )
        with f2:
            r_sectors = ["All Sectors"] + sorted({e.get("sector", "NSE Equities") for e in evals})
            r_sector = st.selectbox("Sector", options=r_sectors, key="rev_sector_filter")
        with f3:
            r_search = st.text_input("Search Symbol or Company", placeholder="e.g. PHARMA, RELIANCE...", key="rev_search_q").strip().upper()

        filtered = []
        for ev in evals:
            sig = ev["signal_side"]
            if r_sig_filter == "SELL / BUY Reversals" and sig not in ("BUY", "SELL"):
                continue
            elif r_sig_filter in ("BUY", "SELL") and sig != r_sig_filter:
                continue
            elif r_sig_filter == "Extreme RSI Only" and not (ev["rsi14"] >= rsi_ob or ev["rsi14"] <= rsi_os):
                continue
            elif r_sig_filter == "Candle Patterns Only" and ev["candle_pattern"] == "None":
                continue
            if r_sector != "All Sectors" and ev.get("sector", "NSE Equities") != r_sector:
                continue
            if r_search and r_search not in ev["symbol"].upper() and r_search not in ev.get("company", "").upper():
                continue
            filtered.append(ev)

        rows = [
            {
                "Symbol": ev["symbol"],
                "Company": ev.get("company", ev["symbol"]),
                "Sector": ev.get("sector", "NSE Equities"),
                "Signal": _mom_signal_badge(ev["signal_side"]),
                "Time (IST)": f"{ev['signal_time']} IST" if (ev.get("signal_time") and ev["signal_side"] in ("BUY", "SELL")) else f"Watch ({ev.get('bar_time', '—')})",
                "LTP (₹)": ev["ltp"],
                "Day %": f"{ev['day_change_pct']:+.2f}%",
                "vs VWAP": f"{ev['dist_vwap_pct']:+.2f}%",
                "RSI (14)": ev["rsi14"],
                "Candle Pattern": ev["candle_pattern"],
                "Vol Fade": f"{'✅' if ev['vol_falling'] else '—'} {ev['vol_fade_ratio']:.2f}×",
                "Entry (₹)": ev["entry"],
                "Tight SL (₹)": ev["stop"],
                "VWAP/Mean Tgt (₹)": ev["target"],
            }
            for ev in filtered
        ]

        st.caption(f"Showing **{len(rows)}** of **{len(evals)}** Nifty 500 stocks · 💡 Tick a row's left checkbox to inspect **Reversal Chart + News Check**")
        df_tbl = pd.DataFrame(rows)
        styled_tbl = df_tbl.style.map(_mom_style_signal, subset=["Signal"]) if not df_tbl.empty else df_tbl
        tbl_ev = st.dataframe(
            styled_tbl,
            use_container_width=True,
            hide_index=True,
            height=430,
            on_select="rerun",
            selection_mode="single-row",
            key="rev_live_tbl",
        )
        sel_idx = int(tbl_ev.selection.rows[0]) if (tbl_ev and getattr(tbl_ev, "selection", None) and tbl_ev.selection.rows) else None
        if sel_idx is None:
            st.session_state["rev_tbl_last_row"] = None
        elif 0 <= sel_idx < len(filtered) and sel_idx != st.session_state.get("rev_tbl_last_row"):
            st.session_state["rev_tbl_last_row"] = sel_idx
            clicked = filtered[sel_idx]["symbol"]
            st.session_state["rev_sel_sym"] = clicked
            st.session_state["rev_popup_symbol"] = clicked

        if not filtered:
            st.info("No stocks match the selected Reversal filter.")
            return

        eval_by_sym = {e["symbol"]: e for e in filtered}
        if st.session_state.get("rev_sel_sym") not in eval_by_sym:
            st.session_state["rev_sel_sym"] = filtered[0]["symbol"]

        sc_c, sb_c = st.columns([3.2, 1.0])
        with sc_c:
            sel_sym = st.selectbox(
                f"Inspect Reversal Candidate ({rev_tf} Chart + VWAP Target):",
                options=[e["symbol"] for e in filtered],
                format_func=lambda s: f"{s} — {eval_by_sym[s].get('company', s)} [{_mom_signal_badge(eval_by_sym[s]['signal_side'])} | RSI {eval_by_sym[s]['rsi14']:.1f} | {eval_by_sym[s]['candle_pattern']}]",
                key="rev_sel_sym",
            )
        with sb_c:
            st.markdown("<div style='height:27px'></div>", unsafe_allow_html=True)
            if st.button("⛶ Full Reversal Chart", key="rev_open_pop_btn", type="primary", use_container_width=True):
                st.session_state["rev_popup_symbol"] = sel_sym

        chosen = eval_by_sym[sel_sym]
        c_left, c_right = st.columns([2.2, 1.0])
        with c_left:
            with st.container(border=True):
                u = _mom_chart_urls(sel_sym)
                hl1, hb1, hb2 = st.columns([2.2, 1.0, 1.0])
                hl1.markdown(f"**{chosen['symbol']}** · {chosen.get('company', sel_sym)} ({_mom_signal_badge(chosen['signal_side'])})")
                if hb1.button("📊 Full Chart ↗", key=f"rev_card_pop_{sel_sym}", use_container_width=True):
                    st.session_state["rev_popup_symbol"] = sel_sym
                hb2.link_button("📈 TradingView ↗", u["tradingview"], use_container_width=True)
                st.plotly_chart(_build_live_reversal_fig(chosen, height=430, rsi_ob=rsi_ob, rsi_os=rsi_os), use_container_width=True, key=f"rev_inline_plt_{sel_sym}_{rev_tf}")

        with c_right:
            st.markdown(f"#### **{chosen['symbol']}** — {_mom_signal_badge(chosen['signal_side'])}")
            st.caption(f"🕯️ **Candle:** `{chosen['candle_pattern']}` • **RSI:** `{chosen['rsi14']:.1f}`")
            st.metric("Counter-Trend Entry", f"₹{chosen['entry']:,.2f}", delta=f"vs VWAP {chosen['dist_vwap_pct']:+.2f}%")
            s1, s2 = st.columns(2)
            s1.metric("Tight SL", f"₹{chosen['stop']:,.2f}")
            s2.metric("Mean Target", f"₹{chosen['target']:,.2f}")

            risk_ps = max(0.5, abs(chosen["entry"] - chosen["stop"]))
            qty = max(1, math.floor(2500.0 / risk_ps))
            st.info(f"🛡️ **MIS Risk Sizing (Max ₹2,500):**\n\n• Qty: **{qty} shares**\n\n• Risk: **{format_inr(qty * risk_ps)}** (1:{chosen['rr_ratio']:.1f} R:R)")
            if st.button("🚀 Send to Trade Approvals", key=f"rev_prop_{sel_sym}", type="primary", use_container_width=True):
                _push_reversal_proposal(scanner, chosen)

            news_items = _fetch_stock_news_headlines(sel_sym)
            with st.expander(f"📰 {sel_sym} News Check ({len(news_items)})"):
                if not news_items:
                    st.caption("No major news headlines right now.")
                else:
                    for ni in news_items[:3]:
                        st.markdown(f"- [{ni['title']}]({ni['link']})" if ni["link"] else f"- {ni['title']}")

        pop_sym = st.session_state.get("rev_popup_symbol")
        if pop_sym and pop_sym in all_by_sym:
            _show_reversal_popup_dialog(all_by_sym[pop_sym], scanner, rsi_ob=rsi_ob, rsi_os=rsi_os)

    with tab_bt:
        st.markdown(f"### ⏮️ Reversal (Mean Reversion) Backtest (`{rev_tf}` • RSI ≥{rsi_ob:.0f}/≤{rsi_os:.0f} • Tight SL {max_sl_pct:.2f}%)")
        st.caption("Tests counter-trend exhaustion setups across your chosen calendar Year targeting VWAP Mean Reversion or Fixed 1:2 R:R.")
        n500_meta = load_intraday_nifty500_meta()
        all_syms = list(n500_meta.keys())

        bc1, bc2, bc3, bc4, bc5 = st.columns([1.45, 1.45, 1.0, 1.0, 0.95])
        with bc1:
            yr_opt = st.selectbox("Select Year / Period", options=list(bt_year_configs.keys()), index=0, key="rev_bt_year")
        with bc2:
            un_opt = st.selectbox(
                "Stock Universe",
                options=["Top 25 Nifty 500 Leaders", "Single Stock (Pick)", "Top 50 Nifty 500", "Full Nifty 500"],
                index=0,
                key="rev_bt_univ",
            )
        with bc3:
            dir_opt = st.selectbox("Direction", options=["BOTH", "SELL", "BUY"], index=0, key="rev_bt_dir")
        with bc4:
            tgt_mode = st.selectbox("Target Mode", options=["VWAP Mean Target", "Fixed 1:2 R:R"], index=0, key="rev_bt_tgt")
        with bc5:
            risk_inr = float(st.number_input("Risk / Trade (₹)", min_value=500, max_value=50000, value=2500, step=500, key="rev_bt_risk"))

        bo1, bo2 = st.columns([2.4, 1.1])
        picked_sym = all_syms[0] if all_syms else "SUNPHARMA"
        with bo1:
            if un_opt == "Single Stock (Pick)":
                picked_sym = st.selectbox("Pick Stock", options=all_syms, format_func=lambda s: f"{s} — {n500_meta[s][0]}", key="rev_bt_single")
            else:
                st.caption(f"Tight SL Cap: `{max_sl_pct:.2f}%` • OB RSI: `≥{rsi_ob:.0f}` • OS RSI: `≤{rsi_os:.0f}`")
        with bo2:
            run_rev_bt = st.button("🚀 Run Reversal Backtest", key="rev_bt_run_btn", type="primary", use_container_width=True)

        target_year, range_str, interval_str, res_desc, by_year = bt_year_configs[yr_opt]
        bt_syms = [picked_sym] if un_opt == "Single Stock (Pick)" else (all_syms[:25] if un_opt == "Top 25 Nifty 500 Leaders" else (all_syms[:50] if un_opt == "Top 50 Nifty 500" else all_syms))

        if run_rev_bt:
            with st.spinner(f"Backtesting Reversal rules across {len(bt_syms)} NSE stocks ({yr_opt})..."):
                bars_map, _ = bt_bars_loader(tuple(bt_syms), range_str, interval_str)
                all_trades = []
                for sym in bt_syms:
                    df_sym = bars_map.get(sym)
                    if df_sym is None or df_sym.empty:
                        continue
                    tr = scanner.backtest_symbol_reversal(
                        symbol=sym,
                        df=df_sym,
                        year=target_year,
                        timeframe=rev_tf if interval_str == "5m" else interval_str,
                        rsi_overbought=rsi_ob,
                        rsi_oversold=rsi_os,
                        max_sl_pct=max_sl_pct,
                        target_mode=tgt_mode,
                        risk_per_trade=risk_inr,
                        direction_filter=dir_opt,
                    )
                    all_trades.extend(tr)

                st.session_state["rev_bt_summary"] = scanner.aggregate_backtest(
                    trades=all_trades,
                    year_label=yr_opt,
                    data_resolution=f"{rev_tf} ({res_desc})" if interval_str == "5m" else res_desc,
                    orb_window=f"Reversal RSI ≥{rsi_ob:.0f}/≤{rsi_os:.0f} | SL ≤{max_sl_pct:.2f}%",
                    universe_label=f"{un_opt} ({len(bt_syms)} stocks)",
                    stocks_tested=len(bt_syms),
                    group_by_year=by_year,
                )

        rsum: IntradayBacktestSummary | None = st.session_state.get("rev_bt_summary")
        if rsum is None:
            st.info("👆 Select your **Year**, **Universe**, and click **🚀 Run Reversal Backtest** to see historical performance.")
            return

        if rsum.total_trades == 0:
            st.warning("No matching Reversal trades triggered for those extreme RSI/pattern thresholds. Try adjusting RSI thresholds (e.g. 75 / 25) and re-running.")
            return

        rk1, rk2, rk3, rk4, rk5, rk6 = st.columns(6)
        rk1.metric("Total Trades", rsum.total_trades, delta=f"BUY {rsum.buy_trades} | SELL {rsum.sell_trades}")
        rk2.metric("Win Rate", f"{rsum.win_rate_pct:.1f}%", delta=f"BUY {rsum.buy_win_rate_pct:.0f}% / SELL {rsum.sell_win_rate_pct:.0f}%")
        rk3.metric("Profit Factor", f"{rsum.profit_factor:.2f}")
        rk4.metric("Net P&L (₹)", format_inr(rsum.total_pnl_inr))
        rk5.metric("Avg R-Multiple", f"{rsum.avg_r_multiple:+.2f}R")
        rk6.metric("Max Drawdown", format_inr(-rsum.max_drawdown_inr))

        eq_df = pd.DataFrame(rsum.equity_curve)
        if not eq_df.empty:
            fig_eq = go.Figure(
                go.Scatter(
                    x=eq_df["date"], y=eq_df["cum_pnl_inr"], mode="lines+markers", fill="tozeroy",
                    line=dict(color="#ea580c" if rsum.total_pnl_inr >= 0 else "#dc2626", width=2.2),
                    fillcolor="rgba(234,88,12,0.12)" if rsum.total_pnl_inr >= 0 else "rgba(220,38,38,0.12)",
                    name="Cumulative P&L (₹)",
                )
            )
            fig_eq.add_hline(y=0, line_dash="dot", line_color="#94a3b8")
            fig_eq.update_layout(title=f"Reversal Mean-Reversion Equity Curve (₹) — {rsum.year_label}", height=320, margin=dict(l=8, r=12, t=36, b=16), template="plotly_white")
            st.plotly_chart(fig_eq, use_container_width=True, key="rev_bt_eq_plt")

        pc1, pc2 = st.columns(2)
        with pc1:
            st.markdown("#### 📅 Period Breakdown")
            st.dataframe(pd.DataFrame(rsum.period_breakdown), use_container_width=True, hide_index=True, height=260)
        with pc2:
            st.markdown("#### 🏆 Stock Leaderboard")
            st.dataframe(pd.DataFrame(rsum.stock_leaderboard), use_container_width=True, hide_index=True, height=260)

        log_df = pd.DataFrame([
            {
                "Symbol": t.symbol, "Date": t.trade_date, "Direction": _mom_signal_badge(t.direction),
                "Signal Time": t.signal_time, "Exit Time": t.exit_time,
                "Entry (₹)": t.entry_price, "SL (₹)": t.stop_loss, "Target (₹)": t.target_price,
                "Exit (₹)": t.exit_price, "Qty": t.qty, "Exit Reason": t.exit_reason,
                "P&L (₹)": t.pnl_inr, "R": f"{t.r_multiple:+.2f}R",
            }
            for t in rsum.trades
        ])
        st.dataframe(log_df, use_container_width=True, hide_index=True, height=340)
        st.download_button(
            "⬇️ Download Reversal Backtest CSV",
            data=log_df.to_csv(index=False).encode("utf-8"),
            file_name=f"reversal_backtest_{range_str}_{rev_tf}.csv",
            mime="text/csv",
            key="rev_bt_csv_dl",
        )
