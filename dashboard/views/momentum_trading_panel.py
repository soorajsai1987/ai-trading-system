"""
Momentum Trading Panel for Intraday Trading.

Implements full Momentum Trading playbook, live Nifty 500 5m/15m scanner
(9:15-10:00 early move, Recent High/Low break, RSI(14) > 60 / < 40,
Volume surge & slowdown exit cue, 0.5%-1.0% tight Stop-Loss),
on-demand live news catalysts, Full Chart popup modal, and Year-selectable backtest.
"""
from __future__ import annotations

import importlib
import json
import math
import os
from datetime import datetime, timedelta
from typing import Any, Callable
from urllib.parse import quote_plus

import httpx
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import streamlit.components.v1 as components

from core.models import TradeDirection
from dashboard.paper_engine import format_inr, get_paper_engine
import strategies.equity.intraday_scanner as _intra_mod

if (
    not getattr(_intra_mod.IntradayScanner, "_SUPPORTS_MOMENTUM_TRADING", False)
    or not hasattr(_intra_mod.IntradayScanner, "evaluate_momentum_rules")
):
    _intra_mod = importlib.reload(_intra_mod)

IntradayBacktestSummary = _intra_mod.IntradayBacktestSummary
IntradayScanResult = _intra_mod.IntradayScanResult
IntradayScanner = _intra_mod.IntradayScanner
IntradaySignalType = _intra_mod.IntradaySignalType
load_intraday_nifty500_meta = _intra_mod.load_intraday_nifty500_meta

_MOMENTUM_PANEL_VERSION = 2


def _mom_signal_badge(signal_side: str) -> str:
    """Format signal direction with distinct color indicators."""
    if signal_side == "BUY":
        return "🟢 BUY"
    if signal_side == "SELL":
        return "🔴 SELL"
    if signal_side == "WATCH (LONG)":
        return "🟡 WATCH (LONG)"
    if signal_side == "WATCH (SHORT)":
        return "🟠 WATCH (SHORT)"
    return signal_side


def _mom_style_signal(val: Any) -> str:
    """Style Signal cells so BUY vs SELL signals pop clearly."""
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


def _mom_chart_urls(symbol: str) -> dict[str, str]:
    clean = symbol.split(":")[-1].strip().upper()
    return {
        "tradingview": f"https://www.tradingview.com/chart/?symbol=NSE:{quote_plus(clean)}",
        "yahoo": f"https://finance.yahoo.com/quote/{quote_plus(clean)}.NS/chart",
        "screener": f"https://www.screener.in/company/{quote_plus(clean)}/",
        "nse": f"https://www.nseindia.com/get-quotes/equity?symbol={quote_plus(clean)}",
    }


@st.cache_data(ttl=600, show_spinner=False)
def _fetch_stock_news_headlines(symbol: str) -> list[dict[str, str]]:
    """Fetch recent Yahoo Finance news catalysts for an NSE stock on demand."""
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return []
    clean = symbol.split(":")[-1].strip().upper()
    try:
        with httpx.Client(headers={"User-Agent": "Mozilla/5.0"}, timeout=4.0, follow_redirects=True) as client:
            resp = client.get(
                "https://query1.finance.yahoo.com/v1/finance/search",
                params={"q": f"{clean}.NS", "newsCount": 5, "quotesCount": 0},
            )
            if resp.status_code != 200:
                return []
            items = (resp.json() or {}).get("news") or []
            out: list[dict[str, str]] = []
            for it in items[:5]:
                title = str(it.get("title") or "").strip()
                if not title:
                    continue
                pub = str(it.get("publisher") or "News").strip()
                link = str(it.get("link") or "").strip()
                ts = it.get("providerPublishTime")
                dt_str = datetime.fromtimestamp(int(ts)).strftime("%d %b %H:%M") if ts else ""
                out.append({"title": title, "publisher": pub, "link": link, "time": dt_str})
            return out
    except Exception:
        return []


def _build_momentum_diagram(is_buy: bool, sl_pct: float = 0.75, rsi_thresh: float = 60.0) -> go.Figure:
    """Build illustrative Momentum Trading chart showing 9:15-10:00 wave, RSI > 60 / < 40 & slowdown exit."""
    start_dt = datetime(2026, 12, 9, 9, 15)
    labels = [(start_dt + timedelta(minutes=5 * i)).strftime("%H:%M") for i in range(13)]

    if is_buy:
        opens =  [700, 703, 706, 705, 708, 712, 718, 723, 727, 731, 732, 730, 728]
        closes = [703, 706, 705, 708, 712, 718, 723, 727, 731, 732, 730, 728, 726]
        highs =  [704, 707, 707, 709, 713, 719, 724, 728, 732, 734, 733, 731, 729]
        lows =   [699, 702, 704, 704, 707, 711, 717, 722, 726, 729, 729, 727, 725]
        vols =   [ 40,  48,  30,  32,  68,  75,  72,  65,  55,  24,  18,  16,  15]
        rsi_v =  [ 52,  56,  54,  58,  63,  69,  74,  77,  79,  74,  66,  61,  57]
        bo_idx, ex_idx, rec_lvl = 4, 9, 709.0
        entry_p = closes[bo_idx]
        stop_p = round(entry_p * (1.0 - sl_pct / 100.0), 2)
        title = f"Bullish Momentum Wave: Recent High Break + RSI>{rsi_thresh:.0f} + Exit on Vol Drop"
    else:
        opens =  [720, 717, 714, 715, 712, 706, 701, 697, 693, 690, 689, 691, 693]
        closes = [717, 714, 715, 712, 706, 701, 697, 693, 690, 689, 691, 693, 695]
        highs =  [721, 718, 716, 716, 713, 707, 702, 698, 694, 691, 692, 694, 696]
        lows =   [716, 713, 713, 711, 705, 700, 696, 692, 689, 687, 688, 690, 692]
        vols =   [ 42,  46,  28,  30,  70,  74,  68,  60,  52,  22,  17,  15,  14]
        rsi_v =  [ 48,  44,  46,  42,  36,  30,  26,  23,  21,  25,  33,  39,  43]
        bo_idx, ex_idx, rec_lvl = 4, 9, 711.0
        entry_p = closes[bo_idx]
        stop_p = round(entry_p * (1.0 + sl_pct / 100.0), 2)
        title = f"Bearish Momentum Wave: Recent Low Break + RSI<{100 - rsi_thresh:.0f} + Exit on Vol Drop"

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
    fig.add_hline(y=rec_lvl, line_dash="dash", line_color="#2563eb", annotation_text="Recent High" if is_buy else "Recent Low", row=1, col=1)
    fig.add_hline(y=stop_p, line_dash="dot", line_color="#ef4444", annotation_text=f"SL ({sl_pct:.2f}%)", row=1, col=1)
    fig.add_annotation(
        x=labels[bo_idx], y=entry_p, text="<b>Ride Wave</b>", showarrow=True, arrowhead=2,
        ay=-24 if is_buy else 24, bgcolor="#15803d" if is_buy else "#dc2626", font=dict(color="#fff", size=9.5), row=1, col=1,
    )
    fig.add_annotation(
        x=labels[ex_idx], y=closes[ex_idx], text="<b>Exit (Vol Drops)</b>", showarrow=True, arrowhead=2,
        ay=-24 if is_buy else 24, bgcolor="#f59e0b", font=dict(color="#0f172a", size=9.5), row=1, col=1,
    )

    v_cols = ["#16a34a" if i == bo_idx else ("#f59e0b" if i == ex_idx else "rgba(100,116,139,0.45)") for i in range(len(vols))]
    fig.add_trace(go.Bar(x=labels, y=vols, marker=dict(color=v_cols), showlegend=False), row=2, col=1)
    fig.add_trace(go.Scatter(x=labels, y=rsi_v, mode="lines+markers", line=dict(color="#7c3aed", width=1.8), marker=dict(size=4), name="RSI(14)"), row=3, col=1)
    fig.add_hline(y=rsi_thresh if is_buy else (100 - rsi_thresh), line_dash="dot", line_color="#7c3aed", line_width=1.0, row=3, col=1)
    fig.update_yaxes(range=[10, 90], row=3, col=1)
    fig.update_layout(
        title=dict(text=title, font=dict(size=12, color="#0f172a")),
        height=350, margin=dict(l=8, r=12, t=36, b=14), template="plotly_white",
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", xaxis_rangeslider_visible=False, showlegend=False,
    )
    return fig


def _build_live_momentum_fig(chosen: dict[str, Any], height: int = 440, rsi_thresh: float = 60.0) -> go.Figure:
    """Build interactive live Momentum chart with Candlesticks, Recent High/Low, Volume & RSI(14)."""
    tdf = chosen["today_df"]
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
    fig.add_hline(y=chosen["recent_high"], line_dash="dash", line_color="#2563eb", annotation_text=f"Recent High ₹{chosen['recent_high']:,.2f}", row=1, col=1)
    fig.add_hline(y=chosen["recent_low"], line_dash="dash", line_color="#64748b", annotation_text=f"Recent Low ₹{chosen['recent_low']:,.2f}", row=1, col=1)
    fig.add_hline(y=chosen["stop"], line_dash="dot", line_color="#ef4444", annotation_text=f"SL ({chosen['stop_loss_pct']:.2f}%) ₹{chosen['stop']:,.2f}", row=1, col=1)
    fig.add_hline(y=chosen["target"], line_dash="dot", line_color="#15803d", annotation_text=f"1:2 Target ₹{chosen['target']:,.2f}", row=1, col=1)

    sig = chosen["signal_side"]
    if sig in ("BUY", "SELL") and not tdf.empty:
        is_buy = sig == "BUY"
        s_idx = chosen.get("signal_bar_idx")
        ann_x = x_vals.iloc[s_idx] if (s_idx is not None and 0 <= s_idx < len(tdf)) else x_vals.iloc[-1]
        ann_y = float(tdf["close"].iloc[s_idx]) if (s_idx is not None and 0 <= s_idx < len(tdf)) else chosen["ltp"]
        s_tm = f" {chosen['signal_time']}" if chosen.get("signal_time") else ""
        fig.add_annotation(
            x=ann_x, y=ann_y, text=f"<b>{sig}{s_tm} @ ₹{ann_y:,.2f}</b>",
            showarrow=True, arrowhead=2, ay=-26 if is_buy else 26,
            bgcolor="#15803d" if is_buy else "#dc2626", font=dict(color="#fff", size=10), row=1, col=1,
        )

    vcols = ["rgba(22,163,74,0.50)" if c >= o else "rgba(220,38,38,0.45)" for o, c in zip(tdf["open"], tdf["close"])]
    fig.add_trace(go.Bar(x=x_vals, y=tdf["volume"], marker=dict(color=vcols), showlegend=False), row=2, col=1)
    fig.add_hline(y=chosen["avg_vol_20"] * 1.5, line_dash="dot", line_color="#f59e0b", annotation_text="1.5x Vol", row=2, col=1)

    fig.add_trace(go.Scatter(x=x_vals, y=rsi_s, mode="lines", line=dict(color="#7c3aed", width=1.8), name="RSI(14)"), row=3, col=1)
    fig.add_hline(y=rsi_thresh, line_dash="dot", line_color="#15803d", annotation_text=f"RSI {rsi_thresh:.0f}", row=3, col=1)
    fig.add_hline(y=100.0 - rsi_thresh, line_dash="dot", line_color="#dc2626", annotation_text=f"RSI {100-rsi_thresh:.0f}", row=3, col=1)
    fig.update_yaxes(title_text="RSI", range=[5, 95], row=3, col=1)

    fig.update_layout(
        title=f"{chosen['symbol']} ({_mom_signal_badge(sig)}) — {chosen['timeframe']} Momentum + RSI(14) + Volume",
        height=height, margin=dict(l=8, r=12, t=38, b=16), template="plotly_white",
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", xaxis_rangeslider_visible=False, showlegend=False,
    )
    return fig


def _render_momentum_lightweight_chart(chosen: dict[str, Any], height: int = 520) -> None:
    """Render TradingView Lightweight Charts 5m/15m momentum candlestick canvas."""
    tdf = chosen["today_df"].copy().reset_index(drop=True)
    epoch = pd.Timestamp("1970-01-01")
    candles, vols, seen = [], [], set()
    for _, row in tdf.iterrows():
        ts_val = int((pd.Timestamp(row["timestamp"]) - epoch).total_seconds())
        if ts_val in seen:
            continue
        seen.add(ts_val)
        o, h, l, c, v = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"]), float(row["volume"])
        candles.append({"time": ts_val, "open": round(o, 2), "high": round(h, 2), "low": round(l, 2), "close": round(c, 2)})
        vols.append({"time": ts_val, "value": v, "color": "rgba(22,163,74,0.45)" if c >= o else "rgba(220,38,38,0.40)"})

    sym = chosen["symbol"]
    html_code = f"""
    <div style="position:relative; width:100%; height:{height}px; border:1px solid #e2e8f0; border-radius:8px; overflow:hidden; background:#ffffff;">
      <div id="mom_lw_legend" style="position:absolute; top:8px; left:12px; z-index:10; font-family:system-ui,sans-serif; font-size:12px; color:#0f172a; background:rgba(255,255,255,0.92); padding:4px 10px; border-radius:4px; pointer-events:none;">
        <b>{sym} · {chosen['timeframe']} Momentum (NSE)</b> &nbsp;|&nbsp; RSI(14): <b>{chosen['rsi14']:.1f}</b> &nbsp;|&nbsp; Recent Hi: <b>₹{chosen['recent_high']:,.1f}</b> · SL: <b>₹{chosen['stop']:,.1f}</b>
      </div>
      <div id="mom_lw_box" style="width:100%; height:{height}px;"></div>
    </div>
    <script src="https://unpkg.com/lightweight-charts@4.2.1/dist/lightweight-charts.standalone.production.js"></script>
    <script>
      (function() {{
        const box = document.getElementById("mom_lw_box");
        const legend = document.getElementById("mom_lw_legend");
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
        cSeries.createPriceLine({{ price: {float(chosen['recent_high'])}, color: "#2563eb", lineWidth: 1, lineStyle: LightweightCharts.LineStyle.Dashed, axisLabelVisible: true, title: "Rec Hi" }});
        cSeries.createPriceLine({{ price: {float(chosen['recent_low'])}, color: "#64748b", lineWidth: 1, lineStyle: LightweightCharts.LineStyle.Dashed, axisLabelVisible: true, title: "Rec Lo" }});
        cSeries.createPriceLine({{ price: {float(chosen['stop'])}, color: "#ef4444", lineWidth: 1, lineStyle: LightweightCharts.LineStyle.Dotted, axisLabelVisible: true, title: "SL" }});
        cSeries.createPriceLine({{ price: {float(chosen['target'])}, color: "#15803d", lineWidth: 1, lineStyle: LightweightCharts.LineStyle.Dotted, axisLabelVisible: true, title: "1:2 Tgt" }});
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


def _push_momentum_proposal(scanner: IntradayScanner, chosen: dict[str, Any]) -> None:
    """Push a Momentum Trading setup into Trade Approvals."""
    sym = chosen["symbol"]
    engine = get_paper_engine()
    if any(p.symbol == sym for p in engine.proposals):
        st.warning(f"A proposal for {sym} is already active in Trade Approvals.")
        return

    is_short = chosen["signal_side"].startswith("SELL") or chosen["signal_side"].endswith("(SHORT)")
    sig_res = IntradayScanResult(
        symbol=sym,
        ltp=chosen["ltp"],
        vwap=chosen["ltp"],
        change_pct=chosen["day_change_pct"],
        rvol=chosen["vol_ratio_20"],
        orb_high=chosen["recent_high"],
        orb_low=chosen["recent_low"],
        day_high=float(chosen["today_df"]["high"].max()),
        day_low=float(chosen["today_df"]["low"].min()),
        signal_type=IntradaySignalType.DAY_LOW_BREAKDOWN if is_short else IntradaySignalType.DAY_HIGH_BREAKOUT,
        direction=TradeDirection.SELL if is_short else TradeDirection.BUY,
        quality_score=86.0 if chosen["signal_side"] in ("BUY", "SELL") else 72.0,
        suggested_entry=chosen["entry"],
        suggested_stop=chosen["stop"],
        suggested_target=chosen["target"],
        risk_reward_ratio=2.0,
        atr=max(1.0, abs(chosen["entry"] - chosen["stop"])),
        description=(
            f"Momentum Trading ({chosen['timeframe']}, {chosen['signal_side']}): RSI(14)={chosen['rsi14']:.1f}, "
            f"9:15-10:00 Move={chosen['morning_move_pct']:+.2f}%, Vol={chosen['vol_ratio_20']:.2f}x, SL={chosen['stop_loss_pct']:.2f}%."
        ),
    )
    prop = scanner.generate_intraday_proposal(sig_res)
    engine.proposals.insert(0, prop)
    engine.system_status.pending_approvals = len(engine.proposals)
    st.success(f"Sent {sym} Momentum MIS proposal to Trade Approvals!")
    st.toast(f"{sym} added to Trade Approvals!", icon="🏄")


def _clear_mom_popup() -> None:
    st.session_state["mom_popup_symbol"] = None


@st.dialog("🏄 Momentum Full Chart, News Catalysts & Trade Plan", width="large", on_dismiss=_clear_mom_popup)
def _show_momentum_popup_dialog(chosen: dict[str, Any], scanner: IntradayScanner, rsi_thresh: float) -> None:
    """Wide modal dialog for Momentum Trading with chart toggle, live news catalysts, and MIS sizing."""
    st.markdown("<style>div[role='dialog'] { max-width: 94vw !important; width: 94vw !important; }</style>", unsafe_allow_html=True)
    sym = chosen["symbol"]
    comp = chosen.get("company", sym)
    sector = chosen.get("sector", "NSE Equities")
    sig = chosen["signal_side"]
    urls = _mom_chart_urls(sym)
    sig_time = f"{chosen['signal_time']} IST" if chosen.get("signal_time") and sig in ("BUY", "SELL") else f"Watch ({chosen.get('bar_time', '—')})"

    if sig == "BUY":
        sig_bg, sig_fg, sig_txt = "#dcfce7", "#166534", "🟢 BULLISH MOMENTUM (BUY)"
    elif sig == "SELL":
        sig_bg, sig_fg, sig_txt = "#fee2e2", "#991b1b", "🔴 BEARISH MOMENTUM (SELL)"
    else:
        sig_bg, sig_fg, sig_txt = "#fef9c3", "#854d0e", f"🟡 {sig}"

    hdr_l, hdr_r = st.columns([2.8, 1.2])
    with hdr_l:
        st.markdown(
            f"<div style='display:flex; align-items:center; gap:8px; flex-wrap:wrap;'>"
            f"<span style='font-size:1.35rem; font-weight:800; color:#0f172a;'>{comp}</span>"
            f"<span style='color:#64748b; font-size:0.9rem; font-weight:600;'>{sym}</span>"
            f"<span style='background:#15803d; color:#fff; padding:1px 6px; border-radius:4px; font-size:0.7rem; font-weight:700;'>NSE</span>"
            f"<span style='background:{sig_bg}; color:{sig_fg}; padding:2px 10px; border-radius:999px; font-size:0.8rem; font-weight:700;'>{sig_txt}</span>"
            f"</div>"
            f"<div style='margin-top:4px; font-size:0.84rem; color:#334155;'>"
            f"{sector} · LTP: <b>₹{chosen['ltp']:,.2f}</b> ({chosen['day_change_pct']:+.2f}%) · 9:15–10:00 Move: <b>{chosen['morning_move_pct']:+.2f}%</b> · Signal Time: <b>{sig_time}</b>"
            f"</div>",
            unsafe_allow_html=True,
        )
    with hdr_r:
        if st.button("🚀 Send to Trade Approvals", key=f"mom_dlg_prop_{sym}", type="primary", use_container_width=True):
            _push_momentum_proposal(scanner, chosen)

    eng_c, l1, l2, l3, l4 = st.columns([2.4, 0.85, 0.85, 0.8, 0.7])
    with eng_c:
        mode = st.radio(
            "Chart Engine",
            options=["📊 Momentum Chart (RSI + Volume)", "📈 Original Chart (Interactive)"],
            horizontal=True,
            label_visibility="collapsed",
            key=f"mom_dlg_mode_{sym}",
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
        f"<div style='background:#f8fafc; border:1px solid #e2e8f0; border-radius:6px; padding:6px 10px; margin:4px 0 8px 0; font-size:0.8rem; color:#334155; display:flex; flex-wrap:wrap; gap:14px;'>"
        f"<span>Timeframe: <b>{chosen['timeframe']}</b></span>"
        f"<span>RSI(14): <b>{chosen['rsi14']:.1f}</b> (Rule &gt;{rsi_thresh:.0f}/&lt;{100-rsi_thresh:.0f})</span>"
        f"<span>Recent High/Low: <b>₹{chosen['recent_low']:,.1f} – ₹{chosen['recent_high']:,.1f}</b></span>"
        f"<span>Vol Surge: <b>{chosen['vol_ratio_20']:.2f}×</b></span>"
        f"<span>Wave Status: <b>{chosen['momentum_status']}</b></span>"
        f"</div>",
        unsafe_allow_html=True,
    )

    if mode == "📈 Original Chart (Interactive)":
        _render_momentum_lightweight_chart(chosen, height=520)
    else:
        st.plotly_chart(_build_live_momentum_fig(chosen, height=520, rsi_thresh=rsi_thresh), use_container_width=True, key=f"mom_dlg_plt_{sym}")

    risk_ps = max(0.5, abs(chosen["entry"] - chosen["stop"]))
    qty = max(1, math.floor(2500.0 / risk_ps))
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Entry Price", f"₹{chosen['entry']:,.2f}")
    k2.metric(f"Stop Loss ({chosen['stop_loss_pct']:.2f}%)", f"₹{chosen['stop']:,.2f}")
    k3.metric("Target (1:2 R:R)", f"₹{chosen['target']:,.2f}")
    k4.metric("MIS Qty (₹2.5K Risk)", f"{qty} shares")
    k5.metric("Momentum Status", chosen["momentum_status"])

    with st.expander("📰 Latest News & Catalysts (Results / Upgrades / Deals / Buzz)", expanded=True):
        news_items = _fetch_stock_news_headlines(sym)
        if not news_items:
            st.caption(f"No recent Yahoo headlines cached for `{sym}`. Check Screener or NSE Announcements above for corporate filings.")
        else:
            for ni in news_items:
                link_part = f"[{ni['title']}]({ni['link']})" if ni["link"] else ni["title"]
                st.markdown(f"- {link_part} — *{ni['publisher']}* ({ni['time']})")


def _evaluate_momentum_universe(
    raw_bundle: dict[str, Any],
    timeframe: str,
    rsi_buy_threshold: float,
    stop_loss_pct: float,
    morning_start: str,
    morning_end: str,
) -> dict[str, Any]:
    """Run Momentum evaluation across cached Nifty 500 bars for chosen 5m/15m settings."""
    scanner = IntradayScanner(orb_minutes=15, rvol_threshold=1.5, max_risk_per_trade=2500.0)
    nifty500_meta = raw_bundle["nifty500_meta"]
    nifty500_syms = raw_bundle["nifty500_syms"]
    stock_frames = raw_bundle["stock_frames"]

    evals: list[dict[str, Any]] = []
    for sym in nifty500_syms:
        comp_name, sector = nifty500_meta[sym]
        df, has_live = stock_frames[sym]
        ev = scanner.evaluate_momentum_rules(
            symbol=sym,
            df=df,
            timeframe=timeframe,
            rsi_buy_threshold=rsi_buy_threshold,
            rsi_sell_threshold=100.0 - rsi_buy_threshold,
            rvol_threshold=1.5,
            stop_loss_pct=stop_loss_pct,
            morning_start=morning_start,
            morning_end=morning_end,
        )
        if ev:
            ev["company"] = comp_name
            ev["sector"] = sector
            ev["is_live_bar"] = has_live
            evals.append(ev)

    evals.sort(key=lambda x: (x["signal_side"] in ("BUY", "SELL"), x["vol_ratio_20"], abs(x["morning_move_pct"])), reverse=True)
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


def render_momentum_trading_section(
    raw_bundle_loader: Callable[[], dict[str, Any]],
    raw_bundle_clearer: Callable[[], None],
    bt_bars_loader: Callable[[tuple[str, ...], str, str], tuple[dict[str, pd.DataFrame], bool]],
    bt_year_configs: dict[str, tuple[int | None, str, str, str, bool]],
) -> None:
    """Render Strategy #2: Momentum Trading playbook, live Nifty 500 5m/15m scanner & backtest."""
    st.markdown(
        "<div style='background:linear-gradient(135deg,#faf5ff 0%,#ecfdf5 100%); border:2px solid #7c3aed; "
        "border-radius:12px; padding:14px 18px; margin-bottom:12px;'>"
        "<div style='display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:8px;'>"
        "<span style='font-size:1.35rem; font-weight:800; color:#4c1d95;'>🏄 Strategy 2: Momentum Trading</span>"
        "<span style='background:#7c3aed; color:#fff; padding:3px 10px; border-radius:999px; font-size:0.75rem; font-weight:700;'>"
        "9:15–10:00 Wave · RSI &gt; 60 · 5m / 15m · 0.5–1% SL</span></div>"
        "<div style='margin-top:8px; font-size:0.92rem; color:#1e293b; line-height:1.5;'>"
        "<b>What is it?</b> Momentum trading is <b>riding the wave</b>. When a stock is moving strongly in one direction, "
        "you jump in and ride that move — then exit before it reverses. Think of it like <b>surfing</b>: wait for the right wave, get on it, and get off before it crashes."
        "</div></div>",
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        mc1, mc2, mc3, mc4 = st.columns([1.2, 1.3, 1.3, 1.2])
        with mc1:
            mom_tf = st.radio("Candlestick Chart Timeframe", options=["5m", "15m"], horizontal=True, key="mom_tf_radio")
        with mc2:
            sl_pct = float(st.slider("Stop-Loss % (Risk Rule: 0.5%–1.0%)", min_value=0.5, max_value=1.0, value=0.75, step=0.05, key="mom_sl_pct"))
        with mc3:
            rsi_thresh = float(st.slider("Bullish RSI(14) Threshold (>60)", min_value=55, max_value=75, value=60, step=1, key="mom_rsi_thresh"))
        with mc4:
            st.caption("**Early Morning Scan Window**")
            st.markdown("`09:15 AM – 10:00 AM IST`")

    tab_live, tab_bt = st.tabs([
        "🏄 Live Nifty 500 Momentum Scanner & Rules",
        "⏮️ Momentum Backtest (Select Year)",
    ])

    scanner = IntradayScanner(orb_minutes=15, rvol_threshold=1.5, max_risk_per_trade=2500.0)

    with tab_live:
        st.markdown("### 1. How It Works in Practice")
        s1, s2, s3, s4 = st.columns(4)
        with s1:
            st.markdown(
                "<div style='background:linear-gradient(135deg,#eff6ff,#dbeafe); border:1.5px solid #3b82f6; border-radius:10px; padding:12px; min-height:118px;'>"
                "<div style='font-weight:800; color:#1d4ed8; font-size:0.95rem;'>1️⃣ Early Morning Movers</div>"
                "<div style='color:#1e293b; font-size:0.84rem; margin-top:6px;'>Look for stocks making strong moves early in the morning (<b>9:15 AM – 10:00 AM</b>).</div>"
                "</div>",
                unsafe_allow_html=True,
            )
        with s2:
            st.markdown(
                "<div style='background:linear-gradient(135deg,#f5f3ff,#ede9fe); border:1.5px solid #8b5cf6; border-radius:10px; padding:12px; min-height:118px;'>"
                "<div style='font-weight:800; color:#6d28d9; font-size:0.95rem;'>2️⃣ Stocks in the News</div>"
                "<div style='color:#1e293b; font-size:0.84rem; margin-top:6px;'>Watch catalysts: <b>quarterly results, broker upgrades, big deals, or sector buzz</b>.</div>"
                "</div>",
                unsafe_allow_html=True,
            )
        with s3:
            st.markdown(
                f"<div style='background:linear-gradient(135deg,#ecfdf5,#d1fae5); border:1.5px solid #10b981; border-radius:10px; padding:12px; min-height:118px;'>"
                f"<div style='font-weight:800; color:#047857; font-size:0.95rem;'>3️⃣ Breakout Entry</div>"
                f"<div style='color:#1e293b; font-size:0.84rem; margin-top:6px;'><b>BUY</b> above a recent high (<b>RSI &gt; {rsi_thresh:.0f}</b> + High Vol), or <b>SELL</b> below a recent low.</div>"
                f"</div>",
                unsafe_allow_html=True,
            )
        with s4:
            st.markdown(
                "<div style='background:linear-gradient(135deg,#fffbeb,#fef3c7); border:1.5px solid #f59e0b; border-radius:10px; padding:12px; min-height:118px;'>"
                "<div style='font-weight:800; color:#b45309; font-size:0.95rem;'>4️⃣ Exit on Slowdown</div>"
                "<div style='color:#1e293b; font-size:0.84rem; margin-top:6px;'>Get off before it reverses: exit when <b>momentum slows (volume drops, price stalls)</b>.</div>"
                "</div>",
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        st.markdown(
            "<div style='background:linear-gradient(90deg,#ecfdf5 0%,#f0fdf4 60%,#fffbeb 100%); border-left:5px solid #16a34a; border:1.5px solid #22c55e; "
            "border-radius:10px; padding:11px 16px; margin-bottom:10px; color:#14532d; font-size:0.9rem;'>"
            "📊 <b>Example (Tata Motors):</b> Imagine <b>Tata Motors</b> announces strong quarterly results before market open. "
            "The stock gaps up and starts rallying with surging volume &amp; <b>RSI &gt; 60</b>. A momentum trader buys early, rides the move for <b>₹15–₹20</b>, and exits when volume slows down."
            "</div>",
            unsafe_allow_html=True,
        )

        dc1, dc2 = st.columns(2)
        with dc1:
            st.plotly_chart(_build_momentum_diagram(is_buy=True, sl_pct=sl_pct, rsi_thresh=rsi_thresh), use_container_width=True, key="mom_diag_buy")
        with dc2:
            st.plotly_chart(_build_momentum_diagram(is_buy=False, sl_pct=sl_pct, rsi_thresh=rsi_thresh), use_container_width=True, key="mom_diag_sell")

        t_col, r_col = st.columns([1.4, 1.0])
        t_col.markdown(
            f"<div style='background:linear-gradient(135deg,#f0f9ff,#e0f2fe); border:1.5px solid #0284c7; border-radius:10px; padding:12px 15px; color:#0c4a6e; font-size:0.88rem;'>"
            f"<b>🛠️ Tools Used:</b><br>"
            f"• <b>Volume:</b> High volume (&gt;1.5× 20-avg) confirms strong momentum; drop signals exit.<br>"
            f"• <b>RSI (14):</b> Above <b>{rsi_thresh:.0f}</b> for bullish momentum (&lt;<b>{100-rsi_thresh:.0f}</b> bearish).<br>"
            f"• <b>Charts:</b> <b>5-minute</b> or <b>15-minute</b> candlestick charts (active: <code>{mom_tf}</code>)."
            f"</div>",
            unsafe_allow_html=True,
        )
        r_col.markdown(
            f"<div style='background:linear-gradient(135deg,#fef2f2,#fee2e2); border:1.5px solid #ef4444; border-radius:10px; padding:12px 15px; color:#7f1d1d; font-size:0.88rem;'>"
            f"<b>⚠️ Risk Management Rule:</b><br>"
            f"Momentum can reverse quickly! Always use a tight stop-loss — typically <b>0.5% to 1.0%</b> from entry (active: <b>{sl_pct:.2f}%</b>)."
            f"</div>",
            unsafe_allow_html=True,
        )

        st.markdown("---")
        st.markdown(f"### 🔍 Live Nifty 500 Momentum Scanner (`{mom_tf}` Candles • 9:15–10:00 Move + RSI > {rsi_thresh:.0f} + Vol Surge)")

        hl, hr = st.columns([3.8, 1.1])
        with st.spinner(f"Scanning Nifty 500 stocks on {mom_tf} candles for momentum waves..."):
            raw_bundle = raw_bundle_loader()
            mom_bundle = _evaluate_momentum_universe(
                raw_bundle,
                timeframe=mom_tf,
                rsi_buy_threshold=rsi_thresh,
                stop_loss_pct=sl_pct,
                morning_start="09:15",
                morning_end="10:00",
            )

        with hl:
            mode_dot = f"🟢 Live NSE {mom_tf} Data ({mom_bundle['live_stock_count']}/{mom_bundle['total_universe']} Nifty 500 stocks)" if mom_bundle["is_live"] else "🟡 Baseline Fallback Mode"
            st.caption(f"{mode_dot} • Last Bar: **{mom_bundle['last_bar_date']} {mom_bundle['last_bar_time']} IST** • Refreshed: **{mom_bundle['refreshed_at']}**")
        with hr:
            if st.button("🔄 Refresh Momentum", key="mom_refresh_btn", use_container_width=True):
                raw_bundle_clearer()
                st.rerun()

        evals = mom_bundle["evals"]
        if not evals:
            st.info("No intraday bars available yet for Momentum scan.")
            return

        st.session_state.setdefault("mom_popup_symbol", None)
        st.session_state.setdefault("mom_tbl_last_row", None)

        all_by_sym = {e["symbol"]: e for e in evals}
        buy_list = [e for e in evals if e["signal_side"] == "BUY"]
        sell_list = [e for e in evals if e["signal_side"] == "SELL"]
        rsi_high_cnt = sum(1 for e in evals if e["rsi14"] >= rsi_thresh)
        morning_cnt = sum(1 for e in evals if abs(e["morning_move_pct"]) >= 1.0)

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Nifty 500 Scanned", len(evals))
        m2.metric("🟢 Bullish BUY", len(buy_list))
        m3.metric("🔴 Bearish SELL", len(sell_list))
        m4.metric(f"🔥 RSI ≥ {rsi_thresh:.0f}", rsi_high_cnt)
        m5.metric("🌅 9:15–10:00 Movers (≥1%)", morning_cnt)

        if buy_list or sell_list:
            q_items = buy_list[:4] + sell_list[:4]
            st.caption("⚡ **Quick Momentum Waves (Click any stock to open Chart + News Catalysts):**")
            q_cols = st.columns(min(8, max(1, len(q_items))))
            for idx, q_ev in enumerate(q_items[:8]):
                q_sym = q_ev["symbol"]
                q_tag = "🟢 BUY" if q_ev["signal_side"] == "BUY" else "🔴 SELL"
                q_tm = f" ({q_ev['signal_time']})" if q_ev.get("signal_time") else ""
                with q_cols[idx]:
                    if st.button(f"{q_tag} · {q_sym}{q_tm}", key=f"mom_qbtn_{q_sym}", use_container_width=True):
                        st.session_state["mom_popup_symbol"] = q_sym

        f1, f2, f3 = st.columns([1.4, 1.4, 1.8])
        with f1:
            m_sig_filter = st.selectbox(
                "Signal Filter",
                options=["All Nifty 500", "BUY / SELL Signals", "BUY", "SELL", "Morning Movers (≥1%)"],
                key="mom_sig_filter",
            )
        with f2:
            m_sectors = ["All Sectors"] + sorted({e.get("sector", "NSE Equities") for e in evals})
            m_sector_filter = st.selectbox("Sector", options=m_sectors, key="mom_sector_filter")
        with f3:
            m_search = st.text_input("Search Symbol or Company", placeholder="e.g. TATAMOTORS, RELIANCE...", key="mom_search_q").strip().upper()

        filtered = []
        for ev in evals:
            sig = ev["signal_side"]
            if m_sig_filter == "BUY / SELL Signals" and sig not in ("BUY", "SELL"):
                continue
            elif m_sig_filter in ("BUY", "SELL") and sig != m_sig_filter:
                continue
            elif m_sig_filter == "Morning Movers (≥1%)" and abs(ev["morning_move_pct"]) < 1.0:
                continue
            if m_sector_filter != "All Sectors" and ev.get("sector", "NSE Equities") != m_sector_filter:
                continue
            if m_search and m_search not in ev["symbol"].upper() and m_search not in ev.get("company", "").upper():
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
                "9:15–10:00 %": f"{ev['morning_move_pct']:+.2f}%",
                "RSI (14)": ev["rsi14"],
                "Vol Surge": f"{ev['vol_ratio_20']:.2f}×",
                "Wave Status": ev["momentum_status"],
                "Entry (₹)": ev["entry"],
                f"SL ({ev['stop_loss_pct']:.2f}%)": ev["stop"],
                "Target (₹)": ev["target"],
            }
            for ev in filtered
        ]

        st.caption(f"Showing **{len(rows)}** of **{len(evals)}** Nifty 500 stocks · 💡 Tick a row's left checkbox to pop up its **Chart + News Catalysts**")
        df_tbl = pd.DataFrame(rows)
        styled_tbl = df_tbl.style.map(_mom_style_signal, subset=["Signal"]) if not df_tbl.empty else df_tbl
        tbl_ev = st.dataframe(
            styled_tbl,
            use_container_width=True,
            hide_index=True,
            height=430,
            on_select="rerun",
            selection_mode="single-row",
            key="mom_live_tbl",
        )
        sel_idx = int(tbl_ev.selection.rows[0]) if (tbl_ev and getattr(tbl_ev, "selection", None) and tbl_ev.selection.rows) else None
        if sel_idx is None:
            st.session_state["mom_tbl_last_row"] = None
        elif 0 <= sel_idx < len(filtered) and sel_idx != st.session_state.get("mom_tbl_last_row"):
            st.session_state["mom_tbl_last_row"] = sel_idx
            clicked = filtered[sel_idx]["symbol"]
            st.session_state["mom_sel_sym"] = clicked
            st.session_state["mom_popup_symbol"] = clicked

        if not filtered:
            st.info("No stocks match the selected Momentum filter.")
            return

        eval_by_sym = {e["symbol"]: e for e in filtered}
        if st.session_state.get("mom_sel_sym") not in eval_by_sym:
            st.session_state["mom_sel_sym"] = filtered[0]["symbol"]

        sc_c, sb_c = st.columns([3.2, 1.0])
        with sc_c:
            sel_sym = st.selectbox(
                f"Inspect Momentum Stock ({mom_tf} Chart + News):",
                options=[e["symbol"] for e in filtered],
                format_func=lambda s: f"{s} — {eval_by_sym[s].get('company', s)} [{_mom_signal_badge(eval_by_sym[s]['signal_side'])} | RSI {eval_by_sym[s]['rsi14']:.1f}]",
                key="mom_sel_sym",
            )
        with sb_c:
            st.markdown("<div style='height:27px'></div>", unsafe_allow_html=True)
            if st.button("⛶ Full Chart & News", key="mom_open_pop_btn", type="primary", use_container_width=True):
                st.session_state["mom_popup_symbol"] = sel_sym

        chosen = eval_by_sym[sel_sym]
        c_left, c_right = st.columns([2.2, 1.0])
        with c_left:
            with st.container(border=True):
                u = _mom_chart_urls(sel_sym)
                hl1, hb1, hb2 = st.columns([2.2, 1.0, 1.0])
                hl1.markdown(f"**{chosen['symbol']}** · {chosen.get('company', sel_sym)} ({_mom_signal_badge(chosen['signal_side'])})")
                if hb1.button("📊 Full Chart ↗", key=f"mom_card_pop_{sel_sym}", use_container_width=True):
                    st.session_state["mom_popup_symbol"] = sel_sym
                hb2.link_button("📈 TradingView ↗", u["tradingview"], use_container_width=True)
                st.plotly_chart(_build_live_momentum_fig(chosen, height=430, rsi_thresh=rsi_thresh), use_container_width=True, key=f"mom_inline_plt_{sel_sym}_{mom_tf}")

        with c_right:
            st.markdown(f"#### **{chosen['symbol']}** — {_mom_signal_badge(chosen['signal_side'])}")
            st.caption(f"⏱️ **RSI(14):** `{chosen['rsi14']:.1f}` • **Wave:** `{chosen['momentum_status']}`")
            st.metric("Entry Price", f"₹{chosen['entry']:,.2f}", delta=f"9:15–10:00 {chosen['morning_move_pct']:+.2f}%")
            s1, s2 = st.columns(2)
            s1.metric(f"SL ({chosen['stop_loss_pct']:.2f}%)", f"₹{chosen['stop']:,.2f}")
            s2.metric("Target (1:2)", f"₹{chosen['target']:,.2f}")

            risk_ps = max(0.5, abs(chosen["entry"] - chosen["stop"]))
            qty = max(1, math.floor(2500.0 / risk_ps))
            st.info(f"🛡️ **MIS Risk Sizing (Max ₹2,500):**\n\n• Qty: **{qty} shares**\n\n• Risk: **{format_inr(qty * risk_ps)}** (1:2 R:R)")
            if st.button("🚀 Send to Trade Approvals", key=f"mom_prop_{sel_sym}", type="primary", use_container_width=True):
                _push_momentum_proposal(scanner, chosen)

            news_items = _fetch_stock_news_headlines(sel_sym)
            with st.expander(f"📰 {sel_sym} News Catalysts ({len(news_items)})"):
                if not news_items:
                    st.caption("No recent headlines available right now.")
                else:
                    for ni in news_items[:3]:
                        st.markdown(f"- [{ni['title']}]({ni['link']})" if ni["link"] else f"- {ni['title']}")

        pop_sym = st.session_state.get("mom_popup_symbol")
        if pop_sym and pop_sym in all_by_sym:
            _show_momentum_popup_dialog(all_by_sym[pop_sym], scanner, rsi_thresh=rsi_thresh)

    with tab_bt:
        st.markdown(f"### ⏮️ Momentum Trading Backtest (`{mom_tf}` • RSI>{rsi_thresh:.0f}/<{100-rsi_thresh:.0f} • {sl_pct:.2f}% SL)")
        st.caption("Tests Recent High/Low breakout + RSI + Volume surge + tight 0.5–1.0% Stop-Loss + optional Momentum Slowdown exit across your selected Year.")
        n500_meta = load_intraday_nifty500_meta()
        all_syms = list(n500_meta.keys())

        bc1, bc2, bc3, bc4, bc5 = st.columns([1.45, 1.45, 1.0, 0.85, 0.95])
        with bc1:
            yr_opt = st.selectbox("Select Year / Period", options=list(bt_year_configs.keys()), index=0, key="mom_bt_year")
        with bc2:
            un_opt = st.selectbox(
                "Stock Universe",
                options=["Top 25 Nifty 500 Leaders", "Single Stock (Pick)", "Top 50 Nifty 500", "Full Nifty 500"],
                index=0,
                key="mom_bt_univ",
            )
        with bc3:
            dir_opt = st.selectbox("Direction", options=["BOTH", "BUY", "SELL"], index=0, key="mom_bt_dir")
        with bc4:
            rr_opt = st.selectbox("Target R:R", options=[2.0, 1.5, 3.0], format_func=lambda x: f"1:{x:g}", index=0, key="mom_bt_rr")
        with bc5:
            risk_inr = float(st.number_input("Risk / Trade (₹)", min_value=500, max_value=50000, value=2500, step=500, key="mom_bt_risk"))

        bo1, bo2, bo3 = st.columns([1.8, 1.3, 1.1])
        picked_sym = all_syms[0] if all_syms else "TATAMOTORS"
        with bo1:
            if un_opt == "Single Stock (Pick)":
                picked_sym = st.selectbox("Pick Stock", options=all_syms, format_func=lambda s: f"{s} — {n500_meta[s][0]}", key="mom_bt_single")
            else:
                st.caption(f"Stop-Loss: `{sl_pct:.2f}%` • Bull RSI: `>{rsi_thresh:.0f}` • Vol Surge: `≥1.5×`")
        with bo2:
            exit_vol_drop = st.checkbox("Exit Early When Momentum Slows (Vol Drop)", value=True, key="mom_bt_vol_exit")
        with bo3:
            run_mom_bt = st.button("🚀 Run Momentum Backtest", key="mom_bt_run_btn", type="primary", use_container_width=True)

        target_year, range_str, interval_str, res_desc, by_year = bt_year_configs[yr_opt]
        bt_syms = [picked_sym] if un_opt == "Single Stock (Pick)" else (all_syms[:25] if un_opt == "Top 25 Nifty 500 Leaders" else (all_syms[:50] if un_opt == "Top 50 Nifty 500" else all_syms))

        if run_mom_bt:
            with st.spinner(f"Backtesting Momentum rules across {len(bt_syms)} NSE stocks ({yr_opt})..."):
                bars_map, _ = bt_bars_loader(tuple(bt_syms), range_str, interval_str)
                all_trades = []
                for sym in bt_syms:
                    df_sym = bars_map.get(sym)
                    if df_sym is None or df_sym.empty:
                        continue
                    tr = scanner.backtest_symbol_momentum(
                        symbol=sym,
                        df=df_sym,
                        year=target_year,
                        timeframe=mom_tf if interval_str == "5m" else interval_str,
                        rsi_buy_threshold=rsi_thresh,
                        rsi_sell_threshold=100.0 - rsi_thresh,
                        rvol_threshold=1.5,
                        stop_loss_pct=sl_pct,
                        rr_ratio=float(rr_opt),
                        risk_per_trade=risk_inr,
                        direction_filter=dir_opt,
                        exit_on_volume_drop=exit_vol_drop,
                    )
                    all_trades.extend(tr)

                st.session_state["mom_bt_summary"] = scanner.aggregate_backtest(
                    trades=all_trades,
                    year_label=yr_opt,
                    data_resolution=f"{mom_tf} ({res_desc})" if interval_str == "5m" else res_desc,
                    orb_window=f"Momentum RSI>{rsi_thresh:.0f} | SL {sl_pct:.2f}%",
                    universe_label=f"{un_opt} ({len(bt_syms)} stocks)",
                    stocks_tested=len(bt_syms),
                    group_by_year=by_year,
                )

        msum: IntradayBacktestSummary | None = st.session_state.get("mom_bt_summary")
        if msum is None:
            st.info("👆 Select your **Year**, **Universe**, and click **🚀 Run Momentum Backtest** to see historical performance.")
            return

        if msum.total_trades == 0:
            st.warning("No matching Momentum trades triggered for the selected year and parameters.")
            return

        mk1, mk2, mk3, mk4, mk5, mk6 = st.columns(6)
        mk1.metric("Total Trades", msum.total_trades, delta=f"BUY {msum.buy_trades} | SELL {msum.sell_trades}")
        mk2.metric("Win Rate", f"{msum.win_rate_pct:.1f}%", delta=f"BUY {msum.buy_win_rate_pct:.0f}% / SELL {msum.sell_win_rate_pct:.0f}%")
        mk3.metric("Profit Factor", f"{msum.profit_factor:.2f}")
        mk4.metric("Net P&L (₹)", format_inr(msum.total_pnl_inr))
        mk5.metric("Avg R-Multiple", f"{msum.avg_r_multiple:+.2f}R")
        mk6.metric("Max Drawdown", format_inr(-msum.max_drawdown_inr))

        eq_df = pd.DataFrame(msum.equity_curve)
        if not eq_df.empty:
            fig_eq = go.Figure(
                go.Scatter(
                    x=eq_df["date"], y=eq_df["cum_pnl_inr"], mode="lines+markers", fill="tozeroy",
                    line=dict(color="#15803d" if msum.total_pnl_inr >= 0 else "#dc2626", width=2.2),
                    fillcolor="rgba(22,163,74,0.12)" if msum.total_pnl_inr >= 0 else "rgba(220,38,38,0.12)",
                    name="Cumulative P&L (₹)",
                )
            )
            fig_eq.add_hline(y=0, line_dash="dot", line_color="#94a3b8")
            fig_eq.update_layout(title=f"Momentum Equity Curve (₹) — {msum.year_label}", height=320, margin=dict(l=8, r=12, t=36, b=16), template="plotly_white")
            st.plotly_chart(fig_eq, use_container_width=True, key="mom_bt_eq_plt")

        pc1, pc2 = st.columns(2)
        with pc1:
            st.markdown("#### 📅 Period Breakdown")
            st.dataframe(pd.DataFrame(msum.period_breakdown), use_container_width=True, hide_index=True, height=260)
        with pc2:
            st.markdown("#### 🏆 Stock Leaderboard")
            st.dataframe(pd.DataFrame(msum.stock_leaderboard), use_container_width=True, hide_index=True, height=260)

        log_df = pd.DataFrame([
            {
                "Symbol": t.symbol, "Date": t.trade_date, "Direction": _mom_signal_badge(t.direction),
                "Signal Time": t.signal_time, "Exit Time": t.exit_time,
                "Entry (₹)": t.entry_price, "SL (₹)": t.stop_loss, "Target (₹)": t.target_price,
                "Exit (₹)": t.exit_price, "Qty": t.qty, "Exit Reason": t.exit_reason,
                "P&L (₹)": t.pnl_inr, "R": f"{t.r_multiple:+.2f}R",
            }
            for t in msum.trades
        ])
        st.dataframe(log_df, use_container_width=True, hide_index=True, height=340)
        st.download_button(
            "⬇️ Download Momentum Backtest CSV",
            data=log_df.to_csv(index=False).encode("utf-8"),
            file_name=f"momentum_backtest_{range_str}_{mom_tf}.csv",
            mime="text/csv",
            key="mom_bt_csv_dl",
        )
