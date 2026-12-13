"""
9/21 EMA Crossover (Mechanical Intraday System + ADX > 20 Filter) Panel.

Implements:
- 5-minute candlestick 9 EMA (fast) & 21 EMA (slow) mechanical crossover rules
- Long: 9 EMA crosses above 21 EMA + candle closes above both EMAs
- Short: 9 EMA crosses below 21 EMA + candle closes below both EMAs
- Stop Loss: Most recent swing low (longs) / swing high (shorts)
- Target: 1.5x stop distance OR previous swing level — whichever comes first
- ADX(14) > 20 Trend Filter (skip choppy ADX < 20 days to avoid whipsaws)
- Side-by-side Trending vs Choppy Day Backtest comparison across calendar Years.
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
    _mom_chart_urls,
    _mom_signal_badge,
    _mom_style_signal,
)
from dashboard.views.stock_news_links import render_stock_news_hub
import strategies.equity.intraday_scanner as _intra_mod

if (
    not getattr(_intra_mod.IntradayScanner, "_SUPPORTS_EMA_CROSSOVER", False)
    or not hasattr(_intra_mod.IntradayScanner, "evaluate_ema_crossover_rules")
):
    _intra_mod = importlib.reload(_intra_mod)

IntradayBacktestSummary = _intra_mod.IntradayBacktestSummary
IntradayScanResult = _intra_mod.IntradayScanResult
IntradayScanner = _intra_mod.IntradayScanner
IntradaySignalType = _intra_mod.IntradaySignalType
load_intraday_nifty500_meta = _intra_mod.load_intraday_nifty500_meta

_EMA_PANEL_VERSION = 1


def _ema_badge(signal_side: str) -> str:
    if signal_side == "SKIP (CHOPPY)":
        return "⏭️ SKIP (ADX<20)"
    return _mom_signal_badge(signal_side)


def _ema_style(val: Any) -> str:
    s = str(val or "")
    if "SKIP" in s:
        return "background-color: #f1f5f9; color: #475569; font-weight: 700;"
    return _mom_style_signal(val)


def _unpack_meta(meta_val: Any, sym: str) -> tuple[str, str]:
    if isinstance(meta_val, (tuple, list)) and len(meta_val) >= 2:
        return str(meta_val[0]), str(meta_val[1])
    if isinstance(meta_val, dict):
        return str(meta_val.get("company_name", sym)), str(meta_val.get("sector", "Nifty 500"))
    return sym, "Nifty 500"


def _build_ema_diagram(is_trending: bool, adx_thresh: float = 20.0, rr_ratio: float = 1.5) -> go.Figure:
    """Build side-by-side illustrative 5m diagrams: Trending Day (ADX > 20) vs Choppy Whipsaw (ADX < 20)."""
    start_dt = datetime(2026, 12, 11, 9, 15)
    labels = [(start_dt + timedelta(minutes=5 * i)).strftime("%H:%M") for i in range(14)]

    if is_trending:
        closes = [1000, 999, 998, 999, 1002, 1005, 1008, 1011, 1014, 1017, 1019, 1021, 1023, 1025]
        opens =  [1001, 1000, 999, 998, 999, 1002, 1005, 1008, 1011, 1014, 1017, 1019, 1021, 1023]
        highs =  [c + 1.5 for c in closes]
        lows =   [min(o, c) - 1.5 for o, c in zip(opens, closes)]
        e9 =     [1001.5, 1000.6, 999.8, 999.5, 1000.3, 1001.9, 1003.9, 1006.2, 1008.7, 1011.4, 1013.9, 1016.3, 1018.5, 1020.6]
        e21 =    [1001.0, 1000.8, 1000.5, 1000.3, 1000.4, 1000.8, 1001.5, 1002.4, 1003.5, 1004.8, 1006.1, 1007.5, 1008.9, 1010.4]
        adx_v =  [16, 17, 19, 21, 23, 25, 27, 29, 30, 31, 32, 33, 33, 34]
        entry_i, entry_p = 5, closes[5]
        sw_low = min(lows[1:6])
        risk = max(1.0, entry_p - sw_low)
        tgt_p = round(entry_p + rr_ratio * risk, 1)
        title = f"Trending Day (ADX > {adx_thresh:.0f}): 9/21 EMA Cross + Close Above -> ~58% WR"
    else:
        closes = [1002, 999, 1003, 998, 1002, 999, 1003, 998, 1001, 999, 1002, 998, 1001, 999]
        opens =  [1000, 1002, 999, 1003, 998, 1002, 999, 1003, 998, 1001, 999, 1002, 998, 1001]
        highs =  [max(o, c) + 1.5 for o, c in zip(opens, closes)]
        lows =   [min(o, c) - 1.5 for o, c in zip(opens, closes)]
        e9 =     [1000.8, 1000.2, 1001.1, 1000.1, 1000.8, 1000.2, 1001.1, 1000.0, 1000.4, 999.9, 1000.6, 999.7, 1000.2, 999.8]
        e21 =    [1000.5, 1000.4, 1000.5, 1000.4, 1000.5, 1000.4, 1000.5, 1000.3, 1000.3, 1000.3, 1000.3, 1000.2, 1000.2, 1000.2]
        adx_v =  [15, 14, 14, 15, 13, 14, 15, 14, 13, 14, 15, 14, 13, 14]
        sw_low, tgt_p, entry_i, entry_p = None, None, None, None
        title = f"Choppy Day (ADX < {adx_thresh:.0f}): 5–6 Whipsaws -> SKIP (~42% WR)"

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05, row_heights=[0.68, 0.32])
    fig.add_trace(
        go.Candlestick(
            x=labels, open=opens, high=highs, low=lows, close=closes,
            increasing=dict(line=dict(color="#15803d"), fillcolor="#16a34a"),
            decreasing=dict(line=dict(color="#b91c1c"), fillcolor="#dc2626"),
            showlegend=False,
        ),
        row=1, col=1,
    )
    fig.add_trace(go.Scatter(x=labels, y=e9, mode="lines", line=dict(color="#2563eb", width=2), name="9 EMA"), row=1, col=1)
    fig.add_trace(go.Scatter(x=labels, y=e21, mode="lines", line=dict(color="#ea580c", width=2), name="21 EMA"), row=1, col=1)

    if is_trending and entry_i is not None and sw_low is not None and tgt_p is not None:
        fig.add_hline(y=sw_low, line_dash="dot", line_color="#ef4444", annotation_text=f"Swing Low SL", row=1, col=1)
        fig.add_hline(y=tgt_p, line_dash="dot", line_color="#16a34a", annotation_text=f"Target {rr_ratio:g}R", row=1, col=1)
        fig.add_annotation(
            x=labels[entry_i], y=entry_p, text="<b>9/21 BUY (ADX>20)</b>",
            showarrow=True, arrowhead=2, ay=-26, bgcolor="#15803d", font=dict(color="#fff", size=9.5), row=1, col=1,
        )
    else:
        for w_i in (2, 4, 6, 10):
            fig.add_annotation(
                x=labels[w_i], y=closes[w_i], text="Whipsaw", showarrow=True, arrowhead=2,
                ay=-18 if w_i % 4 == 2 else 18, bgcolor="#64748b", font=dict(color="#fff", size=8.5), row=1, col=1,
            )

    adx_col = "#16a34a" if is_trending else "#dc2626"
    fig.add_trace(go.Scatter(x=labels, y=adx_v, mode="lines+markers", line=dict(color=adx_col, width=2), marker=dict(size=4), name="ADX(14)"), row=2, col=1)
    fig.add_hline(y=adx_thresh, line_dash="dash", line_color="#475569", annotation_text=f"ADX {adx_thresh:.0f} Gate", row=2, col=1)
    fig.update_yaxes(range=[5, 45], row=2, col=1)
    fig.update_layout(
        title=dict(text=title, font=dict(size=12, color="#0f172a")),
        height=345, margin=dict(l=8, r=12, t=36, b=14), template="plotly_white",
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
    )
    return fig


def _build_live_ema_fig(chosen: dict[str, Any], height: int = 440, adx_thresh: float = 20.0) -> go.Figure:
    """Build interactive live 5m 9/21 EMA Crossover chart with Swing SL, Target & ADX(14) panel."""
    tdf = chosen["today_df"]
    e9 = chosen["ema9_series"]
    e21 = chosen["ema21_series"]
    adx_s = chosen["adx_series"]
    x_vals = tdf["timestamp"]

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=[0.70, 0.30])
    fig.add_trace(
        go.Candlestick(
            x=x_vals, open=tdf["open"], high=tdf["high"], low=tdf["low"], close=tdf["close"],
            increasing=dict(line=dict(color="#15803d"), fillcolor="#16a34a"),
            decreasing=dict(line=dict(color="#b91c1c"), fillcolor="#dc2626"),
            name="5m Price", showlegend=False,
        ),
        row=1, col=1,
    )
    fig.add_trace(go.Scatter(x=x_vals, y=e9, mode="lines", line=dict(color="#2563eb", width=2), name="9 EMA (Fast)"), row=1, col=1)
    fig.add_trace(go.Scatter(x=x_vals, y=e21, mode="lines", line=dict(color="#ea580c", width=2), name="21 EMA (Slow)"), row=1, col=1)

    fig.add_hline(y=chosen["stop"], line_dash="dot", line_color="#ef4444", annotation_text=f"Swing SL ₹{chosen['stop']:,.2f}", row=1, col=1)
    fig.add_hline(y=chosen["target"], line_dash="dot", line_color="#16a34a", annotation_text=f"{chosen['target_type']} ₹{chosen['target']:,.2f}", row=1, col=1)

    sig = chosen["signal_side"]
    s_idx = chosen.get("signal_bar_idx")
    if s_idx is not None and 0 <= s_idx < len(tdf):
        ann_x = x_vals.iloc[s_idx]
        ann_y = float(tdf["close"].iloc[s_idx])
        is_buy = chosen["cross_dir"] == "BUY"
        bg = "#15803d" if sig == "BUY" else ("#dc2626" if sig == "SELL" else "#64748b")
        lbl = f"9/21 {sig} {chosen.get('signal_time', '')} @ ₹{ann_y:,.2f}"
        fig.add_annotation(
            x=ann_x, y=ann_y, text=f"<b>{lbl}</b>",
            showarrow=True, arrowhead=2, ay=-26 if is_buy else 26,
            bgcolor=bg, font=dict(color="#fff", size=10), row=1, col=1,
        )

    adx_col = "#16a34a" if chosen["adx_trending"] else "#dc2626"
    fig.add_trace(go.Scatter(x=x_vals, y=adx_s, mode="lines", line=dict(color=adx_col, width=2), name="Stock ADX(14)"), row=2, col=1)
    fig.add_hline(y=adx_thresh, line_dash="dash", line_color="#475569", annotation_text=f"ADX {adx_thresh:.0f} Gate", row=2, col=1)
    fig.update_yaxes(title_text="ADX", range=[0, max(45, float(adx_s.max()) + 5 if not adx_s.empty else 45)], row=2, col=1)

    fig.update_layout(
        title=f"{chosen['symbol']} ({_ema_badge(sig)}) — 5m 9/21 EMA Crossover + ADX(14)={chosen['active_adx']:.1f}",
        height=height, margin=dict(l=8, r=12, t=38, b=16), template="plotly_white",
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
    )
    return fig


def _render_ema_lightweight_chart(chosen: dict[str, Any], height: int = 500) -> None:
    """Render interactive TradingView Lightweight Charts 5m canvas with 9 EMA & 21 EMA overlays."""
    tdf = chosen["today_df"].copy().reset_index(drop=True)
    e9 = chosen["ema9_series"].reset_index(drop=True)
    e21 = chosen["ema21_series"].reset_index(drop=True)

    candles, e9_pts, e21_pts, vol_pts = [], [], [], []
    for idx, row in tdf.iterrows():
        ts_val = pd.Timestamp(row["timestamp"])
        epoch_sec = int(ts_val.timestamp()) + 19800
        o, h, l, c = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
        v = float(row["volume"])
        candles.append({"time": epoch_sec, "open": round(o, 2), "high": round(h, 2), "low": round(l, 2), "close": round(c, 2)})
        e9_pts.append({"time": epoch_sec, "value": round(float(e9.iloc[idx]), 2)})
        e21_pts.append({"time": epoch_sec, "value": round(float(e21.iloc[idx]), 2)})
        vol_pts.append({"time": epoch_sec, "value": v, "color": "rgba(22,163,74,0.45)" if c >= o else "rgba(220,38,38,0.45)"})

    markers = []
    s_i = chosen.get("signal_bar_idx")
    if s_i is not None and 0 <= s_i < len(candles):
        is_buy = chosen["cross_dir"] == "BUY"
        markers.append({
            "time": candles[s_i]["time"],
            "position": "belowBar" if is_buy else "aboveBar",
            "color": "#15803d" if chosen["signal_side"] == "BUY" else ("#dc2626" if chosen["signal_side"] == "SELL" else "#64748b"),
            "shape": "arrowUp" if is_buy else "arrowDown",
            "text": f"9/21 {chosen['signal_side']} {chosen.get('signal_time', '')}",
        })

    cid = f"ema_lwc_{chosen['symbol'].replace('&', '_')}"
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
        cs.createPriceLine({{ price: {float(chosen['stop'])}, color: '#ef4444', lineWidth: 1, lineStyle: 2, title: 'Swing SL' }});
        cs.createPriceLine({{ price: {float(chosen['target'])}, color: '#16a34a', lineWidth: 1, lineStyle: 2, title: '{chosen["target_type"]}' }});
        const l9 = chart.addLineSeries({{ color: '#2563eb', lineWidth: 2, title: '9 EMA' }});
        l9.setData({json.dumps(e9_pts)});
        const l21 = chart.addLineSeries({{ color: '#ea580c', lineWidth: 2, title: '21 EMA' }});
        l21.setData({json.dumps(e21_pts)});
        const vol = chart.addHistogramSeries({{ priceFormat: {{ type: 'volume' }}, priceScaleId: '' }});
        vol.priceScale().applyOptions({{ scaleMargins: {{ top: 0.78, bottom: 0 }} }});
        vol.setData({json.dumps(vol_pts)});
        chart.timeScale().fitContent();
        new ResizeObserver(() => chart.applyOptions({{ width: el.clientWidth }})).observe(el);
      }})();
    </script>
    """
    components.html(html, height=height + 10)


def _push_ema_proposal(scanner: IntradayScanner, chosen: dict[str, Any]) -> None:
    """Queue a 9/21 EMA Crossover MIS proposal into Paper Engine Trade Approvals."""
    sym = chosen["symbol"]
    engine = get_paper_engine()
    if any(p.symbol == sym for p in engine.proposals):
        st.warning(f"A proposal for {sym} is already active in Trade Approvals.")
        return

    side = chosen["signal_side"]
    is_short = side.startswith("SELL") or side.endswith("(SHORT)") or chosen["cross_dir"] == "SELL"
    direction = TradeDirection.SELL if is_short else TradeDirection.BUY
    entry = float(chosen["entry"])
    stop = float(chosen["stop"])
    target = float(chosen["target"])
    risk_ps = max(0.5, abs(entry - stop))
    tdf = chosen["today_df"]

    cand = IntradayScanResult(
        symbol=sym,
        ltp=float(chosen["ltp"]),
        vwap=float(chosen["ema21"]),
        change_pct=0.0,
        rvol=1.5,
        orb_high=float(chosen["swing_high"]),
        orb_low=float(chosen["swing_low"]),
        day_high=round(float(tdf["high"].max()), 2) if not tdf.empty else entry,
        day_low=round(float(tdf["low"].min()), 2) if not tdf.empty else entry,
        signal_type=IntradaySignalType.ORB_BEARISH_BREAKOUT if is_short else IntradaySignalType.ORB_BULLISH_BREAKOUT,
        direction=direction,
        quality_score=82.0 if side in ("BUY", "SELL") else 60.0,
        suggested_entry=entry,
        suggested_stop=stop,
        suggested_target=target,
        risk_reward_ratio=float(chosen["rr_ratio"]),
        atr=round(max(0.5, risk_ps), 2),
        description=(
            f"9/21 EMA {side}: 9EMA=₹{chosen['ema9']:,.2f}, 21EMA=₹{chosen['ema21']:,.2f} | "
            f"ADX={chosen['active_adx']:.1f} | {chosen['target_type']}"
        ),
    )
    prop = scanner.generate_intraday_proposal(cand)
    engine.proposals.insert(0, prop)
    engine.system_status.pending_approvals = len(engine.proposals)
    st.success(f"Sent **{sym} ({direction.value})** 9/21 EMA proposal to **Trade Approvals**!")
    st.toast(f"{sym} added to Trade Approvals!", icon="⚡")


def _clear_ema_popup() -> None:
    st.session_state["ema_popup_symbol"] = None


@st.dialog("⚡ 9/21 EMA Crossover — Chart, ADX Regime & Trade Plan", width="large", on_dismiss=_clear_ema_popup)
def _show_ema_popup_dialog(chosen: dict[str, Any], scanner: IntradayScanner, adx_thresh: float) -> None:
    """Modal popup with interactive 5m 9/21 EMA chart, ADX check, news links & MIS sizing."""
    st.markdown("<style>div[role='dialog'] { max-width: 94vw !important; width: 94vw !important; }</style>", unsafe_allow_html=True)
    sym = chosen["symbol"]
    comp = chosen.get("company_name", sym)
    sector = chosen.get("sector", "Nifty 500")
    sig = chosen["signal_side"]
    sig_time = f"{chosen['signal_time']} IST" if chosen.get("signal_time") else f"Bar ({chosen.get('bar_time', '—')})"

    st.markdown(
        f"<div style='background:linear-gradient(90deg,#eef2ff 0%,#ecfeff 100%); border:1.5px solid #a5b4fc; border-radius:10px; padding:10px 14px; margin-bottom:10px;'>"
        f"<div style='display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;'>"
        f"<div><span style='font-size:1.25rem; font-weight:800; color:#0f172a;'>{comp}</span> "
        f"<span style='font-size:0.95rem; font-weight:700; color:#4338ca;'>{sym} · NSE</span></div>"
        f"<div><span style='background:#4338ca; color:#fff; padding:4px 10px; border-radius:999px; font-weight:700; font-size:0.82rem;'>"
        f"{_ema_badge(sig)} · {sig_time}</span></div></div>"
        f"<div style='margin-top:6px; font-size:0.86rem; color:#334155;'>"
        f"{sector} · LTP: <b>₹{chosen['ltp']:,.2f}</b> · 9 EMA: <b>₹{chosen['ema9']:,.2f}</b> · 21 EMA: <b>₹{chosen['ema21']:,.2f}</b> · "
        f"ADX(14): <b>{chosen['active_adx']:.1f} ({'TRENDING' if chosen['adx_trending'] else 'CHOPPY'})</b>"
        f"</div></div>",
        unsafe_allow_html=True,
    )

    if not chosen["adx_trending"]:
        st.error(f"⏭️ **Choppy Day Warning (ADX {chosen['active_adx']:.1f} ≤ {adx_thresh:.0f})**: Skip mechanical 9/21 crossovers to avoid whipsaw losses.")

    urls = _mom_chart_urls(sym)
    lk1, lk2, lk3, lk4 = st.columns(4)
    lk1.link_button("📈 TradingView", urls["tradingview"], use_container_width=True)
    lk2.link_button("📊 Yahoo Chart", urls["yahoo"], use_container_width=True)
    lk3.link_button("📋 Screener", urls["screener"], use_container_width=True)
    lk4.link_button("🏛️ NSE Quote", urls["nse"], use_container_width=True)

    tab_pl, tab_tv = st.tabs(["📊 5m 9/21 EMA + ADX Chart", "📈 Original Chart (Interactive)"])
    with tab_pl:
        st.plotly_chart(_build_live_ema_fig(chosen, height=460, adx_thresh=adx_thresh), use_container_width=True, key=f"ema_pop_pl_{sym}")
    with tab_tv:
        _render_ema_lightweight_chart(chosen, height=480)

    risk_ps = max(0.5, abs(chosen["entry"] - chosen["stop"]))
    qty = max(1, math.floor(scanner.max_risk_per_trade / risk_ps))
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Entry", f"₹{chosen['entry']:,.2f}")
    k2.metric("Swing SL", f"₹{chosen['stop']:,.2f}")
    k3.metric(chosen["target_type"], f"₹{chosen['target']:,.2f}")
    k4.metric("MIS Qty (₹2.5K)", f"{qty} shares")
    k5.metric("R:R Ratio", f"1:{chosen['rr_ratio']:.1f}")

    render_stock_news_hub(sym, company_name=comp, key_prefix=f"ema_dlg_{sym}", expanded=True)


def _evaluate_ema_universe(
    raw_bundle: dict[str, Any],
    adx_threshold: float,
    use_nifty_adx: bool,
    rr_ratio: float,
    swing_lookback: int,
) -> dict[str, Any]:
    """Evaluate all Nifty 500 5m sessions under 9/21 EMA Crossover + ADX(14) > 20 rules."""
    nifty500_meta = raw_bundle["nifty500_meta"]
    nifty500_syms = raw_bundle["nifty500_syms"]
    stock_frames = raw_bundle["stock_frames"]
    nifty_df = raw_bundle.get("nifty_df") if use_nifty_adx else None
    scanner = IntradayScanner(orb_minutes=15, rvol_threshold=1.5, max_risk_per_trade=2500.0)

    nifty_adx = float(raw_bundle.get("nifty_adx") or 0.0)
    if nifty_adx <= 0 and raw_bundle.get("nifty_df") is not None:
        _, _, nifty_adx = scanner._build_nifty_adx_map(raw_bundle.get("nifty_df"), period=14)

    evals: list[dict[str, Any]] = []
    for sym in nifty500_syms:
        if sym == "^NSEI":
            continue
        df, has_live = stock_frames[sym]
        ev = scanner.evaluate_ema_crossover_rules(
            symbol=sym,
            df=df,
            nifty_df=nifty_df,
            adx_threshold=adx_threshold,
            rr_ratio=rr_ratio,
            swing_lookback=swing_lookback,
        )
        if ev is not None:
            comp_name, sector = _unpack_meta(nifty500_meta.get(sym), sym)
            ev["company_name"] = comp_name
            ev["sector"] = sector
            ev["is_live_bar"] = has_live
            evals.append(ev)

    priority_ord = {"BUY": 0, "SELL": 1, "WATCH (LONG)": 2, "WATCH (SHORT)": 3, "SKIP (CHOPPY)": 4}
    evals.sort(key=lambda r: (priority_ord.get(r["signal_side"], 5), -int(r["checks"]["ema_cross"]), -r["stock_adx"]))

    last_bar_date = evals[0].get("bar_date", "") if evals else ""
    last_bar_time = evals[0].get("bar_time", "—") if evals else "—"
    return {
        "evals": evals,
        "by_sym": {r["symbol"]: r for r in evals},
        "nifty_adx": round(nifty_adx, 1),
        "is_live": raw_bundle["is_live"],
        "universe_count": raw_bundle["total_universe"],
        "last_bar_date": last_bar_date,
        "last_bar_time": last_bar_time,
        "refreshed_at": raw_bundle["refreshed_at"],
    }


def render_ema_crossover_section(
    raw_bundle_loader: Callable[[], dict[str, Any]],
    raw_bundle_clearer: Callable[[], None],
    bt_bars_loader: Callable[[tuple[str, ...], str, str], tuple[dict[str, pd.DataFrame], bool]],
    bt_year_configs: dict[str, tuple[int | None, str, str, str, bool]],
) -> None:
    """Render Strategy 5: 9/21 EMA Crossover Mechanical System + ADX Filter + Trending vs Choppy Backtest."""
    st.markdown(
        "<div style='background:linear-gradient(135deg,#eef2ff 0%,#ecfeff 100%); border:1.5px solid #818cf8; border-radius:12px; padding:14px 18px; margin-bottom:12px;'>"
        "<div style='display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;'>"
        "<span style='font-size:1.18rem; font-weight:800; color:#3730a3;'>⚡ Strategy 5: 9/21 EMA Crossover — The Simplest Mechanical System</span>"
        "<span style='background:#4338ca; color:#fff; padding:3px 10px; border-radius:999px; font-size:0.78rem; font-weight:700;'>"
        "5m Candles · 9/21 EMA · ADX &gt; 20 Trend Filter · Swing SL &amp; 1.5:1 R:R</span></div>"
        "<div style='margin-top:8px; font-size:0.91rem; color:#1e293b;'>"
        "If VWAP feels discretionary, the <b>9/21 EMA crossover</b> is purely mechanical: "
        "(1) go <b>long</b> when the <b>9 EMA crosses above 21 EMA</b> and candle closes above both; "
        "(2) go <b>short</b> when the <b>9 EMA crosses below 21 EMA</b> and candle closes below both. "
        "The edge comes from skipping choppy days (<b>ADX &lt; 20</b>) where whipsaws destroy accounts."
        "</div></div>",
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        p1, p2, p3, p4 = st.columns([1.0, 1.1, 1.0, 1.0])
        with p1:
            adx_thresh = st.slider("ADX Trend Gate (Skip ≤)", min_value=15.0, max_value=30.0, value=20.0, step=1.0, key="ema_adx_thresh")
        with p2:
            adx_mode = st.radio("ADX Source", ["NIFTY 50 ADX (Index Gate)", "Per-Stock ADX"], index=0, horizontal=True, key="ema_adx_src")
            use_nifty_adx = adx_mode.startswith("NIFTY")
        with p3:
            rr_target = st.slider("Target R:R (or Swing Level)", min_value=1.0, max_value=2.5, value=1.5, step=0.25, key="ema_rr_tgt")
        with p4:
            swing_lb = st.slider("Swing Lookback (Bars)", min_value=4, max_value=12, value=6, step=1, key="ema_sw_lb")

    scanner = IntradayScanner(orb_minutes=15, rvol_threshold=1.5, max_risk_per_trade=2500.0)
    tab_live, tab_bt = st.tabs(["🔍 Live Nifty 500 9/21 EMA & ADX Gate", "⏮️ 9/21 EMA Backtest (Trending ADX>20 vs Choppy)"])

    with tab_live:
        if "ema_bundle" not in st.session_state:
            with st.spinner("Computing 9/21 EMA crossovers & NIFTY ADX(14) across Nifty 500..."):
                raw_b = raw_bundle_loader()
                st.session_state["ema_bundle"] = _evaluate_ema_universe(raw_b, adx_thresh, use_nifty_adx, rr_target, swing_lb)
        bundle = st.session_state["ema_bundle"]
        nifty_adx_val = float(bundle.get("nifty_adx", 0.0))
        nifty_trending = nifty_adx_val > adx_thresh

        if nifty_trending:
            st.success(
                f"🟢 **STEP 1 ADX CHECK — NIFTY 50 ADX(14) = {nifty_adx_val:.1f} (> {adx_thresh:.0f})**: "
                f"**TRENDING SESSION** — Mechanical 9/21 EMA Crossovers are **ACTIVE** (~58% historical WR setup)."
            )
        else:
            st.error(
                f"🔴 **STEP 1 ADX CHECK — NIFTY 50 ADX(14) = {nifty_adx_val:.1f} (≤ {adx_thresh:.0f})**: "
                f"**CHOPPY / RANGE-BOUND SESSION** — Avoid forcing 9/21 EMA crossovers to prevent 5–6 whipsaw losses (~42% WR)."
            )

        st.markdown("### 1. Mechanical 9/21 EMA Crossover Rules")
        rc1, rc2 = st.columns([1.35, 1.0])
        with rc1:
            rules_df = pd.DataFrame([
                {"Parameter": "Chart & EMAs", "Rule": "5-minute candlestick · 9 EMA (fast) & 21 EMA (slow)"},
                {"Parameter": "Long Entry", "Rule": "9 EMA crosses above 21 EMA + candle closes above both EMAs"},
                {"Parameter": "Short Entry", "Rule": "9 EMA crosses below 21 EMA + candle closes below both EMAs"},
                {"Parameter": "Stop Loss", "Rule": "Below most recent swing low (longs) / above swing high (shorts)"},
                {"Parameter": "Target", "Rule": f"{rr_target:g}× stop distance OR previous swing level — whichever comes first"},
                {"Parameter": "CRITICAL Filter", "Rule": f"Only trade when Nifty/Stock ADX > {adx_thresh:.0f}. Skip ADX < {adx_thresh:.0f} (choppy day)"},
            ])
            st.dataframe(rules_df, use_container_width=True, hide_index=True)
        with rc2:
            st.markdown(
                "<div style='background:#eef2ff; border:1.5px solid #a5b4fc; border-radius:10px; padding:14px; height:100%;'>"
                "<div style='font-weight:800; color:#3730a3; font-size:0.98rem;'>📊 Backtest Reality (Why ADX First Matters)</div>"
                "<div style='margin-top:8px; font-size:0.86rem; color:#1e293b;'>"
                "• <b>Trending Days (ADX &gt; 20):</b> ~<b>58% win rate</b> at <b>1.5:1 R:R</b> with 1–2 clean entries capturing the bulk move.<br><br>"
                "• <b>Choppy Days (ADX &lt; 20):</b> Drops to ~<b>42% win rate</b> with 5–6 whipsaw losses of 0.5%–1.0% each.<br><br>"
                "<span style='color:#4338ca; font-weight:700;'>Rule: Always run ADX first, then decide whether to trade.</span>"
                "</div></div>",
                unsafe_allow_html=True,
            )

        d1, d2 = st.columns(2)
        with d1:
            st.plotly_chart(_build_ema_diagram(is_trending=True, adx_thresh=adx_thresh, rr_ratio=rr_target), use_container_width=True, key="ema_diag_trend")
        with d2:
            st.plotly_chart(_build_ema_diagram(is_trending=False, adx_thresh=adx_thresh, rr_ratio=rr_target), use_container_width=True, key="ema_diag_chop")

        st.markdown("---")
        st.markdown(f"### 2. Live Nifty 500 5m 9/21 EMA Scanner (`ADX > {adx_thresh:.0f}` Gate)")

        hc1, hc2, hc3 = st.columns([2.4, 1.0, 1.0])
        with hc1:
            mode_dot = "🟢 Live NSE Intraday Data" if bundle["is_live"] else "🟡 Simulated Fallback Bars"
            st.caption(f"{mode_dot} • Last Bar: **{bundle['last_bar_date']} {bundle['last_bar_time']} IST** • Refreshed: **{bundle['refreshed_at']}**")
        with hc2:
            if st.button("⚙️ Apply ADX / R:R Filters", key="ema_apply_btn", use_container_width=True):
                raw_b = raw_bundle_loader()
                st.session_state["ema_bundle"] = _evaluate_ema_universe(raw_b, adx_thresh, use_nifty_adx, rr_target, swing_lb)
                st.rerun()
        with hc3:
            if st.button("🔄 Refresh EMA Scan", key="ema_refresh_btn", use_container_width=True):
                raw_bundle_clearer()
                raw_b = raw_bundle_loader()
                st.session_state["ema_bundle"] = _evaluate_ema_universe(raw_b, adx_thresh, use_nifty_adx, rr_target, swing_lb)
                st.rerun()

        evals = bundle["evals"]
        by_sym = bundle["by_sym"]
        buy_sigs = [e for e in evals if e["signal_side"] == "BUY"]
        sell_sigs = [e for e in evals if e["signal_side"] == "SELL"]
        skipped_sigs = [e for e in evals if e["signal_side"] == "SKIP (CHOPPY)"]
        cross_count = sum(1 for e in evals if e["checks"]["ema_cross"])

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Nifty 500 Scanned", f"{len(evals)}/{bundle['universe_count']}")
        k2.metric("NIFTY 50 ADX(14)", f"{nifty_adx_val:.1f}", delta="TRENDING" if nifty_trending else "CHOPPY")
        k3.metric("🟢 9/21 BUY", len(buy_sigs))
        k4.metric("🔴 9/21 SELL", len(sell_sigs))
        k5.metric("⏭️ Choppy/Crossed", f"{len(skipped_sigs)} ({cross_count} crosses)")

        fc1, fc2, fc3 = st.columns([1.2, 1.2, 1.5])
        with fc1:
            sig_filter = st.selectbox(
                "Signal Filter",
                ["All Nifty 500", "Confirmed BUY / SELL (ADX > Gate)", "BUY Signals Only", "SELL Signals Only", "Today Crossovers (All ADX)", "Skipped (Choppy ADX)"],
                index=0,
                key="ema_sig_filter",
            )
        with fc2:
            sectors = ["All Sectors"] + sorted({e["sector"] for e in evals if e.get("sector")})
            sec_filter = st.selectbox("Sector", sectors, key="ema_sec_filter")
        with fc3:
            search_q = st.text_input("Search Symbol or Company", placeholder="e.g. RELIANCE, INFY, SBIN...", key="ema_search_q").strip().upper()

        filtered = []
        for e in evals:
            if sig_filter == "Confirmed BUY / SELL (ADX > Gate)" and e["signal_side"] not in ("BUY", "SELL"):
                continue
            elif sig_filter == "BUY Signals Only" and e["signal_side"] != "BUY":
                continue
            elif sig_filter == "SELL Signals Only" and e["signal_side"] != "SELL":
                continue
            elif sig_filter == "Today Crossovers (All ADX)" and not e["checks"]["ema_cross"]:
                continue
            elif sig_filter == "Skipped (Choppy ADX)" and e["signal_side"] != "SKIP (CHOPPY)":
                continue
            if sec_filter != "All Sectors" and e.get("sector") != sec_filter:
                continue
            if search_q and search_q not in e["symbol"] and search_q not in e.get("company_name", "").upper():
                continue
            filtered.append(e)

        st.caption(f"Showing **{len(filtered)}** of **{len(evals)}** Nifty 500 stocks")
        if filtered:
            rows_tbl = [
                {
                    "Symbol": ev["symbol"],
                    "Company": ev["company_name"],
                    "Sector": ev["sector"],
                    "Signal": _ema_badge(ev["signal_side"]),
                    "Time (IST)": f"{ev['signal_time']} IST" if ev.get("signal_time") else f"Bar ({ev.get('bar_time', '—')})",
                    "LTP (₹)": ev["ltp"],
                    "9 EMA (₹)": ev["ema9"],
                    "21 EMA (₹)": ev["ema21"],
                    "ADX(14)": ev["active_adx"],
                    "Trend > Gate": "✅" if ev["adx_trending"] else "⏭️ Chop",
                    "Cross + Close": "✅" if (ev["checks"]["ema_cross"] and ev["checks"]["close_beyond_both"]) else "⬜",
                    "Swing SL (₹)": ev["stop"],
                    "Target (₹)": ev["target"],
                    "Target Rule": ev["target_type"],
                }
                for ev in filtered
            ]
            styled = pd.DataFrame(rows_tbl).style.map(_ema_style, subset=["Signal"])
            table_ev = st.dataframe(
                styled,
                use_container_width=True,
                hide_index=True,
                height=420,
                on_select="rerun",
                selection_mode="single-row",
                key="ema_scanner_grid",
            )
            sel_rows = table_ev.selection.get("rows", []) if table_ev else []
            if sel_rows and 0 <= sel_rows[0] < len(filtered):
                clicked_sym = filtered[sel_rows[0]]["symbol"]
                if st.session_state.get("_ema_last_row") != clicked_sym:
                    st.session_state["_ema_last_row"] = clicked_sym
                    st.session_state["ema_selected_symbol"] = clicked_sym
                    st.session_state["ema_popup_symbol"] = clicked_sym

        all_syms = [e["symbol"] for e in (filtered if filtered else evals)]
        if all_syms:
            st.markdown("---")
            st.markdown("### 3. Inspect 5m 9/21 EMA Chart, Swing Levels & News")
            if st.session_state.get("ema_selected_symbol") not in by_sym:
                st.session_state["ema_selected_symbol"] = all_syms[0]

            ic1, ic2, ic3 = st.columns([1.8, 1.1, 1.1])
            with ic1:
                chosen_sym = st.selectbox(
                    "Select Nifty 500 Stock",
                    all_syms,
                    index=all_syms.index(st.session_state["ema_selected_symbol"]) if st.session_state["ema_selected_symbol"] in all_syms else 0,
                    format_func=lambda s: f"{s} ({_ema_badge(by_sym[s]['signal_side'])} · ADX {by_sym[s]['active_adx']:.1f})",
                    key="ema_inspect_picker",
                )
                st.session_state["ema_selected_symbol"] = chosen_sym
            chosen = by_sym[chosen_sym]
            with ic2:
                st.write("")
                if st.button("🖥️ View Full Chart & ADX Popup", key="ema_open_pop_btn", type="primary", use_container_width=True):
                    st.session_state["ema_popup_symbol"] = chosen_sym
            with ic3:
                st.write("")
                if st.button("🚀 Send to Trade Approvals", key=f"ema_send_prop_{chosen_sym}", use_container_width=True):
                    _push_ema_proposal(scanner, chosen)

            st.plotly_chart(_build_live_ema_fig(chosen, height=440, adx_thresh=adx_thresh), use_container_width=True, key=f"ema_inline_plt_{chosen_sym}")
            render_stock_news_hub(chosen_sym, company_name=chosen.get("company_name", chosen_sym), key_prefix=f"ema_inline_{chosen_sym}", expanded=True)

        popup_sym = st.session_state.get("ema_popup_symbol")
        if popup_sym and popup_sym in by_sym:
            _show_ema_popup_dialog(by_sym[popup_sym], scanner, adx_thresh=adx_thresh)

    with tab_bt:
        st.markdown(f"### ⏮️ 9/21 EMA Backtest Reality (`ADX > {adx_thresh:.0f}` Trending vs `ADX ≤ {adx_thresh:.0f}` Choppy)")
        st.caption("Compare Trending days vs Choppy days on real historical data across your selected Year & Universe.")

        meta_map = load_intraday_nifty500_meta()
        b1, b2, b3, b4, b5 = st.columns([1.4, 1.3, 1.3, 0.9, 0.9])
        with b1:
            yr_opt = st.selectbox("Select Year / Period", list(bt_year_configs.keys()), index=0, key="ema_bt_year")
        with b2:
            un_opt = st.selectbox(
                "Stock Universe",
                ["Top 25 Nifty 500 Leaders", "Top 50 Nifty 500", "Top 100 Nifty 500", "Top 250 Nifty 500", "All 500 Nifty Stocks"],
                index=0,
                key="ema_bt_univ",
            )
        with b3:
            regime_opt = st.selectbox(
                "ADX Filter Regime",
                ["Compare Trending vs Choppy (Prove ADX Edge)", "Trending Only (ADX > Gate)", "All Days (No ADX Filter)", "Choppy Only (ADX ≤ Gate)"],
                index=0,
                key="ema_bt_regime",
            )
        with b4:
            dir_opt = st.selectbox("Direction", ["BOTH", "BUY", "SELL"], index=0, key="ema_bt_dir")
        with b5:
            risk_inr = float(st.number_input("Risk / Trade (₹)", min_value=500, max_value=50000, value=2500, step=500, key="ema_bt_risk"))

        yr_val, range_str, interval_str, res_desc, by_year = bt_year_configs[yr_opt]
        top_n = 25 if "25 " in un_opt else (50 if "50 " in un_opt else (100 if "100 " in un_opt else (250 if "250 " in un_opt else 501)))
        bt_syms = list(meta_map.keys())[:top_n]

        run_clicked = st.button("🚀 Run 9/21 EMA Backtest", key="ema_bt_run", type="primary")
        if run_clicked:
            with st.spinner(f"Backtesting 9/21 EMA Crossover across {len(bt_syms)} stocks for {yr_opt}..."):
                bars_hist, _ = bt_bars_loader(tuple(bt_syms), range_str, interval_str)
                nifty_hist = bars_hist.get("NIFTY 50") if use_nifty_adx else None

                def _run_regime(reg_code: str) -> list[Any]:
                    tr_all = []
                    for sym in bt_syms:
                        sdf = bars_hist.get(sym)
                        if sdf is None or sdf.empty:
                            continue
                        tr_all.extend(
                            scanner.backtest_symbol_ema_crossover(
                                symbol=sym,
                                df=sdf,
                                nifty_df=nifty_hist,
                                year=yr_val,
                                adx_threshold=adx_thresh,
                                adx_regime=reg_code,
                                rr_ratio=rr_target,
                                swing_lookback=swing_lb,
                                risk_per_trade=risk_inr,
                                direction_filter=dir_opt,
                            )
                        )
                    return tr_all

                if regime_opt.startswith("Compare"):
                    t_trades = _run_regime("TRENDING_ONLY")
                    c_trades = _run_regime("CHOPPY_ONLY")
                    t_sum = scanner.aggregate_backtest(t_trades, yr_opt, res_desc, f"ADX > {adx_thresh:.0f}", f"{un_opt} ({len(bt_syms)})", len(bt_syms), by_year)
                    c_sum = scanner.aggregate_backtest(c_trades, yr_opt, res_desc, f"ADX ≤ {adx_thresh:.0f}", f"{un_opt} ({len(bt_syms)})", len(bt_syms), by_year)
                    st.session_state["ema_bt_compare"] = (t_sum, c_sum)
                    st.session_state["ema_bt_summary"] = t_sum
                else:
                    code = "TRENDING_ONLY" if regime_opt.startswith("Trending") else ("CHOPPY_ONLY" if regime_opt.startswith("Choppy") else "ALL_DAYS")
                    st.session_state.pop("ema_bt_compare", None)
                    tr = _run_regime(code)
                    st.session_state["ema_bt_summary"] = scanner.aggregate_backtest(tr, yr_opt, res_desc, regime_opt, f"{un_opt} ({len(bt_syms)})", len(bt_syms), by_year)

        cmp_pair = st.session_state.get("ema_bt_compare")
        if cmp_pair is not None:
            t_sum, c_sum = cmp_pair
            st.markdown("#### ⚖️ Trending (`ADX > Gate`) vs Choppy (`ADX ≤ Gate`) Side-by-Side Comparison")
            cmp_df = pd.DataFrame([
                {
                    "Regime": f"🟢 Trending Days (ADX > {adx_thresh:.0f})",
                    "Trades": t_sum.total_trades,
                    "Win Rate %": f"{t_sum.win_rate_pct:.1f}%",
                    "Profit Factor": f"{t_sum.profit_factor:.2f}",
                    "Net P&L (₹)": format_inr(t_sum.total_pnl_inr),
                    "Avg R": f"{t_sum.avg_r_multiple:+.2f}R",
                },
                {
                    "Regime": f"🔴 Choppy Days (ADX ≤ {adx_thresh:.0f}) [SKIPPED]",
                    "Trades": c_sum.total_trades,
                    "Win Rate %": f"{c_sum.win_rate_pct:.1f}%",
                    "Profit Factor": f"{c_sum.profit_factor:.2f}",
                    "Net P&L (₹)": format_inr(c_sum.total_pnl_inr),
                    "Avg R": f"{c_sum.avg_r_multiple:+.2f}R",
                },
            ])
            st.dataframe(cmp_df, use_container_width=True, hide_index=True)

        esum: IntradayBacktestSummary | None = st.session_state.get("ema_bt_summary")
        if esum is None:
            st.info("👆 Select your **Year**, **ADX Regime**, and click **🚀 Run 9/21 EMA Backtest** to inspect results.")
            return

        if esum.total_trades == 0:
            st.warning("No matching 9/21 EMA trades triggered for that filter. Try lowering the ADX threshold (e.g. 18) or switching Regime.")
            return

        ek1, ek2, ek3, ek4, ek5, ek6 = st.columns(6)
        ek1.metric("Total Trades", esum.total_trades, delta=f"BUY {esum.buy_trades} | SELL {esum.sell_trades}")
        ek2.metric("Win Rate", f"{esum.win_rate_pct:.1f}%", delta=f"BUY {esum.buy_win_rate_pct:.0f}% / SELL {esum.sell_win_rate_pct:.0f}%")
        ek3.metric("Profit Factor", f"{esum.profit_factor:.2f}")
        ek4.metric("Net P&L (₹)", format_inr(esum.total_pnl_inr))
        ek5.metric("Avg R-Multiple", f"{esum.avg_r_multiple:+.2f}R")
        ek6.metric("Max Drawdown", format_inr(-esum.max_drawdown_inr))

        eq_df = pd.DataFrame(esum.equity_curve)
        if not eq_df.empty:
            fig_eq = go.Figure(
                go.Scatter(
                    x=eq_df["date"], y=eq_df["cum_pnl_inr"], mode="lines+markers", fill="tozeroy",
                    line=dict(color="#4338ca" if esum.total_pnl_inr >= 0 else "#dc2626", width=2.2),
                    fillcolor="rgba(67,56,202,0.12)" if esum.total_pnl_inr >= 0 else "rgba(220,38,38,0.12)",
                    name="Cumulative P&L (₹)",
                )
            )
            fig_eq.add_hline(y=0, line_dash="dot", line_color="#94a3b8")
            fig_eq.update_layout(title=f"9/21 EMA Mechanical Equity Curve (₹) — {esum.year_label}", height=320, margin=dict(l=8, r=12, t=36, b=16), template="plotly_white")
            st.plotly_chart(fig_eq, use_container_width=True, key="ema_bt_eq_plt")

        pc1, pc2 = st.columns(2)
        with pc1:
            st.markdown("#### 📅 Period Breakdown")
            st.dataframe(pd.DataFrame(esum.period_breakdown), use_container_width=True, hide_index=True, height=260)
        with pc2:
            st.markdown("#### 🏆 Stock Leaderboard")
            st.dataframe(pd.DataFrame(esum.stock_leaderboard), use_container_width=True, hide_index=True, height=260)

        log_df = pd.DataFrame([
            {
                "Symbol": t.symbol, "Date": t.trade_date, "Direction": _mom_signal_badge(t.direction),
                "Signal Time": t.signal_time, "Exit Time": t.exit_time,
                "Entry (₹)": t.entry_price, "SL (₹)": t.stop_loss, "Target (₹)": t.target_price,
                "Exit (₹)": t.exit_price, "Qty": t.qty, "Exit Reason": t.exit_reason,
                "P&L (₹)": t.pnl_inr, "R": f"{t.r_multiple:+.2f}R",
            }
            for t in esum.trades
        ])
        st.dataframe(log_df, use_container_width=True, hide_index=True, height=340)
        st.download_button(
            "⬇️ Download 9/21 EMA Backtest CSV",
            data=log_df.to_csv(index=False).encode("utf-8"),
            file_name=f"ema_9_21_backtest_{range_str}.csv",
            mime="text/csv",
            key="ema_bt_csv_dl",
        )
