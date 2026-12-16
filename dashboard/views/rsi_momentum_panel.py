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
from datetime import datetime
from typing import Any, Callable

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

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

_RSI_SWING_PANEL_VERSION = 1


def _style_rsi_signal(val: Any) -> str:
    s = str(val or "")
    if "COMBINED" in s or "BUY WATCH (CONFIRMED)" in s or "BUY TRIGGER" in s:
        return "background-color: #dcfce7; color: #166534; font-weight: 700;"
    if "BUY WATCH" in s or "PULLBACK" in s or "RSI MOMENTUM" in s:
        return "background-color: #fef9c3; color: #854d0e; font-weight: 700;"
    if "REJECT" in s or "AVOID" in s:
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
    """Build interactive daily chart showing Price, 20 EMA, 50 EMA, Entry Trigger, SL, 2R & RSI(14) > 50 cross."""
    sub = chosen["df"].tail(lookback).copy()
    x_vals = pd.to_datetime(sub["timestamp"])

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

    lbl = chosen.get("signal_label") or chosen.get("combined_status", "")
    fig.update_layout(
        title=f"{chosen['symbol']} ({lbl}) — Daily RSI(14)={chosen['rsi14']:.1f} (Prev {chosen['rsi_prev']:.1f}) + 20/50 EMA",
        height=height, margin=dict(l=8, r=12, t=38, b=16), template="plotly_white",
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
    )
    return fig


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
            st.dataframe(rep_df.style.map(_style_rsi_signal, subset=["Signal"]), use_container_width=True, hide_index=True, height=400)
            st.download_button(
                "⬇️ Download RSI Scanner Report (Excel CSV)",
                data=rep_df.to_csv(index=False).encode("utf-8"),
                file_name=f"rsi_momentum_scanner_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv",
                key="rm_csv_dl",
            )

        pool = [e["symbol"] for e in (filtered if filtered else evals)]
        if pool:
            st.markdown("---")
            sel_sym = st.selectbox("Inspect Stock Daily RSI + 20/50 EMA Chart & News:", pool, key="rm_pick_sym")
            ch = by_sym[sel_sym]
            c_left, c_right = st.columns([2.2, 1.0])
            with c_left:
                st.plotly_chart(_build_live_rsi_fig(ch), use_container_width=True, key=f"rm_plt_{sel_sym}")
            with c_right:
                st.markdown(f"#### **{sel_sym}** — {ch['signal_label']}")
                st.caption(f"RSI: `{ch['rsi_prev']:.1f} → {ch['rsi14']:.1f}` ({ch['rsi_band']})")
                st.metric("Buy Trigger (Above High)", f"₹{ch['entry']:,.2f}")
                st.metric("Swing Low SL", f"₹{ch['stop_loss']:,.2f}")
                st.metric("2R Target", f"₹{ch['target_2r']:,.2f}")
                st.info(f"Qty: **{ch['qty']} CNC** · Planned Loss: **{format_inr(ch['planned_loss'], decimals=0)}**")
                if st.button("🚀 Send CNC BUY WATCH to Approvals", key=f"rm_prop_{sel_sym}", type="primary", use_container_width=True):
                    proposal_pusher(ch)
            render_stock_news_hub(sel_sym, company_name=ch.get("company", sel_sym), key_prefix=f"rm_news_{sel_sym}", expanded=True)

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
    """Render Strategy 3: Combined Scanner showing RSI Momentum, 20 EMA Pullback & Both Together."""
    st.markdown(
        "<div style='background:linear-gradient(135deg,#fff7ed 0%,#dcfce7 100%); border:1.5px solid #fb923c; border-radius:12px; padding:14px 18px; margin-bottom:12px;'>"
        "<div style='display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;'>"
        "<span style='font-size:1.15rem; font-weight:800; color:#9a3412;'>🔥 Combined Swing Scanner — 20 EMA Pullback + RSI > 50 Crossover</span>"
        "<span style='background:#ea580c; color:#fff; padding:3px 10px; border-radius:999px; font-size:0.78rem; font-weight:700;'>"
        "3 Independent Signals · High-Confluence Setups</span></div>"
        "<div style='margin-top:8px; font-size:0.90rem; color:#1e293b;'>"
        "Tracks all three signals side by side across Nifty 500 daily charts: "
        "(1) <b>20 EMA Pullback</b>, (2) <b>RSI &gt; 50 Momentum</b>, and (3) <b>🔥 Combined Signal</b> when a stock pulls back to its 20 EMA AND RSI recovers above 50 together."
        "</div></div>",
        unsafe_allow_html=True,
    )

    tab_scan, tab_bt = st.tabs(["🔥 Live 3-Signal Nifty 500 Scanner", "⏮️ Combined Signal Backtest (2021–2026)"])

    with tab_scan:
        if "comb_eval_bundle" not in st.session_state:
            with st.spinner("Scanning Nifty 500 for Combined 20 EMA Pullback + RSI > 50 Signals..."):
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
                evals.sort(key=lambda r: (r["is_combined"], r["has_pb"], r["has_rsi"], r["score"]), reverse=True)
                st.session_state["comb_eval_bundle"] = {"evals": evals, "by_sym": {e["symbol"]: e for e in evals}, "total": raw_b["total_universe"]}
        cb = st.session_state["comb_eval_bundle"]
        evals = cb["evals"]
        by_sym = cb["by_sym"]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Nifty 500 Scanned", f"{len(evals)}/{cb['total']}")
        k2.metric("🔥 Combined Signals (Both)", sum(1 for e in evals if e["is_combined"]))
        k3.metric("🌊 20 EMA Pullback", sum(1 for e in evals if e["has_pb"]))
        k4.metric("📈 RSI > 50 Momentum", sum(1 for e in evals if e["has_rsi"]))

        sig_opt = st.selectbox("Filter Signal Group", ["All Nifty 500", "🔥 Combined Only (Both)", "Any Active Signal (Pullback or RSI)", "🌊 20 EMA Pullback Only", "📈 RSI Momentum Only"], key="comb_flt")
        flt = [
            e for e in evals
            if (sig_opt != "🔥 Combined Only (Both)" or e["is_combined"])
            and (sig_opt != "Any Active Signal (Pullback or RSI)" or (e["has_pb"] or e["has_rsi"]))
            and (sig_opt != "🌊 20 EMA Pullback Only" or e["has_pb"])
            and (sig_opt != "📈 RSI Momentum Only" or e["has_rsi"])
        ]

        if flt:
            cdf = pd.DataFrame([
                {
                    "Symbol": e["symbol"], "Company": e["company"], "Combined View": e["combined_status"],
                    "20 EMA Pullback": e["sig_ema20_pullback"], "RSI Momentum": e["sig_rsi_momentum"],
                    "Close (₹)": e["ltp"], "20 EMA": e["ema20"], "50 EMA": e["ema50"],
                    "Prev RSI": e["rsi_prev"], "Curr RSI": e["rsi14"], "Vol (vs 20D)": f"{e['vol_ratio']:.2f}×",
                    "Entry (₹)": e["entry"], "SL (₹)": e["stop_loss"], "2R Target (₹)": e["target_2r"], "Score": e["score"],
                }
                for e in flt
            ])
            st.dataframe(cdf.style.map(_style_rsi_signal, subset=["Combined View", "20 EMA Pullback", "RSI Momentum"]), use_container_width=True, hide_index=True, height=400)

        pool = [e["symbol"] for e in (flt if flt else evals)]
        if pool:
            sel_s = st.selectbox("Inspect Combined Chart & All News Links:", pool, key="comb_pick")
            ch = by_sym[sel_s]
            st.plotly_chart(_build_live_rsi_fig(ch), use_container_width=True, key=f"comb_plt_{sel_s}")
            if st.button("🚀 Send Combined CNC Setup to Trade Approvals", key=f"comb_prop_{sel_s}", type="primary"):
                proposal_pusher(ch)
            render_stock_news_hub(sel_s, company_name=ch.get("company", sel_s), key_prefix=f"comb_news_{sel_s}", expanded=True)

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
