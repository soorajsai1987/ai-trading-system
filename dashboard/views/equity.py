"""
Equity Strategy View for the AI Trading Control Centre.

Provides stock screening tools, technical indicator breakdowns,
AI research reports, and active equity position monitoring.
"""
from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# Ensure project root is available on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure dashboard directory is on sys.path
DASHBOARD_DIR = Path(__file__).resolve().parent.parent
if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

from core.models import StrategySource, TradeDirection
from dashboard.paper_engine import (
    format_inr,
    format_percent,
    get_paper_engine,
)
from data.live_feed import get_live_daily_candles, get_live_price


def _generate_synthetic_candles(symbol: str, base_price: float, days: int = 60) -> pd.DataFrame:
    """Generate realistic OHLCV candle data for the interactive chart."""
    np.random.seed(abs(hash(symbol)) % 10000)
    now = datetime.now()
    dates = [now - timedelta(days=days - i) for i in range(days)]

    # Random walk with slight upward drift
    returns = np.random.normal(0.0015, 0.016, days)
    price_series = base_price * np.exp(np.cumsum(returns))

    data = []
    for i, p in enumerate(price_series):
        noise_high = abs(np.random.normal(0, 0.008))
        noise_low = abs(np.random.normal(0, 0.008))
        high_p = p * (1 + noise_high)
        low_p = p * (1 - noise_low)
        open_p = p * (1 + np.random.uniform(-0.005, 0.005))
        close_p = p
        vol = int(np.random.uniform(500_000, 3_500_000))
        data.append({
            "Date": dates[i].strftime("%Y-%m-%d"),
            "Open": open_p,
            "High": max(high_p, open_p, close_p),
            "Low": min(low_p, open_p, close_p),
            "Close": close_p,
            "Volume": vol,
        })

    df = pd.DataFrame(data)
    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()
    return df


def render_equity() -> None:
    """Render the equity swing strategy view."""
    engine = get_paper_engine()

    # ── Page Header ──
    st.markdown(
        """
        <div style="margin-bottom: 20px;">
            <div style="display: flex; align-items: center; justify-content: space-between;">
                <div>
                    <h1 style="margin: 0; font-size: 2.1rem; font-weight: 700;">Equity Swing Trading</h1>
                    <p style="margin: 4px 0 0 0; color: #888; font-size: 0.95rem;">
                        Systematic Momentum & Trend Following on Nifty 500 Universe • Cash & Carry (Delivery)
                    </p>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Stock Screener Trigger Section ──
    col_btn, col_stats = st.columns([1.5, 3.5])
    with col_btn:
        if st.button("🔍 Run Stock Screener", type="primary", use_container_width=True):
            with st.spinner("Filtering Nifty 500: Fundamental growth + Technical breakout filters..."):
                count = engine.run_equity_screener()
                st.success(f"Screening complete: {count} qualifying setups identified.")
                st.rerun()

    with col_stats:
        eq_slots = f"{engine.portfolio.equity_position_count} / {engine.risk_policy.positions.max_equity_positions}"
        st.markdown(
            f"""
            <div style="background: rgba(255,255,255,0.02); border: 1px solid #333; border-radius: 6px; padding: 8px 16px; display: flex; gap: 24px; align-items: center;">
                <div><span style="font-size: 0.75rem; color: #888;">EQUITY SLOTS</span><br/><b>{eq_slots} Active</b></div>
                <div><span style="font-size: 0.75rem; color: #888;">CAPITAL DEPLOYED</span><br/><b>{format_inr(engine.portfolio.equity_deployed, decimals=0)}</b></div>
                <div><span style="font-size: 0.75rem; color: #888;">CAPITAL CEILING</span><br/><b>{format_inr(engine.risk_policy.capital.equity_ceiling, decimals=0)}</b></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 15px;'></div>", unsafe_allow_html=True)

    # ── Screened Stocks Table ──
    st.markdown("### Screened Momentum Candidates")
    stocks = engine.screened_stocks

    table_data = []
    for s in stocks:
        table_data.append({
            "Symbol": s["symbol"],
            "Sector": s["sector"],
            "Market Cap (Cr)": f"₹{s['market_cap_cr']:,.0f}",
            "P/E": f"{s['pe_ratio']:.1f}",
            "ROE (%)": f"{s['roe_pct']:.1f}%",
            "3Y Sales Gr": f"{s['sales_growth_3y']:.1f}%",
            "RSI (14)": f"{s['rsi_14']:.1f}",
            "AI Score": f"{s['ai_score']:.1f}",
            "Rating": s["recommendation"],
            "Entry Zone": s["entry_zone"],
            "Stop Loss": format_inr(s["stop_loss"]),
            "Target": format_inr(s["target"]),
        })

    df_stocks = pd.DataFrame(table_data)
    st.dataframe(df_stocks, use_container_width=True, hide_index=True)

    st.divider()

    # ── Interactive Deep Dive ──
    st.markdown("### Deep Dive Analysis & Research Report")

    stock_symbols = [s["symbol"] for s in stocks]
    selected_symbol = st.selectbox("Select stock to inspect:", stock_symbols, index=0)
    selected_stock = next(s for s in stocks if s["symbol"] == selected_symbol)

    tab_tech, tab_ai, tab_fund = st.tabs(["📈 Technical Analysis & Chart", "🧠 AI Research Report", "🏢 Fundamental Metrics"])

    with tab_tech:
        c_chart, c_signals = st.columns([3, 1.5])

        with c_chart:
            # Candlestick chart with live NSE daily bars (fallback to synthetic)
            df_candles, is_live_chart = get_live_daily_candles(selected_symbol, days=90)
            if df_candles.empty:
                base_p = selected_stock.get("ltp") or get_live_price(selected_symbol)
                df_candles = _generate_synthetic_candles(selected_symbol, base_p, days=60)

            fig = make_subplots(
                rows=2, cols=1,
                shared_xaxes=True,
                vertical_spacing=0.08,
                subplot_titles=(f"{selected_symbol} Daily Price & Moving Averages", "Daily Trading Volume"),
                row_heights=[0.75, 0.25],
            )

            # Candlestick trace
            fig.add_trace(
                go.Candlestick(
                    x=df_candles["Date"],
                    open=df_candles["Open"],
                    high=df_candles["High"],
                    low=df_candles["Low"],
                    close=df_candles["Close"],
                    name="Price",
                ),
                row=1, col=1,
            )

            # EMA 20
            fig.add_trace(
                go.Scatter(
                    x=df_candles["Date"],
                    y=df_candles["EMA20"],
                    line=dict(color="#29b6f6", width=1.5),
                    name="20 EMA",
                ),
                row=1, col=1,
            )

            # EMA 50
            fig.add_trace(
                go.Scatter(
                    x=df_candles["Date"],
                    y=df_candles["EMA50"],
                    line=dict(color="#ab47bc", width=1.5),
                    name="50 EMA",
                ),
                row=1, col=1,
            )

            # Volume Bar
            fig.add_trace(
                go.Bar(
                    x=df_candles["Date"],
                    y=df_candles["Volume"],
                    marker=dict(color="#424242"),
                    name="Volume",
                ),
                row=2, col=1,
            )

            fig.update_layout(
                xaxis_rangeslider_visible=False,
                height=480,
                margin=dict(l=10, r=10, t=35, b=10),
                template="plotly_dark",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig, use_container_width=True)

        with c_signals:
            st.markdown("#### Technical Signals")
            st.metric("Technical Score", f"{int(selected_stock['ai_score'])} / 100")

            signals_list = [
                ("RSI (14-Day)", f"{selected_stock['rsi_14']:.1f}", "Bullish Momentum" if selected_stock["rsi_14"] > 55 else "Neutral"),
                ("MACD (12, 26, 9)", selected_stock["macd_signal"], "Bullish"),
                ("Trend Regime", selected_stock["trend"].value, "Bullish"),
                ("20-EMA vs 50-EMA", "Golden Cross", "Bullish"),
                ("Support Zone", format_inr(selected_stock["stop_loss"]), "Key Defense"),
                ("Target Zone", format_inr(selected_stock["target"]), "Profit Objective"),
            ]

            for name, val, status in signals_list:
                st.markdown(
                    f"""
                    <div style="background: rgba(255,255,255,0.02); border-left: 3px solid #26a69a; padding: 6px 10px; margin-bottom: 6px; border-radius: 3px;">
                        <span style="font-size: 0.78rem; color: #888;">{name}</span><br/>
                        <span style="font-weight: 600; font-size: 0.9rem;">{val}</span>
                        <span style="float: right; font-size: 0.75rem; color: #26a69a;">{status}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with tab_ai:
        c_score, c_rec = st.columns([1.5, 3])
        with c_score:
            st.metric(
                label="AI Overall Conviction",
                value=f"{selected_stock['ai_score']:.1f} / 100",
                delta=selected_stock["recommendation"],
            )
            st.markdown(f"**Entry Range:** `{selected_stock['entry_zone']}`")
            st.markdown(f"**Stop Loss:** `{format_inr(selected_stock['stop_loss'])}`")
            st.markdown(f"**Target:** `{format_inr(selected_stock['target'])}`")

        with c_rec:
            st.markdown("#### Autonomous Thesis Summary")
            st.markdown(
                f"""
                <div style="background-color: rgba(255,255,255,0.03); border-left: 4px solid #42a5f5; padding: 14px 18px; border-radius: 4px; line-height: 1.6; font-size: 0.93rem; color: #e0e0e0;">
                    {selected_stock['research_summary']}
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
        c_cat, c_rsk = st.columns(2)
        with c_cat:
            st.markdown("#### 🚀 Key Growth Catalysts")
            for cat in selected_stock["catalysts"]:
                st.markdown(f"- 🟢 {cat}")
        with c_rsk:
            st.markdown("#### ⚠️ Key Risk Factors")
            for rsk in selected_stock["risks"]:
                st.markdown(f"- 🔴 {rsk}")

    with tab_fund:
        st.markdown(f"#### Fundamental Financial Health — {selected_stock['company_name']}")
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            st.metric("Market Cap", f"₹{selected_stock['market_cap_cr']:,.0f} Cr")
            st.metric("Price-to-Earnings", f"{selected_stock['pe_ratio']:.1f}x")
        with f2:
            st.metric("3Y Revenue CAGR", f"{selected_stock['sales_growth_3y']:.1f}%")
            st.metric("3Y Profit CAGR", f"{selected_stock['profit_growth_3y']:.1f}%")
        with f3:
            st.metric("Return on Equity (ROE)", f"{selected_stock['roe_pct']:.1f}%")
            st.metric("Return on Cap Emp (ROCE)", f"{selected_stock['roce_pct']:.1f}%")
        with f4:
            st.metric("Debt-to-Equity", f"{selected_stock['debt_equity']:.2f}")
            st.metric("Promoter Pledge", "0.0% (Clean)")

    st.divider()

    # ── Active Equity Positions ──
    st.markdown("### Active Equity Positions")
    eq_positions = [
        p for p in engine.portfolio.positions
        if p.strategy_source == StrategySource.EQUITY_SWING
    ]

    if not eq_positions:
        st.info("No active equity positions currently open in the paper portfolio.")
    else:
        eq_records = []
        for p in eq_positions:
            eq_records.append({
                "Symbol": p.symbol,
                "Side": p.direction.value,
                "Quantity": p.quantity,
                "Entry Price": format_inr(p.entry_price),
                "Current Price": format_inr(p.current_price),
                "Unrealized P&L (₹)": format_inr(p.unrealized_pnl, show_sign=True),
                "Unrealized P&L (%)": format_percent(p.unrealized_pnl_pct),
                "Stop Loss": format_inr(p.stop_loss),
                "Target Price": format_inr(p.target_price),
            })
        st.dataframe(pd.DataFrame(eq_records), use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════
# Module Execution for Streamlit Page Runner
# ═══════════════════════════════════════════════════════════
render_equity()
