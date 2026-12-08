"""
Intraday Stock Scanner View for Streamlit Dashboard.

Scans NSE universe using live 5-minute intraday candles (Yahoo Finance / Kotak Neo)
with automatic synthetic fallback when offline:
- VWAP Crossovers (Price crossing above/below Volume Weighted Average Price)
- Opening Range Breakouts (ORB - 15 minute)
- Relative Volume (RVOL >= 1.5x / 2.0x) Surges
- Day High / Low Momentum Breakouts
"""
from __future__ import annotations

import math
import time
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from loguru import logger

from core.models import TradeDirection
from dashboard.paper_engine import format_inr, get_paper_engine
from data.live_feed import get_live_intraday_bars, get_live_prices
from data.zerodha_client import DEFAULT_MOCK_PRICES
from strategies.equity.intraday_scanner import (
    IntradayScanResult,
    IntradayScanner,
)


UNIVERSE_SYMBOLS: list[str] = [
    "SBIN",
    "RELIANCE",
    "BHARTIARTL",
    "AXISBANK",
    "ICICIBANK",
    "INFY",
    "TCS",
    "HDFCBANK",
    "KOTAKBANK",
    "LT",
    "BAJFINANCE",
    "MARUTI",
]


def _generate_synthetic_intraday_bars(
    symbol: str,
    base_price: float,
    num_bars: int = 45,
) -> pd.DataFrame:
    """Fallback generator for 5-minute intraday bars starting from 09:15 AM IST."""
    seed = abs(hash(symbol)) % 10000
    rng = np.random.default_rng(seed)

    start_dt = datetime.now().replace(hour=9, minute=15, second=0, microsecond=0)
    timestamps = [start_dt + timedelta(minutes=5 * i) for i in range(num_bars)]

    drift = 0.0002
    vol = 0.0025
    returns = rng.normal(drift, vol, num_bars)

    close_prices = base_price * np.exp(np.cumsum(returns))
    open_prices = np.roll(close_prices, 1)
    open_prices[0] = base_price

    noise_h = rng.uniform(0.0005, 0.003, num_bars) * close_prices
    noise_l = rng.uniform(0.0005, 0.003, num_bars) * close_prices
    high_prices = np.maximum(open_prices, close_prices) + noise_h
    low_prices = np.minimum(open_prices, close_prices) - noise_l

    base_vol = rng.integers(15000, 65000, num_bars)
    u_curve = np.linspace(-1, 1, num_bars) ** 2 + 0.5
    volumes = (base_vol * u_curve * rng.uniform(0.8, 2.5, num_bars)).astype(int)

    if symbol in ("ICICIBANK", "INFY", "BHARTIARTL", "SBIN"):
        volumes[-3:] = (volumes[-3:] * 2.8).astype(int)
        close_prices[-1] = high_prices[-1] * 0.999

    return pd.DataFrame({
        "timestamp": timestamps,
        "open": np.round(open_prices, 2),
        "high": np.round(high_prices, 2),
        "low": np.round(low_prices, 2),
        "close": np.round(close_prices, 2),
        "volume": volumes,
    })


def _run_intraday_scan(
    scanner: IntradayScanner,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Fetch live NSE 5m bars (fallback to synthetic if offline) and scan all stocks."""
    bars_map, is_live = get_live_intraday_bars(
        UNIVERSE_SYMBOLS,
        interval="5m",
        period="5d",
        force_refresh=force_refresh,
    )

    fallback_prices = (
        get_live_prices(UNIVERSE_SYMBOLS, force_refresh=force_refresh)
        if not is_live
        else {}
    )

    results: list[IntradayScanResult] = []
    snapshots: dict[str, dict[str, Any]] = {}
    session_bars: dict[str, pd.DataFrame] = {}

    for sym in UNIVERSE_SYMBOLS:
        df = bars_map.get(sym)
        used_live = df is not None and not df.empty
        if not used_live:
            base_p = fallback_prices.get(sym, DEFAULT_MOCK_PRICES.get(sym, 1000.0))
            df = _generate_synthetic_intraday_bars(sym, base_p)

        metrics = scanner.get_session_metrics(sym, df)
        res = scanner.scan_stock(sym, df)
        if res:
            results.append(res)

        if metrics:
            session_bars[sym] = metrics["today_df"]
            snapshots[sym] = {
                "symbol": sym,
                "ltp": metrics["ltp"],
                "vwap": metrics["vwap"],
                "change_pct": metrics["change_pct"],
                "rvol": metrics["rvol"],
                "orb_high": metrics["orb_high"],
                "orb_low": metrics["orb_low"],
                "day_high": metrics["day_high"],
                "day_low": metrics["day_low"],
                "last_timestamp": metrics["last_timestamp"],
                "signal": res.signal_type.value.replace("_", " ") if res else (
                    "ABOVE VWAP" if metrics["ltp"] >= metrics["vwap"] else "BELOW VWAP"
                ),
                "direction": res.direction.value if res else (
                    "BULLISH" if metrics["ltp"] >= metrics["vwap"] else "BEARISH"
                ),
                "triggered": res is not None,
                "is_live": used_live,
            }

    results.sort(key=lambda x: x.quality_score, reverse=True)
    return {
        "results": results,
        "snapshots": snapshots,
        "session_bars": session_bars,
        "is_live": is_live,
        "scanned_at": time.time(),
    }


def render_intraday_view() -> None:
    """Render the complete Intraday Stock Scanner dashboard page."""
    st.title("⚡ Intraday Momentum Scanner")
    st.markdown(
        "Real-time institutional momentum scanner for NSE equities. Tracks **Volume Weighted Average Price (VWAP)**, "
        "**15-minute Opening Range Breakouts (ORB)**, and **Relative Volume (RVOL $\\ge$ 1.5x)**."
    )

    engine = get_paper_engine()
    scanner = IntradayScanner(orb_minutes=15, rvol_threshold=1.5, max_risk_per_trade=2500.0)

    # Auto-refresh if uninitialized, missing snapshots, or older than TTL (15s if fallback)
    cached_scan = st.session_state.get("intraday_scan_bundle")
    ttl = 120.0 if isinstance(cached_scan, dict) and cached_scan.get("is_live") else 15.0
    stale = (
        not isinstance(cached_scan, dict)
        or "snapshots" not in cached_scan
        or (time.time() - float(cached_scan.get("scanned_at", 0.0))) > ttl
    )
    if stale:
        with st.spinner("Fetching live NSE 5-minute candles and scanning VWAP / ORB setups..."):
            cached_scan = _run_intraday_scan(scanner, force_refresh=False)
            st.session_state["intraday_scan_bundle"] = cached_scan

    results: list[IntradayScanResult] = cached_scan["results"]
    snapshots: dict[str, dict[str, Any]] = cached_scan["snapshots"]
    session_bars: dict[str, pd.DataFrame] = cached_scan["session_bars"]
    is_live: bool = cached_scan["is_live"]

    # Feed status indicator
    sample_ts = next(
        (s["last_timestamp"] for s in snapshots.values() if s.get("last_timestamp") is not None),
        None,
    )
    ts_label = (
        sample_ts.strftime("%d-%b %H:%M IST")
        if isinstance(sample_ts, (datetime, pd.Timestamp))
        else str(sample_ts or "Latest Session")
    )
    if is_live:
        st.caption(f"🟢 **Live NSE Market Feed Active** • Latest 5m Candle: `{ts_label}`")
    else:
        st.caption("🟡 **Offline / Fallback Mode** • Using baseline prices (live feed unavailable).")

    # ─────────────────────────────────────────────────────────────
    # Telemetry Metric Row
    # ─────────────────────────────────────────────────────────────
    now = datetime.now()
    cutoff_time = now.replace(hour=15, minute=15, second=0)
    mins_to_cutoff = max(0, int((cutoff_time - now).total_seconds() // 60))

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Scanned Universe", f"{len(UNIVERSE_SYMBOLS)} Stocks", delta="NSE Liquid")
    with col2:
        bullish_count = sum(1 for r in results if r.direction == TradeDirection.BUY)
        st.metric("Momentum Setups", f"{len(results)} Triggered", delta=f"{bullish_count} Long Setups")
    with col3:
        rvols = [s["rvol"] for s in snapshots.values()] if snapshots else [1.0]
        avg_rvol = round(float(np.mean(rvols)), 2)
        st.metric("Avg Relative Volume", f"{avg_rvol}x", delta="High Liquidity")
    with col4:
        st.metric(
            "Auto Square-Off",
            "3:15 PM IST",
            delta=f"{mins_to_cutoff}m remaining" if mins_to_cutoff > 0 else "Square-off active",
            delta_color="normal" if mins_to_cutoff > 30 else "inverse",
        )

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    # ─────────────────────────────────────────────────────────────
    # Action Trigger & Filter Pills
    # ─────────────────────────────────────────────────────────────
    c_btn, c_filter = st.columns([1, 3])
    with c_btn:
        if st.button("🔄 Rescan Live NSE Universe", type="primary", use_container_width=True):
            with st.spinner("Downloading latest 5-minute NSE bars & recomputing VWAP/ORB..."):
                cached_scan = _run_intraday_scan(scanner, force_refresh=True)
                st.session_state["intraday_scan_bundle"] = cached_scan
                st.success(f"Scan complete: {len(cached_scan['results'])} active intraday setups discovered.")
                st.rerun()

    with c_filter:
        filter_mode = st.radio(
            "Filter Setups:",
            options=["All Setups", "ORB Breakouts", "Above VWAP", "High RVOL (≥ 1.5x)"],
            horizontal=True,
            label_visibility="collapsed",
        )

    filtered_results = results
    if filter_mode == "ORB Breakouts":
        filtered_results = [r for r in results if "ORB" in r.signal_type.value]
    elif filter_mode == "Above VWAP":
        filtered_results = [r for r in results if r.ltp > r.vwap]
    elif filter_mode == "High RVOL (≥ 1.5x)":
        filtered_results = [r for r in results if r.rvol >= 1.5]

    # ─────────────────────────────────────────────────────────────
    # Triggered Setups Table & Full Live Universe Tab
    # ─────────────────────────────────────────────────────────────
    tab_setups, tab_universe = st.tabs([
        f"🎯 Triggered Intraday Setups ({len(filtered_results)})",
        f"📊 Full Live NSE Universe ({len(snapshots)})",
    ])

    with tab_setups:
        if not filtered_results:
            st.info("No intraday breakout/crossover setups match the selected filter on the latest 5m candle. Inspect all live stocks in the Full Universe tab or chart below.")
        else:
            table_rows = []
            for r in filtered_results:
                table_rows.append({
                    "Symbol": r.symbol,
                    "Side": r.direction.value,
                    "Setup Type": r.signal_type.value.replace("_", " "),
                    "LTP": f"₹{r.ltp:,.2f}",
                    "VWAP": f"₹{r.vwap:,.2f}",
                    "Change": f"{r.change_pct:+.2f}%",
                    "RVOL": f"{r.rvol:.1f}x",
                    "Entry": f"₹{r.suggested_entry:,.2f}",
                    "Stop Loss": f"₹{r.suggested_stop:,.2f}",
                    "Target": f"₹{r.suggested_target:,.2f}",
                    "R:R": f"1:{r.risk_reward_ratio:.1f}",
                    "Score": f"{r.quality_score:.0f}/100",
                })
            st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

    with tab_universe:
        if snapshots:
            uni_rows = []
            for sym in UNIVERSE_SYMBOLS:
                s = snapshots.get(sym)
                if not s:
                    continue
                uni_rows.append({
                    "Symbol": s["symbol"],
                    "Bias": s["direction"],
                    "Status": s["signal"],
                    "LTP": f"₹{s['ltp']:,.2f}",
                    "VWAP": f"₹{s['vwap']:,.2f}",
                    "Change": f"{s['change_pct']:+.2f}%",
                    "15m ORB Low": f"₹{s['orb_low']:,.2f}",
                    "15m ORB High": f"₹{s['orb_high']:,.2f}",
                    "Day Range": f"₹{s['day_low']:,.2f} – ₹{s['day_high']:,.2f}",
                    "RVOL": f"{s['rvol']:.1f}x",
                })
            st.dataframe(pd.DataFrame(uni_rows), use_container_width=True, hide_index=True)

    # ─────────────────────────────────────────────────────────────
    # Detailed Setup Inspector & Candlestick Chart
    # ─────────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 🔍 Technical Chart & One-Click Approval Proposal")

    candidate_options = [r.symbol for r in filtered_results] + [
        sym for sym in UNIVERSE_SYMBOLS if sym not in {r.symbol for r in filtered_results} and sym in session_bars
    ]

    if candidate_options:
        selected_symbol = st.selectbox(
            "Select Candidate to Inspect & Chart:",
            options=candidate_options,
        )

        selected_res = next((r for r in results if r.symbol == selected_symbol), None)
        snap = snapshots.get(selected_symbol, {})
        selected_df = session_bars.get(selected_symbol)
        if selected_df is None or selected_df.empty:
            selected_df = _generate_synthetic_intraday_bars(
                selected_symbol,
                DEFAULT_MOCK_PRICES.get(selected_symbol, 1000.0),
            )
        vwap_line = scanner.calculate_vwap(selected_df)
        orb_high = selected_res.orb_high if selected_res else snap.get("orb_high", float(selected_df["high"].iloc[:3].max()))
        orb_low = selected_res.orb_low if selected_res else snap.get("orb_low", float(selected_df["low"].iloc[:3].min()))

        col_chart, col_details = st.columns([2, 1])

        with col_chart:
            fig = go.Figure()

            fig.add_trace(go.Candlestick(
                x=selected_df["timestamp"],
                open=selected_df["open"],
                high=selected_df["high"],
                low=selected_df["low"],
                close=selected_df["close"],
                name="Price",
            ))

            fig.add_trace(go.Scatter(
                x=selected_df["timestamp"],
                y=vwap_line,
                mode="lines",
                line=dict(color="#ab47bc", width=2),
                name="VWAP",
            ))

            fig.add_hline(
                y=orb_high,
                line_dash="dash",
                line_color="#26a69a",
                annotation_text=f"15m ORB High (₹{orb_high:,.2f})",
                annotation_position="top right",
            )
            fig.add_hline(
                y=orb_low,
                line_dash="dash",
                line_color="#ef5350",
                annotation_text=f"15m ORB Low (₹{orb_low:,.2f})",
                annotation_position="bottom right",
            )

            fig.update_layout(
                title=f"{selected_symbol} 5-Minute Intraday (VWAP & 15m ORB)",
                yaxis_title="Price (INR)",
                xaxis_title="Time (IST)",
                height=450,
                margin=dict(l=10, r=10, t=35, b=10),
                template="plotly_dark",
                xaxis_rangeslider_visible=False,
            )
            st.plotly_chart(fig, use_container_width=True)

        with col_details:
            st.markdown(f"#### **{selected_symbol} Live Telemetry**")
            if selected_res:
                st.write(f"**Signal:** `{selected_res.signal_type.value}`")
                st.write(f"**Rationale:** {selected_res.description}")

                st.metric("Suggested Entry (LTP)", f"₹{selected_res.suggested_entry:,.2f}")
                c_sl, c_tgt = st.columns(2)
                with c_sl:
                    st.metric("Stop Loss", f"₹{selected_res.suggested_stop:,.2f}")
                with c_tgt:
                    st.metric("Target", f"₹{selected_res.suggested_target:,.2f}")

                risk_dist = abs(selected_res.suggested_entry - selected_res.suggested_stop)
                est_qty = max(1, math.floor(2500.0 / max(0.5, risk_dist)))
                est_risk = est_qty * risk_dist

                st.info(
                    f"🛡️ **Position Sizing (Max ₹2,500 Risk):**\n\n"
                    f"• Quantity: **{est_qty} shares**\n\n"
                    f"• Planned Risk: **{format_inr(est_risk)}**\n\n"
                    f"• Product: **MIS (Intraday)**"
                )

                if st.button("🚀 Push to Trade Approvals Queue", type="primary", use_container_width=True):
                    proposal = scanner.generate_intraday_proposal(selected_res)
                    existing_symbols = [p.symbol for p in engine.proposals]
                    if selected_symbol in existing_symbols:
                        st.warning(f"A proposal for {selected_symbol} is already active in the Approvals queue.")
                    else:
                        engine.proposals.insert(0, proposal)
                        engine.system_status.pending_approvals = len(engine.proposals)
                        st.success(f"Generated Intraday Trade Proposal for {selected_symbol}!")
                        st.toast(f"Proposal for {selected_symbol} sent to Trade Approvals!", icon="🛡️")
            else:
                ltp_val = snap.get("ltp", float(selected_df["close"].iloc[-1]))
                vwap_val = snap.get("vwap", float(vwap_line.iloc[-1]))
                st.metric("Live LTP", f"₹{ltp_val:,.2f}", delta=f"{snap.get('change_pct', 0.0):+.2f}%")
                st.metric("Session VWAP", f"₹{vwap_val:,.2f}")
                st.metric("Relative Volume", f"{snap.get('rvol', 1.0):.1f}x")
                st.info(
                    f"No active breakout/crossover trigger on {selected_symbol}'s latest bar.\n\n"
                    f"15m ORB Range: **₹{orb_low:,.2f} – ₹{orb_high:,.2f}**"
                )


if __name__ == "__main__":
    render_intraday_view()
else:
    render_intraday_view()
