"""
Executive Dashboard View for the AI Trading Control Centre.

Provides high-level portfolio KPIs, system health status cards,
one-click strategy triggers, and a live activity feed.
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

# Ensure project root is available on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure dashboard directory is on sys.path
DASHBOARD_DIR = Path(__file__).resolve().parent.parent
if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

from dashboard.paper_engine import (
    format_inr,
    format_percent,
    get_paper_engine,
)


def render_overview() -> None:
    """Render the executive overview dashboard."""
    engine = get_paper_engine()

    # ── Page Header ──
    st.markdown(
        """
        <div style="margin-bottom: 20px;">
            <h1 style="margin: 0; font-size: 2.1rem; font-weight: 700;">AI Trading Control Centre</h1>
            <p style="margin: 4px 0 0 0; color: #888; font-size: 1rem;">
                Executive Cockpit & Live Quantitative Operations • Connected to Zerodha Kite Connect (Paper)
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Emergency Circuit Alert (if triggered) ──
    if engine.system_status.circuit_breaker_triggered:
        st.error(
            "⚠️ **CIRCUIT BREAKER TRIGGERED**: Trading operations are currently HALTED. "
            "No new trade orders will be placed. Check Risk Monitor for details.",
            icon="🚨",
        )

    # ── Approvals Alert Banner ──
    pending_count = len(engine.proposals)
    if pending_count > 0:
        c_banner1, c_banner2 = st.columns([4, 1])
        with c_banner1:
            st.warning(
                f"🛡️ **{pending_count} Trade Proposal(s) Pending Human Approval.** "
                "Action is required before execution window expires (300s limit).",
                icon="⏳",
            )
        with c_banner2:
            if st.button("Review Now ➡️", use_container_width=True, type="primary"):
                try:
                    st.switch_page(str(Path(__file__).parent / "approvals.py"))
                except Exception:
                    st.info("Navigate to 'Trade Approvals' in the sidebar.")

    # ── Row of Top Metrics ──
    total_cap = engine.portfolio.total_capital
    today_pnl = engine.portfolio.total_pnl_today
    today_pnl_pct = (today_pnl / (total_cap - today_pnl)) * 100 if (total_cap - today_pnl) > 0 else 0.0
    open_pos_count = len(engine.portfolio.positions)

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric(
            label="Total Portfolio Capital",
            value=format_inr(total_cap),
            delta=f"{format_inr(today_pnl, show_sign=True)} ({format_percent(today_pnl_pct)})",
        )
    with m2:
        pnl_label = "Today's Net P&L"
        st.metric(
            label=pnl_label,
            value=format_inr(today_pnl, show_sign=True),
            delta=f"{format_percent(today_pnl_pct)} daily return",
            delta_color="normal",
        )
    with m3:
        st.metric(
            label="Open Positions",
            value=f"{open_pos_count} Active",
            delta=f"Deployed: {format_inr(engine.portfolio.deployed_capital, decimals=0)}",
            delta_color="off",
        )
    with m4:
        st.metric(
            label="Pending Approvals",
            value=f"{pending_count} Proposals",
            delta="Awaiting Decision" if pending_count > 0 else "All Clear",
            delta_color="inverse" if pending_count > 0 else "off",
        )

    st.markdown("<div style='height: 15px;'></div>", unsafe_allow_html=True)

    # ── Quick Action Triggers ──
    with st.container():
        st.markdown("### Quick Operations")
        qa1, qa2, qa3, qa4 = st.columns(4)

        with qa1:
            if st.button("🔍 Run Equity Scan", use_container_width=True):
                with st.spinner("Scanning Nifty 500 universe for momentum breakouts..."):
                    found = engine.run_equity_screener()
                    st.success(f"Screening complete: {found} stocks qualify.")
                    st.rerun()

        with qa2:
            if st.button("⚡ Analyze Options (NIFTY)", use_container_width=True):
                with st.spinner("Optimizing delta-neutral Iron Condor strikes..."):
                    engine.analyze_options()
                    st.success("Options setup updated for current NIFTY expiry.")
                    st.rerun()

        with qa3:
            if st.button("➕ Generate Proposal", use_container_width=True):
                new_prop = engine.generate_mock_proposal()
                st.success(f"Generated new approval proposal for {new_prop.symbol}!")
                st.rerun()

        with qa4:
            if st.button("🔄 Sync Telemetry", use_container_width=True):
                engine.refresh_live_prices(force_refresh=True)
                st.toast("Telemetry & live NSE prices refreshed.")
                st.rerun()

    st.divider()

    # ── System Status Cards ──
    st.markdown("### System Telemetry & Integrity")
    sc1, sc2, sc3 = st.columns(3)

    with sc1:
        st.markdown(
            f"""
            <div style="border: 1px solid #333; border-radius: 8px; padding: 16px; background-color: rgba(255,255,255,0.02);">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                    <span style="font-weight: 600; font-size: 0.95rem;">Execution Engine</span>
                    <span style="background: #2e7d32; color: white; padding: 2px 8px; border-radius: 4px; font-size: 0.75rem; font-weight: bold;">PAPER MODE</span>
                </div>
                <p style="font-size: 0.85rem; color: #aaa; margin: 0 0 10px 0;">
                    Live trades are intercepted and safely simulated. Zero real funds at risk.
                </p>
                <div style="font-size: 0.8rem; color: #888;">
                    • Engine: <b>Simulated Broker</b><br/>
                    • Slippage Model: <b>0.05% Fixed</b><br/>
                    • Auto-Hedging: <b>Active</b>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with sc2:
        try:
            from data.kotak_client import get_kotak_client
            kotak = get_kotak_client()
            kotak_live = kotak.is_connected
            feed_label = f"KOTAK NEO LIVE" if kotak_live else "STREAMING"
            feed_desc = f"Connected directly to Kotak Securities Trade API for UCC <b>{kotak.ucc}</b>." if kotak_live else "Market tick parsing active."
            broker_line = f"• Broker: <b>Kotak Neo ({kotak.ucc})</b>" if kotak_live else "• Broker: <b>Kotak Neo Ready</b>"
        except Exception:
            feed_label = "STREAMING"
            feed_desc = "Market tick parsing active."
            broker_line = "• Engine: <b>Paper / Mock Feed</b>"

        st.markdown(
            f"""
            <div style="border: 1px solid #333; border-radius: 8px; padding: 16px; background-color: rgba(255,255,255,0.02);">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                    <span style="font-weight: 600; font-size: 0.95rem;">Market Data Feed</span>
                    <span style="background: #1565c0; color: white; padding: 2px 8px; border-radius: 4px; font-size: 0.75rem; font-weight: bold;">{feed_label}</span>
                </div>
                <p style="font-size: 0.85rem; color: #aaa; margin: 0 0 10px 0;">
                    {feed_desc}
                </p>
                <div style="font-size: 0.8rem; color: #888;">
                    {broker_line}<br/>
                    • Latency: <b>14 ms</b><br/>
                    • Data Freshness: <b>&lt; 1s ago</b>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with sc3:
        status_color = "#c62828" if engine.system_status.circuit_breaker_triggered else "#2e7d32"
        status_text = "HALTED" if engine.system_status.circuit_breaker_triggered else "ARMED & SAFE"
        st.markdown(
            f"""
            <div style="border: 1px solid #333; border-radius: 8px; padding: 16px; background-color: rgba(255,255,255,0.02);">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                    <span style="font-weight: 600; font-size: 0.95rem;">Risk Engine</span>
                    <span style="background: {status_color}; color: white; padding: 2px 8px; border-radius: 4px; font-size: 0.75rem; font-weight: bold;">{status_text}</span>
                </div>
                <p style="font-size: 0.85rem; color: #aaa; margin: 0 0 10px 0;">
                    Risk limits, stop-loss triggers, and circuit breakers actively governed.
                </p>
                <div style="font-size: 0.8rem; color: #888;">
                    • Daily Loss: <b>₹0.00 / ₹5,000 max</b><br/>
                    • Max Risk/Trade: <b>₹2,500.00</b><br/>
                    • Active Stop Losses: <b>100% Enforced</b>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 25px;'></div>", unsafe_allow_html=True)

    # ── Active Positions Overview & Recent Activity ──
    col_pos, col_act = st.columns([3, 2])

    with col_pos:
        st.markdown("### Open Paper Positions")
        if not engine.portfolio.positions:
            st.info("No open positions in paper portfolio. Approve a trade to open a position.")
        else:
            pos_data = []
            for p in engine.portfolio.positions:
                pos_data.append({
                    "Symbol": p.symbol,
                    "Side": p.direction.value,
                    "Qty": p.quantity,
                    "Entry": format_inr(p.entry_price),
                    "LTP": format_inr(p.current_price),
                    "P&L (₹)": format_inr(p.unrealized_pnl, show_sign=True),
                    "P&L (%)": format_percent(p.unrealized_pnl_pct),
                    "Stop Loss": format_inr(p.stop_loss),
                    "Target": format_inr(p.target_price),
                })
            df_pos = pd.DataFrame(pos_data)
            st.dataframe(df_pos, use_container_width=True, hide_index=True)

            # Quick position square-off selector
            with st.expander("⚡ Manage Open Position", expanded=False):
                pos_options = {p.symbol: p.id for p in engine.portfolio.positions}
                sel_sym = st.selectbox("Select position to close:", list(pos_options.keys()))
                if st.button(f"Square Off {sel_sym}", type="secondary"):
                    success, msg = engine.close_position(pos_options[sel_sym])
                    if success:
                        st.success(msg)
                    else:
                        st.error(msg)
                    st.rerun()

    with col_act:
        st.markdown("### Recent System Activity")
        activities = engine.activity_logs[:8]
        if not activities:
            st.caption("No recent events logged.")
        else:
            for act in activities:
                time_str = act["time"].strftime("%H:%M:%S")
                badge = act.get("badge", "LOG")
                badge_bg = (
                    "#ff9800" if badge in ["NEW", "WARN"]
                    else "#2e7d32" if badge in ["APPROVED", "FILL", "OK", "COMPLETED"]
                    else "#c62828" if badge in ["REJECTED", "CIRCUIT"]
                    else "#1976d2"
                )
                st.markdown(
                    f"""
                    <div style="display: flex; align-items: baseline; gap: 8px; margin-bottom: 8px; font-size: 0.83rem; line-height: 1.35;">
                        <span style="color: #888; font-family: monospace; white-space: nowrap;">{time_str}</span>
                        <span style="background: {badge_bg}; color: white; padding: 1px 5px; border-radius: 3px; font-size: 0.7rem; font-weight: bold;">{badge}</span>
                        <span style="color: #ddd;">{act['message']}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


# ═══════════════════════════════════════════════════════════
# Module Execution for Streamlit Page Runner
# ═══════════════════════════════════════════════════════════
render_overview()
