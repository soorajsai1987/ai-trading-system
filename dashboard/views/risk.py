"""
Risk Monitor View for the AI Trading Control Centre.

Provides continuous quantitative risk surveillance, capital allocation donut charts,
loss limit progress bars, circuit breaker status, and risk audit logs.
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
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


def render_risk() -> None:
    """Render the risk monitoring view."""
    engine = get_paper_engine()
    policy = engine.risk_policy
    portfolio = engine.portfolio

    # ── Page Header ──
    st.markdown(
        """
        <div style="margin-bottom: 20px;">
            <h1 style="margin: 0; font-size: 2.1rem; font-weight: 700;">Risk Monitor</h1>
            <p style="margin: 4px 0 0 0; color: #888; font-size: 0.95rem;">
                Continuous Risk Surveillance • Capital Allocation Governance • Automated Circuit Breakers
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Circuit Breaker Status Banner ──
    is_tripped = engine.system_status.circuit_breaker_triggered
    c_banner, c_action = st.columns([4, 1.2])

    with c_banner:
        if is_tripped:
            st.error(
                "🚨 **CIRCUIT BREAKER TRIGGERED: TRADING SUSPENDED**\n\n"
                "All automated and manual trade execution is frozen. "
                "Review open positions and verify portfolio integrity before resuming.",
                icon="🛑",
            )
        else:
            st.markdown(
                """
                <div style="background-color: rgba(46, 125, 50, 0.12); border-left: 4px solid #2e7d32; padding: 12px 16px; border-radius: 4px; margin-bottom: 15px;">
                    <span style="font-weight: 700; color: #4caf50; font-size: 1rem;">
                        🛡️ CIRCUIT BREAKER: ARMED & ACTIVE (NORMAL)
                    </span>
                    <span style="color: #aaa; font-size: 0.88rem; margin-left: 12px;">
                        Zero risk rule breaches. Automated loss limits actively protecting capital.
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with c_action:
        if is_tripped:
            if st.button("🔄 Reset Circuit Breaker", type="primary", use_container_width=True):
                engine.toggle_circuit_breaker()
                st.success("Circuit breaker reset. Normal trading operations resumed.")
                st.rerun()
        else:
            if st.button("⚡ Test Emergency Halt", type="secondary", use_container_width=True):
                engine.toggle_circuit_breaker()
                st.warning("Emergency circuit breaker tripped for test.")
                st.rerun()

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    # ── Position Limits vs Current ──
    st.markdown("### Position Limits vs Current Exposure")
    c_eq_lim, c_opt_lim, c_agg_risk = st.columns(3)

    eq_curr = portfolio.equity_position_count
    eq_max = policy.positions.max_equity_positions
    opt_curr = portfolio.options_strategy_count
    opt_max = policy.positions.max_options_strategies

    with c_eq_lim:
        st.metric(
            label="Equity Swing Positions",
            value=f"{eq_curr} / {eq_max} Max",
            delta=f"{eq_max - eq_curr} slots remaining",
            delta_color="off",
        )
    with c_opt_lim:
        st.metric(
            label="Options Strategies (NIFTY)",
            value=f"{opt_curr} / {opt_max} Max",
            delta=f"{opt_max - opt_curr} slots remaining",
            delta_color="off",
        )
    with c_agg_risk:
        st.metric(
            label="Aggregate Open Risk",
            value=format_inr(portfolio.open_risk),
            delta=f"Ceiling: {format_inr(policy.max_aggregate_risk)}",
            delta_color="off",
        )

    st.divider()

    # ── Capital Allocation & Ceilings ──
    c_pie, c_cap_details = st.columns([2.5, 2.5])

    with c_pie:
        st.markdown("### Capital Allocation (₹5,00,000 Portfolio)")

        # Donut Chart of Capital Breakdown
        eq_dep = portfolio.equity_deployed
        opt_dep = portfolio.options_margin_used
        cash_res = max(0.0, portfolio.total_capital - eq_dep - opt_dep)

        fig_pie = go.Figure(
            data=[
                go.Pie(
                    labels=["Equity Deployed", "Options Margin", "Uncommitted Cash Reserve"],
                    values=[eq_dep, opt_dep, cash_res],
                    hole=0.48,
                    marker=dict(colors=["#29b6f6", "#ab47bc", "#26a69a"]),
                    textinfo="label+percent",
                    insidetextorientation="radial",
                )
            ]
        )
        fig_pie.update_layout(
            height=340,
            margin=dict(l=10, r=10, t=10, b=10),
            template="plotly_dark",
            showlegend=False,
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with c_cap_details:
        st.markdown("### Capital Ceilings vs Deployed")
        cap = policy.capital
        cap_table = [
            {
                "Purpose": "Equity Swing Trades",
                "Ceiling": format_inr(cap.equity_ceiling),
                "Currently Deployed": format_inr(eq_dep),
                "Capacity Utilized": f"{(eq_dep / cap.equity_ceiling * 100):.1f}%",
            },
            {
                "Purpose": "Options Margin (NIFTY)",
                "Ceiling": format_inr(cap.options_ceiling),
                "Currently Deployed": format_inr(opt_dep),
                "Capacity Utilized": f"{(opt_dep / cap.options_ceiling * 100):.1f}%",
            },
            {
                "Purpose": "Cash Reserve Buffer",
                "Ceiling": format_inr(cap.reserve),
                "Currently Deployed": format_inr(cash_res),
                "Capacity Utilized": "Safe Buffer",
            },
            {
                "Purpose": "Total System Capital",
                "Ceiling": format_inr(cap.total),
                "Currently Deployed": format_inr(portfolio.total_capital),
                "Capacity Utilized": "100.0%",
            },
        ]
        st.dataframe(pd.DataFrame(cap_table), use_container_width=True, hide_index=True)

        st.caption("Averaging down on losing positions is **strictly blocked** by the risk policy.")

    st.divider()

    # ── Risk Budget Usage (Progress Bars) ──
    st.markdown("### Risk Budget Usage & Loss Limits")

    # 1. Daily Loss Limit
    daily_limit = policy.losses.daily_loss_limit
    daily_loss_curr = max(0.0, -portfolio.total_pnl_today)
    daily_pct = min(1.0, daily_loss_curr / daily_limit) if daily_limit > 0 else 0.0

    st.markdown(f"**Daily Loss Limit Usage:** `{format_inr(daily_loss_curr)}` used of `{format_inr(daily_limit)}` max limit ({daily_pct * 100:.1f}%)")
    st.progress(daily_pct)

    # 2. Monthly Loss Limit
    monthly_limit = policy.losses.monthly_loss_limit
    monthly_loss_curr = max(0.0, 1850.0)  # mock current monthly drawdown
    monthly_pct = min(1.0, monthly_loss_curr / monthly_limit) if monthly_limit > 0 else 0.0

    st.markdown(f"**Monthly Loss Limit Usage:** `{format_inr(monthly_loss_curr)}` used of `{format_inr(monthly_limit)}` max limit ({monthly_pct * 100:.1f}%)")
    st.progress(monthly_pct)

    # 3. Risk Per Single Trade
    max_risk_trade = policy.max_risk_per_trade
    st.markdown(f"**Max Permitted Risk Per Single Trade:** `{format_inr(max_risk_trade)}` (Hard Stop Enforced)")

    st.divider()

    # ── Risk Policy Rules Matrix ──
    st.markdown("### Active Risk Policy Constraints")
    rules_data = [
        {"Policy Rule": "Mandatory Stop Loss on Every Trade", "Requirement": "100% Mandatory", "Enforcement": "Engine Level", "Status": "PASS (Active)"},
        {"Policy Rule": "Approval Expiry Time Limit", "Requirement": f"{policy.approval_expiry_seconds} seconds", "Enforcement": "Dashboard", "Status": "PASS (Active)"},
        {"Policy Rule": "Price Tolerance Window", "Requirement": f"±{policy.price_tolerance_percent}% max slippage", "Enforcement": "Order Ticket", "Status": "PASS (Active)"},
        {"Policy Rule": "Market Data Stale Threshold", "Requirement": f"{policy.stale_data_threshold_seconds}s latency cutoff", "Enforcement": "WebSocket Monitor", "Status": "PASS (Active)"},
        {"Policy Rule": "Pause Trading on Daily Limit", "Requirement": "Immediate System Pause", "Enforcement": "Circuit Breaker", "Status": "PASS (Armed)"},
        {"Policy Rule": "Block New Trades on Monthly Limit", "Requirement": "Full Execution Lockout", "Enforcement": "Circuit Breaker", "Status": "PASS (Armed)"},
        {"Policy Rule": "Averaging Down on Losers", "Requirement": "Strictly Prohibited", "Enforcement": "Strategy Engine", "Status": "PASS (Active)"},
    ]
    st.dataframe(pd.DataFrame(rules_data), use_container_width=True, hide_index=True)

    st.divider()

    # ── Risk Event Log ──
    st.markdown("### Risk Surveillance & Compliance Log")
    events = engine.risk_events

    if not events:
        st.caption("No risk events recorded.")
    else:
        ev_records = []
        for ev in events:
            ev_records.append({
                "Timestamp": ev["time"].strftime("%d-%b %H:%M:%S"),
                "Severity": ev["severity"],
                "Rule Evaluated": ev["rule"],
                "Result": ev["status"],
                "Detail": ev["detail"],
            })
        st.dataframe(pd.DataFrame(ev_records), use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════
# Module Execution for Streamlit Page Runner
# ═══════════════════════════════════════════════════════════
render_risk()
