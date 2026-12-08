"""
Options Strategy View for the AI Trading Control Centre.

Provides NIFTY market context, quantitative Iron Condor strike optimization,
visual P&L payoff curves, portfolio Greeks metrics, and position tracking.
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import numpy as np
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

from core.models import StrategySource
from dashboard.paper_engine import (
    format_inr,
    format_percent,
    get_paper_engine,
)


def _compute_iron_condor_payoff(
    spot_range: np.ndarray,
    short_put_strike: float,
    short_put_prem: float,
    long_put_strike: float,
    long_put_prem: float,
    short_call_strike: float,
    short_call_prem: float,
    long_call_strike: float,
    long_call_prem: float,
    lot_size: int = 75,
) -> np.ndarray:
    """Calculate Iron Condor P&L across a range of underlying spot prices at expiry."""
    # Put spread payoff
    short_put_pnl = short_put_prem - np.maximum(0.0, short_put_strike - spot_range)
    long_put_pnl = np.maximum(0.0, long_put_strike - spot_range) - long_put_prem
    put_spread_pnl = short_put_pnl + long_put_pnl

    # Call spread payoff
    short_call_pnl = short_call_prem - np.maximum(0.0, spot_range - short_call_strike)
    long_call_pnl = np.maximum(0.0, spot_range - long_call_strike) - long_call_prem
    call_spread_pnl = short_call_pnl + long_call_pnl

    total_pnl_per_share = put_spread_pnl + call_spread_pnl
    return total_pnl_per_share * lot_size


def render_options() -> None:
    """Render the NIFTY options strategy view."""
    engine = get_paper_engine()
    ic = engine.current_iron_condor

    # ── Page Header ──
    st.markdown(
        """
        <div style="margin-bottom: 20px;">
            <h1 style="margin: 0; font-size: 2.1rem; font-weight: 700;">NIFTY Options Strategy</h1>
            <p style="margin: 4px 0 0 0; color: #888; font-size: 0.95rem;">
                Delta-Neutral Systematic Iron Condor • Weekly Expiry Theta Harvesting • Defined Risk Wings
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Market Context Row ──
    c_spot, c_vix, c_regime, c_iv = st.columns(4)
    with c_spot:
        st.metric(
            label="NIFTY 50 Spot",
            value="24,350.00",
            delta="+110.50 (+0.45%)",
        )
    with c_vix:
        st.metric(
            label="India VIX",
            value="14.82",
            delta="-0.32 (-2.11%)",
            delta_color="inverse",
        )
    with c_regime:
        st.metric(
            label="Volatility Regime",
            value="LOW-MEDIUM",
            delta="Ideal for Condors",
            delta_color="off",
        )
    with c_iv:
        st.metric(
            label="ATM Implied Volatility",
            value="13.6%",
            delta="IVP: 58th percentile",
            delta_color="off",
        )

    st.markdown("<div style='height: 15px;'></div>", unsafe_allow_html=True)

    # ── Strategy Control Button ──
    col_act, col_info = st.columns([1.5, 3.5])
    with col_act:
        if st.button("⚡ Analyze Iron Condor", type="primary", use_container_width=True):
            with st.spinner("Optimizing 15-delta strikes and pricing current option chain..."):
                engine.analyze_options()
                st.success("Iron Condor setup optimized for current weekly expiry.")
                st.rerun()

    with col_info:
        st.markdown(
            f"""
            <div style="background: rgba(255,255,255,0.02); border: 1px solid #333; border-radius: 6px; padding: 8px 16px; display: flex; gap: 24px; align-items: center;">
                <div><span style="font-size: 0.75rem; color: #888;">STRATEGY SLOTS</span><br/><b>{engine.portfolio.options_strategy_count} / {engine.risk_policy.positions.max_options_strategies} Active</b></div>
                <div><span style="font-size: 0.75rem; color: #888;">MARGIN UTILIZATION</span><br/><b>{format_inr(engine.portfolio.options_margin_used, decimals=0)}</b></div>
                <div><span style="font-size: 0.75rem; color: #888;">MARGIN CEILING</span><br/><b>{format_inr(engine.risk_policy.capital.options_ceiling, decimals=0)}</b></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()

    # ── Iron Condor Setup & Payoff Graph ──
    st.markdown("### Iron Condor Setup Specification")

    if not ic:
        st.warning("No active Iron Condor configuration. Click 'Analyze Iron Condor' to generate setup.")
    else:
        # Legs table
        legs_data = [
            {
                "Leg Name": "Short Call",
                "Contract": f"NIFTY {ic.short_call.strike:.0f} CE",
                "Action": "SELL",
                "Premium": format_inr(ic.short_call.premium),
                "IV (%)": f"{ic.short_call.iv}%",
                "Delta": f"{ic.short_call.delta:.2f}",
                "Gamma": f"{ic.short_call.gamma:.4f}",
                "Theta (₹)": f"+₹{ic.short_call.theta * ic.lot_size:.0f}",
                "Vega (₹)": f"{ic.short_call.vega * ic.lot_size:.0f}",
            },
            {
                "Leg Name": "Long Call (Hedge)",
                "Contract": f"NIFTY {ic.long_call.strike:.0f} CE",
                "Action": "BUY",
                "Premium": format_inr(ic.long_call.premium),
                "IV (%)": f"{ic.long_call.iv}%",
                "Delta": f"{ic.long_call.delta:.2f}",
                "Gamma": f"{ic.long_call.gamma:.4f}",
                "Theta (₹)": f"-₹{abs(ic.long_call.theta) * ic.lot_size:.0f}",
                "Vega (₹)": f"{ic.long_call.vega * ic.lot_size:.0f}",
            },
            {
                "Leg Name": "Short Put",
                "Contract": f"NIFTY {ic.short_put.strike:.0f} PE",
                "Action": "SELL",
                "Premium": format_inr(ic.short_put.premium),
                "IV (%)": f"{ic.short_put.iv}%",
                "Delta": f"{ic.short_put.delta:.2f}",
                "Gamma": f"{ic.short_put.gamma:.4f}",
                "Theta (₹)": f"+₹{ic.short_put.theta * ic.lot_size:.0f}",
                "Vega (₹)": f"{ic.short_put.vega * ic.lot_size:.0f}",
            },
            {
                "Leg Name": "Long Put (Hedge)",
                "Contract": f"NIFTY {ic.long_put.strike:.0f} PE",
                "Action": "BUY",
                "Premium": format_inr(ic.long_put.premium),
                "IV (%)": f"{ic.long_put.iv}%",
                "Delta": f"{ic.long_put.delta:.2f}",
                "Gamma": f"{ic.long_put.gamma:.4f}",
                "Theta (₹)": f"-₹{abs(ic.long_put.theta) * ic.lot_size:.0f}",
                "Vega (₹)": f"{ic.long_put.vega * ic.lot_size:.0f}",
            },
        ]
        st.dataframe(pd.DataFrame(legs_data), use_container_width=True, hide_index=True)

        # Key strategy parameters
        p1, p2, p3, p4, p5 = st.columns(5)
        with p1:
            st.metric("Net Credit (Max Profit)", format_inr(ic.max_profit))
        with p2:
            st.metric("Defined Max Loss", format_inr(ic.max_loss))
        with p3:
            st.metric("Lower Breakeven", f"{ic.lower_breakeven:.0f}")
        with p4:
            st.metric("Upper Breakeven", f"{ic.upper_breakeven:.0f}")
        with p5:
            st.metric("Win Probability (POP)", f"{ic.probability_of_profit * 100:.1f}%")

        st.markdown("<div style='height: 15px;'></div>", unsafe_allow_html=True)

        # ── Greeks Summary Row ──
        st.markdown("### Portfolio Greeks Exposure (1 Lot)")
        net_delta = (ic.short_call.delta + ic.long_call.delta + ic.short_put.delta + ic.long_put.delta) * ic.lot_size
        net_gamma = (ic.short_call.gamma + ic.long_call.gamma + ic.short_put.gamma + ic.long_put.gamma) * ic.lot_size
        net_theta = (ic.short_call.theta + ic.long_call.theta + ic.short_put.theta + ic.long_put.theta) * ic.lot_size
        net_vega = (ic.short_call.vega + ic.long_call.vega + ic.short_put.vega + ic.long_put.vega) * ic.lot_size

        g1, g2, g3, g4 = st.columns(4)
        with g1:
            st.metric("Net Delta (Δ)", f"{net_delta:.2f}", "Delta Neutral")
        with g2:
            st.metric("Net Gamma (Γ)", f"{net_gamma:.4f}", "Controlled Risk")
        with g3:
            st.metric("Net Theta (Θ)", f"+{format_inr(net_theta)} / day", "Daily Decay Harvest")
        with g4:
            st.metric("Net Vega (ν)", f"{format_inr(net_vega)} / 1% IV", "Short Volatility")

        st.markdown("<div style='height: 15px;'></div>", unsafe_allow_html=True)

        # ── Interactive Plotly Payoff Diagram ──
        st.markdown("### Expiry P&L Payoff Diagram")
        current_spot = 24350.0
        spot_axis = np.linspace(23900, 24800, 250)
        payoff_vals = _compute_iron_condor_payoff(
            spot_range=spot_axis,
            short_put_strike=ic.short_put.strike,
            short_put_prem=ic.short_put.premium,
            long_put_strike=ic.long_put.strike,
            long_put_prem=ic.long_put.premium,
            short_call_strike=ic.short_call.strike,
            short_call_prem=ic.short_call.premium,
            long_call_strike=ic.long_call.strike,
            long_call_prem=ic.long_call.premium,
            lot_size=ic.lot_size,
        )

        fig_payoff = go.Figure()

        # Zero benchmark line
        fig_payoff.add_trace(
            go.Scatter(
                x=[23900, 24800],
                y=[0, 0],
                mode="lines",
                line=dict(color="#555", dash="dash", width=1),
                name="Zero P&L Baseline",
            )
        )

        # Payoff curve
        fig_payoff.add_trace(
            go.Scatter(
                x=spot_axis,
                y=payoff_vals,
                mode="lines",
                line=dict(color="#00e676", width=2.5),
                name="Iron Condor Payoff (₹)",
            )
        )

        # Vertical line for Current Spot
        fig_payoff.add_vline(
            x=current_spot,
            line_width=2,
            line_dash="dot",
            line_color="#29b6f6",
            annotation_text=f"Spot: {current_spot:,.0f}",
            annotation_position="top",
        )

        # Vertical lines for Breakevens
        fig_payoff.add_vline(
            x=ic.lower_breakeven,
            line_width=1.5,
            line_dash="dash",
            line_color="#ffb74d",
            annotation_text=f"Lower BE: {ic.lower_breakeven:,.0f}",
            annotation_position="bottom left",
        )
        fig_payoff.add_vline(
            x=ic.upper_breakeven,
            line_width=1.5,
            line_dash="dash",
            line_color="#ffb74d",
            annotation_text=f"Upper BE: {ic.upper_breakeven:,.0f}",
            annotation_position="bottom right",
        )

        fig_payoff.update_layout(
            title="NIFTY Iron Condor Expiry P&L Payoff (₹)",
            xaxis_title="NIFTY 50 Spot Price at Expiry",
            yaxis_title="Net Profit / Loss (₹)",
            height=440,
            margin=dict(l=20, r=20, t=40, b=20),
            template="plotly_dark",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_payoff, use_container_width=True)

    st.divider()

    # ── Active Options Positions ──
    st.markdown("### Active Options Positions")
    opt_positions = [
        p for p in engine.portfolio.positions
        if p.strategy_source == StrategySource.OPTIONS_IRON_CONDOR
    ]

    if not opt_positions:
        st.info("No active options strategies currently open in the paper portfolio. Approve the pending NIFTY Iron Condor proposal to initiate.")
    else:
        opt_records = []
        for p in opt_positions:
            opt_records.append({
                "Strategy": f"{p.symbol} Iron Condor",
                "Side": p.direction.value,
                "Quantity": p.quantity,
                "Net Credit": format_inr(p.entry_price),
                "Current Value": format_inr(p.current_price),
                "Unrealized P&L (₹)": format_inr(p.unrealized_pnl, show_sign=True),
                "Target Return": format_inr(p.target_price),
                "Loss Stop": format_inr(p.stop_loss),
            })
        st.dataframe(pd.DataFrame(opt_records), use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════
# Module Execution for Streamlit Page Runner
# ═══════════════════════════════════════════════════════════
render_options()
