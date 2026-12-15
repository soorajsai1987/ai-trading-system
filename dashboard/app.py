"""
Main Streamlit Application Entrypoint for the AI Trading Control Centre.

Configures application layout, multi-page routing via st.navigation,
system-wide status monitoring in the sidebar, and paper trading state management.
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import streamlit as st

# Ensure project root is available on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure dashboard directory is on sys.path
DASHBOARD_DIR = Path(__file__).resolve().parent
if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

from dashboard.paper_engine import (
    PaperTradingEngine,
    format_inr,
    format_percent,
    get_paper_engine,
)

# ═══════════════════════════════════════════════════════════
# Streamlit Page Configuration
# ═══════════════════════════════════════════════════════════

st.set_page_config(
    page_title="AI Trading Control Centre",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ═══════════════════════════════════════════════════════════
# Multi-page Navigation Setup
# ═══════════════════════════════════════════════════════════

views_dir = Path(__file__).parent / "views"

overview_page = st.Page(
    str(views_dir / "overview.py"),
    title="Overview",
    icon="📊",
    default=True,
)
approvals_page = st.Page(
    str(views_dir / "approvals.py"),
    title="Trade Approvals",
    icon="🛡️",
)
equity_page = st.Page(
    str(views_dir / "equity.py"),
    title="Equity Strategy",
    icon="📈",
)
swing_trading_page = st.Page(
    str(views_dir / "swing_trading.py"),
    title="Swing Trading",
    icon="🌊",
)
intraday_trading_page = st.Page(
    str(views_dir / "intraday_trading.py"),
    title="Intraday Trading",
    icon="💹",
)
intraday_page = st.Page(
    str(views_dir / "intraday.py"),
    title="Intraday Scanner",
    icon="⚡",
)
pattern_screens_page = st.Page(
    str(views_dir / "pattern_screens.py"),
    title="Banana Pattern",
    icon="🍌",
)
getmarket_strength_page = st.Page(
    str(views_dir / "getmarket_strength.py"),
    title="GetMarket Strength",
    icon="💪",
)
options_page = st.Page(
    str(views_dir / "options.py"),
    title="Options Strategy",
    icon="🎯",
)
performance_page = st.Page(
    str(views_dir / "performance.py"),
    title="Performance",
    icon="📊",
)
risk_page = st.Page(
    str(views_dir / "risk.py"),
    title="Risk Monitor",
    icon="⚠️",
)
kotak_page = st.Page(
    str(views_dir / "kotak_connect.py"),
    title="Kotak Neo Connect",
    icon="🔗",
)

# Organize pages into logical navigation sections
pg = st.navigation(
    {
        "Control Centre": [overview_page, approvals_page],
        "Strategy Engines": [equity_page, swing_trading_page, intraday_trading_page, intraday_page, pattern_screens_page, getmarket_strength_page, options_page],
        "Governance & Analytics": [performance_page, risk_page],
        "Broker Integration": [kotak_page],
    }
)


# ═══════════════════════════════════════════════════════════
# Global Sidebar: Status Indicators & Quick Controls
# ═══════════════════════════════════════════════════════════

def render_sidebar() -> None:
    """Render the global system status indicators in the sidebar."""
    engine = get_paper_engine()

    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 4px 0px 12px 0px;">
                <h2 style="margin: 0; font-size: 1.35rem; font-weight: 700;">AI Trading System</h2>
                <span style="font-size: 0.8rem; color: #888; letter-spacing: 0.5px;">ZERODHA KITE QUANT DESK</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # ── Mode Indicator Card ──
        st.markdown(
            """
            <div style="background-color: rgba(38, 166, 154, 0.12); border-left: 4px solid #26a69a; padding: 10px 12px; border-radius: 4px; margin-bottom: 12px;">
                <div style="display: flex; align-items: center; justify-content: space-between;">
                    <span style="font-weight: 600; font-size: 0.85rem; color: #26a69a;">PAPER TRADING</span>
                    <span style="font-size: 0.75rem; background: #26a69a; color: white; padding: 1px 6px; border-radius: 10px; font-weight: bold;">ACTIVE</span>
                </div>
                <div style="font-size: 0.75rem; color: #888; margin-top: 4px;">Zero live capital risk • Kite API Mock</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("### System Telemetry")

        # Kotak Neo Broker Status
        try:
            from data.kotak_client import get_kotak_client
            kotak = get_kotak_client()
            if kotak.is_connected:
                st.markdown(f"🟢 **Kotak Neo Live** (`{kotak.ucc}`)")
            else:
                st.caption("Broker Link: ⚪ Kotak Neo Offline")
        except Exception:
            pass

        # Telemetry Status Rows
        c1, c2 = st.columns([1, 1])
        with c1:
            st.caption("Market Feed")
            st.markdown("🟢 **Connected**")
        with c2:
            st.caption("Risk Engine")
            if engine.system_status.circuit_breaker_triggered:
                st.markdown("🔴 **HALTED**")
            else:
                st.markdown("🟢 **Active**")

        c3, c4 = st.columns([1, 1])
        with c3:
            st.caption("Equity Slots")
            eq_count = engine.portfolio.equity_position_count
            eq_max = engine.risk_policy.positions.max_equity_positions
            st.markdown(f"**{eq_count} / {eq_max}**")
        with c4:
            st.caption("Options Slots")
            opt_count = engine.portfolio.options_strategy_count
            opt_max = engine.risk_policy.positions.max_options_strategies
            st.markdown(f"**{opt_count} / {opt_max}**")

        st.divider()

        # ── Pending Approvals Callout ──
        pending_count = len(engine.proposals)
        if pending_count > 0:
            st.markdown(
                f"""
                <div style="background-color: rgba(255, 152, 0, 0.15); border: 1px solid #ff9800; border-radius: 6px; padding: 10px; text-align: center; margin-bottom: 15px;">
                    <span style="font-size: 1.1rem; font-weight: 700; color: #ff9800;">⚠️ {pending_count} Action Required</span>
                    <p style="font-size: 0.78rem; margin: 4px 0 0 0; color: #ccc;">Trade proposals waiting for human approval decision.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # ── Quick Portfolio Snapshot ──
        st.markdown("### Portfolio At A Glance")
        st.metric(
            label="Total Equity",
            value=format_inr(engine.portfolio.total_capital),
            delta=format_inr(engine.portfolio.total_pnl_today, show_sign=True),
        )

        c_dep, c_avl = st.columns(2)
        with c_dep:
            st.caption("Deployed")
            st.write(format_inr(engine.portfolio.deployed_capital, decimals=0))
        with c_avl:
            st.caption("Available Cash")
            st.write(format_inr(engine.portfolio.available_capital, decimals=0))

        st.divider()

        # ── Quick Testing Controls ──
        with st.expander("🛠️ Developer Tools", expanded=False):
            st.caption("Simulate system events for testing:")
            if st.button("➕ Generate Test Proposal", use_container_width=True):
                new_prop = engine.generate_mock_proposal()
                st.success(f"Generated {new_prop.symbol} proposal!")
                st.rerun()

            if st.button(
                "⚡ Toggle Circuit Breaker",
                use_container_width=True,
                type="secondary",
            ):
                is_tripped = engine.toggle_circuit_breaker()
                if is_tripped:
                    st.error("Circuit breaker TRIPPED!")
                else:
                    st.success("Circuit breaker RESET.")
                st.rerun()

            st.caption(f"Last sync: {datetime.now().strftime('%H:%M:%S')}")


# ═══════════════════════════════════════════════════════════
# Application Entrypoint
# ═══════════════════════════════════════════════════════════

# Render sidebar telemetry on every view run
render_sidebar()

# Route and execute active page
pg.run()
