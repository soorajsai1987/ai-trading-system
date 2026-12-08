"""
Kotak Neo Live Broker Connection View.

Allows connecting directly to Kotak Securities Trade API using
Consumer Key, UCC, Mobile, MPIN, and TOTP. Automatically syncs
live positions, cash balance, and quotes into the platform.
"""
from __future__ import annotations

import streamlit as st
from loguru import logger

from config.settings import get_settings
from data.kotak_client import get_kotak_client
from dashboard.paper_engine import format_inr, get_paper_engine


def render_kotak_connect_view() -> None:
    """Render the Kotak Neo Broker Connection dashboard page."""
    st.title("🔗 Kotak Neo Broker Integration")
    st.markdown(
        "Connect your **Kotak Neo** account using the free Kotak Trade API. "
        "Once authenticated, live portfolio positions, margins, and market quotes "
        "will sync directly into your AI Trading Control Centre."
    )

    kotak_client = get_kotak_client()
    paper_engine = get_paper_engine()
    settings = get_settings()

    # ─────────────────────────────────────────────────────────────
    # Connection Status Banner
    # ─────────────────────────────────────────────────────────────
    st.markdown("---")

    if kotak_client.is_connected:
        st.success(f"🟢 **Kotak Neo Connected** — Active Trading Session for UCC: `{kotak_client.ucc}`")

        # Fetch live limits and positions
        limits = kotak_client.get_limits()
        positions = kotak_client.get_positions()

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Available Cash", format_inr(limits.get("available_cash", 0.0)))
        with col2:
            st.metric("Collateral Value", format_inr(limits.get("collateral", 0.0)))
        with col3:
            st.metric("Open Kotak Positions", len(positions))
        with col4:
            st.metric("Broker Status", "Live API Ready")

        # Tabs for Positions and Holdings
        tab_pos, tab_holdings = st.tabs(["📋 Active Positions", "💼 Portfolio Holdings"])
        with tab_pos:
            if positions:
                st.dataframe(positions, use_container_width=True)
            else:
                st.info("No open intraday/F&O positions found in your Kotak Neo account today.")

        with tab_holdings:
            holdings = kotak_client.get_holdings()
            if holdings:
                st.dataframe(holdings, use_container_width=True)
            else:
                st.info("No delivery holdings found or holdings not active.")

        st.markdown("---")
        if st.button("🚪 Disconnect Kotak Neo", type="secondary"):
            kotak_client.logout()
            st.success("Logged out from Kotak Neo successfully.")
            st.rerun()

        return

    # ─────────────────────────────────────────────────────────────
    # Not Connected: Authentication Form
    # ─────────────────────────────────────────────────────────────
    st.warning("⚪ **Kotak Neo Disconnected** — Complete the 2-step TOTP authentication below to activate.")

    with st.expander("ℹ️ How to get your Kotak Neo Trade API Consumer Key (1-time setup)", expanded=False):
        st.markdown(
            """
            1. Log in to the [Kotak Neo Web Portal](https://neo.kotaksecurities.com) or Kotak Trade API portal.
            2. In the menu, go to **Settings / More → Trade API**.
            3. Click **Create Application** (e.g. name it `AITradingPlatform`).
            4. Copy your **Consumer Key**. *(Kotak Neo Trade API is 100% free for Kotak account holders)*.
            """
        )

    # Form inputs
    with st.form("kotak_login_form"):
        st.subheader("🔑 Enter Kotak Neo API Credentials")

        consumer_key = st.text_input(
            "Consumer Key (API Key)",
            value=st.session_state.get("kotak_consumer_key", settings.kotak_consumer_key or ""),
            type="password",
            help="Found under Settings -> Trade API on Kotak Neo portal.",
            placeholder="Paste your Consumer Key from Kotak Trade API",
        )

        col_a, col_b = st.columns(2)
        with col_a:
            mobile_number = st.text_input(
                "Registered Mobile Number",
                value=st.session_state.get("kotak_mobile", settings.kotak_mobile_number or ""),
                placeholder="e.g. 9876543210 (10 digits)",
                help="Mobile number registered with Kotak Securities.",
            )
            ucc = st.text_input(
                "Kotak Client Code (UCC)",
                value=st.session_state.get("kotak_ucc", settings.kotak_ucc or ""),
                placeholder="e.g. AB1234",
                help="Your unique 6-character client code visible on your Kotak profile.",
            )

        with col_b:
            mpin = st.text_input(
                "6-Digit Login MPIN",
                value=st.session_state.get("kotak_mpin", settings.kotak_mpin or ""),
                type="password",
                max_chars=6,
                placeholder="••••••",
                help="The 6-digit MPIN you use to unlock Kotak Neo app.",
            )
            totp = st.text_input(
                "Current 6-Digit TOTP",
                max_chars=6,
                placeholder="e.g. 123456",
                help="Current one-time code from your Google/Microsoft Authenticator app.",
            )

        remember_keys = st.checkbox("Remember Consumer Key & UCC in session", value=True)

        submitted = st.form_submit_button("🚀 Authenticate & Connect Kotak Neo", type="primary", use_container_width=True)

        if submitted:
            # Basic validation
            if not consumer_key:
                st.error("Please enter your Consumer Key.")
            elif not mobile_number:
                st.error("Please enter your registered mobile number.")
            elif not ucc:
                st.error("Please enter your Kotak Client Code (UCC).")
            elif not mpin or len(mpin) != 6:
                st.error("MPIN must be exactly 6 digits.")
            elif not totp or len(totp) != 6:
                st.error("Please enter the current 6-digit TOTP from your authenticator app.")
            else:
                with st.spinner("Connecting to Kotak Neo Trade API (TOTP & MPIN validation)..."):
                    success, msg = kotak_client.login(
                        consumer_key=consumer_key,
                        mobile_number=mobile_number,
                        ucc=ucc,
                        mpin=mpin,
                        totp=totp,
                    )

                if success:
                    if remember_keys:
                        st.session_state["kotak_consumer_key"] = consumer_key
                        st.session_state["kotak_mobile"] = mobile_number
                        st.session_state["kotak_ucc"] = ucc
                        st.session_state["kotak_mpin"] = mpin

                    st.success(msg)
                    logger.info(f"User authenticated Kotak Neo for UCC {ucc}")

                    # Sync cash into paper engine if available
                    limits = kotak_client.get_limits()
                    available_cash = limits.get("available_cash", 0.0)
                    if available_cash > 0:
                        paper_engine.portfolio.available_capital = available_cash
                        st.toast(f"Synchronized Kotak Neo balance: {format_inr(available_cash)}")

                    st.rerun()
                else:
                    st.error(f"Authentication failed: {msg}")
                    st.info(
                        "Tips: Verify that your TOTP has not expired on your Authenticator app, "
                        "ensure your Mobile number is linked to Kotak Neo, and check your MPIN."
                    )


if __name__ == "__main__":
    render_kotak_connect_view()
else:
    render_kotak_connect_view()
