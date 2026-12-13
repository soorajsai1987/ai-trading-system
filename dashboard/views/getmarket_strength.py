"""
GetMarket Strength (#india) — RS Stock Screener, Market Pulse, Sector Rotation,
Scan Board, Strategy Backtests, and Learning Track for Indian Equities (NSE).
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from dashboard.paper_engine import get_paper_engine
from dashboard.views.stock_news_links import render_stock_news_hub
from strategies.equity.market_strength_engine import (
    GetMarketStrengthEngine,
    IndexQuoteCard,
    MarketPulseBreadth,
    RotationQuadrant,
    ScanBoardCard,
    SectorStrengthCard,
    StockStrengthRow,
    WeinsteinStage,
)


@st.cache_resource(ttl=1800, show_spinner=False)
def _get_cached_live_bundle() -> dict[str, Any]:
    """Compute and cache GetMarket Strength universe across sessions (30m TTL)."""
    return _load_gms_bundle(force_refresh=False)


def _load_gms_bundle(force_refresh: bool = False) -> dict[str, Any]:
    """Fetch live NSE indices + stock histories and compute all GetMarket Strength metrics."""
    idx_map, stk_map, is_live = GetMarketStrengthEngine.fetch_live_histories(
        force_refresh=force_refresh,
        period="2y",
    )
    engine = GetMarketStrengthEngine()
    analysis = engine.analyze_market(idx_map, stk_map)
    return {
        "index_histories": idx_map,
        "stock_histories": stk_map,
        "is_live": is_live,
        "loaded_at": time.time(),
        **analysis,
    }


def _render_breadth_gauge(breadth: MarketPulseBreadth) -> go.Figure:
    """Render 180-degree Market Breadth semicircle gauge (red -> amber -> green)."""
    val = breadth.pct_above_50dma
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=val,
            number={"suffix": "%", "font": {"size": 28}},
            title={
                "text": f"Market Breadth (Above 50-DMA) · <b>{breadth.regime_label}</b>",
                "font": {"size": 13, "color": "#cccccc"},
            },
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#666"},
                "bar": {"color": "#ffffff", "thickness": 0.22},
                "bgcolor": "rgba(0,0,0,0)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 35], "color": "#c0483f"},
                    {"range": [35, 65], "color": "#c98a1c"},
                    {"range": [65, 100], "color": "#2f8f5b"},
                ],
                "threshold": {
                    "line": {"color": "#ffffff", "width": 3},
                    "thickness": 0.85,
                    "value": val,
                },
            },
        )
    )
    fig.update_layout(
        height=210,
        margin=dict(l=16, r=16, t=42, b=10),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def _render_spotlight_chart(
    stock_df: pd.DataFrame,
    nifty_df: pd.DataFrame,
    row: StockStrengthRow,
) -> go.Figure:
    """Render Spotlight chart: 6-month daily candlesticks + 50-SMA + Volume + RS line vs Nifty."""
    tail_n = min(126, len(stock_df))
    sub = stock_df.tail(tail_n).copy()
    sub["sma50"] = stock_df["close"].rolling(50, min_periods=1).mean().tail(tail_n)

    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.56, 0.18, 0.26],
        subplot_titles=(
            f"{row.symbol} ({row.company_name}) · 50-DMA",
            "Volume",
            "RS Line vs Nifty 50",
        ),
    )

    fig.add_trace(
        go.Candlestick(
            x=sub["timestamp"],
            open=sub["open"],
            high=sub["high"],
            low=sub["low"],
            close=sub["close"],
            name="Price",
            showlegend=False,
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=sub["timestamp"], y=sub["sma50"],
            mode="lines", line=dict(color="#42a5f5", width=1.6),
            name="50-DMA", showlegend=False,
        ),
        row=1, col=1,
    )

    vol_colors = ["#2f8f5b" if c >= o else "#c0483f" for o, c in zip(sub["open"], sub["close"])]
    fig.add_trace(
        go.Bar(x=sub["timestamp"], y=sub["volume"], marker=dict(color=vol_colors), showlegend=False),
        row=2, col=1,
    )

    # RS line vs Nifty
    if not nifty_df.empty:
        s_idx = sub.set_index("timestamp")["close"]
        b_idx = nifty_df.set_index("timestamp")["close"]
        aligned = pd.concat([s_idx.rename("s"), b_idx.rename("b")], axis=1).dropna()
        if not aligned.empty:
            rs_line = (aligned["s"] / aligned["b"]) / max(1e-9, float(aligned["s"].iloc[0] / aligned["b"].iloc[0])) * 100.0
            fig.add_trace(
                go.Scatter(
                    x=rs_line.index, y=rs_line.values,
                    mode="lines", line=dict(color="#64b5f6", width=1.8),
                    name="RS vs Nifty", showlegend=False,
                ),
                row=3, col=1,
            )
            fig.add_hline(
                y=float(rs_line.max()),
                line_dash="dot",
                line_color="#888",
                annotation_text="High",
                row=3, col=1,
            )

    fig.update_layout(
        height=410,
        margin=dict(l=8, r=8, t=28, b=8),
        template="plotly_dark",
        xaxis_rangeslider_visible=False,
    )
    return fig


def _quadrant_pill_html(q: RotationQuadrant) -> str:
    colors = {
        RotationQuadrant.LEADING: ("#1b5e20", "#a5d6a7"),
        RotationQuadrant.IMPROVING: ("#1565c0", "#90caf9"),
        RotationQuadrant.WEAKENING: ("#b26a00", "#ffe082"),
        RotationQuadrant.LAGGING: ("#8e2424", "#ef9a9a"),
    }
    bg, fg = colors.get(q, ("#424242", "#e0e0e0"))
    return (
        f"<span style='background:{bg}; color:{fg}; padding:2px 8px; "
        f"border-radius:10px; font-size:0.74rem; font-weight:600;'>{q.value}</span>"
    )


def _propose_stock(row: StockStrengthRow) -> None:
    engine = get_paper_engine()
    if any(p.symbol == row.symbol for p in engine.proposals):
        st.warning(f"A proposal for {row.symbol} is already active in Trade Approvals.")
        return
    prop = GetMarketStrengthEngine.build_trade_proposal(row)
    engine.proposals.insert(0, prop)
    engine.system_status.pending_approvals = len(engine.proposals)
    st.success(f"Sent {row.symbol} (RS {row.rs_rating}) to Trade Approvals Gate!")
    st.toast(f"Proposal for {row.symbol} added to Trade Approvals!", icon="🛡️")


def _render_stock_detail_panel(
    row: StockStrengthRow,
    stock_df: pd.DataFrame,
    nifty_df: pd.DataFrame,
    key_prefix: str,
) -> None:
    """Render full Candlestick (50/200-DMA) + Volume + RS Line chart and complete metrics for a clicked stock."""
    if stock_df.empty:
        return

    with st.container(border=True):
        h_left, h_right = st.columns([3.2, 1.3])
        with h_left:
            chg_col = "#2f8f5b" if row.change_1d_pct >= 0 else "#c0483f"
            flags_str = " · ".join(f"`{fl}`" for fl in row.flags) if row.flags else "`Leader`"
            st.markdown(
                f"#### 📈 **{row.symbol}** — {row.company_name} "
                f"<span style='color:#9e9e9e; font-size:0.9rem;'>({row.sector})</span>",
                unsafe_allow_html=True,
            )
            st.markdown(
                f"**Close:** `₹{row.close:,.2f}` (<span style='color:{chg_col}; font-weight:700;'>{row.change_1d_pct:+.2f}%</span>) "
                f"• **RS:** `{row.rs_rating}/99` (`{row.rs_delta:+d}` 5D) • **{row.stage.value}** • "
                f"**Trend Template:** `{row.trend_template_score}/8` • {flags_str}",
                unsafe_allow_html=True,
            )
        with h_right:
            win_days = st.radio(
                "Chart Window",
                options=[63, 126, 252],
                index=1,
                format_func=lambda d: "3M" if d == 63 else ("6M" if d == 126 else "1Y"),
                horizontal=True,
                key=f"{key_prefix}_win_{row.symbol}",
                label_visibility="collapsed",
            )

        last_bar = stock_df.iloc[-1]
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Open / High", f"₹{float(last_bar['open']):,.1f}", delta=f"H ₹{float(last_bar['high']):,.1f}", delta_color="off")
        m2.metric("Low / Volume", f"₹{float(last_bar['low']):,.1f}", delta=f"{int(last_bar['volume']):,} vol", delta_color="off")
        m3.metric("1M Return", f"{row.return_1m_pct:+.1f}%")
        m4.metric("3M Return", f"{row.return_3m_pct:+.1f}%")
        m5.metric("From 52W High", f"{row.from_52w_high_pct:+.1f}%")
        m6.metric("RS Rating", f"{row.rs_rating} / 99", delta=f"{row.rs_delta:+d} (5D)")

        # Full Candlestick + 50-DMA + 200-DMA + Volume + RS Line
        tail_n = min(win_days, len(stock_df))
        sub = stock_df.tail(tail_n).copy()
        closes_all = stock_df["close"].astype(float)
        sub["sma50"] = closes_all.rolling(50, min_periods=1).mean().tail(tail_n)
        sub["sma200"] = closes_all.rolling(200, min_periods=1).mean().tail(tail_n)

        fig = make_subplots(
            rows=3, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.04,
            row_heights=[0.56, 0.18, 0.26],
            subplot_titles=(f"{row.symbol} Price · 50-DMA (Blue) · 200-DMA (Red)", "Volume", "RS Line vs Nifty 50"),
        )
        fig.add_trace(
            go.Candlestick(
                x=sub["timestamp"], open=sub["open"], high=sub["high"], low=sub["low"], close=sub["close"],
                name="Price", showlegend=False,
            ),
            row=1, col=1,
        )
        fig.add_trace(go.Scatter(x=sub["timestamp"], y=sub["sma50"], mode="lines", line=dict(color="#42a5f5", width=1.5), name="50-DMA"), row=1, col=1)
        fig.add_trace(go.Scatter(x=sub["timestamp"], y=sub["sma200"], mode="lines", line=dict(color="#ef5350", width=1.5), name="200-DMA"), row=1, col=1)

        vol_cols = ["#2f8f5b" if c >= o else "#c0483f" for o, c in zip(sub["open"], sub["close"])]
        fig.add_trace(go.Bar(x=sub["timestamp"], y=sub["volume"], marker=dict(color=vol_cols), showlegend=False), row=2, col=1)

        if not nifty_df.empty:
            s_idx = sub.set_index("timestamp")["close"]
            b_idx = nifty_df.set_index("timestamp")["close"]
            aligned = pd.concat([s_idx.rename("s"), b_idx.rename("b")], axis=1).dropna()
            if not aligned.empty:
                rs_line = (aligned["s"] / aligned["b"]) / max(1e-9, float(aligned["s"].iloc[0] / aligned["b"].iloc[0])) * 100.0
                fig.add_trace(go.Scatter(x=rs_line.index, y=rs_line.values, mode="lines", line=dict(color="#64b5f6", width=1.8), name="RS Line", showlegend=False), row=3, col=1)

        fig.update_layout(
            height=450,
            margin=dict(l=8, r=8, t=28, b=8),
            template="plotly_dark",
            xaxis_rangeslider_visible=False,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig, use_container_width=True, key=f"{key_prefix}_plt_{row.symbol}")

        a1, a2 = st.columns([1.2, 2.5])
        with a1:
            if st.button(f"🚀 Push {row.symbol} to Trade Approvals", key=f"{key_prefix}_prop_{row.symbol}", type="primary", use_container_width=True):
                _propose_stock(row)
        with a2:
            stop_p = round(row.close * 0.94, 2)
            tgt_p = round(row.close + 2.5 * (row.close - stop_p), 2)
            st.caption(
                f"Risk-sized CNC swing estimate (max ₹2,500 risk): Entry `₹{row.close:,.2f}` · "
                f"Stop `₹{stop_p:,.2f}` (-6%) · Target `₹{tgt_p:,.2f}` (2.5R)"
            )

        render_stock_news_hub(row.symbol, company_name=row.company_name, key_prefix=f"gms_{key_prefix}_{row.symbol}", expanded=True)


def _render_clickable_stock_table(
    rows: list[StockStrengthRow],
    stock_histories: dict[str, pd.DataFrame],
    nifty_df: pd.DataFrame,
    table_key: str,
    include_sector: bool = True,
) -> None:
    """Render a clickable single-row-select dataframe that opens _render_stock_detail_panel on click."""
    if not rows:
        st.info("No stocks to display.")
        return

    st.caption("💡 **Click any stock button below, tick a row's left checkbox, or use the dropdown** to view its Candlestick + 50/200-DMA + RS chart & full details.")

    sym_options = [r.symbol for r in rows]
    select_key = f"{table_key}_select"
    prev_row_key = f"{table_key}_last_tbl_row"

    if st.session_state.get(select_key) not in sym_options:
        st.session_state[select_key] = sym_options[0]

    # One-click symbol buttons for top stocks in the current list
    quick_rows = rows[:6]
    qcols = st.columns(len(quick_rows))
    for qi, qrow in enumerate(quick_rows):
        with qcols[qi]:
            is_curr = st.session_state.get(select_key) == qrow.symbol
            if st.button(
                f"📈 {qrow.symbol} ({qrow.rs_rating})",
                key=f"{table_key}_qbtn_{qrow.symbol}",
                type="primary" if is_curr else "secondary",
                use_container_width=True,
            ):
                st.session_state[select_key] = qrow.symbol
                st.rerun()

    # Cap very large tables (e.g., 500-stock Scanner) to keep browser grid rendering snappy
    display_rows = rows
    if len(rows) > 100:
        limit_choice = st.radio(
            "Table Rows Shown:",
            options=[100, 250, len(rows)],
            index=0,
            horizontal=True,
            format_func=lambda v: f"All {v}" if v == len(rows) else f"Top {v} (by RS)",
            key=f"{table_key}_row_limit",
        )
        display_rows = rows[:limit_choice]

    records = []
    for idx, r in enumerate(display_rows):
        rec: dict[str, Any] = {
            "#": idx + 1,
            "Symbol": r.symbol,
            "Company": r.company_name,
        }
        if include_sector:
            rec["Sector"] = r.sector
        rec.update({
            "Close (₹)": round(r.close, 2),
            "1D %": f"{r.change_1d_pct:+.2f}%",
            "1M %": f"{r.return_1m_pct:+.1f}%",
            "3M %": f"{r.return_3m_pct:+.1f}%",
            "From High": f"{r.from_52w_high_pct:+.1f}%",
            "RS": r.rs_rating,
            "Stage": r.stage.value,
            "TT": f"{r.trend_template_score}/8",
            "Flags": " ".join(r.flags) or "—",
            "6M Trend": r.sparkline_6m,
        })
        records.append(rec)

    event = st.dataframe(
        pd.DataFrame(records),
        use_container_width=True,
        height=300,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key=f"{table_key}_tbl",
        column_config={
            "RS": st.column_config.ProgressColumn("RS", min_value=1, max_value=99, format="%d"),
            "6M Trend": st.column_config.LineChartColumn("6 Months"),
        },
    )

    selected_row_idx: int | None = None
    if event and getattr(event, "selection", None) and event.selection.rows:
        selected_row_idx = int(event.selection.rows[0])

    if selected_row_idx is None:
        st.session_state[prev_row_key] = None
    elif 0 <= selected_row_idx < len(display_rows) and selected_row_idx != st.session_state.get(prev_row_key):
        st.session_state[prev_row_key] = selected_row_idx
        st.session_state[select_key] = display_rows[selected_row_idx].symbol

    chosen_sym = st.selectbox(
        "Inspect Stock Chart & Details:",
        options=sym_options,
        key=select_key,
        format_func=lambda s: f"{s} — {next(x.company_name for x in rows if x.symbol == s)} (RS {next(x.rs_rating for x in rows if x.symbol == s)})",
    )
    chosen_row = next(r for r in rows if r.symbol == chosen_sym)
    _render_stock_detail_panel(chosen_row, stock_histories.get(chosen_sym, pd.DataFrame()), nifty_df, key_prefix=table_key)


def render_getmarket_strength_view() -> None:
    """Render the full GetMarket Strength (#india) dashboard."""
    st.title("📊 GetMarket Strength — India")
    st.caption("Relative-strength ranks, Stage 2 momentum, Sector Rotation (RRG), Today's Scan Board & Point-in-Time Backtests for NSE equities.")

    with st.spinner("Loading live Nifty 500 universe (~500 NSE stocks)..."):
        bundle = _get_cached_live_bundle()
    if not bundle.get("is_live") or len(bundle.get("stocks", [])) < 100:
        _get_cached_live_bundle.clear()
        bundle = _load_gms_bundle(force_refresh=False)

    indices: list[IndexQuoteCard] = bundle["indices"]
    breadth: MarketPulseBreadth = bundle["breadth"]
    stocks: list[StockStrengthRow] = bundle["stocks"]
    scan_board: list[ScanBoardCard] = bundle["scan_board"]
    sectors: list[SectorStrengthCard] = bundle["sectors"]
    stock_histories: dict[str, pd.DataFrame] = bundle["stock_histories"]
    nifty_df: pd.DataFrame = bundle["index_histories"].get("Nifty 50", pd.DataFrame())
    is_live: bool = bundle["is_live"]

    c_top1, c_top2 = st.columns([4.2, 1])
    with c_top1:
        status_dot = "🟢 Live NSE Close Data (Nifty 500 Index)" if is_live else "🟡 Offline Baseline Mode (Nifty 500)"
        st.markdown(
            f"`{status_dot}` • **{breadth.stocks_ranked} stocks ranked** • Updated **{breadth.as_of_date}** • "
            f"*Screen results only, for research and education.*"
        )
    with c_top2:
        if st.button("🔄 Refresh Pulse", use_container_width=True):
            with st.spinner("Refreshing live Nifty 500 universe (~500 stocks)..."):
                _get_cached_live_bundle.clear()
                GetMarketStrengthEngine.fetch_live_histories(force_refresh=True, period="2y")
                st.session_state["gms_bt_cache"] = {}
                st.rerun()

    section_options = [
        "💓 Market Pulse (#india)",
        "🔎 Scanner",
        "🔄 Sector Rotation",
        "📋 Scans",
        "⏮️ Backtests",
        "📘 Learn",
    ]
    active_section = st.radio(
        "Section",
        options=section_options,
        horizontal=True,
        label_visibility="collapsed",
        key="gms_active_section",
    )
    st.markdown("---")

    # ═════════════════════════════════════════════════════════════
    # TAB 1: Market Pulse (#india)
    # ═════════════════════════════════════════════════════════════
    if active_section == "💓 Market Pulse (#india)":
        hero_left, hero_right = st.columns([1.15, 1.35])

        with hero_left:
            st.markdown("## Find the stocks that lead the market")
            st.markdown(
                "Relative-strength ranks for liquid NSE stocks, sectors and industries, refreshed after each close."
            )
            st.plotly_chart(_render_breadth_gauge(breadth), use_container_width=True)

            # Live Search across stocks, sectors, scans
            search_term = st.text_input(
                "Search stocks, sectors and scans",
                placeholder="e.g. INFY, CUPID, Textiles, Cup with handle",
                key="gms_hero_search",
            )
            if search_term.strip():
                q = search_term.strip().lower()
                matched_stks = [s for s in stocks if q in s.symbol.lower() or q in s.company_name.lower() or q in s.sector.lower()][:5]
                matched_scns = [sc for sc in scan_board if q in sc.name.lower()][:3]
                if matched_stks or matched_scns:
                    with st.container(border=True):
                        for ms in matched_stks:
                            c_s1, c_s2 = st.columns([3.5, 1])
                            with c_s1:
                                st.markdown(f"**{ms.symbol}** · {ms.company_name} ({ms.sector}) — `RS {ms.rs_rating}` · `₹{ms.close:,.2f}` ({ms.change_1d_pct:+.2f}%)")
                            with c_s2:
                                if st.button("Chart ↗", key=f"srch_{ms.symbol}", use_container_width=True):
                                    st.session_state["gms_spotlight_sym"] = ms.symbol
                                    st.rerun()
                        for mc in matched_scns:
                            c_sc1, c_sc2 = st.columns([3.5, 1])
                            with c_sc1:
                                st.markdown(f"📋 **{mc.name}** · `{mc.match_count} stocks` ({mc.filter_rule})")
                            with c_sc2:
                                if st.button("Open ▾", key=f"srch_sc_{mc.name}", use_container_width=True):
                                    st.session_state["gms_active_board_scan"] = mc.name
                                    st.rerun()
                else:
                    st.caption("No matching stocks, sectors, or scans.")

        with hero_right:
            # Top 5 RS Spotlight candidates within 12% of 52W high
            spotlight_pool = [s for s in stocks if s.from_52w_high_pct >= -12.0][:5]
            if not spotlight_pool:
                spotlight_pool = stocks[:5]

            stock_by_sym = {s.symbol: s for s in stocks}
            if "gms_spotlight_sym" not in st.session_state or st.session_state["gms_spotlight_sym"] not in stock_by_sym:
                st.session_state["gms_spotlight_sym"] = spotlight_pool[0].symbol

            with st.container(border=True):
                st.caption("✨ **Stock Spotlight** · Click any leader (or select from Search / Scans below) · screen output, not advice")
                chip_cols = st.columns(len(spotlight_pool))
                for idx_c, sp_row in enumerate(spotlight_pool):
                    with chip_cols[idx_c]:
                        is_sel = sp_row.symbol == st.session_state["gms_spotlight_sym"]
                        if st.button(
                            sp_row.symbol,
                            key=f"spot_{sp_row.symbol}",
                            type="primary" if is_sel else "secondary",
                            use_container_width=True,
                        ):
                            st.session_state["gms_spotlight_sym"] = sp_row.symbol
                            st.rerun()

                active_spot = stock_by_sym[st.session_state["gms_spotlight_sym"]]
                chg_c = "#2f8f5b" if active_spot.change_1d_pct >= 0 else "#c0483f"
                badge_bits = [f"<b>{active_spot.stage.value}</b>", f"<b>Trend template {active_spot.trend_template_score}/8</b>"]
                if active_spot.rs_line_new_high:
                    badge_bits.append("<b>RS line new high</b>")

                st.markdown(
                    f"<div style='display:flex; justify-content:space-between; align-items:center; margin:6px 0;'>"
                    f"<div><span style='font-size:1.25rem; font-weight:800;'>{active_spot.symbol}</span> "
                    f"<span style='background:#2f8f5b; color:#fff; padding:2px 8px; border-radius:10px; font-size:0.75rem; font-weight:700;'>RS {active_spot.rs_rating}</span> "
                    f"<span style='color:#aaa; font-size:0.84rem; margin-left:6px;'>{' · '.join(badge_bits)}</span></div>"
                    f"<div><b style='font-size:1.1rem;'>₹{active_spot.close:,.2f}</b> "
                    f"<span style='color:{chg_c}; font-weight:600;'>({active_spot.change_1d_pct:+.2f}%)</span></div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

                sm1, sm2, sm3 = st.columns(3)
                sm1.metric("1M Return", f"{active_spot.return_1m_pct:+.1f}%")
                sm2.metric("3M Return", f"{active_spot.return_3m_pct:+.1f}%")
                sm3.metric("From 52W High", f"{active_spot.from_52w_high_pct:+.1f}%")

                st.plotly_chart(
                    _render_spotlight_chart(stock_histories[active_spot.symbol], nifty_df, active_spot),
                    use_container_width=True,
                )
                if st.button(f"🚀 Propose Trade for {active_spot.symbol}", key="spot_propose", type="primary", use_container_width=True):
                    _propose_stock(active_spot)

        st.markdown("---")
        # Strongest Sectors Right Now
        st.markdown("### 💪 Strongest Sectors Right Now")
        if "gms_active_sector" not in st.session_state:
            st.session_state["gms_active_sector"] = None
        sec_cols = st.columns(min(5, max(1, len(sectors[:5]))))
        for i, sec in enumerate(sectors[:5]):
            with sec_cols[i]:
                with st.container(border=True):
                    st.markdown(f"**{sec.sector}**")
                    st.markdown(
                        f"RS **{sec.rs_rating}** &nbsp; {_quadrant_pill_html(sec.quadrant)}",
                        unsafe_allow_html=True,
                    )
                    st.progress(min(100, max(1, sec.rs_rating)) / 100.0)
                    st.caption(f"Stage 2: **{sec.stage_2_pct:.0f}%** • **{sec.stock_count}** stocks • Top: **{sec.top_stock}**")
                    is_sec_open = st.session_state.get("gms_active_sector") == sec.sector
                    if st.button(
                        "Hide Stocks ▴" if is_sec_open else f"View {sec.stock_count} Stocks ▾",
                        key=f"sec_btn_{sec.sector}",
                        type="primary" if is_sec_open else "secondary",
                        use_container_width=True,
                    ):
                        st.session_state["gms_active_sector"] = None if is_sec_open else sec.sector
                        st.rerun()

        active_sec_name = st.session_state.get("gms_active_sector")
        if active_sec_name:
            sec_stocks = [s for s in stocks if s.sector == active_sec_name]
            with st.container(border=True):
                c_sh1, c_sh2 = st.columns([4, 1])
                c_sh1.markdown(f"#### 📂 **{active_sec_name}** — All {len(sec_stocks)} Nifty 500 Stocks")
                if c_sh2.button("✖ Close", key="sec_close_btn", use_container_width=True):
                    st.session_state["gms_active_sector"] = None
                    st.rerun()
                _render_clickable_stock_table(
                    sec_stocks,
                    stock_histories,
                    nifty_df,
                    table_key=f"sec_tbl_{active_sec_name}",
                    include_sector=False,
                )

        st.markdown("---")
        # Market Today (5 Indices + 4 Breadth Metrics)
        st.markdown("### 🏛️ Market Today")
        idx_cols = st.columns(5)
        for i, idx_card in enumerate(indices[:5]):
            with idx_cols[i]:
                st.metric(
                    idx_card.name,
                    f"{idx_card.price:,.2f}",
                    delta=f"{idx_card.change_1d_pct:+.2f}%",
                )

        br_cols = st.columns(4)
        br_cols[0].metric("Advancing · Declining", f"{breadth.advancing} · {breadth.declining}", delta=f"{breadth.stocks_ranked} ranked")
        br_cols[1].metric("Above 50-Day Avg", f"{breadth.pct_above_50dma:.0f}%", delta=breadth.regime_label)
        br_cols[2].metric("Above 200-Day Avg", f"{breadth.pct_above_200dma:.0f}%", delta="Long-term trend")
        br_cols[3].metric("52-Week Highs · Lows", f"{breadth.new_52w_highs} · {breadth.new_52w_lows}", delta="New extremes")

        st.markdown("---")
        # Today's Scan Board (8 Clickable Scans -> loads full matching table inline)
        st.markdown(f"### 📌 Today's Scan Board  *(As of {breadth.as_of_date})*")
        if "gms_active_board_scan" not in st.session_state:
            # Default-open first non-empty scan so user immediately sees loaded scan stocks
            first_match = next((sc.name for sc in scan_board if sc.match_count > 0), scan_board[0].name if scan_board else None)
            st.session_state["gms_active_board_scan"] = first_match

        board_filter = st.radio("Filter scan board:", options=["All scans", "Breakouts", "Trend"], horizontal=True, key="gms_board_filter")
        shown_scans = scan_board if board_filter == "All scans" else [
            sc for sc in scan_board if (board_filter == "Breakouts" and sc.category == "Breakout") or (board_filter == "Trend" and sc.category == "Trend")
        ]

        for i in range(0, len(shown_scans), 4):
            row_cols = st.columns(4)
            for j in range(4):
                if i + j >= len(shown_scans):
                    break
                sc = shown_scans[i + j]
                with row_cols[j]:
                    with st.container(border=True):
                        badge_col = "#c98a1c" if sc.category == "Breakout" else "#3a6fb0"
                        st.markdown(
                            f"<div style='display:flex; justify-content:space-between;'>"
                            f"<b>{sc.name}</b>"
                            f"<span style='background:{badge_col}; color:#fff; padding:1px 7px; border-radius:8px; font-size:0.72rem;'>{sc.category}</span>"
                            f"</div>",
                            unsafe_allow_html=True,
                        )
                        st.metric("Matches", f"{sc.match_count} stocks", delta=sc.filter_rule)
                        top_txt = ", ".join(sc.top_rs_symbols) if sc.top_rs_symbols else "No matches today"
                        st.caption(f"Highest RS: **{top_txt}**")
                        is_active_sc = st.session_state.get("gms_active_board_scan") == sc.name
                        if st.button(
                            "Showing Stocks ✓" if is_active_sc else f"Load {sc.match_count} Stocks ▾",
                            key=f"board_btn_{sc.name}",
                            type="primary" if is_active_sc else "secondary",
                            use_container_width=True,
                            disabled=(sc.match_count == 0),
                        ):
                            st.session_state["gms_active_board_scan"] = sc.name
                            st.session_state["gms_scan_drawer"] = sc.name
                            st.rerun()

        # Inline Loaded Scan Results Drawer directly under Today's Scan Board
        active_board_name = st.session_state.get("gms_active_board_scan")
        active_sc_obj = next((sc for sc in scan_board if sc.name == active_board_name), None)
        if active_sc_obj:
            board_matched = [s for s in stocks if s.symbol in active_sc_obj.matching_symbols]
            with st.container(border=True):
                st.markdown(
                    f"#### 📋 **{active_sc_obj.name}** — `{len(board_matched)} stocks` "
                    f"({active_sc_obj.category} · `{active_sc_obj.filter_rule}`)"
                )
                st.caption(active_sc_obj.description)
                if not board_matched:
                    st.info("No stocks matched this scan today.")
                else:
                    _render_clickable_stock_table(
                        board_matched,
                        stock_histories,
                        nifty_df,
                        table_key=f"board_tbl_{active_sc_obj.name}",
                        include_sector=True,
                    )

        # Bottom RS Leader Ticker Strip
        st.markdown("---")
        top_strip = "  •  ".join(f"**{s.symbol}** `RS {s.rs_rating}`" for s in stocks[:10])
        st.markdown(f"🔥 **RS Leaders:** {top_strip}")

    # ═════════════════════════════════════════════════════════════
    # TAB 2: Scanner
    # ═════════════════════════════════════════════════════════════
    elif active_section == "🔎 Scanner":
        st.markdown("### 🔎 Relative Strength Stock Scanner")
        st2_cnt = sum(1 for s in stocks if s.stage == WeinsteinStage.STAGE_2)
        tt8_cnt = sum(1 for s in stocks if s.trend_template_score == 8)
        sc_m1, sc_m2, sc_m3, sc_m4 = st.columns(4)
        sc_m1.metric("Stocks Ranked", len(stocks))
        sc_m2.metric("In Stage 2", st2_cnt)
        sc_m3.metric("Trend Template 8/8", tt8_cnt)
        sc_m4.metric("RS Line New Highs", sum(1 for s in stocks if s.rs_line_new_high))

        sf1, sf2, sf3 = st.columns([2, 1.2, 1.2])
        with sf1:
            pill_filter = st.radio(
                "Quick Filter:",
                options=["All", "Stage 2", "Trend 8/8", "RS line high", "Near high"],
                horizontal=True,
                key="gms_scanner_pill",
            )
        with sf2:
            sec_opt = ["All Sectors"] + sorted({s.sector for s in stocks})
            sec_pick = st.selectbox("Sector", options=sec_opt, key="gms_scanner_sec")
        with sf3:
            q_scan = st.text_input("Filter Symbol", placeholder="e.g. HAL, SBIN", key="gms_scanner_q")

        filtered_stks = stocks
        if pill_filter == "Stage 2":
            filtered_stks = [s for s in filtered_stks if s.stage == WeinsteinStage.STAGE_2]
        elif pill_filter == "Trend 8/8":
            filtered_stks = [s for s in filtered_stks if s.trend_template_score == 8]
        elif pill_filter == "RS line high":
            filtered_stks = [s for s in filtered_stks if s.rs_line_new_high]
        elif pill_filter == "Near high":
            filtered_stks = [s for s in filtered_stks if s.from_52w_high_pct >= -8.0]
        if sec_pick != "All Sectors":
            filtered_stks = [s for s in filtered_stks if s.sector == sec_pick]
        if q_scan.strip():
            qu = q_scan.strip().upper()
            filtered_stks = [s for s in filtered_stks if qu in s.symbol or qu in s.company_name.upper()]

        if not filtered_stks:
            st.info("No stocks matched the selected scanner filters.")
        else:
            _render_clickable_stock_table(
                filtered_stks,
                stock_histories,
                nifty_df,
                table_key="scanner_main",
                include_sector=True,
            )

    # ═════════════════════════════════════════════════════════════
    # TAB 3: Sector Rotation (RRG + Week Slider)
    # ═════════════════════════════════════════════════════════════
    elif active_section == "🔄 Sector Rotation":
        st.markdown("### 🔄 Sector Rotation (Relative Rotation Graph vs Nifty 50)")
        leading_n = sum(1 for s in sectors if s.quadrant == RotationQuadrant.LEADING)
        impr_n = sum(1 for s in sectors if s.quadrant == RotationQuadrant.IMPROVING)
        rm1, rm2, rm3, rm4 = st.columns(4)
        rm1.metric("Sectors Tracked", len(sectors))
        rm2.metric("Leading", leading_n)
        rm3.metric("Improving", impr_n)
        rm4.metric("Breadth > 50-DMA", f"{breadth.pct_above_50dma:.0f}%")

        weeks_ago = st.slider(
            "Rotation Timeline (9 weeks ago → Current):",
            min_value=0, max_value=9, value=0,
            format="%d wks ago",
            help="Slide from 9 weeks ago to 0 (Latest) to inspect sector rotation trails.",
        )

        rrg_left, rrg_right = st.columns([1.55, 1.15])
        with rrg_left:
            fig_rot = go.Figure()
            q_colors = {
                RotationQuadrant.LEADING: "#2f8f5b",
                RotationQuadrant.IMPROVING: "#3a6fb0",
                RotationQuadrant.WEAKENING: "#c98a1c",
                RotationQuadrant.LAGGING: "#c0483f",
            }
            for sec in sectors:
                pts = [p for p in sec.trail_points if p["weeks_ago"] >= weeks_ago]
                if not pts:
                    continue
                tail_pts = pts[-4:]  # 3-week trailing tail + head
                xs = [p["rs_ratio"] for p in tail_pts]
                ys = [p["rs_momentum"] for p in tail_pts]
                col = q_colors.get(sec.quadrant, "#ffffff")
                fig_rot.add_trace(go.Scatter(
                    x=xs, y=ys,
                    mode="lines+markers",
                    line=dict(color=col, width=1.6),
                    marker=dict(size=[5] * (len(xs) - 1) + [13], color=col),
                    name=sec.sector,
                    showlegend=False,
                ))
                fig_rot.add_annotation(
                    x=xs[-1], y=ys[-1], text=sec.sector,
                    showarrow=False, yshift=12, font=dict(size=10, color="#eeeeee"),
                )

            fig_rot.add_vline(x=100.0, line_dash="dash", line_color="#666")
            fig_rot.add_hline(y=100.0, line_dash="dash", line_color="#666")
            fig_rot.add_annotation(x=104, y=103, text="LEADING", showarrow=False, font=dict(color="#2f8f5b"))
            fig_rot.add_annotation(x=96, y=103, text="IMPROVING", showarrow=False, font=dict(color="#3a6fb0"))
            fig_rot.add_annotation(x=104, y=97, text="WEAKENING", showarrow=False, font=dict(color="#c98a1c"))
            fig_rot.add_annotation(x=96, y=97, text="LAGGING", showarrow=False, font=dict(color="#c0483f"))
            fig_rot.update_layout(
                title=f"Sector Rotation RRG ({'Latest Close' if weeks_ago == 0 else f'{weeks_ago} weeks ago'})",
                xaxis_title="RS-Ratio vs Nifty 50",
                yaxis_title="RS-Momentum",
                height=460,
                template="plotly_dark",
            )
            st.plotly_chart(fig_rot, use_container_width=True)

        with rrg_right:
            sec_df = pd.DataFrame([
                {
                    "Sector": s.sector,
                    "Stocks": s.stock_count,
                    "RS": s.rs_rating,
                    "Stage 2 %": f"{s.stage_2_pct:.0f}%",
                    "Quadrant": s.quadrant.value,
                    "3M %": f"{s.return_3m_pct:+.1f}%",
                    "Top Leader": s.top_stock,
                }
                for s in sectors
            ])
            st.dataframe(sec_df, use_container_width=True, hide_index=True)

    # ═════════════════════════════════════════════════════════════
    # TAB 4: Scans Directory & Match Drawer
    # ═════════════════════════════════════════════════════════════
    elif active_section == "📋 Scans":
        total_matches = sum(sc.match_count for sc in scan_board)
        bo_matches = sum(sc.match_count for sc in scan_board if sc.category == "Breakout")
        st.markdown(f"### 📋 Ready-Made Scans (`{total_matches}` total signals • `{bo_matches}` breakout setups)")

        chosen_scan_name = st.selectbox(
            "Open a Scan to inspect all matching stocks:",
            options=[sc.name for sc in scan_board],
            key="gms_scan_drawer",
        )
        chosen_scan = next(sc for sc in scan_board if sc.name == chosen_scan_name)
        st.info(f"**{chosen_scan.name}** ({chosen_scan.category} · `{chosen_scan.filter_rule}`) — {chosen_scan.description}")

        matched_rows = [s for s in stocks if s.symbol in chosen_scan.matching_symbols]
        if not matched_rows:
            st.warning("No stocks matched this scan criteria on today's close.")
        else:
            _render_clickable_stock_table(
                matched_rows,
                stock_histories,
                nifty_df,
                table_key=f"scans_tab_{chosen_scan.name}",
                include_sector=True,
            )

    # ═════════════════════════════════════════════════════════════
    # TAB 5: Backtests (4 Systematic Strategies)
    # ═════════════════════════════════════════════════════════════
    elif active_section == "⏮️ Backtests":
        st.markdown("### ⏮️ Point-in-Time Strategy Backtests (0.5% Trade Cost)")
        strat_choice = st.radio(
            "Select Strategy:",
            options=["Trend pullback", "Breakout", "Early leader", "Momentum"],
            horizontal=True,
            key="gms_bt_strat",
        )
        bt_cache = st.session_state.setdefault("gms_bt_cache", {})
        bt_key = f"{strat_choice}:{bundle.get('loaded_at', 0)}"
        if bt_key not in bt_cache:
            bt_cache[bt_key] = GetMarketStrengthEngine.run_strategy_backtest(
                strat_choice,
                stock_histories=stock_histories,
                benchmark_df=nifty_df,
                cost_pct=0.5,
            )
        rep = bt_cache[bt_key]
        st.caption(rep.description)

        bm1, bm2, bm3, bm4 = st.columns(4)
        bm1.metric("Strategy CAGR", f"{rep.cagr_pct:+.1f}%", delta=f"Nifty CAGR {rep.nifty_cagr_pct:+.1f}%")
        bm2.metric("Total Trades", rep.total_trades, delta=f"Win Rate {rep.win_rate_pct:.1f}%")
        bm3.metric("Profit Factor", f"{rep.profit_factor:.2f}", delta=f"Avg Return {rep.avg_return_pct:+.2f}%")
        bm4.metric("Max Drawdown", f"-{rep.max_drawdown_pct:.1f}%", delta=f"Avg Hold {rep.avg_holding_days:.0f}d")

        if rep.equity_curve:
            eq_df = pd.DataFrame(rep.equity_curve)
            fig_bt = go.Figure()
            fig_bt.add_trace(go.Scatter(
                x=eq_df["trade"], y=eq_df["equity"],
                mode="lines", fill="tozeroy",
                line=dict(color="#2f8f5b", width=2),
                name="Growth of ₹100",
            ))
            fig_bt.update_layout(
                title=f"Growth of ₹100 — {rep.strategy_name} (Total Return: {rep.total_return_pct:+.1f}%)",
                xaxis_title="Closed Trade #",
                yaxis_title="Equity (₹)",
                height=310,
                template="plotly_dark",
            )
            st.plotly_chart(fig_bt, use_container_width=True)

        if rep.yearly_comparison:
            yr_df = pd.DataFrame(rep.yearly_comparison)
            fig_yr = go.Figure()
            fig_yr.add_trace(go.Bar(x=yr_df["year"], y=yr_df["strategy_pct"], name=rep.strategy_name, marker_color="#2f8f5b"))
            fig_yr.add_trace(go.Bar(x=yr_df["year"], y=yr_df["nifty_pct"], name="Nifty 50", marker_color="#3a6fb0"))
            fig_yr.update_layout(
                title="Year by Year · Strategy vs Nifty 50 (%)",
                barmode="group",
                height=290,
                template="plotly_dark",
            )
            st.plotly_chart(fig_yr, use_container_width=True)

        with st.expander("📜 Strategy Rules & Exit Parameters", expanded=True):
            for idx_r, rule in enumerate(rep.rules, start=1):
                st.markdown(f"{idx_r}. {rule}")

    # ═════════════════════════════════════════════════════════════
    # TAB 6: Learn (4-Step Track)
    # ═════════════════════════════════════════════════════════════
    elif active_section == "📘 Learn":
        st.markdown("### 📘 From Zero to Your First Scan")
        st.markdown(
            """
            1. **Relative Strength (RS 1–99):** Ranks every NSE stock against the universe using weighted 3M/6M/9M/12M returns. Focus on **RS ≥ 70** leaders outperforming Nifty 50.
            2. **Weinstein Stage Analysis (Stage 1–4):** Stage 2 marks institutional accumulation above rising 150-day and 200-day moving averages. Avoid Stage 4 downtrends.
            3. **Trend Template (8/8) & Chart Patterns:** Combines Minervini's 8 moving-average checks with **VCP**, **Darvas Box**, **Cup with Handle**, and **Pocket Pivot** volume surges.
            4. **Sector Rotation & Backtesting:** Trade high-RS stocks inside **Leading / Improving** sectors and validate edge with point-in-time historical backtests (with slippage deducted).
            """
        )


if __name__ == "__main__":
    render_getmarket_strength_view()
else:
    render_getmarket_strength_view()
