"""
Paper Trading Engine and Session State Management for the Streamlit Dashboard.

Provides a self-contained paper trading simulation environment, realistic mock data,
and state synchronization across all dashboard views.
"""
from __future__ import annotations

import random
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import streamlit as st

# Ensure project root is available in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.risk_config import RiskPolicy, get_risk_policy
from config.settings import Settings, get_settings
from core.models import (
    ApprovalRecord,
    ApprovalStatus,
    EquityResearchReport,
    Exchange,
    IronCondorSetup,
    MarketRegime,
    MarketTrend,
    OptionType,
    OptionsLeg,
    OptionsResearchReport,
    OrderTicket,
    OrderType,
    OrderStatus,
    PortfolioSnapshot,
    Position,
    Product,
    SignalStrength,
    StockFundamentals,
    StrategySource,
    SystemStatus,
    TechnicalAnalysisResult,
    TechnicalSignal,
    TradeDirection,
    TradeJournalEntry,
    TradeProposal,
    VolatilityLevel,
    generate_id,
)
from data.live_feed import get_live_price, get_live_prices


# ═══════════════════════════════════════════════════════════
# Currency & Formatting Helpers
# ═══════════════════════════════════════════════════════════

def format_inr(value: float | None, decimals: int = 2, show_sign: bool = False) -> str:
    """
    Format a numeric amount into standard Indian Rupee notation (e.g. ₹5,00,000.00).

    Uses Indian numbering system grouping: last 3 digits, then groups of 2.
    """
    if value is None:
        return "₹0.00"

    sign = ""
    if value < 0:
        sign = "-"
        val = abs(value)
    elif show_sign and value > 0:
        sign = "+"
        val = value
    else:
        val = abs(value)

    parts = f"{val:.{decimals}f}".split(".")
    int_part = parts[0]
    dec_part = f".{parts[1]}" if decimals > 0 else ""

    if len(int_part) <= 3:
        formatted_int = int_part
    else:
        last_three = int_part[-3:]
        remaining = int_part[:-3]
        groups = []
        while len(remaining) > 2:
            groups.insert(0, remaining[-2:])
            remaining = remaining[:-2]
        if remaining:
            groups.insert(0, remaining)
        formatted_int = ",".join(groups) + "," + last_three

    return f"{sign}₹{formatted_int}{dec_part}"


def format_percent(value: float | None, decimals: int = 2, show_sign: bool = True) -> str:
    """Format a percentage with optional +/- sign."""
    if value is None:
        return "0.00%"
    sign = "+" if show_sign and value > 0 else ""
    return f"{sign}{value:.{decimals}f}%"


# ═══════════════════════════════════════════════════════════
# Paper Trading Engine
# ═══════════════════════════════════════════════════════════

class PaperTradingEngine:
    """
    Simulated execution engine and state store for the AI Trading Control Centre.

    Operates in memory during session lifecycle, storing active proposals,
    executed positions, risk metrics, and trade journals without needing
    a live backend or real broker connection.
    """

    def __init__(self) -> None:
        self.settings: Settings = get_settings()
        self.risk_policy: RiskPolicy = get_risk_policy()

        # Core portfolio tracking
        self.portfolio: PortfolioSnapshot = PortfolioSnapshot(
            total_capital=self.settings.trading_capital,
            deployed_capital=226_720.0,
            available_capital=273_280.0,
            equity_deployed=226_720.0,
            options_margin_used=0.0,
            unrealized_pnl=1_540.0,
            realized_pnl_today=0.0,
            realized_pnl_month=14_250.0,
            open_risk=4_850.0,
            timestamp=datetime.now(),
        )

        # System health
        self.system_status: SystemStatus = SystemStatus(
            market_data_connected=True,
            risk_engine_active=True,
            paper_trading_mode=True,
            live_execution_enabled=False,
            pending_approvals=2,
            open_positions=2,
            daily_pnl=1_540.0,
            circuit_breaker_triggered=False,
            last_data_update=datetime.now(),
            uptime_seconds=14_400.0,
        )

        # Proposals and Approvals
        self.proposals: list[TradeProposal] = []
        self.approval_history: list[ApprovalRecord] = []
        self.order_tickets: list[OrderTicket] = []
        self.journal_entries: list[TradeJournalEntry] = []
        self.activity_logs: list[dict[str, Any]] = []
        self.risk_events: list[dict[str, Any]] = []

        # Market data & strategy views
        self.screened_stocks: list[dict[str, Any]] = []
        self.current_iron_condor: IronCondorSetup | None = None
        self.options_report: OptionsResearchReport | None = None
        self.equity_curve_data: list[dict[str, Any]] = []

        # Seed initial realistic data
        self._seed_initial_data()
        self.refresh_live_prices(force_refresh=False)

    def refresh_live_prices(self, force_refresh: bool = False) -> None:
        """Synchronize open equity positions and unrealized P&L with live NSE prices."""
        eq_symbols = [
            p.symbol for p in self.portfolio.positions
            if p.strategy_source == StrategySource.EQUITY_SWING
        ]
        if not eq_symbols:
            return

        live_map = get_live_prices(eq_symbols, force_refresh=force_refresh)
        total_unrealized = 0.0
        for pos in self.portfolio.positions:
            if pos.strategy_source == StrategySource.EQUITY_SWING and pos.symbol in live_map:
                pos.current_price = live_map[pos.symbol]
            total_unrealized += pos.unrealized_pnl

        self.portfolio.unrealized_pnl = round(total_unrealized, 2)
        self.portfolio.timestamp = datetime.now()
        self.system_status.daily_pnl = round(total_unrealized + self.portfolio.realized_pnl_today, 2)
        self.system_status.last_data_update = datetime.now()

    # ─────────────────────────────────────────────────────────
    # Seeding Logic
    # ─────────────────────────────────────────────────────────

    def _seed_initial_data(self) -> None:
        """Populate initial realistic state for the dashboard."""
        now = datetime.now()

        # 1. Initial Positions
        pos_reliance = Position(
            id=generate_id(),
            symbol="RELIANCE",
            exchange=Exchange.NSE,
            direction=TradeDirection.BUY,
            quantity=60,
            entry_price=1350.00,
            current_price=1380.00,
            stop_loss=1310.00,
            target_price=1450.00,
            strategy_source=StrategySource.EQUITY_SWING,
            opened_at=now - timedelta(days=3),
        )
        pos_infy = Position(
            id=generate_id(),
            symbol="INFY",
            exchange=Exchange.NSE,
            direction=TradeDirection.BUY,
            quantity=80,
            entry_price=1160.00,
            current_price=1184.00,
            stop_loss=1130.00,
            target_price=1240.00,
            strategy_source=StrategySource.EQUITY_SWING,
            opened_at=now - timedelta(days=1, hours=4),
        )
        self.portfolio.positions = [pos_reliance, pos_infy]

        # 2. Pending Trade Proposals (priced against live NSE quotes)
        icici_ltp = get_live_price("ICICIBANK")
        icici_sl = round(icici_ltp * 0.976, 2)
        icici_tgt = round(icici_ltp * 1.06, 2)
        icici_risk_ps = max(1.0, icici_ltp - icici_sl)
        icici_qty = max(1, int(2000.0 / icici_risk_ps))
        prop_icici = TradeProposal(
            id="prop_" + generate_id(),
            symbol="ICICIBANK",
            exchange=Exchange.NSE,
            direction=TradeDirection.BUY,
            entry_price=icici_ltp,
            stop_loss=icici_sl,
            target_price=icici_tgt,
            quantity=icici_qty,
            risk_amount=round(icici_qty * icici_risk_ps, 2),
            risk_reward_ratio=round((icici_tgt - icici_ltp) / icici_risk_ps, 2),
            confidence=0.86,
            reasoning=(
                f"ICICI Bank demonstrates stellar credit growth (+16.2% YoY) with industry-leading net interest "
                f"margins (NIM) sustained at 4.36%. Asset quality remains pristine with GNPA falling to 1.97%. "
                f"Technical setup confirms a bullish flag breakout near ₹{icici_ltp:,.2f} with expanding volume, "
                f"supported by rising 20-day and 50-day moving averages. RSI stands at 62.1 with healthy momentum."
            ),
            invalidation_conditions=[
                f"Daily candle closes below support stop at ₹{icici_sl:,.2f}",
                "Bank Nifty index falls below 200-day moving average",
                "Breakout bar low broken on higher volume session",
                "Adverse RBI policy rate adjustment or credit deposit ratio regulatory curbs",
            ],
            strategy_source=StrategySource.EQUITY_SWING,
            holding_period_days=10,
            proposed_at=now,
            expires_at=now + timedelta(seconds=300),
        )

        # Options setup for second proposal
        ic_setup = IronCondorSetup(
            short_call=OptionsLeg(
                strike=24500.0,
                option_type=OptionType.CE,
                direction=TradeDirection.SELL,
                quantity=75,
                premium=48.50,
                iv=13.2,
                delta=-0.16,
                gamma=-0.0002,
                theta=5.8,
                vega=-2.4,
                trading_symbol="NIFTY26DEC24500CE",
            ),
            long_call=OptionsLeg(
                strike=24600.0,
                option_type=OptionType.CE,
                direction=TradeDirection.BUY,
                quantity=75,
                premium=21.00,
                iv=13.8,
                delta=0.08,
                gamma=0.0001,
                theta=-3.2,
                vega=1.6,
                trading_symbol="NIFTY26DEC24600CE",
            ),
            short_put=OptionsLeg(
                strike=24200.0,
                option_type=OptionType.PE,
                direction=TradeDirection.SELL,
                quantity=75,
                premium=44.00,
                iv=14.1,
                delta=0.15,
                gamma=-0.0002,
                theta=5.4,
                vega=-2.2,
                trading_symbol="NIFTY26DEC24200PE",
            ),
            long_put=OptionsLeg(
                strike=24100.0,
                option_type=OptionType.PE,
                direction=TradeDirection.BUY,
                quantity=75,
                premium=19.50,
                iv=14.6,
                delta=-0.07,
                gamma=0.0001,
                theta=-2.9,
                vega=1.4,
                trading_symbol="NIFTY26DEC24100PE",
            ),
            net_credit=3900.0,  # (48.50 - 21.00 + 44.00 - 19.50) * 75 = 52.00 * 75 = 3900
            max_profit=3900.0,
            max_loss=3600.0,    # (100 wing width * 75) - 3900 = 3600
            upper_breakeven=24552.0,
            lower_breakeven=24148.0,
            probability_of_profit=0.74,
            days_to_expiry=5,
            lot_size=75,
            expiry_date=now + timedelta(days=5),
        )
        self.current_iron_condor = ic_setup

        prop_options = TradeProposal(
            id="prop_" + generate_id(),
            symbol="NIFTY",
            exchange=Exchange.NFO,
            direction=TradeDirection.SELL,
            entry_price=52.00,
            stop_loss=100.00,
            target_price=10.00,
            quantity=75,
            risk_amount=2400.00,
            risk_reward_ratio=1.62,
            confidence=0.78,
            reasoning=(
                "NIFTY 50 is trading in a defined range (24,250 - 24,450) with India VIX declining to 14.82. "
                "Weekly implied volatility percentile is elevated compared to historical 10-day realized volatility. "
                "A balanced 15-delta Iron Condor captures aggressive theta decay with an attractive 74% win probability "
                "and clearly defined loss wings (100-point strikes)."
            ),
            invalidation_conditions=[
                "India VIX rises above 17.5 prior to execution",
                "NIFTY spot breaches 24,520 or 24,180 on a 15-minute closing basis",
                "Unexpected major macroeconomic or monetary policy announcement",
            ],
            strategy_source=StrategySource.OPTIONS_IRON_CONDOR,
            holding_period_days=5,
            proposed_at=now - timedelta(seconds=110),
            expires_at=now + timedelta(seconds=190),
            iron_condor=ic_setup,
        )

        self.proposals = [prop_icici, prop_options]

        # 3. Preloaded Approval Records
        self.approval_history = [
            ApprovalRecord(
                id="app_" + generate_id(),
                proposal_id="prop_hist_01",
                status=ApprovalStatus.APPROVED,
                approved_by="user",
                decided_at=now - timedelta(days=3),
                bound_symbol="RELIANCE",
                bound_quantity=60,
                bound_entry_price=1350.00,
                bound_direction=TradeDirection.BUY,
                notes="Manual approval granted via dashboard button.",
            ),
            ApprovalRecord(
                id="app_" + generate_id(),
                proposal_id="prop_hist_02",
                status=ApprovalStatus.APPROVED,
                approved_by="user",
                decided_at=now - timedelta(days=1, hours=4),
                bound_symbol="INFY",
                bound_quantity=80,
                bound_entry_price=1160.00,
                bound_direction=TradeDirection.BUY,
                notes="Approved. Tech sector showing relative strength.",
            ),
            ApprovalRecord(
                id="app_" + generate_id(),
                proposal_id="prop_hist_03",
                status=ApprovalStatus.REJECTED,
                approved_by="user",
                decided_at=now - timedelta(days=2),
                bound_symbol="ADANIENT",
                bound_quantity=30,
                bound_entry_price=3150.00,
                bound_direction=TradeDirection.BUY,
                notes="Rejected: Risk/reward ratio of 1.15 was beneath 1.50 minimum.",
            ),
            ApprovalRecord(
                id="app_" + generate_id(),
                proposal_id="prop_hist_04",
                status=ApprovalStatus.EXPIRED,
                approved_by="system",
                decided_at=now - timedelta(days=4),
                bound_symbol="BAJFINANCE",
                bound_quantity=25,
                bound_entry_price=7120.00,
                bound_direction=TradeDirection.BUY,
                notes="Proposal timed out after 300 seconds without human decision.",
            ),
        ]

        # 4. Activity Logs
        self.activity_logs = [
            {"time": now - timedelta(minutes=4), "type": "PROPOSAL", "badge": "NEW", "message": "New Options Iron Condor proposal generated for NIFTY (POP: 74%)"},
            {"time": now - timedelta(minutes=8), "type": "PROPOSAL", "badge": "NEW", "message": "New Equity Swing proposal generated for ICICIBANK (Confidence: 86%)"},
            {"time": now - timedelta(minutes=24), "type": "SCAN", "badge": "SCAN", "message": "Equity Screener completed: scanned 50 stocks, 6 setups passed filters"},
            {"time": now - timedelta(minutes=45), "type": "RISK", "badge": "OK", "message": "Automated risk policy audit completed: 0 violations, capital allocation safe"},
            {"time": now - timedelta(hours=2), "type": "POSITION", "badge": "UPDATE", "message": "RELIANCE position unrealized gain reached +₹1,800.00 (+2.22%)"},
            {"time": now - timedelta(hours=3), "type": "MARKET", "badge": "FEED", "message": "Kite Connect tick stream synchronized: 50 market instruments active"},
            {"time": now - timedelta(hours=5), "type": "SYSTEM", "badge": "BOOT", "message": "AI Trading Intelligence System started in PAPER TRADING mode"},
            {"time": now - timedelta(days=1), "type": "TRADE", "badge": "FILL", "message": "Executed Paper BUY order: 80 shares of INFY @ ₹1,160.00"},
            {"time": now - timedelta(days=2), "type": "REJECT", "badge": "USER", "message": "User rejected trade proposal for ADANIENT (R:R unacceptable)"},
            {"time": now - timedelta(days=3), "type": "TRADE", "badge": "FILL", "message": "Executed Paper BUY order: 60 shares of RELIANCE @ ₹1,350.00"},
        ]

        # 5. Risk Events Log
        self.risk_events = [
            {"time": now - timedelta(minutes=45), "severity": "INFO", "rule": "Position Count Limit", "status": "PASS", "detail": "Active equity positions: 2 / 3 maximum."},
            {"time": now - timedelta(minutes=45), "severity": "INFO", "rule": "Daily Loss Circuit", "status": "PASS", "detail": "Today's loss: ₹0.00 / ₹5,000.00 ceiling."},
            {"time": now - timedelta(minutes=45), "severity": "INFO", "rule": "Aggregate Risk Cap", "status": "PASS", "detail": "Total open risk ₹4,850.00 / ₹7,500.00 ceiling."},
            {"time": now - timedelta(days=1), "severity": "INFO", "rule": "Stop Loss Enforcement", "status": "PASS", "detail": "INFY trade verified with hard stop at ₹1,130.00."},
            {"time": now - timedelta(days=2), "severity": "WARNING", "rule": "Risk:Reward Check", "status": "TRIGGERED", "detail": "ADANIENT proposal rejected due to R:R < 1.5."},
        ]

        # 6. Screened Stocks Database
        self._seed_screened_stocks()

        # 7. Performance Journal
        self._seed_performance_data()

    def _seed_screened_stocks(self) -> None:
        """Seed pre-calculated screener results with live NSE pricing levels."""
        screened_syms = ["SBIN", "BHARTIARTL", "LT", "TITAN", "SUNPHARMA", "ICICIBANK"]
        live_prices = get_live_prices(screened_syms)

        def _levels(sym: str) -> tuple[float, str, float, float]:
            ltp = live_prices.get(sym, 1000.0)
            low_z = round(ltp * 0.99, 0)
            high_z = round(ltp * 1.005, 0)
            return (
                ltp,
                f"₹{low_z:,.0f} - ₹{high_z:,.0f}",
                round(ltp * 0.96, 1),
                round(ltp * 1.08, 1),
            )

        sbin_ltp, sbin_ez, sbin_sl, sbin_tgt = _levels("SBIN")
        bharti_ltp, bharti_ez, bharti_sl, bharti_tgt = _levels("BHARTIARTL")
        lt_ltp, lt_ez, lt_sl, lt_tgt = _levels("LT")
        titan_ltp, titan_ez, titan_sl, titan_tgt = _levels("TITAN")
        sun_ltp, sun_ez, sun_sl, sun_tgt = _levels("SUNPHARMA")
        icici_ltp, icici_ez, icici_sl, icici_tgt = _levels("ICICIBANK")

        self.screened_stocks = [
            {
                "symbol": "SBIN",
                "company_name": "State Bank of India",
                "sector": "Banking & Finance",
                "market_cap_cr": 1020000.0,
                "pe_ratio": 11.8,
                "roe_pct": 18.4,
                "roce_pct": 15.2,
                "debt_equity": 0.90,
                "sales_growth_3y": 17.5,
                "profit_growth_3y": 28.4,
                "rsi_14": 61.4,
                "macd_signal": "Bullish Crossover",
                "trend": MarketTrend.TRENDING_UP,
                "ai_score": 86.5,
                "recommendation": "STRONG BUY",
                "ltp": sbin_ltp,
                "entry_zone": sbin_ez,
                "stop_loss": sbin_sl,
                "target": sbin_tgt,
                "catalysts": [
                    "Healthy PSU credit expansion with improving NIM stability",
                    "Gross NPA ratio at multi-year lows with strong recovery pipeline",
                    "Digital YONO platform driving retail and SME loan origination",
                ],
                "risks": [
                    "Deposit mobilization competition could raise cost of funds",
                    "Slower corporate capex drawdowns in cyclical sectors",
                ],
                "research_summary": (
                    "State Bank of India combines sovereign balance-sheet strength with multi-year improvement in asset "
                    "quality and return ratios. Technical structure holds cleanly above intermediate moving averages."
                ),
            },
            {
                "symbol": "BHARTIARTL",
                "company_name": "Bharti Airtel Ltd.",
                "sector": "Telecommunications",
                "market_cap_cr": 1205000.0,
                "pe_ratio": 42.1,
                "roe_pct": 19.2,
                "roce_pct": 16.8,
                "debt_equity": 1.25,
                "sales_growth_3y": 18.7,
                "profit_growth_3y": 38.4,
                "rsi_14": 58.6,
                "macd_signal": "Bullish Momentum",
                "trend": MarketTrend.TRENDING_UP,
                "ai_score": 84.0,
                "recommendation": "BUY",
                "ltp": bharti_ltp,
                "entry_zone": bharti_ez,
                "stop_loss": bharti_sl,
                "target": bharti_tgt,
                "catalysts": [
                    "Industry-leading blended ARPU with organic tariff hike pipeline",
                    "Africa business delivered strong constant-currency revenue growth",
                    "Significant 5G capex cycle peaking, free cash flow generation accelerating",
                ],
                "risks": [
                    "Currency depreciation headwinds across East African subsidiaries",
                    "Regulatory spectrum renewals timeline uncertainties",
                ],
                "research_summary": (
                    "Bharti Airtel stands as the prime compounding asset in Indian telecom. Industry tariff rationalization "
                    "provides secular margin tailwinds, while high conversion to premium post-paid plans sustains revenue durability."
                ),
            },
            {
                "symbol": "LT",
                "company_name": "Larsen & Toubro Ltd.",
                "sector": "Capital Goods & Infra",
                "market_cap_cr": 578000.0,
                "pe_ratio": 33.2,
                "roe_pct": 16.4,
                "roce_pct": 15.2,
                "debt_equity": 0.65,
                "sales_growth_3y": 19.3,
                "profit_growth_3y": 23.8,
                "rsi_14": 54.2,
                "macd_signal": "Consolidation / Accumulation",
                "trend": MarketTrend.SIDEWAYS,
                "ai_score": 79.5,
                "recommendation": "ACCUMULATE",
                "ltp": lt_ltp,
                "entry_zone": lt_ez,
                "stop_loss": lt_sl,
                "target": lt_tgt,
                "catalysts": [
                    "Consolidated order book surpasses ₹4.75 lakh crore (3.2x trailing revenue)",
                    "Strong order intake momentum across hydrocarbon and Middle East energy transition",
                ],
                "risks": [
                    "Input raw material price inflation could compress fixed-price contracts",
                ],
                "research_summary": (
                    "L&T remains the unrivaled proxy for national capex and Gulf infrastructure spending. "
                    "Current consolidation near 50-day moving average offers an attractive risk-reward entry."
                ),
            },
            {
                "symbol": "TITAN",
                "company_name": "Titan Company Ltd.",
                "sector": "Consumer Discretionary",
                "market_cap_cr": 418000.0,
                "pe_ratio": 78.4,
                "roe_pct": 28.5,
                "roce_pct": 26.2,
                "debt_equity": 0.45,
                "sales_growth_3y": 28.1,
                "profit_growth_3y": 27.5,
                "rsi_14": 52.0,
                "macd_signal": "Neutral Reversal",
                "trend": MarketTrend.SIDEWAYS,
                "ai_score": 75.0,
                "recommendation": "WATCHLIST",
                "ltp": titan_ltp,
                "entry_zone": titan_ez,
                "stop_loss": titan_sl,
                "target": titan_tgt,
                "catalysts": [
                    "Custom duty reduction on gold imported bullion boosting consumer footfalls",
                    "Fast-paced retail expansion of Taneira and international jewelry boutiques",
                ],
                "risks": [
                    "Elevated valuation multiple limits near-term multiple expansion",
                ],
                "research_summary": (
                    "High brand equity and best-in-class return metrics are countered by stretched headline valuations. "
                    "Best approached on pullbacks towards primary channel trendline support."
                ),
            },
            {
                "symbol": "SUNPHARMA",
                "company_name": "Sun Pharmaceutical Ind. Ltd.",
                "sector": "Pharmaceuticals",
                "market_cap_cr": 472000.0,
                "pe_ratio": 36.8,
                "roe_pct": 17.5,
                "roce_pct": 19.8,
                "debt_equity": 0.08,
                "sales_growth_3y": 14.2,
                "profit_growth_3y": 29.4,
                "rsi_14": 64.8,
                "macd_signal": "Bullish Expansion",
                "trend": MarketTrend.TRENDING_UP,
                "ai_score": 82.5,
                "recommendation": "BUY",
                "ltp": sun_ltp,
                "entry_zone": sun_ez,
                "stop_loss": sun_sl,
                "target": sun_tgt,
                "catalysts": [
                    "Global specialty portfolio revenues grew 19% led by Ilumya and Cequa",
                    "Robust balance sheet with zero net financial debt and strong free cash flow",
                ],
                "risks": [
                    "US FDA inspection observations at Dadra facility pending clearance",
                ],
                "research_summary": (
                    "Sun Pharma is successfully transitioning from generic price erosion into high-margin proprietary specialty drugs. "
                    "Technical breakout confirms institutional accumulation."
                ),
            },
            {
                "symbol": "ICICIBANK",
                "company_name": "ICICI Bank Ltd.",
                "sector": "Banking & Finance",
                "market_cap_cr": 1185000.0,
                "pe_ratio": 17.9,
                "roe_pct": 18.8,
                "roce_pct": 16.5,
                "debt_equity": 0.95,
                "sales_growth_3y": 22.4,
                "profit_growth_3y": 34.1,
                "rsi_14": 57.3,
                "macd_signal": "Bullish Trend Support",
                "trend": MarketTrend.TRENDING_UP,
                "ai_score": 83.5,
                "recommendation": "BUY",
                "ltp": icici_ltp,
                "entry_zone": icici_ez,
                "stop_loss": icici_sl,
                "target": icici_tgt,
                "catalysts": [
                    "Best-in-class Net NPA at 0.42% with provision coverage ratio exceeding 82%",
                    "Net Interest Margin defended at 4.36% despite deposit competition",
                ],
                "risks": [
                    "Regulatory tightening on unsecured retail personal loans",
                ],
                "research_summary": (
                    "ICICI Bank continues to outperform peer private banks on underwriting discipline, digital customer acquisition, "
                    "and sustained return on assets (RoA > 2.3%). Consistently reliable trend follower."
                ),
            },
        ]

    def _seed_performance_data(self) -> None:
        """Seed 30-day equity curve and completed trade journal entries."""
        now = datetime.now()
        start_cap = 500_000.0

        # Daily cumulative equity history (30 trading days)
        # Smooth realistic compounding curve from ₹5,00,000 to ₹5,24,650
        daily_returns = [
            0.0, 450.0, 820.0, -320.0, 1100.0, 650.0, -480.0, 1420.0, 950.0, -600.0,
            1250.0, 800.0, 2100.0, -750.0, 1300.0, 950.0, -400.0, 1680.0, 1150.0, -520.0,
            1850.0, 1200.0, -900.0, 2250.0, 1400.0, -350.0, 1750.0, 1320.0, 980.0, 1540.0,
        ]

        running_equity = start_cap
        self.equity_curve_data = []
        for i, daily_diff in enumerate(daily_returns):
            running_equity += daily_diff
            date_pt = now - timedelta(days=29 - i)
            # Simulated benchmark (NIFTY 50 scaled)
            nifty_val = start_cap * (1.0 + 0.025 * (i / 30.0) + (random.uniform(-0.005, 0.005)))
            self.equity_curve_data.append({
                "date": date_pt.strftime("%Y-%m-%d"),
                "portfolio_equity": round(running_equity, 2),
                "benchmark_nifty": round(nifty_val, 2),
                "drawdown_pct": round(min(0.0, ((running_equity - 524_650.0) / 524_650.0) * 100), 2),
            })

        # Completed historical trades (14 closed trades: 10 wins, 4 losses)
        self.journal_entries = [
            TradeJournalEntry(
                proposal_id="hist_01",
                symbol="KOTAKBANK",
                direction=TradeDirection.BUY,
                strategy_source=StrategySource.EQUITY_SWING,
                entry_price=1740.0,
                exit_price=1835.0,
                quantity=50,
                planned_risk=2200.0,
                planned_target=4750.0,
                actual_pnl=4750.0,
                actual_pnl_pct=5.46,
                holding_days=7,
                exit_reason="Target Price Achieved",
                lessons="Patient holding allowed full extension into resistance band.",
                opened_at=now - timedelta(days=28),
                closed_at=now - timedelta(days=21),
            ),
            TradeJournalEntry(
                proposal_id="hist_02",
                symbol="NIFTY",
                direction=TradeDirection.SELL,
                strategy_source=StrategySource.OPTIONS_IRON_CONDOR,
                entry_price=48.0,
                exit_price=12.0,
                quantity=75,
                planned_risk=2100.0,
                planned_target=2700.0,
                actual_pnl=2700.0,
                actual_pnl_pct=75.0,
                holding_days=5,
                exit_reason="75% Max Profit Reached on Expiry Day",
                lessons="Theta decay was optimal due to subdued mid-week VIX.",
                opened_at=now - timedelta(days=25),
                closed_at=now - timedelta(days=20),
            ),
            TradeJournalEntry(
                proposal_id="hist_03",
                symbol="TCS",
                direction=TradeDirection.BUY,
                strategy_source=StrategySource.EQUITY_SWING,
                entry_price=3980.0,
                exit_price=3910.0,
                quantity=25,
                planned_risk=1750.0,
                planned_target=3800.0,
                actual_pnl=-1750.0,
                actual_pnl_pct=-1.76,
                holding_days=4,
                exit_reason="Stop Loss Triggered",
                lessons="Tech sector faced sudden mid-week profit booking post US inflation print.",
                opened_at=now - timedelta(days=22),
                closed_at=now - timedelta(days=18),
            ),
            TradeJournalEntry(
                proposal_id="hist_04",
                symbol="MARUTI",
                direction=TradeDirection.BUY,
                strategy_source=StrategySource.EQUITY_SWING,
                entry_price=12200.0,
                exit_price=12750.0,
                quantity=8,
                planned_risk=2000.0,
                planned_target=4400.0,
                actual_pnl=4400.0,
                actual_pnl_pct=4.51,
                holding_days=9,
                exit_reason="Target Price Hit",
                lessons="Clean channel breakout confirmed by monthly retail dispatch numbers.",
                opened_at=now - timedelta(days=20),
                closed_at=now - timedelta(days=11),
            ),
            TradeJournalEntry(
                proposal_id="hist_05",
                symbol="NIFTY",
                direction=TradeDirection.SELL,
                strategy_source=StrategySource.OPTIONS_IRON_CONDOR,
                entry_price=54.0,
                exit_price=18.0,
                quantity=75,
                planned_risk=2250.0,
                planned_target=2700.0,
                actual_pnl=2700.0,
                actual_pnl_pct=66.7,
                holding_days=6,
                exit_reason="Target Met",
                lessons="Short strikes placed safely outside 1.5 standard deviation range.",
                opened_at=now - timedelta(days=17),
                closed_at=now - timedelta(days=11),
            ),
            TradeJournalEntry(
                proposal_id="hist_06",
                symbol="ASIANPAINT",
                direction=TradeDirection.BUY,
                strategy_source=StrategySource.EQUITY_SWING,
                entry_price=2890.0,
                exit_price=2830.0,
                quantity=30,
                planned_risk=1800.0,
                planned_target=3600.0,
                actual_pnl=-1800.0,
                actual_pnl_pct=-2.08,
                holding_days=3,
                exit_reason="Stop Loss Hit",
                lessons="Crude oil spike increased raw material margin anxiety.",
                opened_at=now - timedelta(days=14),
                closed_at=now - timedelta(days=11),
            ),
            TradeJournalEntry(
                proposal_id="hist_07",
                symbol="HINDUNILVR",
                direction=TradeDirection.BUY,
                strategy_source=StrategySource.EQUITY_SWING,
                entry_price=2450.0,
                exit_price=2560.0,
                quantity=35,
                planned_risk=1900.0,
                planned_target=3850.0,
                actual_pnl=3850.0,
                actual_pnl_pct=4.49,
                holding_days=8,
                exit_reason="Trailing Stop Locked Profit",
                lessons="Defensive FMCG rotation provided smooth upward momentum.",
                opened_at=now - timedelta(days=12),
                closed_at=now - timedelta(days=4),
            ),
            TradeJournalEntry(
                proposal_id="hist_08",
                symbol="NIFTY",
                direction=TradeDirection.SELL,
                strategy_source=StrategySource.OPTIONS_IRON_CONDOR,
                entry_price=46.0,
                exit_price=72.0,
                quantity=75,
                planned_risk=1950.0,
                planned_target=2500.0,
                actual_pnl=-1950.0,
                actual_pnl_pct=-56.5,
                holding_days=3,
                exit_reason="Delta Hedge Stop Loss Exited",
                lessons="Gap-up open on global geopolitical ceasefire news tested call wing.",
                opened_at=now - timedelta(days=9),
                closed_at=now - timedelta(days=6),
            ),
        ]

    # ─────────────────────────────────────────────────────────
    # Action Handlers
    # ─────────────────────────────────────────────────────────

    def approve_proposal(self, proposal_id: str, notes: str = "") -> tuple[bool, str]:
        """
        Execute human approval for a pending trade proposal.

        Converts proposal into an approved order ticket, creates open position,
        and synchronizes portfolio metrics in paper trading mode.
        """
        proposal = next((p for p in self.proposals if p.id == proposal_id), None)
        if not proposal:
            return False, f"Proposal {proposal_id} not found."

        # Check expiration
        if proposal.is_expired:
            self.approval_history.insert(0, ApprovalRecord(
                proposal_id=proposal.id,
                status=ApprovalStatus.EXPIRED,
                approved_by="system",
                decided_at=datetime.now(),
                bound_symbol=proposal.symbol,
                bound_quantity=proposal.quantity,
                bound_entry_price=proposal.entry_price,
                bound_direction=proposal.direction,
                notes="Approval rejected: Trade proposal time window expired.",
            ))
            self.proposals = [p for p in self.proposals if p.id != proposal_id]
            self.system_status.pending_approvals = len(self.proposals)
            return False, "This trade proposal has expired and cannot be approved."

        # Check maximum position limits from risk policy
        if proposal.strategy_source == StrategySource.EQUITY_SWING:
            if self.portfolio.equity_position_count >= self.risk_policy.positions.max_equity_positions:
                return False, f"Cannot approve: Max equity position limit ({self.risk_policy.positions.max_equity_positions}) reached."
        elif proposal.strategy_source == StrategySource.OPTIONS_IRON_CONDOR:
            if self.portfolio.options_strategy_count >= self.risk_policy.positions.max_options_strategies:
                return False, f"Cannot approve: Max options strategy limit ({self.risk_policy.positions.max_options_strategies}) reached."

        # Check capital allocation ceilings
        capital_needed = (
            (proposal.entry_price * proposal.quantity)
            if proposal.strategy_source == StrategySource.EQUITY_SWING
            else 35_000.0  # approximate margin for 1 lot iron condor
        )

        if self.portfolio.available_capital < capital_needed:
            return False, f"Insufficient paper trading capital. Needed: {format_inr(capital_needed)}, Available: {format_inr(self.portfolio.available_capital)}"

        now = datetime.now()

        # 1. Record approval
        approval_rec = ApprovalRecord(
            proposal_id=proposal.id,
            status=ApprovalStatus.APPROVED,
            approved_by="user",
            decided_at=now,
            bound_symbol=proposal.symbol,
            bound_quantity=proposal.quantity,
            bound_entry_price=proposal.entry_price,
            bound_direction=proposal.direction,
            notes=notes or "Approved via Streamlit Trade Approvals page.",
        )
        self.approval_history.insert(0, approval_rec)

        # 2. Generate simulated filled OrderTicket
        ticket_product = (
            getattr(proposal, "product", Product.CNC)
            if proposal.strategy_source == StrategySource.EQUITY_SWING
            else Product.NRML
        )
        order = OrderTicket(
            proposal_id=proposal.id,
            approval_id=approval_rec.id,
            symbol=proposal.symbol,
            exchange=proposal.exchange,
            direction=proposal.direction,
            order_type=OrderType.LIMIT,
            quantity=proposal.quantity,
            price=proposal.entry_price,
            product=ticket_product,
            status=OrderStatus.FILLED,
            broker_order_id=f"PAPER_{generate_id()}",
            filled_quantity=proposal.quantity,
            average_fill_price=proposal.entry_price,
            created_at=now,
            submitted_at=now,
            filled_at=now,
        )
        self.order_tickets.append(order)

        # 3. Create open Position
        new_position = Position(
            symbol=proposal.symbol,
            exchange=proposal.exchange,
            direction=proposal.direction,
            quantity=proposal.quantity,
            entry_price=proposal.entry_price,
            current_price=proposal.entry_price,
            stop_loss=proposal.stop_loss,
            target_price=proposal.target_price,
            strategy_source=proposal.strategy_source,
            opened_at=now,
            order_id=order.id,
            proposal_id=proposal.id,
            option_legs=proposal.options_legs,
        )
        self.portfolio.positions.append(new_position)

        # 4. Update Portfolio Capital
        if proposal.strategy_source == StrategySource.EQUITY_SWING:
            self.portfolio.equity_deployed += capital_needed
        else:
            self.portfolio.options_margin_used += capital_needed

        self.portfolio.deployed_capital += capital_needed
        self.portfolio.available_capital -= capital_needed
        self.portfolio.open_risk += proposal.risk_amount

        # 5. Remove from active proposals
        self.proposals = [p for p in self.proposals if p.id != proposal_id]
        self.system_status.pending_approvals = len(self.proposals)
        self.system_status.open_positions = len(self.portfolio.positions)

        # 6. Add Activity Log
        self.activity_logs.insert(0, {
            "time": now,
            "type": "APPROVE",
            "badge": "APPROVED",
            "message": f"User APPROVED {proposal.symbol} {proposal.direction.value}: {proposal.quantity} units @ {format_inr(proposal.entry_price)} (Paper fill recorded)",
        })

        return True, f"Successfully executed paper order for {proposal.symbol} ({proposal.quantity} shares @ {format_inr(proposal.entry_price)})."

    def reject_proposal(self, proposal_id: str, reason: str = "") -> tuple[bool, str]:
        """Reject and archive a pending trade proposal."""
        proposal = next((p for p in self.proposals if p.id == proposal_id), None)
        if not proposal:
            return False, f"Proposal {proposal_id} not found."

        now = datetime.now()
        reject_rec = ApprovalRecord(
            proposal_id=proposal.id,
            status=ApprovalStatus.REJECTED,
            approved_by="user",
            decided_at=now,
            bound_symbol=proposal.symbol,
            bound_quantity=proposal.quantity,
            bound_entry_price=proposal.entry_price,
            bound_direction=proposal.direction,
            notes=reason or "Manual rejection by user from approval interface.",
        )
        self.approval_history.insert(0, reject_rec)

        self.proposals = [p for p in self.proposals if p.id != proposal_id]
        self.system_status.pending_approvals = len(self.proposals)

        self.activity_logs.insert(0, {
            "time": now,
            "type": "REJECT",
            "badge": "REJECTED",
            "message": f"User REJECTED proposal for {proposal.symbol} {proposal.direction.value}. Reason: {reason or 'Discretionary'}",
        })

        return True, f"Trade proposal for {proposal.symbol} rejected and logged."

    def close_position(self, position_id: str, exit_price: float | None = None, exit_reason: str = "Manual Close") -> tuple[bool, str]:
        """Close an existing open position, calculate realized P&L, and move to journal."""
        pos = next((p for p in self.portfolio.positions if p.id == position_id), None)
        if not pos:
            return False, f"Position {position_id} not found."

        price = exit_price if exit_price is not None else pos.current_price
        now = datetime.now()

        # Realized P&L
        if pos.direction == TradeDirection.BUY:
            pnl = (price - pos.entry_price) * pos.quantity
        else:
            pnl = (pos.entry_price - price) * pos.quantity

        pnl_pct = (pnl / (pos.entry_price * pos.quantity)) * 100 if (pos.entry_price * pos.quantity) > 0 else 0.0

        # Move to journal
        holding_days = (now - pos.opened_at).days
        self.journal_entries.insert(0, TradeJournalEntry(
            proposal_id=pos.proposal_id or generate_id(),
            symbol=pos.symbol,
            direction=pos.direction,
            strategy_source=pos.strategy_source,
            entry_price=pos.entry_price,
            exit_price=price,
            quantity=pos.quantity,
            planned_risk=abs(pos.entry_price - pos.stop_loss) * pos.quantity,
            planned_target=abs(pos.target_price - pos.entry_price) * pos.quantity,
            actual_pnl=round(pnl, 2),
            actual_pnl_pct=round(pnl_pct, 2),
            holding_days=max(1, holding_days),
            exit_reason=exit_reason,
            lessons=f"Closed at {format_inr(price)}. Strategy executed as planned.",
            opened_at=pos.opened_at,
            closed_at=now,
        ))

        # Adjust capital
        capital_freed = pos.entry_price * pos.quantity
        if pos.strategy_source == StrategySource.EQUITY_SWING:
            self.portfolio.equity_deployed = max(0.0, self.portfolio.equity_deployed - capital_freed)
        else:
            self.portfolio.options_margin_used = max(0.0, self.portfolio.options_margin_used - 35_000.0)

        self.portfolio.deployed_capital = max(0.0, self.portfolio.deployed_capital - capital_freed)
        self.portfolio.available_capital += (capital_freed + pnl)
        self.portfolio.total_capital += pnl
        self.portfolio.realized_pnl_today += pnl
        self.portfolio.realized_pnl_month += pnl

        # Remove from active positions
        self.portfolio.positions = [p for p in self.portfolio.positions if p.id != position_id]
        self.system_status.open_positions = len(self.portfolio.positions)

        self.activity_logs.insert(0, {
            "time": now,
            "type": "CLOSE",
            "badge": "CLOSED",
            "message": f"Closed position in {pos.symbol} @ {format_inr(price)} | P&L: {format_inr(pnl, show_sign=True)} ({format_percent(pnl_pct)})",
        })

        return True, f"Closed {pos.symbol} position with P&L {format_inr(pnl, show_sign=True)}."

    def run_equity_screener(self) -> int:
        """Refresh screened stocks with live NSE pricing levels and log scan completion."""
        now = datetime.now()
        self._seed_screened_stocks()
        self.activity_logs.insert(0, {
            "time": now,
            "type": "SCAN",
            "badge": "COMPLETED",
            "message": f"Stock Screener scanned 50 candidate stocks: {len(self.screened_stocks)} setups verified against live NSE prices.",
        })
        return len(self.screened_stocks)

    def analyze_options(self) -> IronCondorSetup:
        """Simulate quantitative Iron Condor optimization for current NIFTY parameters."""
        now = datetime.now()
        self.activity_logs.insert(0, {
            "time": now,
            "type": "OPTIONS",
            "badge": "ANALYSIS",
            "message": "NIFTY Iron Condor quantitative analyzer recalculated strikes for 5 DTE (POP: 74.2%).",
        })
        return self.current_iron_condor

    def generate_mock_proposal(self) -> TradeProposal:
        """Create a fresh trade proposal priced against live NSE market quotes."""
        now = datetime.now()
        candidates = [
            ("BHARTIARTL", 0.82, "Telecom tariff tailwinds + 5G capex turnaround"),
            ("LT", 0.79, "Order backlog expansion across Middle East infrastructure"),
            ("SUNPHARMA", 0.81, "Specialty dermatological portfolio sales acceleration"),
            ("SBIN", 0.84, "Strong credit growth and pristine PSU asset quality"),
            ("AXISBANK", 0.80, "Steady NIM resilience and institutional accumulation"),
        ]
        sym, conf, note = random.choice(candidates)
        entry = get_live_price(sym, force_refresh=True)
        stop = round(entry * 0.97, 2)
        tgt = round(entry * 1.065, 2)
        risk_ps = max(1.0, entry - stop)
        qty = max(1, int(1600.0 / risk_ps))
        risk = round(qty * risk_ps, 2)
        rr = round((tgt - entry) / risk_ps, 2)

        prop = TradeProposal(
            id="prop_" + generate_id(),
            symbol=sym,
            exchange=Exchange.NSE,
            direction=TradeDirection.BUY,
            entry_price=entry,
            stop_loss=stop,
            target_price=tgt,
            quantity=qty,
            risk_amount=risk,
            risk_reward_ratio=rr,
            confidence=conf,
            reasoning=f"{sym} triggered a high-conviction momentum swing setup. {note}. Volume is 2.3x 20-day moving average.",
            invalidation_conditions=[
                f"Close below stop loss level ₹{stop:.2f}",
                "Broad market Nifty 50 falls >1.2% intraday",
                "Sectoral index demonstrates adverse relative weakness",
            ],
            strategy_source=StrategySource.EQUITY_SWING,
            holding_period_days=7,
            proposed_at=now,
            expires_at=now + timedelta(minutes=5),
        )
        self.proposals.append(prop)
        self.system_status.pending_approvals = len(self.proposals)

        self.activity_logs.insert(0, {
            "time": now,
            "type": "PROPOSAL",
            "badge": "NEW",
            "message": f"Generated new trade proposal for {sym} (Approval required within 300s)",
        })
        return prop

    def toggle_circuit_breaker(self) -> bool:
        """Toggle system circuit breaker for safety demonstration."""
        self.system_status.circuit_breaker_triggered = not self.system_status.circuit_breaker_triggered
        state_str = "TRIPPED (Trading Suspended)" if self.system_status.circuit_breaker_triggered else "RESET (Trading Active)"
        self.activity_logs.insert(0, {
            "time": datetime.now(),
            "type": "RISK",
            "badge": "CIRCUIT",
            "message": f"Circuit breaker status changed to: {state_str}",
        })
        return self.system_status.circuit_breaker_triggered


# ═══════════════════════════════════════════════════════════
# Session State Singleton
# ═══════════════════════════════════════════════════════════

def get_paper_engine() -> PaperTradingEngine:
    """
    Retrieve or initialize the singleton PaperTradingEngine in Streamlit session_state.

    Ensures that all pages share the exact same in-memory state during execution.
    """
    if "paper_engine" not in st.session_state:
        st.session_state["paper_engine"] = PaperTradingEngine()
    return st.session_state["paper_engine"]
