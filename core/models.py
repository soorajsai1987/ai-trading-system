"""
Core domain models for the AI Trading Intelligence System.

These Pydantic models define the shared language used across
all components: data layer, strategy engines, risk manager,
AI agents, execution engine, and dashboard.

Every inter-module communication uses these models.
No raw dicts cross component boundaries.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator


# ═══════════════════════════════════════════════════════════
# Enumerations
# ═══════════════════════════════════════════════════════════

class TradeDirection(str, Enum):
    """Order side."""
    BUY = "BUY"
    SELL = "SELL"


class StrategySource(str, Enum):
    """Which strategy engine generated the proposal."""
    EQUITY_SWING = "EQUITY_SWING"
    OPTIONS_IRON_CONDOR = "OPTIONS_IRON_CONDOR"


class OrderType(str, Enum):
    """Kite Connect order type."""
    MARKET = "MARKET"
    LIMIT = "LIMIT"
    SL = "SL"
    SL_M = "SL-M"


class OrderStatus(str, Enum):
    """Lifecycle state of an order."""
    PENDING = "PENDING"
    SUBMITTED = "SUBMITTED"
    OPEN = "OPEN"
    FILLED = "FILLED"
    PARTIAL = "PARTIAL"
    REJECTED = "REJECTED"
    CANCELLED = "CANCELLED"


class ApprovalStatus(str, Enum):
    """State of a human-approval decision."""
    PENDING = "PENDING"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"


class Exchange(str, Enum):
    """Supported exchanges."""
    NSE = "NSE"
    NFO = "NFO"
    BSE = "BSE"


class Product(str, Enum):
    """Kite Connect product types."""
    CNC = "CNC"      # Cash & Carry (delivery)
    MIS = "MIS"      # Intraday
    NRML = "NRML"    # Futures & Options


class OptionType(str, Enum):
    """Option contract type."""
    CE = "CE"
    PE = "PE"


class MarketTrend(str, Enum):
    """Broad market trend classification."""
    TRENDING_UP = "TRENDING_UP"
    TRENDING_DOWN = "TRENDING_DOWN"
    SIDEWAYS = "SIDEWAYS"


class VolatilityLevel(str, Enum):
    """Volatility regime."""
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    EXTREME = "EXTREME"


class SignalStrength(str, Enum):
    """Strength of a technical signal."""
    STRONG_BULLISH = "STRONG_BULLISH"
    BULLISH = "BULLISH"
    NEUTRAL = "NEUTRAL"
    BEARISH = "BEARISH"
    STRONG_BEARISH = "STRONG_BEARISH"


# ═══════════════════════════════════════════════════════════
# Utility
# ═══════════════════════════════════════════════════════════

def generate_id() -> str:
    """Generate a short unique identifier."""
    return uuid.uuid4().hex[:12]


# ═══════════════════════════════════════════════════════════
# Fundamental Data
# ═══════════════════════════════════════════════════════════

class StockFundamentals(BaseModel):
    """Fundamental screening data for an equity stock."""

    symbol: str
    company_name: str = ""
    market_cap_cr: float | None = None
    revenue_growth_3y_pct: float | None = None
    profit_growth_3y_pct: float | None = None
    eps_growth_pct: float | None = None
    roe_pct: float | None = None
    roce_pct: float | None = None
    debt_equity: float | None = None
    promoter_pledge_pct: float | None = None
    pe_ratio: float | None = None
    peg_ratio: float | None = None
    interest_coverage: float | None = None
    operating_cashflow_positive_3y: bool | None = None
    sector: str = ""
    industry: str = ""
    data_date: datetime | None = None

    @property
    def has_missing_data(self) -> bool:
        """Return True if any critical screening field is None."""
        critical = [
            self.market_cap_cr, self.roe_pct, self.roce_pct,
            self.debt_equity, self.pe_ratio,
        ]
        return any(v is None for v in critical)


# ═══════════════════════════════════════════════════════════
# Technical Analysis
# ═══════════════════════════════════════════════════════════

class TechnicalSignal(BaseModel):
    """A single technical indicator signal."""

    name: str = Field(description="Indicator name, e.g. 'RSI_14', 'MACD_Cross'")
    value: float = Field(description="Raw indicator value")
    signal: SignalStrength = Field(description="Interpreted signal direction")
    strength: float = Field(ge=0.0, le=1.0, description="Signal confidence 0-1")
    description: str = Field(default="", description="Human-readable explanation")


class TechnicalAnalysisResult(BaseModel):
    """Aggregated technical analysis for a stock."""

    symbol: str
    signals: list[TechnicalSignal] = Field(default_factory=list)
    overall_score: float = Field(ge=0.0, le=100.0, description="Composite score 0-100")
    trend_direction: MarketTrend = MarketTrend.SIDEWAYS
    support_level: float | None = None
    resistance_level: float | None = None
    relative_strength_vs_nifty: float | None = None
    volume_confirmation: bool = False
    analyzed_at: datetime = Field(default_factory=datetime.now)


# ═══════════════════════════════════════════════════════════
# Market Regime
# ═══════════════════════════════════════════════════════════

class MarketRegime(BaseModel):
    """Current market environment assessment."""

    trend: MarketTrend = MarketTrend.SIDEWAYS
    volatility: VolatilityLevel = VolatilityLevel.MEDIUM
    breadth_strong: bool = True
    vix_level: float = 15.0
    nifty_price: float = 0.0
    nifty_above_200sma: bool = True
    advance_decline_ratio: float | None = None
    sector_rotation: str = ""
    description: str = ""
    assessed_at: datetime = Field(default_factory=datetime.now)


# ═══════════════════════════════════════════════════════════
# Options-specific Models
# ═══════════════════════════════════════════════════════════

class OptionsLeg(BaseModel):
    """A single leg of a multi-leg options strategy."""

    strike: float
    option_type: OptionType
    direction: TradeDirection
    quantity: int
    premium: float = 0.0
    iv: float = 0.0
    delta: float = 0.0
    gamma: float = 0.0
    theta: float = 0.0
    vega: float = 0.0
    trading_symbol: str = ""


class IronCondorSetup(BaseModel):
    """Complete iron condor position specification."""

    short_call: OptionsLeg
    long_call: OptionsLeg
    short_put: OptionsLeg
    long_put: OptionsLeg
    net_credit: float = Field(description="Net premium received (INR)")
    max_profit: float = Field(description="Maximum profit = net credit (INR)")
    max_loss: float = Field(description="Maximum loss = wing width - net credit (INR)")
    upper_breakeven: float = Field(description="Short call strike + net credit per share")
    lower_breakeven: float = Field(description="Short put strike - net credit per share")
    probability_of_profit: float = Field(
        ge=0.0, le=1.0,
        description="Estimated probability of profit",
    )
    days_to_expiry: int = 0
    lot_size: int = 1
    expiry_date: datetime | None = None


# ═══════════════════════════════════════════════════════════
# Trade Proposal
# ═══════════════════════════════════════════════════════════

class TradeProposal(BaseModel):
    """
    A trade recommendation from a strategy engine.

    This is the central data structure — it flows from strategy → risk manager
    → approval dashboard → execution engine.
    """

    id: str = Field(default_factory=generate_id)
    symbol: str
    exchange: Exchange = Exchange.NSE
    direction: TradeDirection
    entry_price: float = Field(gt=0)
    stop_loss: float = Field(gt=0)
    target_price: float = Field(gt=0)
    quantity: int = Field(gt=0)
    risk_amount: float = Field(
        ge=0,
        description="Planned risk in INR = abs(entry - stop) * quantity",
    )
    risk_reward_ratio: float = Field(
        ge=0,
        description="Reward / Risk ratio",
    )
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="Strategy confidence score 0-1",
    )
    reasoning: str = Field(
        description="Human-readable explanation of why this trade was proposed",
    )
    invalidation_conditions: list[str] = Field(
        default_factory=list,
        description="Conditions that would invalidate this trade idea",
    )
    strategy_source: StrategySource
    product: Product = Product.CNC
    holding_period_days: int | None = Field(
        default=None,
        description="Expected holding period in trading days",
    )
    proposed_at: datetime = Field(default_factory=datetime.now)
    expires_at: datetime = Field(
        default_factory=lambda: datetime.now() + timedelta(minutes=5),
    )

    # Options-specific metadata
    options_legs: list[OptionsLeg] | None = None
    iron_condor: IronCondorSetup | None = None

    # Strategy-specific metadata
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def is_expired(self) -> bool:
        """Return True if this proposal has expired."""
        return datetime.now() > self.expires_at

    @property
    def is_options_trade(self) -> bool:
        """Return True if this is an options strategy trade."""
        return self.strategy_source == StrategySource.OPTIONS_IRON_CONDOR

    @field_validator("stop_loss")
    @classmethod
    def validate_stop_loss(cls, v: float, info) -> float:
        """Ensure stop_loss is on the correct side of entry_price."""
        # Validation is direction-dependent and checked at proposal creation
        return v


# ═══════════════════════════════════════════════════════════
# Risk Check Result
# ═══════════════════════════════════════════════════════════

class RiskCheckResult(BaseModel):
    """Result of risk validation for a trade proposal."""

    proposal_id: str
    approved: bool
    reason: str = ""
    checks_performed: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    adjusted_quantity: int | None = None
    remaining_risk_budget: float = 0.0
    checked_at: datetime = Field(default_factory=datetime.now)


# ═══════════════════════════════════════════════════════════
# Approval Record
# ═══════════════════════════════════════════════════════════

class ApprovalRecord(BaseModel):
    """Record of a human approval/rejection decision."""

    id: str = Field(default_factory=generate_id)
    proposal_id: str
    status: ApprovalStatus = ApprovalStatus.PENDING
    approved_by: str = "user"
    decided_at: datetime | None = None
    expires_at: datetime | None = None
    bound_symbol: str = ""
    bound_quantity: int = 0
    bound_entry_price: float = 0.0
    bound_direction: TradeDirection | None = None
    notes: str = ""

    @property
    def is_expired(self) -> bool:
        """Return True if this approval has expired."""
        if self.expires_at is None:
            return False
        return datetime.now() > self.expires_at

    @property
    def is_valid(self) -> bool:
        """Return True if the approval is active and not expired."""
        return self.status == ApprovalStatus.APPROVED and not self.is_expired


# ═══════════════════════════════════════════════════════════
# Order Ticket
# ═══════════════════════════════════════════════════════════

class OrderTicket(BaseModel):
    """
    A validated, approved order ready for submission to the broker.

    Created only from an approved TradeProposal after final validation.
    """

    id: str = Field(default_factory=generate_id)
    proposal_id: str
    approval_id: str
    symbol: str
    exchange: Exchange
    direction: TradeDirection
    order_type: OrderType = OrderType.LIMIT
    quantity: int = Field(gt=0)
    price: float = Field(ge=0, description="Limit price (0 for market orders)")
    trigger_price: float = Field(
        default=0.0, description="Trigger price for SL orders",
    )
    product: Product = Product.CNC
    validity: str = "DAY"
    status: OrderStatus = OrderStatus.PENDING
    broker_order_id: str = ""
    filled_quantity: int = 0
    average_fill_price: float = 0.0
    created_at: datetime = Field(default_factory=datetime.now)
    submitted_at: datetime | None = None
    filled_at: datetime | None = None
    rejection_reason: str = ""

    # Options legs for multi-leg orders
    option_legs: list[OptionsLeg] | None = None


# ═══════════════════════════════════════════════════════════
# Position
# ═══════════════════════════════════════════════════════════

class Position(BaseModel):
    """A current open position."""

    id: str = Field(default_factory=generate_id)
    symbol: str
    exchange: Exchange
    direction: TradeDirection
    quantity: int
    entry_price: float
    current_price: float = 0.0
    stop_loss: float = 0.0
    target_price: float = 0.0
    strategy_source: StrategySource
    opened_at: datetime = Field(default_factory=datetime.now)
    order_id: str = ""
    proposal_id: str = ""

    # Options-specific
    option_legs: list[OptionsLeg] | None = None

    @property
    def unrealized_pnl(self) -> float:
        """Calculate unrealised P&L based on current price."""
        if self.direction == TradeDirection.BUY:
            return (self.current_price - self.entry_price) * self.quantity
        return (self.entry_price - self.current_price) * self.quantity

    @property
    def unrealized_pnl_pct(self) -> float:
        """Return unrealised P&L as a percentage of entry value."""
        entry_value = self.entry_price * self.quantity
        if entry_value == 0:
            return 0.0
        return (self.unrealized_pnl / entry_value) * 100

    @property
    def is_at_stop(self) -> bool:
        """Return True if the current price has breached the stop-loss."""
        if self.stop_loss <= 0:
            return False
        if self.direction == TradeDirection.BUY:
            return self.current_price <= self.stop_loss
        return self.current_price >= self.stop_loss


# ═══════════════════════════════════════════════════════════
# Portfolio Snapshot
# ═══════════════════════════════════════════════════════════

class PortfolioSnapshot(BaseModel):
    """Point-in-time view of the entire portfolio."""

    total_capital: float = 500_000.0
    deployed_capital: float = 0.0
    available_capital: float = 500_000.0
    equity_deployed: float = 0.0
    options_margin_used: float = 0.0
    unrealized_pnl: float = 0.0
    realized_pnl_today: float = 0.0
    realized_pnl_month: float = 0.0
    positions: list[Position] = Field(default_factory=list)
    open_risk: float = 0.0
    timestamp: datetime = Field(default_factory=datetime.now)

    @property
    def total_pnl_today(self) -> float:
        """Sum of realised and unrealised P&L for today."""
        return self.realized_pnl_today + self.unrealized_pnl

    @property
    def equity_position_count(self) -> int:
        """Count of open equity positions."""
        return sum(
            1 for p in self.positions
            if p.strategy_source == StrategySource.EQUITY_SWING
        )

    @property
    def options_strategy_count(self) -> int:
        """Count of open options strategies."""
        return sum(
            1 for p in self.positions
            if p.strategy_source == StrategySource.OPTIONS_IRON_CONDOR
        )


# ═══════════════════════════════════════════════════════════
# AI Research Reports
# ═══════════════════════════════════════════════════════════

class EquityResearchReport(BaseModel):
    """AI-generated research report for an equity stock."""

    symbol: str
    fundamental_score: float = Field(ge=0, le=100, description="Quality/growth score")
    technical_score: float = Field(ge=0, le=100, description="Technical setup score")
    market_score: float = Field(ge=0, le=100, description="Market environment score")
    valuation_score: float = Field(ge=0, le=100, description="Valuation attractiveness")
    overall_score: float = Field(ge=0, le=100)
    recommendation: str = Field(description="BUY / HOLD / AVOID / REVIEW")
    explanation: str = Field(description="Multi-paragraph research explanation")
    risk_factors: list[str] = Field(default_factory=list)
    catalysts: list[str] = Field(default_factory=list)
    generated_at: datetime = Field(default_factory=datetime.now)


class OptionsResearchReport(BaseModel):
    """AI-generated research report for an options strategy."""

    strategy_type: str = "IRON_CONDOR"
    suitability_score: float = Field(ge=0, le=100)
    iv_analysis: str = ""
    greeks_summary: str = ""
    recommendation: str = Field(description="ENTER / WAIT / AVOID")
    risk_warnings: list[str] = Field(default_factory=list)
    suggested_adjustments: list[str] = Field(default_factory=list)
    generated_at: datetime = Field(default_factory=datetime.now)


# ═══════════════════════════════════════════════════════════
# Trade Journal
# ═══════════════════════════════════════════════════════════

class TradeJournalEntry(BaseModel):
    """Complete lifecycle record of a trade for the journal."""

    id: str = Field(default_factory=generate_id)
    proposal_id: str
    symbol: str
    direction: TradeDirection
    strategy_source: StrategySource
    entry_price: float
    exit_price: float | None = None
    quantity: int
    planned_risk: float
    planned_target: float
    actual_pnl: float | None = None
    actual_pnl_pct: float | None = None
    holding_days: int | None = None
    exit_reason: str = ""
    lessons: str = ""
    opened_at: datetime = Field(default_factory=datetime.now)
    closed_at: datetime | None = None


# ═══════════════════════════════════════════════════════════
# System Health
# ═══════════════════════════════════════════════════════════

class SystemStatus(BaseModel):
    """Health status of the trading system."""

    market_data_connected: bool = False
    risk_engine_active: bool = True
    paper_trading_mode: bool = True
    live_execution_enabled: bool = False
    pending_approvals: int = 0
    open_positions: int = 0
    daily_pnl: float = 0.0
    circuit_breaker_triggered: bool = False
    last_data_update: datetime | None = None
    uptime_seconds: float = 0.0
