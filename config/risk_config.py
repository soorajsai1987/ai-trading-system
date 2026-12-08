"""
Risk policy configuration.

Defines all risk limits, capital allocation rules, and trading constraints
as immutable Pydantic models. These are loaded from the global Settings
but can be overridden per-strategy or per-session.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from config.settings import get_settings


class CapitalAllocation(BaseModel):
    """Capital allocation ceilings by purpose."""

    equity_ceiling: float = Field(
        description="Maximum capital deployable to equity swing trades (INR)",
    )
    options_ceiling: float = Field(
        description="Maximum capital allocatable to options margin (INR)",
    )
    reserve: float = Field(
        description="Uncommitted cash reserve (INR)",
    )
    total: float = Field(
        description="Total trading capital (INR)",
    )

    def validate_allocations(self) -> bool:
        """Check that allocations do not exceed total capital."""
        return (self.equity_ceiling + self.options_ceiling + self.reserve) <= self.total


class PositionLimits(BaseModel):
    """Maximum concurrent position limits."""

    max_equity_positions: int = Field(
        default=3,
        description="Maximum concurrent equity swing positions",
    )
    max_options_strategies: int = Field(
        default=1,
        description="Maximum concurrent NIFTY options strategies",
    )
    allow_averaging_down: bool = Field(
        default=False,
        description="Whether averaging down on losing positions is permitted",
    )


class LossLimits(BaseModel):
    """Daily and monthly loss limits (INR)."""

    daily_loss_limit: float = Field(
        description="Maximum permitted realised + unrealised loss in a single trading day",
    )
    monthly_loss_limit: float = Field(
        description="Maximum permitted cumulative loss in a calendar month",
    )
    pause_on_daily_limit: bool = Field(
        default=True,
        description="Pause trading and require manual review after daily limit",
    )
    block_on_monthly_limit: bool = Field(
        default=True,
        description="Block all new trades after monthly limit is breached",
    )


class RiskPolicy(BaseModel):
    """
    Complete risk policy for the trading system.

    Both strategy engines must pass through these checks before
    any trade proposal reaches the approval dashboard.
    """

    max_risk_per_trade: float = Field(
        description="Maximum planned risk per individual trade (INR)",
    )
    max_aggregate_risk: float = Field(
        description="Maximum total open risk across all positions (INR)",
    )
    options_max_loss_per_strategy: float = Field(
        description="Maximum defined loss per options strategy (INR)",
    )
    capital: CapitalAllocation
    positions: PositionLimits
    losses: LossLimits
    require_stop_loss: bool = Field(
        default=True,
        description="Reject any trade that cannot define a stop-loss",
    )
    require_fresh_data: bool = Field(
        default=True,
        description="Reject trades when market data is stale (>5 min old)",
    )
    stale_data_threshold_seconds: int = Field(
        default=300,
        description="Market data older than this is considered stale",
    )
    approval_expiry_seconds: int = Field(
        default=300,
        description="Approved trades expire after this many seconds",
    )
    price_tolerance_percent: float = Field(
        default=1.0,
        description="Maximum price movement (%) before approval is invalidated",
    )


def get_risk_policy() -> RiskPolicy:
    """Build the risk policy from the current application settings."""
    s = get_settings()
    return RiskPolicy(
        max_risk_per_trade=s.max_risk_per_trade,
        max_aggregate_risk=s.max_aggregate_risk,
        options_max_loss_per_strategy=s.options_max_loss_per_strategy,
        capital=CapitalAllocation(
            equity_ceiling=s.equity_capital_ceiling,
            options_ceiling=s.options_capital_ceiling,
            reserve=s.reserve_capital,
            total=s.trading_capital,
        ),
        positions=PositionLimits(
            max_equity_positions=s.max_equity_positions,
            max_options_strategies=s.max_options_strategies,
            allow_averaging_down=False,
        ),
        losses=LossLimits(
            daily_loss_limit=s.daily_loss_limit,
            monthly_loss_limit=s.monthly_loss_limit,
            pause_on_daily_limit=True,
            block_on_monthly_limit=True,
        ),
        require_stop_loss=True,
        require_fresh_data=True,
        stale_data_threshold_seconds=300,
        approval_expiry_seconds=s.approval_expiry_seconds,
        price_tolerance_percent=s.price_tolerance_percent,
    )
