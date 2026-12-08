"""
Unit tests for the Risk Manager module.

Tests risk validation rules: risk per trade, aggregate open risk, daily/monthly loss
limits, position count limits, stop loss presence, proposal expiry, and capital ceilings.
"""
from __future__ import annotations

from datetime import datetime, timedelta

import pytest
from pydantic import ValidationError

from config.risk_config import RiskPolicy
from core.models import (
    Exchange,
    PortfolioSnapshot,
    Position,
    StrategySource,
    TradeDirection,
    TradeProposal,
)
from risk.risk_manager import RiskManager


def test_valid_proposal_passes(
    sample_risk_policy: RiskPolicy,
    sample_trade_proposal: TradeProposal,
    sample_portfolio_empty: PortfolioSnapshot,
) -> None:
    """A valid proposal within all risk boundaries should be approved."""
    rm = RiskManager(policy=sample_risk_policy)
    result = rm.validate_proposal(sample_trade_proposal, sample_portfolio_empty)

    assert result.approved is True
    assert "passed" in result.reason.lower()
    assert result.remaining_risk_budget > 0
    assert "stop_loss_defined" in result.checks_performed
    assert "risk_per_trade" in result.checks_performed
    assert "aggregate_risk" in result.checks_performed


def test_exceeds_risk_per_trade(
    sample_risk_policy: RiskPolicy,
    sample_trade_proposal: TradeProposal,
    sample_portfolio_empty: PortfolioSnapshot,
) -> None:
    """Proposal with risk amount exceeding the per-trade limit (₹2,500) must be rejected."""
    rm = RiskManager(policy=sample_risk_policy)

    # Set risk amount to 3,500 (> 2,500 limit)
    oversized_prop = sample_trade_proposal.model_copy(
        update={"quantity": 50, "risk_amount": 4000.0}
    )
    result = rm.validate_proposal(oversized_prop, sample_portfolio_empty)

    assert result.approved is False
    assert "risk per trade" in result.reason.lower()
    assert result.adjusted_quantity is not None
    assert result.adjusted_quantity < oversized_prop.quantity


def test_exceeds_aggregate_risk(
    sample_risk_policy: RiskPolicy,
    sample_trade_proposal: TradeProposal,
    sample_portfolio_empty: PortfolioSnapshot,
) -> None:
    """Trade that would push portfolio open risk beyond aggregate ceiling (₹7,500) must be rejected."""
    rm = RiskManager(policy=sample_risk_policy)

    # Portfolio already has ₹6,000 open risk; adding ₹2,480 pushes total to ₹8,480 > ₹7,500
    portfolio_high_risk = sample_portfolio_empty.model_copy(
        update={"open_risk": 6000.0}
    )
    result = rm.validate_proposal(sample_trade_proposal, portfolio_high_risk)

    assert result.approved is False
    assert "aggregate open risk" in result.reason.lower() or "aggregate" in result.reason.lower()


def test_daily_loss_limit_reached(
    sample_risk_policy: RiskPolicy,
    sample_trade_proposal: TradeProposal,
    sample_portfolio_empty: PortfolioSnapshot,
) -> None:
    """When daily loss reaches or breaches daily loss limit (-₹5,000), new proposals must be rejected."""
    rm = RiskManager(policy=sample_risk_policy)

    portfolio_daily_loss = sample_portfolio_empty.model_copy(
        update={"realized_pnl_today": -5000.0, "unrealized_pnl": 0.0}
    )
    result = rm.validate_proposal(sample_trade_proposal, portfolio_daily_loss)

    assert result.approved is False
    assert "daily loss limit" in result.reason.lower()


def test_monthly_loss_limit_reached(
    sample_risk_policy: RiskPolicy,
    sample_trade_proposal: TradeProposal,
    sample_portfolio_empty: PortfolioSnapshot,
) -> None:
    """When monthly realized loss hits monthly limit (-₹10,000), new proposals must be rejected."""
    rm = RiskManager(policy=sample_risk_policy)

    portfolio_monthly_loss = sample_portfolio_empty.model_copy(
        update={"realized_pnl_month": -10000.0}
    )
    result = rm.validate_proposal(sample_trade_proposal, portfolio_monthly_loss)

    assert result.approved is False
    assert "monthly loss limit" in result.reason.lower()


def test_max_equity_positions_reached(
    sample_risk_policy: RiskPolicy,
    sample_trade_proposal: TradeProposal,
    sample_portfolio_empty: PortfolioSnapshot,
) -> None:
    """When 3 equity positions are already open, 4th proposal must be rejected."""
    rm = RiskManager(policy=sample_risk_policy)

    positions = [
        Position(
            symbol=f"STOCK_{i}",
            exchange=Exchange.NSE,
            direction=TradeDirection.BUY,
            quantity=10,
            entry_price=100.0,
            strategy_source=StrategySource.EQUITY_SWING,
        )
        for i in range(3)
    ]
    portfolio_at_limit = sample_portfolio_empty.model_copy(
        update={"positions": positions}
    )

    result = rm.validate_proposal(sample_trade_proposal, portfolio_at_limit)

    assert result.approved is False
    assert "max equity positions" in result.reason.lower()


def test_no_stop_loss(
    sample_risk_policy: RiskPolicy,
    sample_trade_proposal: TradeProposal,
    sample_portfolio_empty: PortfolioSnapshot,
) -> None:
    """Proposal with missing or zero stop-loss must be rejected."""
    rm = RiskManager(policy=sample_risk_policy)

    # 1. Pydantic schema validation check
    with pytest.raises(ValidationError):
        TradeProposal(
            symbol="RELIANCE",
            exchange=Exchange.NSE,
            direction=TradeDirection.BUY,
            entry_price=2800.0,
            stop_loss=0.0,  # Field(gt=0)
            target_price=2960.0,
            quantity=31,
            risk_amount=2480.0,
            risk_reward_ratio=2.0,
            confidence=0.8,
            reasoning="Test proposal with zero stop loss",
            strategy_source=StrategySource.EQUITY_SWING,
        )

    # 2. RiskManager business logic check using model_construct to test gatekeeper
    zero_sl_proposal = sample_trade_proposal.model_construct(
        id="prop_zero_sl",
        symbol="RELIANCE",
        exchange=Exchange.NSE,
        direction=TradeDirection.BUY,
        entry_price=2800.0,
        stop_loss=0.0,
        target_price=2960.0,
        quantity=31,
        risk_amount=2480.0,
        risk_reward_ratio=2.0,
        confidence=0.8,
        reasoning="Test",
        strategy_source=StrategySource.EQUITY_SWING,
        expires_at=datetime.now() + timedelta(minutes=5),
        is_expired=False,
    )
    result = rm.validate_proposal(zero_sl_proposal, sample_portfolio_empty)

    assert result.approved is False
    assert "stop-loss" in result.reason.lower()


def test_expired_proposal(
    sample_risk_policy: RiskPolicy,
    sample_trade_proposal: TradeProposal,
    sample_portfolio_empty: PortfolioSnapshot,
) -> None:
    """Proposal past its expiration timestamp must be rejected."""
    rm = RiskManager(policy=sample_risk_policy)

    expired_proposal = sample_trade_proposal.model_copy(
        update={"expires_at": datetime.now() - timedelta(minutes=5)}
    )
    result = rm.validate_proposal(expired_proposal, sample_portfolio_empty)

    assert result.approved is False
    assert "expired" in result.reason.lower()


def test_options_capital_ceiling(
    sample_risk_policy: RiskPolicy,
    sample_options_proposal: TradeProposal,
    sample_portfolio_empty: PortfolioSnapshot,
) -> None:
    """Options proposal requiring margin beyond the options capital ceiling (₹125,000) must be rejected."""
    rm = RiskManager(policy=sample_risk_policy)

    # Require margin of ₹150,000 (> ₹125,000 ceiling)
    excessive_options_prop = sample_options_proposal.model_copy(
        update={"metadata": {"margin_required": 150_000.0}}
    )
    result = rm.validate_proposal(excessive_options_prop, sample_portfolio_empty)

    assert result.approved is False
    assert "capital ceiling" in result.reason.lower()
