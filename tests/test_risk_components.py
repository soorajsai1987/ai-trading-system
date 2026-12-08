"""
Unit tests for Risk Management components:
- Position Sizing Calculator (risk/position_sizing.py)
- Cross-Strategy Exposure Manager (risk/exposure_manager.py)
- Safety Circuit Breaker (risk/circuit_breaker.py)
- RiskManager edge cases (averaging down, SELL stop loss)
"""
from __future__ import annotations

from datetime import datetime, timedelta
import pytest

from config.risk_config import RiskPolicy, get_risk_policy
from config.settings import Settings
from core.models import (
    Exchange,
    PortfolioSnapshot,
    Position,
    StrategySource,
    TradeDirection,
    TradeProposal,
)
from risk.circuit_breaker import CircuitBreaker, CircuitBreakerStatus
from risk.exposure_manager import ExposureManager
from risk.position_sizing import (
    calculate_quantity,
    calculate_risk_amount,
    calculate_risk_reward,
)
from risk.risk_manager import RiskManager


# ═══════════════════════════════════════════════════════════════
# Position Sizing Tests
# ═══════════════════════════════════════════════════════════════

def test_calculate_quantity_equity() -> None:
    """Test standard equity position sizing with lot_size=1."""
    # Entry: 100, Stop Loss: 90, Max Risk: 2500
    # Price risk = 10, Qty = floor(2500 / 10) = 250
    qty = calculate_quantity(entry=100.0, stop_loss=90.0, max_risk=2500.0, lot_size=1)
    assert qty == 250


def test_calculate_quantity_options_lot_size() -> None:
    """Test options position sizing rounded down to multiples of lot_size."""
    # Entry: 150, Stop Loss: 130, Max Risk: 2500, Lot Size: 50 (NIFTY)
    # Price risk = 20, Raw qty = floor(2500 / 20) = 125
    # Rounded to lot_size 50: (125 // 50) * 50 = 100
    qty = calculate_quantity(entry=150.0, stop_loss=130.0, max_risk=2500.0, lot_size=50)
    assert qty == 100


def test_calculate_quantity_minimum_enforcement() -> None:
    """Quantity must guarantee a minimum of 1 (or 1 lot)."""
    # Very high risk per share relative to max_risk
    # Entry: 5000, Stop: 1000, Max Risk: 100 -> raw = 0
    qty = calculate_quantity(entry=5000.0, stop_loss=1000.0, max_risk=100.0, lot_size=1)
    assert qty == 1

    # For options, clamps to at least 1 lot
    qty_opt = calculate_quantity(entry=5000.0, stop_loss=1000.0, max_risk=100.0, lot_size=25)
    assert qty_opt == 25


def test_calculate_quantity_invalid_inputs() -> None:
    """Invalid parameters must raise ValueError."""
    with pytest.raises(ValueError, match="positive"):
        calculate_quantity(entry=-100.0, stop_loss=90.0, max_risk=1000.0)

    with pytest.raises(ValueError, match="positive"):
        calculate_quantity(entry=100.0, stop_loss=-90.0, max_risk=1000.0)

    # Zero distance returns minimum quantity safely
    assert calculate_quantity(entry=100.0, stop_loss=100.0, max_risk=1000.0) == 1

    with pytest.raises(ValueError, match=r"(?i)lot"):
        calculate_quantity(entry=100.0, stop_loss=90.0, max_risk=1000.0, lot_size=0)


def test_calculate_risk_amount() -> None:
    """Test monetary risk calculation."""
    # (200 - 180) * 50 = 1000.0
    risk = calculate_risk_amount(entry=200.0, stop_loss=180.0, quantity=50)
    assert risk == 1000.0


def test_calculate_risk_reward() -> None:
    """Test risk/reward ratio calculation."""
    # Entry 100, SL 90 (risk 10), Target 130 (reward 30) -> 3.0
    rr = calculate_risk_reward(entry=100.0, stop_loss=90.0, target=130.0)
    assert rr == 3.0

    # Risk is zero -> 0.0
    rr_zero = calculate_risk_reward(entry=100.0, stop_loss=100.0, target=130.0)
    assert rr_zero == 0.0


# ═══════════════════════════════════════════════════════════════
# ExposureManager Tests
# ═══════════════════════════════════════════════════════════════

def test_exposure_manager_breakdown_and_headroom() -> None:
    """Test exposure breakdown, utilization, and strategy headroom."""
    policy = get_risk_policy()
    em = ExposureManager(policy=policy)

    portfolio = PortfolioSnapshot(
        total_capital=500_000.0,
        deployed_capital=150_000.0,
        available_capital=350_000.0,
        equity_deployed=100_000.0,
        options_margin_used=50_000.0,
        unrealized_pnl=2_500.0,
        realized_pnl_today=0.0,
        realized_pnl_month=0.0,
        positions=[],
        open_risk=4_000.0,
    )

    exp = em.get_current_exposure(portfolio)
    assert exp["equity_deployed"] == 100_000.0
    assert exp["options_margin"] == 50_000.0
    assert exp["total_deployed"] == 150_000.0
    assert exp["utilization_pct"] == 30.0  # 150,000 / 500,000 * 100

    # Equity headroom: ceiling is 250,000, deployed is 100,000 -> 150,000 available
    eq_headroom = em.get_strategy_headroom(StrategySource.EQUITY_SWING, portfolio)
    assert eq_headroom == 150_000.0
    assert em.can_deploy(100_000.0, StrategySource.EQUITY_SWING, portfolio) is True
    assert em.can_deploy(160_000.0, StrategySource.EQUITY_SWING, portfolio) is False

    # Options headroom: ceiling is 125,000, deployed is 50,000 -> 75,000 available
    opt_headroom = em.get_strategy_headroom(StrategySource.OPTIONS_IRON_CONDOR, portfolio)
    assert opt_headroom == 75_000.0
    assert em.can_deploy(50_000.0, StrategySource.OPTIONS_IRON_CONDOR, portfolio) is True
    assert em.can_deploy(80_000.0, StrategySource.OPTIONS_IRON_CONDOR, portfolio) is False


# ═══════════════════════════════════════════════════════════════
# CircuitBreaker Tests
# ═══════════════════════════════════════════════════════════════

def test_circuit_breaker_normal_state() -> None:
    """Circuit breaker should allow trading under normal healthy portfolio conditions."""
    cb = CircuitBreaker()
    portfolio = PortfolioSnapshot(
        total_capital=500_000.0,
        available_capital=500_000.0,
        realized_pnl_today=500.0,
        unrealized_pnl=200.0,
    )
    status = cb.check(portfolio)
    assert status.triggered is False
    assert cb.is_trading_allowed() is True


def test_circuit_breaker_daily_loss_trip() -> None:
    """Breaching daily loss limit must trip the circuit breaker and halt trading."""
    cb = CircuitBreaker()
    # Daily loss limit is 5000.0
    portfolio = PortfolioSnapshot(
        total_capital=500_000.0,
        available_capital=494_000.0,
        realized_pnl_today=-4000.0,
        unrealized_pnl=-1500.0,  # Total today: -5500 <= -5000
    )
    status = cb.check(portfolio)
    assert status.triggered is True
    assert status.action == "HALT_TRADING"
    assert "Daily loss limit breached" in status.reason
    assert cb.is_trading_allowed() is False


def test_circuit_breaker_unusual_activity_multiple_stops() -> None:
    """Multiple positions breaching stop-losses simultaneously must trigger circuit breaker."""
    cb = CircuitBreaker()
    pos1 = Position(
        symbol="STOCK_A",
        exchange=Exchange.NSE,
        direction=TradeDirection.BUY,
        quantity=10,
        entry_price=100.0,
        current_price=85.0,
        stop_loss=90.0,  # Breached!
        strategy_source=StrategySource.EQUITY_SWING,
    )
    pos2 = Position(
        symbol="STOCK_B",
        exchange=Exchange.NSE,
        direction=TradeDirection.BUY,
        quantity=10,
        entry_price=200.0,
        current_price=175.0,
        stop_loss=180.0,  # Breached!
        strategy_source=StrategySource.EQUITY_SWING,
    )

    portfolio = PortfolioSnapshot(
        total_capital=500_000.0,
        available_capital=490_000.0,
        positions=[pos1, pos2],
    )
    status = cb.check(portfolio)
    assert status.triggered is True
    assert "Multiple positions breached stop-loss" in status.reason
    assert cb.is_trading_allowed() is False


def test_circuit_breaker_manual_trip_and_reset() -> None:
    """Test manual tripping and resetting of circuit breaker."""
    cb = CircuitBreaker()
    cb.trip(reason="External market circuit halt", action="HALT_TRADING")
    assert cb.is_trading_allowed() is False

    # Attempting reset without justification should raise error
    with pytest.raises(ValueError):
        cb.reset(reason="")

    # Reset with valid operator reason
    cb.reset(reason="Market stabilized after RBI policy announcement")
    assert cb.is_trading_allowed() is True
    assert "Reset" in cb.status.reason


# ═══════════════════════════════════════════════════════════════
# RiskManager Additional Edge Cases
# ═══════════════════════════════════════════════════════════════

def test_risk_manager_prohibits_averaging_down() -> None:
    """RiskManager must reject proposals for a symbol that already has a losing position."""
    rm = RiskManager()
    losing_pos = Position(
        symbol="TATAMOTORS",
        exchange=Exchange.NSE,
        direction=TradeDirection.BUY,
        quantity=50,
        entry_price=1000.0,
        current_price=950.0,  # Unrealized P&L = -2500
        stop_loss=920.0,
        strategy_source=StrategySource.EQUITY_SWING,
    )
    portfolio = PortfolioSnapshot(
        total_capital=500_000.0,
        available_capital=450_000.0,
        equity_deployed=50_000.0,
        positions=[losing_pos],
    )

    avg_down_proposal = TradeProposal(
        symbol="TATAMOTORS",
        exchange=Exchange.NSE,
        direction=TradeDirection.BUY,
        entry_price=950.0,
        stop_loss=920.0,
        target_price=1020.0,
        quantity=20,
        risk_amount=600.0,
        risk_reward_ratio=2.33,
        confidence=0.75,
        reasoning="Attempt to buy more at a lower price",
        strategy_source=StrategySource.EQUITY_SWING,
    )

    result = rm.validate_proposal(avg_down_proposal, portfolio)
    assert result.approved is False
    assert "averaging down prohibited" in result.reason.lower()


def test_risk_manager_validates_sell_stop_loss() -> None:
    """For a SELL proposal, stop loss must be strictly greater than entry price."""
    rm = RiskManager()
    portfolio = PortfolioSnapshot(total_capital=500_000.0, available_capital=500_000.0)

    # Invalid SELL proposal: SL is below entry!
    invalid_sell = TradeProposal(
        symbol="INFY",
        exchange=Exchange.NSE,
        direction=TradeDirection.SELL,
        entry_price=1800.0,
        stop_loss=1750.0,  # Invalid for SELL
        target_price=1700.0,
        quantity=10,
        risk_amount=500.0,
        risk_reward_ratio=2.0,
        confidence=0.8,
        reasoning="Short setup",
        strategy_source=StrategySource.EQUITY_SWING,
    )
    result = rm.validate_proposal(invalid_sell, portfolio)
    assert result.approved is False
    assert "higher than entry" in result.reason.lower()
