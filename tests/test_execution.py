"""
Unit tests for the Execution Layer.

Tests:
1. ApprovalManager: submission, approval, rejection, expiration, price tolerance invalidation.
2. OrderManager: order ticket creation, pre-submission funds and price checks, submission, cancellation.
3. PaperTradingEngine: simulated fills with slippage, cash deductions, portfolio snapshot, mark-to-market updates, closing positions.
4. KiteExecutionEngine: safety guardrail (disabled mode raises RuntimeError), execution when enabled.
5. OrderReconciler: paper trading auto-reconciliation, live discrepancy detection.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from unittest.mock import MagicMock
import pytest

from config.settings import Settings
from core.models import (
    ApprovalRecord,
    ApprovalStatus,
    Exchange,
    OrderStatus,
    OrderTicket,
    OrderType,
    Position,
    Product,
    RiskCheckResult,
    StrategySource,
    TradeDirection,
    TradeProposal,
)
from execution.approval_manager import ApprovalManager
from execution.kite_execution import KiteExecutionEngine
from execution.order_manager import OrderManager
from execution.order_reconciliation import OrderReconciler
from execution.paper_trading import PaperTradingEngine


@pytest.fixture
def test_settings() -> Settings:
    """Settings configured for testing in paper mode."""
    return Settings(
        trading_capital=500_000.0,
        equity_capital_ceiling=250_000.0,
        options_capital_ceiling=125_000.0,
        reserve_capital=125_000.0,
        paper_trading=True,
        live_execution_enabled=False,
        approval_expiry_seconds=300,
        price_tolerance_percent=1.0,
    )


@pytest.fixture
def approved_proposal() -> TradeProposal:
    """Standard approved trade proposal."""
    return TradeProposal(
        symbol="RELIANCE",
        exchange=Exchange.NSE,
        direction=TradeDirection.BUY,
        entry_price=2800.0,
        stop_loss=2720.0,
        target_price=2960.0,
        quantity=30,
        risk_amount=2400.0,
        risk_reward_ratio=2.0,
        confidence=0.85,
        reasoning="Test proposal",
        strategy_source=StrategySource.EQUITY_SWING,
        proposed_at=datetime.now(),
        expires_at=datetime.now() + timedelta(minutes=5),
    )


@pytest.fixture
def risk_approved_result(approved_proposal: TradeProposal) -> RiskCheckResult:
    """Passing risk check result."""
    return RiskCheckResult(
        proposal_id=approved_proposal.id,
        approved=True,
        reason="All checks passed",
        checks_performed=["risk_per_trade", "aggregate_risk"],
        remaining_risk_budget=5100.0,
    )


# ═══════════════════════════════════════════════════════════════
# ApprovalManager Tests
# ═══════════════════════════════════════════════════════════════

def test_approval_manager_submit_and_approve(
    test_settings: Settings,
    approved_proposal: TradeProposal,
    risk_approved_result: RiskCheckResult,
) -> None:
    """Test standard approval lifecycle: submit -> pending -> approve."""
    am = ApprovalManager(settings=test_settings)
    approval_id = am.submit_for_approval(approved_proposal, risk_approved_result)

    assert approval_id is not None
    assert len(am.get_pending()) == 1

    record = am.approve(approval_id, notes="Approved for swing trade", approved_by="trader_bob")
    assert record.status == ApprovalStatus.APPROVED
    assert record.approved_by == "trader_bob"
    assert record.bound_symbol == "RELIANCE"
    assert record.bound_quantity == 30
    assert record.bound_entry_price == 2800.0
    assert len(am.get_pending()) == 0


def test_approval_manager_reject(
    test_settings: Settings,
    approved_proposal: TradeProposal,
    risk_approved_result: RiskCheckResult,
) -> None:
    """Test rejecting an approval request."""
    am = ApprovalManager(settings=test_settings)
    approval_id = am.submit_for_approval(approved_proposal, risk_approved_result)

    record = am.reject(approval_id, reason="Market looking weak today")
    assert record.status == ApprovalStatus.REJECTED
    assert record.notes == "Market looking weak today"
    assert len(am.get_pending()) == 0


def test_approval_manager_cannot_submit_rejected_risk(
    test_settings: Settings,
    approved_proposal: TradeProposal,
) -> None:
    """Submitting a proposal that failed risk checks must raise ValueError."""
    am = ApprovalManager(settings=test_settings)
    failed_risk = RiskCheckResult(
        proposal_id=approved_proposal.id,
        approved=False,
        reason="Daily loss limit breached",
    )
    with pytest.raises(ValueError, match="failed risk validation"):
        am.submit_for_approval(approved_proposal, failed_risk)


def test_approval_manager_price_tolerance(
    test_settings: Settings,
    approved_proposal: TradeProposal,
    risk_approved_result: RiskCheckResult,
) -> None:
    """Approval should invalidate if market price drifts beyond price_tolerance_percent."""
    am = ApprovalManager(settings=test_settings)
    approval_id = am.submit_for_approval(approved_proposal, risk_approved_result)
    am.approve(approval_id)

    # Approved price: 2800.0, tolerance: 1.0% (max drift = 28.0)
    # Price 2820 is +0.71% -> valid
    assert am.is_approval_valid(approval_id, current_price=2820.0) is True

    # Price 2835 is +1.25% (> 1.0%) -> invalid
    assert am.is_approval_valid(approval_id, current_price=2835.0) is False


def test_approval_manager_expired(
    test_settings: Settings,
    approved_proposal: TradeProposal,
    risk_approved_result: RiskCheckResult,
) -> None:
    """Expired approval record must not be approvable or valid."""
    am = ApprovalManager(settings=test_settings)
    approval_id = am.submit_for_approval(approved_proposal, risk_approved_result)

    # Artificially expire the record
    record = am.get_record(approval_id)
    assert record is not None
    record.expires_at = datetime.now() - timedelta(seconds=10)

    with pytest.raises(ValueError, match="expired"):
        am.approve(approval_id)

    assert am.is_approval_valid(approval_id, current_price=2800.0) is False


# ═══════════════════════════════════════════════════════════════
# OrderManager Tests
# ═══════════════════════════════════════════════════════════════

def test_order_manager_create_and_submit(
    test_settings: Settings,
    approved_proposal: TradeProposal,
    risk_approved_result: RiskCheckResult,
) -> None:
    """Create order from approved proposal and submit it through paper executor."""
    paper_engine = PaperTradingEngine(initial_capital=500_000.0, settings=test_settings)
    om = OrderManager(settings=test_settings, executor=paper_engine)
    am = ApprovalManager(settings=test_settings)

    approval_id = am.submit_for_approval(approved_proposal, risk_approved_result)
    approval_record = am.approve(approval_id)

    ticket = om.create_order(approved_proposal, approval_record)
    assert ticket.status == OrderStatus.PENDING
    assert ticket.symbol == "RELIANCE"
    assert ticket.quantity == 30
    assert ticket.price == 2800.0

    # Submit with ample available funds and spot price
    executed_ticket = om.submit_order(ticket, current_price=2805.0, available_funds=500_000.0)
    assert executed_ticket.status == OrderStatus.FILLED
    assert executed_ticket.average_fill_price > 0.0


def test_order_manager_pre_submission_funds_rejection(
    test_settings: Settings,
    approved_proposal: TradeProposal,
    risk_approved_result: RiskCheckResult,
) -> None:
    """Order should be rejected on pre-submission check if available funds are insufficient."""
    om = OrderManager(settings=test_settings)
    am = ApprovalManager(settings=test_settings)

    approval_id = am.submit_for_approval(approved_proposal, risk_approved_result)
    approval_record = am.approve(approval_id)

    ticket = om.create_order(approved_proposal, approval_record)
    # Required: 30 * 2800 = 84,000, available: 50,000
    res = om.submit_order(ticket, available_funds=50_000.0)
    assert res.status == OrderStatus.REJECTED
    assert "insufficient funds" in res.rejection_reason.lower()


def test_order_manager_pre_submission_price_drift_rejection(
    test_settings: Settings,
    approved_proposal: TradeProposal,
    risk_approved_result: RiskCheckResult,
) -> None:
    """Order should be rejected on pre-submission check if price moved beyond tolerance."""
    om = OrderManager(settings=test_settings)
    am = ApprovalManager(settings=test_settings)

    approval_id = am.submit_for_approval(approved_proposal, risk_approved_result)
    approval_record = am.approve(approval_id)

    ticket = om.create_order(approved_proposal, approval_record)
    # Price 2840 is +1.43% drift (> 1.0%)
    res = om.submit_order(ticket, current_price=2840.0, available_funds=500_000.0)
    assert res.status == OrderStatus.REJECTED
    assert "price drift" in res.rejection_reason.lower()


def test_order_manager_cancel_order(
    test_settings: Settings,
    approved_proposal: TradeProposal,
    risk_approved_result: RiskCheckResult,
) -> None:
    """Test cancelling an order in pending state."""
    om = OrderManager(settings=test_settings)
    am = ApprovalManager(settings=test_settings)

    approval_id = am.submit_for_approval(approved_proposal, risk_approved_result)
    approval_record = am.approve(approval_id)

    ticket = om.create_order(approved_proposal, approval_record)
    assert om.cancel_order(ticket.id) is True
    assert om.get_order_status(ticket.id).status == OrderStatus.CANCELLED


# ═══════════════════════════════════════════════════════════════
# PaperTradingEngine Tests
# ═══════════════════════════════════════════════════════════════

def test_paper_trading_execution_and_portfolio_snapshot(test_settings: Settings) -> None:
    """Test fill simulation, slippage, cash accounting, and portfolio metrics."""
    engine = PaperTradingEngine(initial_capital=100_000.0, slippage_pct=0.001, settings=test_settings)

    ticket = OrderTicket(
        proposal_id="p1",
        approval_id="a1",
        symbol="TCS",
        exchange=Exchange.NSE,
        direction=TradeDirection.BUY,
        order_type=OrderType.LIMIT,
        quantity=10,
        price=4000.0,
        product=Product.CNC,
    )

    filled_ticket = engine.execute_order(ticket)
    assert filled_ticket.status == OrderStatus.FILLED
    # Slippage: 4000 * 1.001 = 4004.0
    assert filled_ticket.average_fill_price == 4004.0

    # Total cost = 4004 * 10 = 40,040. Cash = 100,000 - 40,040 = 59,960
    assert engine.cash_balance == 59_960.0

    positions = engine.get_positions()
    assert len(positions) == 1
    pos = positions[0]
    assert pos.symbol == "TCS"
    assert pos.quantity == 10

    # Test price update and unrealized P&L
    engine.update_prices({"TCS": 4100.0})
    snapshot = engine.get_portfolio_snapshot()
    # Unrealized P&L = (4100 - 4004) * 10 = 960.0
    assert snapshot.unrealized_pnl == 960.0
    assert snapshot.equity_deployed == 40040.0

    # Test closing position
    journal_entry = engine.close_position(pos.id, price=4100.0, reason="TARGET_HIT")
    assert journal_entry.actual_pnl == 960.0
    assert journal_entry.exit_reason == "TARGET_HIT"
    # Cash returned: 41,000 + 59,960 = 100,960.0
    assert engine.cash_balance == 100_960.0
    assert len(engine.get_positions()) == 0


def test_paper_trading_insufficient_cash(test_settings: Settings) -> None:
    """Order requiring more cash than available balance must be rejected."""
    engine = PaperTradingEngine(initial_capital=10_000.0, settings=test_settings)

    ticket = OrderTicket(
        proposal_id="p2",
        approval_id="a2",
        symbol="RELIANCE",
        exchange=Exchange.NSE,
        direction=TradeDirection.BUY,
        order_type=OrderType.LIMIT,
        quantity=10,
        price=3000.0,  # Requires ~30,000 > 10,000
        product=Product.CNC,
    )

    res = engine.execute_order(ticket)
    assert res.status == OrderStatus.REJECTED
    assert "insufficient paper funds" in res.rejection_reason.lower()


# ═══════════════════════════════════════════════════════════════
# KiteExecutionEngine Safety Tests
# ═══════════════════════════════════════════════════════════════

def test_kite_execution_disabled_raises_error(test_settings: Settings) -> None:
    """Ensure KiteExecutionEngine strictly refuses calls when live_execution_enabled is False."""
    assert test_settings.live_execution_enabled is False
    engine = KiteExecutionEngine(settings=test_settings)

    ticket = OrderTicket(
        proposal_id="p3",
        approval_id="a3",
        symbol="INFY",
        exchange=Exchange.NSE,
        direction=TradeDirection.BUY,
        order_type=OrderType.LIMIT,
        quantity=5,
        price=1800.0,
        product=Product.CNC,
    )

    with pytest.raises(RuntimeError, match="Live execution is disabled"):
        engine.execute_order(ticket)

    with pytest.raises(RuntimeError, match="Live execution is disabled"):
        engine.get_order_status("broker_123")

    with pytest.raises(RuntimeError, match="Live execution is disabled"):
        engine.cancel_order("broker_123")


def test_kite_execution_when_enabled_with_mock_client() -> None:
    """Test KiteExecutionEngine when live_execution_enabled is True with a mock client."""
    live_settings = Settings(
        live_execution_enabled=True,
        paper_trading=False,
    )
    mock_kite = MagicMock()
    mock_kite.place_order.return_value = "kite_order_998877"

    engine = KiteExecutionEngine(settings=live_settings, kite_client=mock_kite)

    ticket = OrderTicket(
        proposal_id="p4",
        approval_id="a4",
        symbol="SBIN",
        exchange=Exchange.NSE,
        direction=TradeDirection.BUY,
        order_type=OrderType.LIMIT,
        quantity=100,
        price=800.0,
        product=Product.CNC,
    )

    result = engine.execute_order(ticket)
    assert result.status == OrderStatus.SUBMITTED
    assert result.broker_order_id == "kite_order_998877"
    mock_kite.place_order.assert_called_once()


# ═══════════════════════════════════════════════════════════════
# OrderReconciler Tests
# ═══════════════════════════════════════════════════════════════

def test_reconciler_paper_mode(test_settings: Settings) -> None:
    """In paper mode, reconciliation should automatically report as reconciled."""
    reconciler = OrderReconciler(settings=test_settings)
    pos = Position(
        symbol="TCS",
        exchange=Exchange.NSE,
        direction=TradeDirection.BUY,
        quantity=10,
        entry_price=4000.0,
        strategy_source=StrategySource.EQUITY_SWING,
    )
    result = reconciler.reconcile(internal_positions=[pos])
    assert result.is_reconciled is True
    assert result.mode == "PAPER"
    assert len(result.matched) == 1


def test_reconciler_discrepancy_detection() -> None:
    """In live mode, discrepancies in quantities and unmatched positions must be flagged."""
    live_settings = Settings(live_execution_enabled=True, paper_trading=False)
    reconciler = OrderReconciler(settings=live_settings)

    internal_positions = [
        Position(
            symbol="INFY",
            exchange=Exchange.NSE,
            direction=TradeDirection.BUY,
            quantity=50,
            entry_price=1800.0,
            strategy_source=StrategySource.EQUITY_SWING,
        ),
        Position(
            symbol="WIPRO",
            exchange=Exchange.NSE,
            direction=TradeDirection.BUY,
            quantity=100,
            entry_price=500.0,
            strategy_source=StrategySource.EQUITY_SWING,
        ),
    ]

    # Broker has INFY with quantity 40 (mismatch: internal 50 vs broker 40)
    # Broker has HDFCBANK 20 (unmatched broker)
    # WIPRO is missing from broker (unmatched internal)
    broker_positions = [
        {"tradingsymbol": "INFY", "quantity": 40, "buy_price": 1800.0},
        {"tradingsymbol": "HDFCBANK", "quantity": 20, "buy_price": 1600.0},
    ]

    res = reconciler.reconcile(internal_positions=internal_positions, broker_positions=broker_positions)
    assert res.is_reconciled is False
    assert len(res.discrepancies) == 1
    assert res.discrepancies[0]["symbol"] == "INFY"
    assert res.discrepancies[0]["issue"] == "QUANTITY_MISMATCH"
    assert len(res.unmatched_internal) == 1
    assert res.unmatched_internal[0].symbol == "WIPRO"
    assert len(res.unmatched_broker) == 1
    assert res.unmatched_broker[0]["tradingsymbol"] == "HDFCBANK"
