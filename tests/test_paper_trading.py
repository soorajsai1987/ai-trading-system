"""
Unit tests for the Paper Trading Execution Engine.

Tests:
  - Initial capital initialization and defaults
  - Buy order execution with cash deduction and position creation
  - Slippage application on fill price
  - Position closure and realized P&L calculation
  - Portfolio snapshot capital accounting and mark-to-market valuations
"""
from __future__ import annotations

import pytest

from core.models import (
    Exchange,
    OrderStatus,
    OrderTicket,
    OrderType,
    Product,
    TradeDirection,
)
from execution.paper_trading import PaperTradingEngine


def test_initial_capital() -> None:
    """Engine starts with correct initial virtual capital and zero open positions."""
    engine = PaperTradingEngine(initial_capital=500_000.0)

    assert engine.cash_balance == 500_000.0
    assert len(engine.get_positions()) == 0

    snapshot = engine.get_portfolio_snapshot()
    assert snapshot.total_capital == 500_000.0
    assert snapshot.available_capital == 500_000.0
    assert snapshot.deployed_capital == 0.0
    assert snapshot.unrealized_pnl == 0.0
    assert len(snapshot.positions) == 0


def test_execute_buy_order() -> None:
    """Buy order execution creates an open position and reduces available cash."""
    engine = PaperTradingEngine(initial_capital=500_000.0, slippage_pct=0.001)

    order = OrderTicket(
        proposal_id="prop_buy_1",
        approval_id="app_buy_1",
        symbol="RELIANCE",
        exchange=Exchange.NSE,
        direction=TradeDirection.BUY,
        order_type=OrderType.LIMIT,
        quantity=100,
        price=2800.0,
        product=Product.CNC,
    )

    filled_order = engine.execute_order(order)

    assert filled_order.status == OrderStatus.FILLED
    assert filled_order.filled_quantity == 100
    assert filled_order.average_fill_price > 0.0

    positions = engine.get_positions()
    assert len(positions) == 1
    pos = positions[0]
    assert pos.symbol == "RELIANCE"
    assert pos.quantity == 100
    assert pos.direction == TradeDirection.BUY

    expected_cost = round(filled_order.average_fill_price * 100, 2)
    assert engine.cash_balance == 500_000.0 - expected_cost


def test_slippage_applied() -> None:
    """Fill price must differ from limit price according to configured slippage."""
    slippage = 0.002  # 0.2%
    engine = PaperTradingEngine(initial_capital=500_000.0, slippage_pct=slippage)

    order = OrderTicket(
        proposal_id="prop_slip_1",
        approval_id="app_slip_1",
        symbol="TCS",
        exchange=Exchange.NSE,
        direction=TradeDirection.BUY,
        order_type=OrderType.LIMIT,
        quantity=50,
        price=3500.0,
        product=Product.CNC,
    )

    filled = engine.execute_order(order)

    # For BUY with 0.2% slippage: 3500 * (1 + 0.002) = 3507.0
    expected_fill = round(3500.0 * (1.0 + slippage), 2)
    assert filled.average_fill_price == expected_fill
    assert filled.average_fill_price != 3500.0
    assert filled.average_fill_price > 3500.0


def test_execute_sell_closes_position() -> None:
    """Selling an existing position closes it, calculates realized P&L, and returns funds to cash."""
    engine = PaperTradingEngine(initial_capital=500_000.0, slippage_pct=0.0)

    # 1. Buy 100 shares at ₹100
    buy_order = OrderTicket(
        proposal_id="prop_close_1",
        approval_id="app_close_1",
        symbol="INFY",
        exchange=Exchange.NSE,
        direction=TradeDirection.BUY,
        order_type=OrderType.LIMIT,
        quantity=100,
        price=100.0,
        product=Product.CNC,
    )
    engine.execute_order(buy_order)
    assert engine.cash_balance == 490_000.0  # 500k - (100 * 100)

    positions = engine.get_positions()
    assert len(positions) == 1
    pos_id = positions[0].id

    # 2. Close position at ₹110 (+₹10 gain per share -> ₹1,000 P&L)
    journal_entry = engine.close_position(pos_id, price=110.0, reason="TARGET_REACHED")

    # 3. Assert position is removed and metrics updated
    assert len(engine.get_positions()) == 0
    assert journal_entry.actual_pnl == 1000.0
    assert journal_entry.actual_pnl_pct == 10.0
    assert journal_entry.exit_reason == "TARGET_REACHED"
    assert engine.cash_balance == 501_000.0  # Initial 500k + 1k profit


def test_portfolio_snapshot() -> None:
    """Verify capital accounting and mark-to-market accuracy in portfolio snapshot."""
    engine = PaperTradingEngine(initial_capital=500_000.0, slippage_pct=0.0)

    order = OrderTicket(
        proposal_id="prop_snap_1",
        approval_id="app_snap_1",
        symbol="SBIN",
        exchange=Exchange.NSE,
        direction=TradeDirection.BUY,
        order_type=OrderType.LIMIT,
        quantity=200,
        price=750.0,
        trigger_price=720.0,
        product=Product.CNC,
    )
    engine.execute_order(order)
    # Deployed: 200 * 750 = 150,000; Cash: 350,000

    # Mark price up to 780 (+30 per share -> +6,000 unrealized PnL)
    engine.update_prices({"SBIN": 780.0})

    snapshot = engine.get_portfolio_snapshot()
    assert snapshot.deployed_capital == 150_000.0
    assert snapshot.available_capital == 350_000.0
    assert snapshot.unrealized_pnl == 6000.0
    assert snapshot.total_capital == 506_000.0
    assert snapshot.open_risk == (750.0 - 720.0) * 200  # 6,000
    assert snapshot.equity_position_count == 1
