"""
Unit tests for Position Sizing and Risk Calculation utilities.

Tests:
  - Basic position sizing with risk budget and stop distance
  - Lot size rounding constraints
  - Minimum position size enforcement
  - Zero risk distance edge cases
  - Risk / Reward ratio calculation
"""
from __future__ import annotations

import pytest

from risk.position_sizing import (
    calculate_position_size,
    calculate_quantity,
    calculate_risk_amount,
    calculate_risk_reward,
)


def test_basic_position_sizing() -> None:
    """Entry=100, stop=95, risk=2500 -> risk_distance=5 -> quantity=500."""
    qty = calculate_quantity(entry=100.0, stop_loss=95.0, max_risk=2500.0)
    assert qty == 500

    # Also verify calculate_position_size alias
    alias_qty = calculate_position_size(entry=100.0, stop_loss=95.0, max_risk=2500.0)
    assert alias_qty == 500


def test_lot_size_rounding() -> None:
    """When lot size is specified (e.g. 50), quantity should round down to nearest lot."""
    # entry=100, stop=95 -> risk_distance=5
    # max_risk=2600 -> raw_quantity = 520
    # lot_size=50 -> 520 // 50 * 50 = 10 * 50 = 500
    qty = calculate_quantity(entry=100.0, stop_loss=95.0, max_risk=2600.0, lot_size=50)
    assert qty == 500
    assert qty % 50 == 0

    # Test with lot size 25 (e.g. NIFTY)
    # raw_qty = 520 -> 520 // 25 = 20 -> 500
    qty_nifty = calculate_quantity(entry=100.0, stop_loss=95.0, max_risk=2600.0, lot_size=25)
    assert qty_nifty == 500
    assert qty_nifty % 25 == 0


def test_minimum_quantity() -> None:
    """Position size must always be at least 1 (or 1 lot)."""
    # Large distance (entry=1000, stop=500 -> diff 500), low risk=100 -> raw = 0.2
    qty = calculate_quantity(entry=1000.0, stop_loss=500.0, max_risk=100.0, lot_size=1)
    assert qty >= 1
    assert qty == 1

    # For options/futures with lot size 25:
    qty_lot = calculate_quantity(entry=1000.0, stop_loss=500.0, max_risk=100.0, lot_size=25)
    assert qty_lot >= 25


def test_zero_risk_distance() -> None:
    """When entry == stop_loss, risk distance is zero; must return minimum quantity safely."""
    qty = calculate_quantity(entry=100.0, stop_loss=100.0, max_risk=2500.0, lot_size=1)
    assert qty == 1

    # With lot size 50:
    qty_lot = calculate_quantity(entry=100.0, stop_loss=100.0, max_risk=2500.0, lot_size=50)
    assert qty_lot == 50


def test_risk_reward_calculation() -> None:
    """Entry=100, stop=95, target=115 -> Risk=5, Reward=15 -> RR=3.0."""
    rr = calculate_risk_reward(entry=100.0, stop_loss=95.0, target=115.0)
    assert rr == 3.0

    # Short trade: Entry=100, stop=105, target=85 -> Risk=5, Reward=15 -> RR=3.0
    rr_short = calculate_risk_reward(entry=100.0, stop_loss=105.0, target=85.0)
    assert rr_short == 3.0

    # Zero risk distance check returns 0.0
    assert calculate_risk_reward(entry=100.0, stop_loss=100.0, target=115.0) == 0.0
