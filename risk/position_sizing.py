"""
Position sizing and risk calculation utilities.

Calculates risk-adjusted position sizes based on entry, stop-loss,
and maximum capital risk limits. Supports both equity and options lot sizing.
"""
from __future__ import annotations

import math
from loguru import logger


def calculate_quantity(
    entry: float,
    stop_loss: float,
    max_risk: float,
    lot_size: int = 1,
) -> int:
    """
    Calculate the position size (quantity) given risk parameters.

    Formula:
        floor(max_risk / abs(entry - stop_loss))
    Rounded down to the nearest lot_size for instruments with lot requirements (e.g. options).
    Guarantees a minimum quantity of 1.

    Args:
        entry: Planned entry price (INR). Must be > 0.
        stop_loss: Planned stop-loss price (INR). Must be > 0.
        max_risk: Maximum allowable risk amount (INR). Must be >= 0.
        lot_size: Minimum lot size / multiplier (default 1 for equity). Must be >= 1.

    Returns:
        int: Calculated quantity respecting lot size constraints (minimum 1).

    Raises:
        ValueError: If entry <= 0, stop_loss <= 0, lot_size < 1, or entry == stop_loss.
    """
    if entry <= 0:
        raise ValueError(f"Entry price must be positive, got {entry}")
    if stop_loss <= 0:
        raise ValueError(f"Stop loss must be positive, got {stop_loss}")
    if lot_size < 1:
        raise ValueError(f"Lot size must be >= 1, got {lot_size}")
    if max_risk < 0:
        raise ValueError(f"Max risk cannot be negative, got {max_risk}")

    price_risk = abs(entry - stop_loss)
    if price_risk < 1e-6:
        logger.warning("Stop loss is identical or near entry price (risk=0). Returning minimum quantity.")
        return max(1, lot_size)

    raw_quantity = math.floor(max_risk / price_risk)

    if lot_size <= 1:
        qty = max(1, raw_quantity)
    else:
        lots = raw_quantity // lot_size
        if lots < 1:
            # When calculated quantity is less than one lot, allocate at least 1 lot
            # to preserve executable order validity, logged as a sizing notice.
            logger.debug(
                "Raw quantity {} is below lot size {}. Clamping to 1 lot.",
                raw_quantity,
                lot_size,
            )
            qty = lot_size
        else:
            qty = lots * lot_size

    logger.debug(
        "Position sizing: entry={}, sl={}, max_risk={}, lot_size={} -> qty={}",
        entry,
        stop_loss,
        max_risk,
        lot_size,
        qty,
    )
    return qty


def calculate_risk_amount(entry: float, stop_loss: float, quantity: int) -> float:
    """
    Calculate the total monetary risk for a trade setup.

    Formula:
        abs(entry - stop_loss) * quantity

    Args:
        entry: Planned entry price (INR).
        stop_loss: Planned stop-loss price (INR).
        quantity: Order quantity. Must be >= 0.

    Returns:
        float: Total monetary risk in INR rounded to 2 decimal places.
    """
    if quantity < 0:
        raise ValueError(f"Quantity must be non-negative, got {quantity}")
    return round(abs(entry - stop_loss) * quantity, 2)


def calculate_risk_reward(entry: float, stop_loss: float, target: float) -> float:
    """
    Calculate the Risk/Reward ratio for a proposed trade.

    Formula:
        abs(target - entry) / abs(entry - stop_loss)

    Args:
        entry: Planned entry price (INR).
        stop_loss: Planned stop-loss price (INR).
        target: Target exit price (INR).

    Returns:
        float: Reward-to-risk ratio rounded to 2 decimal places. Returns 0.0 if risk is 0.
    """
    risk = abs(entry - stop_loss)
    reward = abs(target - entry)
    if risk < 1e-6:
        return 0.0
    return round(reward / risk, 2)


# Alias for calculate_quantity
calculate_position_size = calculate_quantity

