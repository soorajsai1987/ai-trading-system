"""
NSE trading calendar utilities.

Provides helpers for determining trading days, market hours,
expiry dates, and holiday management for NSE/BSE.
"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta
from enum import Enum

from loguru import logger


class MarketSession(str, Enum):
    """Current market session state."""

    PRE_OPEN = "pre_open"
    OPEN = "open"
    CLOSING = "closing"
    CLOSED = "closed"
    HOLIDAY = "holiday"
    WEEKEND = "weekend"


# ── NSE holidays for 2025-2026 (update annually) ──
# Source: NSE circulars — these must be verified each year
NSE_HOLIDAYS: set[date] = {
    # 2025
    date(2025, 1, 26),   # Republic Day
    date(2025, 2, 26),   # Mahashivratri
    date(2025, 3, 14),   # Holi
    date(2025, 3, 31),   # Id-Ul-Fitr (Ramadan)
    date(2025, 4, 10),   # Shri Mahavir Jayanti
    date(2025, 4, 14),   # Dr. Ambedkar Jayanti
    date(2025, 4, 18),   # Good Friday
    date(2025, 5, 1),    # Maharashtra Day
    date(2025, 8, 15),   # Independence Day
    date(2025, 8, 27),   # Ganesh Chaturthi
    date(2025, 10, 2),   # Mahatma Gandhi Jayanti
    date(2025, 10, 21),  # Diwali (Laxmi Puja)
    date(2025, 10, 22),  # Diwali Balipratipada
    date(2025, 11, 5),   # Guru Nanak Jayanti
    date(2025, 12, 25),  # Christmas
    # 2026
    date(2026, 1, 26),   # Republic Day
    date(2026, 3, 5),    # Mahashivratri
    date(2026, 3, 20),   # Id-Ul-Fitr
    date(2026, 4, 3),    # Good Friday
    date(2026, 4, 14),   # Dr. Ambedkar Jayanti
    date(2026, 5, 1),    # Maharashtra Day
    date(2026, 8, 15),   # Independence Day
    date(2026, 10, 2),   # Mahatma Gandhi Jayanti
    date(2026, 11, 9),   # Diwali (Laxmi Puja)
    date(2026, 12, 25),  # Christmas
}

# Market timing
MARKET_OPEN = time(9, 15)
MARKET_CLOSE = time(15, 30)
PRE_OPEN_START = time(9, 0)
PRE_OPEN_END = time(9, 8)


def is_weekend(d: date) -> bool:
    """Return True if the date falls on Saturday or Sunday."""
    return d.weekday() >= 5


def is_holiday(d: date) -> bool:
    """Return True if the date is a known NSE holiday."""
    return d in NSE_HOLIDAYS


def is_trading_day(d: date | None = None) -> bool:
    """Return True if the given date is a trading day (not weekend, not holiday)."""
    if d is None:
        d = date.today()
    return not is_weekend(d) and not is_holiday(d)


def get_market_session(dt: datetime | None = None) -> MarketSession:
    """Determine the current market session based on time."""
    if dt is None:
        dt = datetime.now()

    d = dt.date()
    t = dt.time()

    if is_weekend(d):
        return MarketSession.WEEKEND
    if is_holiday(d):
        return MarketSession.HOLIDAY
    if PRE_OPEN_START <= t < MARKET_OPEN:
        return MarketSession.PRE_OPEN
    if MARKET_OPEN <= t < time(15, 20):
        return MarketSession.OPEN
    if time(15, 20) <= t <= MARKET_CLOSE:
        return MarketSession.CLOSING
    return MarketSession.CLOSED


def next_trading_day(d: date | None = None) -> date:
    """Return the next trading day after the given date."""
    if d is None:
        d = date.today()
    candidate = d + timedelta(days=1)
    while not is_trading_day(candidate):
        candidate += timedelta(days=1)
    return candidate


def previous_trading_day(d: date | None = None) -> date:
    """Return the most recent trading day before the given date."""
    if d is None:
        d = date.today()
    candidate = d - timedelta(days=1)
    while not is_trading_day(candidate):
        candidate -= timedelta(days=1)
    return candidate


def trading_days_between(start: date, end: date) -> list[date]:
    """Return all trading days in the range [start, end] inclusive."""
    days: list[date] = []
    current = start
    while current <= end:
        if is_trading_day(current):
            days.append(current)
        current += timedelta(days=1)
    return days


def get_current_month_expiry(d: date | None = None) -> date:
    """
    Return the last Thursday of the month as the monthly NIFTY expiry.

    Note: This is a heuristic. Actual expiry dates should be fetched
    from the NSE instrument master for accuracy, as exchange holidays
    can shift expiry dates.
    """
    if d is None:
        d = date.today()

    # Find the last day of the month
    if d.month == 12:
        last_day = date(d.year + 1, 1, 1) - timedelta(days=1)
    else:
        last_day = date(d.year, d.month + 1, 1) - timedelta(days=1)

    # Walk backwards to find the last Thursday
    while last_day.weekday() != 3:  # Thursday = 3
        last_day -= timedelta(days=1)

    # If the Thursday is a holiday, move to the previous trading day
    if is_holiday(last_day):
        last_day = previous_trading_day(last_day)
        logger.info(f"Monthly expiry shifted from holiday to {last_day}")

    return last_day


def get_weekly_expiry(d: date | None = None) -> date:
    """
    Return the nearest upcoming Thursday (weekly NIFTY expiry).

    Note: Same caveat as monthly — verify against instrument master.
    """
    if d is None:
        d = date.today()

    days_ahead = 3 - d.weekday()  # Thursday = 3
    if days_ahead <= 0:
        days_ahead += 7
    expiry = d + timedelta(days=days_ahead)

    if is_holiday(expiry):
        expiry = previous_trading_day(expiry)
        logger.info(f"Weekly expiry shifted from holiday to {expiry}")

    return expiry


def days_to_expiry(expiry: date, from_date: date | None = None) -> int:
    """Return the number of calendar days until expiry."""
    if from_date is None:
        from_date = date.today()
    return max(0, (expiry - from_date).days)


def trading_days_to_expiry(expiry: date, from_date: date | None = None) -> int:
    """Return the number of trading days until expiry."""
    if from_date is None:
        from_date = date.today()
    return len(trading_days_between(from_date, expiry)) - 1  # exclude from_date


def is_market_open(dt: datetime | None = None) -> bool:
    """Return True if the market is currently in a tradeable session."""
    session = get_market_session(dt)
    return session in (MarketSession.OPEN, MarketSession.PRE_OPEN)
