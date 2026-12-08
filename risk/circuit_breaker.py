"""
Emergency circuit breaker and portfolio protection.

Monitors portfolio drawdown and abnormal conditions, automatically halting
all trading activities when loss limits or anomalous metrics are detected.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any
from loguru import logger
from pydantic import BaseModel, Field

from config.risk_config import RiskPolicy, get_risk_policy
from core.models import PortfolioSnapshot


class CircuitBreakerStatus(BaseModel):
    """Status report representing circuit breaker state."""

    triggered: bool = False
    reason: str = ""
    action: str = "NONE"  # "NONE", "HALT_TRADING", "PAUSE_NEW_ORDERS", "MANUAL_REVIEW"
    triggered_at: datetime | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class CircuitBreaker:
    """
    In-memory safety circuit breaker for the trading system.

    Monitors portfolio P&L against daily and monthly loss limits, as well as
    unusual activities (e.g. multiple simultaneous stop breaches, abnormal leverage).
    Once tripped, all trading is blocked until a manual reset is performed.
    """

    def __init__(self, policy: RiskPolicy | None = None) -> None:
        """
        Initialize the CircuitBreaker.

        Args:
            policy: Optional RiskPolicy. Uses global risk policy if omitted.
        """
        self.policy: RiskPolicy = policy or get_risk_policy()
        self._status: CircuitBreakerStatus = CircuitBreakerStatus(
            triggered=False,
            reason="",
            action="NONE",
            triggered_at=None,
            details={},
        )

    @property
    def status(self) -> CircuitBreakerStatus:
        """Return the current circuit breaker status."""
        return self._status

    def is_trading_allowed(self) -> bool:
        """
        Check if trading is currently permitted.

        Returns:
            bool: True if circuit breaker has not been tripped.
        """
        return not self._status.triggered

    def check(self, portfolio: PortfolioSnapshot) -> CircuitBreakerStatus:
        """
        Evaluate current portfolio conditions against circuit breaker rules.

        If the circuit breaker is already triggered, returns the existing status.
        Otherwise, inspects daily loss, monthly loss, and anomalous conditions.

        Args:
            portfolio: Latest portfolio snapshot.

        Returns:
            CircuitBreakerStatus: Current status after evaluation.
        """
        # If already triggered, maintain the tripped state
        if self._status.triggered:
            logger.warning(
                "Circuit breaker is ACTIVE. Reason: {} (Action: {})",
                self._status.reason,
                self._status.action,
            )
            return self._status

        # 1. Daily loss limit check
        daily_loss_limit = abs(self.policy.losses.daily_loss_limit)
        today_pnl = portfolio.total_pnl_today  # realized_pnl_today + unrealized_pnl
        if today_pnl <= -daily_loss_limit:
            reason = (
                f"Daily loss limit breached: today P&L ₹{today_pnl:.2f} "
                f"exceeds daily limit -₹{daily_loss_limit:.2f}"
            )
            return self.trip(
                reason=reason,
                action="HALT_TRADING",
                details={
                    "today_pnl": today_pnl,
                    "daily_loss_limit": daily_loss_limit,
                    "realized_pnl_today": portfolio.realized_pnl_today,
                    "unrealized_pnl": portfolio.unrealized_pnl,
                },
            )

        # 2. Monthly loss limit check
        monthly_loss_limit = abs(self.policy.losses.monthly_loss_limit)
        month_pnl = portfolio.realized_pnl_month
        if month_pnl <= -monthly_loss_limit:
            reason = (
                f"Monthly loss limit breached: month realized P&L ₹{month_pnl:.2f} "
                f"exceeds limit -₹{monthly_loss_limit:.2f}"
            )
            return self.trip(
                reason=reason,
                action="HALT_TRADING",
                details={
                    "month_pnl": month_pnl,
                    "monthly_loss_limit": monthly_loss_limit,
                },
            )

        # 3. Unusual activity checks
        # Check A: Extreme intraday unrealized drawdown (>1.5x daily limit)
        if portfolio.unrealized_pnl <= -(1.5 * daily_loss_limit):
            reason = (
                f"Unusual activity: Extreme unrealized drawdown ₹{portfolio.unrealized_pnl:.2f} "
                f"exceeds 150% of daily loss limit"
            )
            return self.trip(
                reason=reason,
                action="HALT_TRADING",
                details={"unrealized_pnl": portfolio.unrealized_pnl},
            )

        # Check B: Multiple simultaneous stop breaches (2 or more positions hitting stop)
        positions_at_stop = [p.symbol for p in portfolio.positions if p.is_at_stop]
        if len(positions_at_stop) >= 2:
            reason = (
                f"Unusual activity: Multiple positions breached stop-loss simultaneously: "
                f"{', '.join(positions_at_stop)}"
            )
            return self.trip(
                reason=reason,
                action="HALT_TRADING",
                details={"breached_symbols": positions_at_stop},
            )

        # Check C: Inconsistent negative available capital
        if portfolio.available_capital < -1.0:
            reason = (
                f"Unusual activity: Negative available capital detected: ₹{portfolio.available_capital:.2f}"
            )
            return self.trip(
                reason=reason,
                action="HALT_TRADING",
                details={"available_capital": portfolio.available_capital},
            )

        # No triggers tripped
        return self._status

    def trip(
        self,
        reason: str,
        action: str = "HALT_TRADING",
        details: dict[str, Any] | None = None,
    ) -> CircuitBreakerStatus:
        """
        Manually or automatically trip the circuit breaker.

        Args:
            reason: Human-readable explanation of why trading was halted.
            action: Action code (default "HALT_TRADING").
            details: Optional dictionary containing context data.

        Returns:
            CircuitBreakerStatus: The newly tripped status.
        """
        self._status = CircuitBreakerStatus(
            triggered=True,
            reason=reason,
            action=action,
            triggered_at=datetime.now(),
            details=details or {},
        )
        logger.critical(
            "CIRCUIT BREAKER TRIGGERED! Action: {} | Reason: {} | Details: {}",
            action,
            reason,
            self._status.details,
        )
        return self._status

    def reset(self, reason: str) -> None:
        """
        Manually reset the circuit breaker, allowing trading to resume.

        Args:
            reason: Operator's documented justification for clearing the breaker.

        Raises:
            ValueError: If reason is empty or whitespace.
        """
        if not reason or not reason.strip():
            raise ValueError("A clear justification must be provided to reset the circuit breaker.")

        logger.warning(
            "Circuit breaker manually RESET by operator. Previous trigger: '{}'. Reason: '{}'",
            self._status.reason,
            reason,
        )
        self._status = CircuitBreakerStatus(
            triggered=False,
            reason=f"Reset on {datetime.now().isoformat()}: {reason}",
            action="NONE",
            triggered_at=None,
            details={"reset_reason": reason, "reset_at": datetime.now().isoformat()},
        )
