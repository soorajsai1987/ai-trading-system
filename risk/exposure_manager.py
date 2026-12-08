"""
Cross-strategy capital exposure and headroom management.

Tracks capital deployed across Equity Swing trading and Options strategies,
enforcing strategy-specific ceilings, uncommitted reserve requirements,
and preventing double-counting of capital.
"""
from __future__ import annotations

from typing import Any
from loguru import logger

from config.risk_config import RiskPolicy, get_risk_policy
from core.models import PortfolioSnapshot, StrategySource


class ExposureManager:
    """
    Manages capital exposure limits across trading strategies.

    Ensures that neither equity nor options exceed their configured
    capital ceilings, while preserving the uncommitted cash reserve.
    """

    def __init__(self, policy: RiskPolicy | None = None) -> None:
        """
        Initialize the ExposureManager.

        Args:
            policy: Optional RiskPolicy instance. Uses global policy if omitted.
        """
        self.policy: RiskPolicy = policy or get_risk_policy()

    def get_current_exposure(self, portfolio: PortfolioSnapshot) -> dict[str, float]:
        """
        Compute the current capital exposure breakdown.

        Args:
            portfolio: Current portfolio snapshot.

        Returns:
            dict containing:
                - equity_deployed (float): Total capital deployed in equity positions
                - options_margin (float): Margin utilized by options strategies
                - total_deployed (float): Combined capital actively engaged
                - available_capital (float): Uncommitted free cash in portfolio
                - utilization_pct (float): Percentage of total capital deployed
                - equity_ceiling (float): Maximum allowed equity deployment
                - options_ceiling (float): Maximum allowed options margin
                - reserve_capital (float): Protected cash reserve
                - total_capital (float): Total portfolio capital base
        """
        equity_deployed = float(portfolio.equity_deployed)
        options_margin = float(portfolio.options_margin_used)
        total_deployed = float(portfolio.deployed_capital)
        if total_deployed == 0.0 and (equity_deployed > 0 or options_margin > 0):
            total_deployed = equity_deployed + options_margin

        total_capital = float(portfolio.total_capital)
        utilization_pct = (
            round((total_deployed / total_capital) * 100.0, 2)
            if total_capital > 0.0
            else 0.0
        )

        exposure = {
            "equity_deployed": round(equity_deployed, 2),
            "options_margin": round(options_margin, 2),
            "total_deployed": round(total_deployed, 2),
            "available_capital": round(float(portfolio.available_capital), 2),
            "utilization_pct": utilization_pct,
            "equity_ceiling": round(self.policy.capital.equity_ceiling, 2),
            "options_ceiling": round(self.policy.capital.options_ceiling, 2),
            "reserve_capital": round(self.policy.capital.reserve, 2),
            "total_capital": round(total_capital, 2),
        }

        logger.debug(
            "Exposure check: Equity={}/{}, Options={}/{}, Deployed={}/{} ({}%)",
            exposure["equity_deployed"],
            exposure["equity_ceiling"],
            exposure["options_margin"],
            exposure["options_ceiling"],
            exposure["total_deployed"],
            exposure["total_capital"],
            exposure["utilization_pct"],
        )
        return exposure

    def get_strategy_headroom(
        self,
        strategy: StrategySource,
        portfolio: PortfolioSnapshot,
    ) -> float:
        """
        Calculate remaining capital available for deployment in a specific strategy.

        Takes into account strategy-specific ceilings, overall deployable capital
        (total minus reserve), and currently available unencumbered cash.

        Args:
            strategy: Target strategy engine (EQUITY_SWING or OPTIONS_IRON_CONDOR).
            portfolio: Current portfolio snapshot.

        Returns:
            float: Available headroom in INR (>= 0.0).
        """
        # 1. Strategy-specific headroom
        if strategy == StrategySource.EQUITY_SWING:
            strategy_ceiling = self.policy.capital.equity_ceiling
            strategy_headroom = max(0.0, strategy_ceiling - portfolio.equity_deployed)
        elif strategy == StrategySource.OPTIONS_IRON_CONDOR:
            strategy_ceiling = self.policy.capital.options_ceiling
            strategy_headroom = max(0.0, strategy_ceiling - portfolio.options_margin_used)
        else:
            strategy_headroom = 0.0

        # 2. Portfolio-wide deployable headroom respecting cash reserve
        max_deployable = max(0.0, self.policy.capital.total - self.policy.capital.reserve)
        total_deployed = portfolio.deployed_capital
        if total_deployed == 0.0 and (portfolio.equity_deployed > 0 or portfolio.options_margin_used > 0):
            total_deployed = portfolio.equity_deployed + portfolio.options_margin_used
        aggregate_headroom = max(0.0, max_deployable - total_deployed)

        # 3. Available cash headroom
        cash_headroom = max(0.0, portfolio.available_capital)

        # Minimum across all three constraints
        headroom = min(strategy_headroom, aggregate_headroom, cash_headroom)
        logger.debug(
            "Headroom for {}: Strategy={:.2f}, Aggregate={:.2f}, Cash={:.2f} -> Effective={:.2f}",
            strategy.value,
            strategy_headroom,
            aggregate_headroom,
            cash_headroom,
            headroom,
        )
        return round(headroom, 2)

    def can_deploy(
        self,
        amount: float,
        strategy: StrategySource,
        portfolio: PortfolioSnapshot,
    ) -> bool:
        """
        Check if a given capital amount can be deployed safely under a strategy.

        Args:
            amount: Capital required for trade in INR.
            strategy: Strategy requesting allocation.
            portfolio: Current portfolio snapshot.

        Returns:
            bool: True if deployment does not breach strategy ceilings,
                  aggregate deployable limits, or available cash.
        """
        if amount <= 0.0:
            return True

        headroom = self.get_strategy_headroom(strategy, portfolio)
        can_proceed = amount <= (headroom + 1e-4)

        if not can_proceed:
            logger.warning(
                "Deployment rejected for {}: requested ₹{:.2f} exceeds headroom ₹{:.2f}",
                strategy.value,
                amount,
                headroom,
            )
        else:
            logger.debug(
                "Deployment approved for {}: ₹{:.2f} within headroom ₹{:.2f}",
                strategy.value,
                amount,
                headroom,
            )
        return can_proceed
