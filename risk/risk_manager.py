"""
Central Risk Manager for the AI Trading Intelligence System.

Validates trade proposals against all pre-trade risk constraints:
position limits, capital ceilings, stop-loss requirements, aggregate risk,
drawdown limits, and circuit breaker status.
"""
from __future__ import annotations

from datetime import datetime
from loguru import logger

from config.risk_config import RiskPolicy, get_risk_policy
from core.models import (
    PortfolioSnapshot,
    RiskCheckResult,
    StrategySource,
    TradeDirection,
    TradeProposal,
)
from risk.circuit_breaker import CircuitBreaker
from risk.exposure_manager import ExposureManager
from risk.position_sizing import calculate_quantity


class RiskManager:
    """
    Central risk gatekeeper.

    Every TradeProposal produced by any strategy must pass through validate_proposal
    before it can be presented to the user for approval or sent for execution.
    """

    def __init__(
        self,
        policy: RiskPolicy | None = None,
        circuit_breaker: CircuitBreaker | None = None,
        exposure_manager: ExposureManager | None = None,
    ) -> None:
        """
        Initialize the RiskManager with configuration policy and sub-managers.

        Args:
            policy: System risk policy. Defaults to global get_risk_policy().
            circuit_breaker: Circuit breaker instance. Created if not provided.
            exposure_manager: Exposure manager instance. Created if not provided.
        """
        self.policy: RiskPolicy = policy or get_risk_policy()
        self.circuit_breaker: CircuitBreaker = circuit_breaker or CircuitBreaker(self.policy)
        self.exposure_manager: ExposureManager = exposure_manager or ExposureManager(self.policy)

    def validate_proposal(
        self,
        proposal: TradeProposal,
        portfolio: PortfolioSnapshot,
    ) -> RiskCheckResult:
        """
        Run comprehensive risk validation on a trade proposal.

        Checks executed:
            1. Circuit Breaker status
            2. Proposal freshness (expiry check)
            3. Stop-loss definition and orientation
            4. Daily loss limit compliance
            5. Monthly loss limit compliance
            6. Position count limits (equity and options)
            7. Averaging down restrictions
            8. Strategy-specific capital ceiling and headroom
            9. Risk per trade limit
           10. Aggregate portfolio open risk limit

        Args:
            proposal: Proposed trade recommendation.
            portfolio: Latest portfolio snapshot.

        Returns:
            RiskCheckResult: Detailed approval status, checks performed, warnings,
                             suggested adjusted quantity, and remaining risk budget.
        """
        checks_performed: list[str] = []
        failures: list[str] = []
        warnings: list[str] = []

        logger.info(
            "Validating proposal [{}] for {} ({}) - Qty: {}, Entry: ₹{}, SL: ₹{}",
            proposal.id,
            proposal.symbol,
            proposal.direction.value,
            proposal.quantity,
            proposal.entry_price,
            proposal.stop_loss,
        )

        # ── 1. Circuit Breaker Check ──
        cb_status = self.circuit_breaker.check(portfolio)
        checks_performed.append("circuit_breaker")
        if cb_status.triggered:
            failure_msg = f"Circuit breaker is active: {cb_status.reason}"
            logger.error("Risk check failed [circuit_breaker]: {}", failure_msg)
            failures.append(failure_msg)

        # ── 2. Proposal Expiry Check ──
        checks_performed.append("proposal_not_expired")
        now = datetime.now()
        if proposal.is_expired or now > proposal.expires_at:
            failure_msg = f"Proposal expired at {proposal.expires_at.isoformat()}"
            logger.warning("Risk check failed [proposal_not_expired]: {}", failure_msg)
            failures.append(failure_msg)

        # ── 3. Stop-Loss Validation ──
        checks_performed.append("stop_loss_defined")
        if self.policy.require_stop_loss:
            if proposal.stop_loss <= 0.0:
                failure_msg = f"Stop-loss must be strictly positive, got {proposal.stop_loss}"
                logger.warning("Risk check failed [stop_loss_defined]: {}", failure_msg)
                failures.append(failure_msg)
            elif proposal.direction == TradeDirection.BUY and proposal.stop_loss >= proposal.entry_price:
                failure_msg = (
                    f"Invalid BUY stop-loss: SL ₹{proposal.stop_loss} "
                    f"must be strictly lower than entry ₹{proposal.entry_price}"
                )
                logger.warning("Risk check failed [stop_loss_defined]: {}", failure_msg)
                failures.append(failure_msg)
            elif proposal.direction == TradeDirection.SELL and proposal.stop_loss <= proposal.entry_price:
                failure_msg = (
                    f"Invalid SELL stop-loss: SL ₹{proposal.stop_loss} "
                    f"must be strictly higher than entry ₹{proposal.entry_price}"
                )
                logger.warning("Risk check failed [stop_loss_defined]: {}", failure_msg)
                failures.append(failure_msg)

        # ── 4. Daily Loss Limit Check ──
        checks_performed.append("daily_loss_limit")
        daily_loss_limit = abs(self.policy.losses.daily_loss_limit)
        today_total_pnl = portfolio.total_pnl_today
        if today_total_pnl <= -daily_loss_limit:
            failure_msg = (
                f"Daily loss limit breached: today P&L ₹{today_total_pnl:.2f} "
                f"exceeds limit -₹{daily_loss_limit:.2f}"
            )
            logger.warning("Risk check failed [daily_loss_limit]: {}", failure_msg)
            failures.append(failure_msg)
        elif today_total_pnl <= -(0.8 * daily_loss_limit):
            warnings.append(
                f"Daily loss is at 80% of threshold: ₹{today_total_pnl:.2f} / -₹{daily_loss_limit:.2f}"
            )

        # ── 5. Monthly Loss Limit Check ──
        checks_performed.append("monthly_loss_limit")
        monthly_loss_limit = abs(self.policy.losses.monthly_loss_limit)
        month_realized = portfolio.realized_pnl_month
        if month_realized <= -monthly_loss_limit:
            failure_msg = (
                f"Monthly loss limit breached: month realized P&L ₹{month_realized:.2f} "
                f"exceeds limit -₹{monthly_loss_limit:.2f}"
            )
            logger.warning("Risk check failed [monthly_loss_limit]: {}", failure_msg)
            failures.append(failure_msg)

        # ── 6. Position Count Limits ──
        checks_performed.append("position_count_limits")
        if proposal.strategy_source == StrategySource.EQUITY_SWING:
            current_count = portfolio.equity_position_count
            max_count = self.policy.positions.max_equity_positions
            if current_count >= max_count:
                failure_msg = (
                    f"Max equity positions reached: {current_count}/{max_count}"
                )
                logger.warning("Risk check failed [position_count_limits]: {}", failure_msg)
                failures.append(failure_msg)
        elif proposal.strategy_source == StrategySource.OPTIONS_IRON_CONDOR:
            current_count = portfolio.options_strategy_count
            max_count = self.policy.positions.max_options_strategies
            if current_count >= max_count:
                failure_msg = (
                    f"Max options strategies reached: {current_count}/{max_count}"
                )
                logger.warning("Risk check failed [position_count_limits]: {}", failure_msg)
                failures.append(failure_msg)

        # ── 7. Averaging Down Check ──
        checks_performed.append("no_averaging_down")
        if not self.policy.positions.allow_averaging_down:
            existing_matches = [
                p for p in portfolio.positions if p.symbol.upper() == proposal.symbol.upper()
            ]
            if existing_matches:
                losing_positions = [p for p in existing_matches if p.unrealized_pnl < 0]
                if losing_positions:
                    failure_msg = (
                        f"Averaging down prohibited: existing position in {proposal.symbol} "
                        f"has unrealized loss of ₹{losing_positions[0].unrealized_pnl:.2f}"
                    )
                    logger.warning("Risk check failed [no_averaging_down]: {}", failure_msg)
                    failures.append(failure_msg)
                else:
                    failure_msg = (
                        f"Adding to existing position in {proposal.symbol} is disabled "
                        f"(allow_averaging_down=False)"
                    )
                    logger.warning("Risk check failed [no_averaging_down]: {}", failure_msg)
                    failures.append(failure_msg)

        # ── Calculate Trade Capital & Trade Risk ──
        if proposal.is_options_trade and proposal.iron_condor:
            trade_capital = (
                proposal.metadata.get("margin_required")
                or proposal.iron_condor.max_loss
            )
            effective_risk = proposal.iron_condor.max_loss
        else:
            trade_capital = proposal.entry_price * proposal.quantity
            price_risk = abs(proposal.entry_price - proposal.stop_loss)
            effective_risk = (
                proposal.risk_amount
                if proposal.risk_amount > 0
                else price_risk * proposal.quantity
            )

        # ── 8. Strategy-Specific Capital Ceiling ──
        checks_performed.append("capital_ceiling")
        if not self.exposure_manager.can_deploy(trade_capital, proposal.strategy_source, portfolio):
            headroom = self.exposure_manager.get_strategy_headroom(
                proposal.strategy_source, portfolio
            )
            failure_msg = (
                f"Capital ceiling exceeded for {proposal.strategy_source.value}: "
                f"requires ₹{trade_capital:.2f}, but headroom is only ₹{headroom:.2f}"
            )
            logger.warning("Risk check failed [capital_ceiling]: {}", failure_msg)
            failures.append(failure_msg)

        # ── 9. Risk per Trade Limit ──
        checks_performed.append("risk_per_trade")
        max_trade_risk = self.policy.max_risk_per_trade
        if effective_risk > (max_trade_risk + 1e-4):
            failure_msg = (
                f"Risk per trade ₹{effective_risk:.2f} exceeds limit ₹{max_trade_risk:.2f}"
            )
            logger.warning("Risk check failed [risk_per_trade]: {}", failure_msg)
            failures.append(failure_msg)

        # ── 10. Aggregate Portfolio Open Risk Limit ──
        checks_performed.append("aggregate_risk")
        projected_open_risk = portfolio.open_risk + effective_risk
        max_agg_risk = self.policy.max_aggregate_risk
        if projected_open_risk > (max_agg_risk + 1e-4):
            failure_msg = (
                f"Aggregate open risk ₹{projected_open_risk:.2f} "
                f"exceeds ceiling ₹{max_agg_risk:.2f} (current: ₹{portfolio.open_risk:.2f})"
            )
            logger.warning("Risk check failed [aggregate_risk]: {}", failure_msg)
            failures.append(failure_msg)

        # ── Determine Adjusted Quantity (if sizing caused rejection) ──
        adjusted_quantity: int | None = None
        price_diff = abs(proposal.entry_price - proposal.stop_loss)
        if price_diff > 1e-6 and proposal.entry_price > 0 and proposal.stop_loss > 0:
            available_agg_risk = max(0.0, max_agg_risk - portfolio.open_risk)
            target_risk_cap = min(max_trade_risk, available_agg_risk)
            if target_risk_cap > 0:
                lot_size = 1
                if proposal.is_options_trade and proposal.iron_condor:
                    lot_size = proposal.iron_condor.lot_size or 1
                adj_qty = calculate_quantity(
                    entry=proposal.entry_price,
                    stop_loss=proposal.stop_loss,
                    max_risk=target_risk_cap,
                    lot_size=lot_size,
                )
                if adj_qty < proposal.quantity:
                    adjusted_quantity = adj_qty

        # ── Remaining Risk Budget ──
        approved = len(failures) == 0
        current_committed = portfolio.open_risk + (effective_risk if approved else 0.0)
        remaining_risk_budget = max(0.0, max_agg_risk - current_committed)

        primary_reason = "; ".join(failures) if failures else "All risk checks passed successfully."

        result = RiskCheckResult(
            proposal_id=proposal.id,
            approved=approved,
            reason=primary_reason,
            checks_performed=checks_performed,
            warnings=warnings,
            adjusted_quantity=adjusted_quantity,
            remaining_risk_budget=round(remaining_risk_budget, 2),
            checked_at=datetime.now(),
        )

        if approved:
            logger.info(
                "Proposal [{}] APPROVED by RiskManager. Remaining risk budget: ₹{:.2f}",
                proposal.id,
                result.remaining_risk_budget,
            )
        else:
            logger.warning(
                "Proposal [{}] REJECTED by RiskManager. Reason: {}",
                proposal.id,
                result.reason,
            )

        return result
