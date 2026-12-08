"""
Paper Trading Execution Engine and Virtual Portfolio Simulator.

Simulates realistic order execution with configurable slippage, tracks virtual cash
and positions, updates unrealized P&L, and generates comprehensive trade journal entries.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any
from loguru import logger

from config.settings import Settings, get_settings
from core.models import (
    OrderStatus,
    OrderTicket,
    PortfolioSnapshot,
    Position,
    Product,
    StrategySource,
    TradeDirection,
    TradeJournalEntry,
)


class PaperTradingEngine:
    """
    Virtual order execution and portfolio management engine for paper trading.

    Operates without broker connection, maintaining an isolated ledger of cash,
    open positions, closed trades, and real-time portfolio metrics.
    """

    def __init__(
        self,
        initial_capital: float | None = None,
        slippage_pct: float = 0.001,
        settings: Settings | None = None,
    ) -> None:
        """
        Initialize the Paper Trading Engine.

        Args:
            initial_capital: Starting virtual cash (INR). Defaults to settings.trading_capital.
            slippage_pct: Fractional slippage model (default 0.001 = 0.1%).
            settings: System settings instance.
        """
        self.settings: Settings = settings or get_settings()
        self.initial_capital: float = (
            initial_capital if initial_capital is not None else self.settings.trading_capital
        )
        self.slippage_pct: float = slippage_pct
        self.cash_balance: float = self.initial_capital
        self._positions: dict[str, Position] = {}
        self._orders: dict[str, OrderTicket] = {}
        self._realized_pnl_today: float = 0.0
        self._realized_pnl_month: float = 0.0
        self._journal_entries: list[TradeJournalEntry] = []

        logger.info(
            "PaperTradingEngine initialized. Capital: ₹{:.2f}, Slippage: {:.2f}%",
            self.cash_balance,
            self.slippage_pct * 100.0,
        )

    def execute_order(self, ticket: OrderTicket) -> OrderTicket:
        """
        Simulate the fill of an approved OrderTicket.

        Applies simulated market slippage:
            - BUY: fill_price = price * (1 + slippage_pct)
            - SELL: fill_price = price * (1 - slippage_pct)

        Verifies virtual cash availability for BUY orders before executing.
        Creates a new Position in the virtual portfolio upon fill.

        Args:
            ticket: The OrderTicket to be simulated.

        Returns:
            OrderTicket: Updated ticket with FILLED (or REJECTED) status.
        """
        base_price = ticket.price if ticket.price > 0.0 else 100.0

        # Calculate fill price with slippage
        if ticket.direction == TradeDirection.BUY:
            fill_price = round(base_price * (1.0 + self.slippage_pct), 2)
            required_cash = round(fill_price * ticket.quantity, 2)

            if required_cash > self.cash_balance:
                ticket.status = OrderStatus.REJECTED
                ticket.rejection_reason = (
                    f"Insufficient paper funds: requires ₹{required_cash:.2f}, "
                    f"cash balance is ₹{self.cash_balance:.2f}"
                )
                logger.warning(
                    "Paper order [{}] rejected for {}: {}",
                    ticket.id,
                    ticket.symbol,
                    ticket.rejection_reason,
                )
                self._orders[ticket.id] = ticket
                return ticket

            self.cash_balance -= required_cash
            logger.debug(
                "Deducted ₹{:.2f} from paper cash. New balance: ₹{:.2f}",
                required_cash,
                self.cash_balance,
            )
        else:
            fill_price = round(base_price * (1.0 - self.slippage_pct), 2)

        # Mark ticket as filled
        ticket.status = OrderStatus.FILLED
        ticket.filled_quantity = ticket.quantity
        ticket.average_fill_price = fill_price
        ticket.filled_at = datetime.now()
        ticket.submitted_at = ticket.submitted_at or datetime.now()
        self._orders[ticket.id] = ticket

        # Infer strategy source
        if ticket.product == Product.NRML or (ticket.option_legs and len(ticket.option_legs) > 0):
            strategy_source = StrategySource.OPTIONS_IRON_CONDOR
        else:
            strategy_source = StrategySource.EQUITY_SWING

        # Create new Position
        position = Position(
            symbol=ticket.symbol,
            exchange=ticket.exchange,
            direction=ticket.direction,
            quantity=ticket.quantity,
            entry_price=fill_price,
            current_price=fill_price,
            stop_loss=ticket.trigger_price if ticket.trigger_price > 0.0 else 0.0,
            target_price=0.0,
            strategy_source=strategy_source,
            order_id=ticket.id,
            proposal_id=ticket.proposal_id,
            option_legs=ticket.option_legs,
            opened_at=datetime.now(),
        )
        self._positions[position.id] = position

        logger.info(
            "Paper order [{}] FILLED: {} {} {} @ ₹{:.2f} (Slippage: ₹{:.2f}). Position ID: [{}]",
            ticket.id,
            ticket.direction.value,
            ticket.quantity,
            ticket.symbol,
            fill_price,
            abs(fill_price - base_price),
            position.id,
        )
        return ticket

    def get_positions(self) -> list[Position]:
        """
        Get all current open positions in the virtual portfolio.

        Returns:
            list[Position]: Current open positions.
        """
        return list(self._positions.values())

    def update_prices(self, prices: dict[str, float]) -> None:
        """
        Update mark-to-market prices for all open positions.

        Args:
            prices: Mapping of symbol -> latest market price.
        """
        for pos in self._positions.values():
            if pos.symbol in prices:
                old_price = pos.current_price
                pos.current_price = prices[pos.symbol]
                logger.debug(
                    "Updated price for {} (Pos [{}]): ₹{:.2f} -> ₹{:.2f}",
                    pos.symbol,
                    pos.id,
                    old_price,
                    pos.current_price,
                )

    def close_position(
        self,
        position_id: str,
        price: float,
        reason: str = "MANUAL_CLOSE",
    ) -> TradeJournalEntry:
        """
        Close an existing virtual position at the given market price.

        Calculates realized P&L, returns capital to the cash balance,
        and logs a completed TradeJournalEntry.

        Args:
            position_id: ID of the position to close.
            price: Execution exit price (INR).
            reason: Explanation for closing (e.g. "TARGET_HIT", "STOP_LOSS", "MANUAL_CLOSE").

        Returns:
            TradeJournalEntry: Detailed record of the closed trade.

        Raises:
            KeyError: If position_id does not exist.
        """
        pos = self._positions.pop(position_id, None)
        if pos is None:
            raise KeyError(f"Position ID '{position_id}' not found in active positions.")

        # Calculate realized P&L
        if pos.direction == TradeDirection.BUY:
            pnl = (price - pos.entry_price) * pos.quantity
            pnl_pct = (
                ((price - pos.entry_price) / pos.entry_price) * 100.0
                if pos.entry_price > 0.0
                else 0.0
            )
            # Return cost basis + P&L back to cash
            returned_capital = price * pos.quantity
            self.cash_balance += returned_capital
        else:
            pnl = (pos.entry_price - price) * pos.quantity
            pnl_pct = (
                ((pos.entry_price - price) / pos.entry_price) * 100.0
                if pos.entry_price > 0.0
                else 0.0
            )
            # For short sale, return margin + P&L
            returned_capital = (pos.entry_price * pos.quantity) + pnl
            self.cash_balance += returned_capital

        self._realized_pnl_today += pnl
        self._realized_pnl_month += pnl

        holding_days = max(0, (datetime.now() - pos.opened_at).days)
        planned_risk = (
            abs(pos.entry_price - pos.stop_loss) * pos.quantity if pos.stop_loss > 0.0 else 0.0
        )

        entry = TradeJournalEntry(
            proposal_id=pos.proposal_id,
            symbol=pos.symbol,
            direction=pos.direction,
            strategy_source=pos.strategy_source,
            entry_price=pos.entry_price,
            exit_price=price,
            quantity=pos.quantity,
            planned_risk=planned_risk,
            planned_target=pos.target_price,
            actual_pnl=round(pnl, 2),
            actual_pnl_pct=round(pnl_pct, 2),
            holding_days=holding_days,
            exit_reason=reason,
            opened_at=pos.opened_at,
            closed_at=datetime.now(),
        )
        self._journal_entries.append(entry)

        logger.info(
            "Closed paper position [{}] {} @ ₹{:.2f} -> P&L: ₹{:.2f} ({:.2f}%). Cash now: ₹{:.2f}",
            position_id,
            pos.symbol,
            price,
            pnl,
            pnl_pct,
            self.cash_balance,
        )
        return entry

    def get_portfolio_snapshot(self) -> PortfolioSnapshot:
        """
        Generate a point-in-time snapshot of the virtual portfolio.

        Returns:
            PortfolioSnapshot: Aggregated capital, exposure, and risk statistics.
        """
        equity_deployed = sum(
            p.entry_price * p.quantity
            for p in self._positions.values()
            if p.strategy_source == StrategySource.EQUITY_SWING
        )
        options_margin_used = sum(
            p.entry_price * p.quantity
            for p in self._positions.values()
            if p.strategy_source == StrategySource.OPTIONS_IRON_CONDOR
        )
        total_deployed = equity_deployed + options_margin_used
        unrealized_pnl = sum(p.unrealized_pnl for p in self._positions.values())
        available_capital = max(0.0, self.cash_balance)
        total_capital = self.cash_balance + total_deployed + unrealized_pnl

        open_risk = sum(
            abs(p.entry_price - p.stop_loss) * p.quantity
            for p in self._positions.values()
            if p.stop_loss > 0.0
        )

        return PortfolioSnapshot(
            total_capital=round(total_capital, 2),
            deployed_capital=round(total_deployed, 2),
            available_capital=round(available_capital, 2),
            equity_deployed=round(equity_deployed, 2),
            options_margin_used=round(options_margin_used, 2),
            unrealized_pnl=round(unrealized_pnl, 2),
            realized_pnl_today=round(self._realized_pnl_today, 2),
            realized_pnl_month=round(self._realized_pnl_month, 2),
            positions=list(self._positions.values()),
            open_risk=round(open_risk, 2),
            timestamp=datetime.now(),
        )

    def get_journal(self) -> list[TradeJournalEntry]:
        """Return all historical trade journal entries."""
        return list(self._journal_entries)

    def get_orders(self) -> list[OrderTicket]:
        """Return all executed paper order tickets."""
        return list(self._orders.values())
