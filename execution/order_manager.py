"""
Order Lifecycle Management.

Coordinates order creation from approved proposals, enforces final pre-submission
validation (funds check, real-time price slippage check), and tracks order state
across execution targets (paper or live).
"""
from __future__ import annotations

from datetime import datetime
from typing import Any
from loguru import logger

from config.settings import Settings, get_settings
from core.models import (
    ApprovalRecord,
    ApprovalStatus,
    OrderStatus,
    OrderTicket,
    OrderType,
    Product,
    TradeProposal,
)


class OrderManager:
    """
    Manages order creation, pre-submission validation, execution dispatch, and lifecycle state.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        executor: Any | None = None,
    ) -> None:
        """
        Initialize the OrderManager.

        Args:
            settings: Optional system Settings. Defaults to get_settings().
            executor: Execution backend (PaperTradingEngine or KiteExecutionEngine).
        """
        self.settings: Settings = settings or get_settings()
        self.executor: Any | None = executor
        self._orders: dict[str, OrderTicket] = {}

    def create_order(
        self,
        proposal: TradeProposal,
        approval: ApprovalRecord,
    ) -> OrderTicket:
        """
        Create a new OrderTicket from an approved TradeProposal and ApprovalRecord.

        Args:
            proposal: The source trade proposal.
            approval: The valid, matching approval record.

        Returns:
            OrderTicket: New order ticket in PENDING state.

        Raises:
            ValueError: If approval record is not in APPROVED state, is expired,
                        or does not correspond to the proposal.
        """
        if approval.status != ApprovalStatus.APPROVED:
            raise ValueError(
                f"Cannot create order: Approval [{approval.id}] is in state {approval.status.value}"
            )

        if approval.is_expired:
            raise ValueError(f"Cannot create order: Approval [{approval.id}] has expired.")

        if approval.proposal_id != proposal.id:
            raise ValueError(
                f"Cannot create order: Approval proposal_id '{approval.proposal_id}' "
                f"does not match TradeProposal id '{proposal.id}'"
            )

        # Determine product type
        if proposal.is_options_trade:
            product = Product.NRML
        else:
            product = Product.CNC

        # Bind to approved parameters
        symbol = approval.bound_symbol or proposal.symbol
        quantity = approval.bound_quantity if approval.bound_quantity > 0 else proposal.quantity
        price = approval.bound_entry_price if approval.bound_entry_price > 0 else proposal.entry_price
        direction = approval.bound_direction or proposal.direction

        ticket = OrderTicket(
            proposal_id=proposal.id,
            approval_id=approval.id,
            symbol=symbol,
            exchange=proposal.exchange,
            direction=direction,
            order_type=OrderType.LIMIT,
            quantity=quantity,
            price=price,
            trigger_price=proposal.stop_loss if proposal.metadata.get("is_sl_order") else 0.0,
            product=product,
            validity="DAY",
            status=OrderStatus.PENDING,
            option_legs=proposal.options_legs,
            created_at=datetime.now(),
        )

        self._orders[ticket.id] = ticket
        logger.info(
            "Created OrderTicket [{}] from proposal [{}] (Approval: [{}]): {} {} {} @ ₹{}",
            ticket.id,
            proposal.id,
            approval.id,
            ticket.direction.value,
            ticket.quantity,
            ticket.symbol,
            ticket.price,
        )
        return ticket

    def submit_order(
        self,
        ticket: OrderTicket,
        current_price: float | None = None,
        available_funds: float | None = None,
    ) -> OrderTicket:
        """
        Perform final pre-submission validation and dispatch order to executor.

        Pre-submission validations:
            1. Status is PENDING
            2. Available funds sufficiency (if available_funds provided)
            3. Price drift check (if current_price provided, ensures drift <= price_tolerance_percent)

        Args:
            ticket: The OrderTicket to submit.
            current_price: Optional real-time market price for final drift check.
            available_funds: Optional available cash balance to verify funding.

        Returns:
            OrderTicket: Ticket after submission or execution attempt.

        Raises:
            ValueError: If ticket is not in PENDING state.
        """
        if ticket.status != OrderStatus.PENDING:
            raise ValueError(
                f"Cannot submit order [{ticket.id}]: current status is {ticket.status.value}"
            )

        # 1. Final funds check
        if available_funds is not None and ticket.price > 0.0:
            required_funds = ticket.price * ticket.quantity
            if required_funds > (available_funds + 1e-4):
                ticket.status = OrderStatus.REJECTED
                ticket.rejection_reason = (
                    f"Insufficient funds: pre-submission check failed: needed ₹{required_funds:.2f}, "
                    f"available ₹{available_funds:.2f}"
                )
                logger.warning(
                    "Order [{}] rejected on pre-submission funds check: {}",
                    ticket.id,
                    ticket.rejection_reason,
                )
                self._orders[ticket.id] = ticket
                return ticket

        # 2. Final price drift check
        if current_price is not None and ticket.price > 0.0:
            drift_pct = abs(current_price - ticket.price) / ticket.price * 100.0
            tolerance = self.settings.price_tolerance_percent
            if drift_pct > tolerance:
                ticket.status = OrderStatus.REJECTED
                ticket.rejection_reason = (
                    f"Pre-submission price drift check failed: drifted {drift_pct:.2f}% "
                    f"(current ₹{current_price:.2f} vs ticket ₹{ticket.price:.2f}, max tolerance {tolerance}%)"
                )
                logger.warning(
                    "Order [{}] rejected on pre-submission price drift check: {}",
                    ticket.id,
                    ticket.rejection_reason,
                )
                self._orders[ticket.id] = ticket
                return ticket

        ticket.status = OrderStatus.SUBMITTED
        ticket.submitted_at = datetime.now()
        self._orders[ticket.id] = ticket

        logger.info("OrderTicket [{}] validated and SUBMITTED for execution.", ticket.id)

        # Dispatch to execution engine if configured
        if self.executor is not None:
            executed_ticket = self.executor.execute_order(ticket)
            self._orders[ticket.id] = executed_ticket
            return executed_ticket

        return ticket

    def cancel_order(self, order_id: str) -> bool:
        """
        Cancel a pending or submitted order.

        Args:
            order_id: Unique order ID.

        Returns:
            bool: True if order was successfully transitioned to CANCELLED.
        """
        ticket = self._orders.get(order_id)
        if ticket is None:
            logger.warning("Cannot cancel order: ID [{}] not found", order_id)
            return False

        if ticket.status in (OrderStatus.FILLED, OrderStatus.REJECTED, OrderStatus.CANCELLED):
            logger.warning(
                "Cannot cancel order [{}]: already in terminal status {}",
                order_id,
                ticket.status.value,
            )
            return False

        ticket.status = OrderStatus.CANCELLED
        logger.info("Order [{}] marked as CANCELLED.", order_id)

        # Delegate cancellation to live broker if broker_order_id exists
        if self.executor is not None and hasattr(self.executor, "cancel_order") and ticket.broker_order_id:
            try:
                self.executor.cancel_order(ticket.broker_order_id)
            except Exception as e:
                logger.error("Error cancelling broker order for ticket [{}]: {}", order_id, str(e))

        return True

    def get_order_status(self, order_id: str) -> OrderTicket:
        """
        Retrieve the latest status of an order ticket.

        Args:
            order_id: Unique order ID.

        Returns:
            OrderTicket: Order ticket details.

        Raises:
            KeyError: If order_id is not found.
        """
        ticket = self._orders.get(order_id)
        if ticket is None:
            raise KeyError(f"Order ID '{order_id}' not found.")
        return ticket

    def get_all_orders(self) -> list[OrderTicket]:
        """
        Return all managed orders.

        Returns:
            list[OrderTicket]: All order tickets.
        """
        return list(self._orders.values())
