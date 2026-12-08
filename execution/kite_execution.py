"""
Live Zerodha Kite Connect Execution Engine.

CRITICAL SAFETY:
This engine interacts with the live broker API. It is STRICTLY DISABLED by default
and requires settings.live_execution_enabled=True to perform any operational calls.
Attempting to execute any order when live execution is disabled immediately raises
a RuntimeError.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any
from loguru import logger

from config.settings import Settings, get_settings
from core.models import (
    OrderStatus,
    OrderTicket,
    OrderType,
    Product,
    TradeDirection,
)

# Optional import of KiteClientWrapper from data layer
try:
    from data.zerodha_client import KiteClientWrapper
except ImportError:
    KiteClientWrapper = None  # type: ignore


class KiteExecutionEngine:
    """
    Live order execution engine interfacing with Zerodha Kite Connect.

    Enforces hard guardrails: will refuse to run unless live_execution_enabled is True.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        kite_client: Any | None = None,
    ) -> None:
        """
        Initialize the Kite execution engine.

        Args:
            settings: Optional system Settings. Defaults to get_settings().
            kite_client: Optional KiteClientWrapper instance or mock.
        """
        self.settings: Settings = settings or get_settings()
        self.kite_client = kite_client

        if not self.settings.live_execution_enabled:
            logger.info(
                "KiteExecutionEngine created in DISABLED standby mode "
                "(settings.live_execution_enabled is False)."
            )
        else:
            logger.warning(
                "⚠️ CAUTION: KiteExecutionEngine is initialized with LIVE EXECUTION ENABLED! "
                "Orders placed will be sent to Zerodha Kite Connect."
            )
            if self.kite_client is None and KiteClientWrapper is not None:
                self.kite_client = KiteClientWrapper(settings=self.settings)

    def _ensure_live_enabled(self) -> None:
        """
        Verify that live execution is explicitly enabled in system settings.

        Raises:
            RuntimeError: If live_execution_enabled is False.
        """
        if not self.settings.live_execution_enabled:
            logger.error(
                "CRITICAL: Order rejected! Live execution is disabled in settings "
                "(live_execution_enabled=False)."
            )
            raise RuntimeError("Live execution is disabled")

    def execute_order(self, ticket: OrderTicket) -> OrderTicket:
        """
        Submit a live order to Zerodha Kite Connect.

        Args:
            ticket: Approved OrderTicket ready for transmission.

        Returns:
            OrderTicket: Updated ticket with broker_order_id and SUBMITTED status.

        Raises:
            RuntimeError: If live execution is disabled or broker client is unavailable.
        """
        self._ensure_live_enabled()

        if self.kite_client is None:
            raise RuntimeError("Broker client is not configured or connected.")

        logger.info(
            "Transmitting LIVE order to Zerodha: {} {} {} @ ₹{} (Type: {}, Product: {})",
            ticket.direction.value,
            ticket.quantity,
            ticket.symbol,
            ticket.price,
            ticket.order_type.value,
            ticket.product.value,
        )

        try:
            # Map params for Kite Connect API
            order_params = {
                "variety": "regular",
                "exchange": ticket.exchange.value,
                "tradingsymbol": ticket.symbol,
                "transaction_type": ticket.direction.value,
                "quantity": ticket.quantity,
                "product": ticket.product.value,
                "order_type": ticket.order_type.value,
                "price": ticket.price if ticket.order_type == OrderType.LIMIT else 0.0,
                "trigger_price": (
                    ticket.trigger_price
                    if ticket.order_type in (OrderType.SL, OrderType.SL_M)
                    else 0.0
                ),
                "validity": ticket.validity,
            }

            # Call broker API
            if hasattr(self.kite_client, "place_order"):
                broker_order_id = self.kite_client.place_order(**order_params)
            elif hasattr(self.kite_client, "kite") and hasattr(self.kite_client.kite, "place_order"):
                broker_order_id = self.kite_client.kite.place_order(**order_params)
            else:
                raise RuntimeError("Kite client does not implement place_order method.")

            if isinstance(broker_order_id, dict):
                broker_order_id = broker_order_id.get("order_id", "")
            ticket.broker_order_id = str(broker_order_id)
            ticket.status = OrderStatus.SUBMITTED
            ticket.submitted_at = datetime.now()

            logger.info(
                "Live order SUBMITTED successfully. Ticket [{}] -> Zerodha Broker ID: [{}]",
                ticket.id,
                ticket.broker_order_id,
            )
            return ticket

        except Exception as e:
            logger.error("Live order submission failed for ticket [{}]: {}", ticket.id, str(e))
            ticket.status = OrderStatus.REJECTED
            ticket.rejection_reason = f"Broker error: {str(e)}"
            raise

    def get_order_status(self, broker_order_id: str) -> dict[str, Any]:
        """
        Query order status and execution history from Zerodha Kite Connect.

        Args:
            broker_order_id: Zerodha order ID.

        Returns:
            dict: Broker order details.

        Raises:
            RuntimeError: If live execution is disabled.
        """
        self._ensure_live_enabled()

        if self.kite_client is None:
            raise RuntimeError("Broker client is not configured.")

        logger.info("Fetching order status from broker for ID [{}]", broker_order_id)

        try:
            if hasattr(self.kite_client, "order_history"):
                history = self.kite_client.order_history(broker_order_id)
                return {"order_id": broker_order_id, "history": history}
            elif hasattr(self.kite_client, "kite") and hasattr(self.kite_client.kite, "order_history"):
                history = self.kite_client.kite.order_history(order_id=broker_order_id)
                return {"order_id": broker_order_id, "history": history}
            else:
                return {"order_id": broker_order_id, "status": "UNKNOWN"}
        except Exception as e:
            logger.error("Failed to query broker order [{}]: {}", broker_order_id, str(e))
            raise

    def cancel_order(self, broker_order_id: str, variety: str = "regular") -> bool:
        """
        Cancel an open order on Zerodha Kite Connect.

        Args:
            broker_order_id: Zerodha order ID.
            variety: Order variety (default 'regular').

        Returns:
            bool: True if cancellation request was accepted.

        Raises:
            RuntimeError: If live execution is disabled.
        """
        self._ensure_live_enabled()

        if self.kite_client is None:
            raise RuntimeError("Broker client is not configured.")

        logger.info("Requesting live order cancellation for [{}]", broker_order_id)

        try:
            if hasattr(self.kite_client, "cancel_order"):
                self.kite_client.cancel_order(variety=variety, order_id=broker_order_id)
            elif hasattr(self.kite_client, "kite") and hasattr(self.kite_client.kite, "cancel_order"):
                self.kite_client.kite.cancel_order(variety=variety, order_id=broker_order_id)
            logger.info("Live order [{}] cancellation request submitted.", broker_order_id)
            return True
        except Exception as e:
            logger.error("Failed to cancel live order [{}]: {}", broker_order_id, str(e))
            raise
