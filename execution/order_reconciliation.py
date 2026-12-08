"""
Position and Order Reconciliation Engine.

Compares internal position records against external broker statements
to identify discrepancies, ghost orders, or out-of-sync quantities.
In paper trading mode, positions are automatically reconciled.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any
from loguru import logger
from pydantic import BaseModel, Field

from config.settings import Settings, get_settings
from core.models import Position, TradeDirection


class ReconciliationResult(BaseModel):
    """Structured audit report produced by position reconciliation."""

    matched: list[dict[str, Any]] = Field(default_factory=list)
    unmatched_internal: list[Position] = Field(default_factory=list)
    unmatched_broker: list[dict[str, Any]] = Field(default_factory=list)
    discrepancies: list[dict[str, Any]] = Field(default_factory=list)
    is_reconciled: bool = True
    reconciled_at: datetime = Field(default_factory=datetime.now)
    mode: str = "PAPER"


class OrderReconciler:
    """
    Reconciles internal position states against broker account data.

    Detects:
        - Internal positions missing on broker
        - Broker positions not registered internally
        - Quantity and direction discrepancies between internal and broker records
    """

    def __init__(self, settings: Settings | None = None) -> None:
        """
        Initialize the OrderReconciler.

        Args:
            settings: Optional system Settings. Defaults to get_settings().
        """
        self.settings: Settings = settings or get_settings()

    def reconcile(
        self,
        internal_positions: list[Position],
        broker_positions: list[dict[str, Any]] | None = None,
    ) -> ReconciliationResult:
        """
        Reconcile internal positions against live broker positions.

        In paper trading mode, internal positions are self-authoritative and
        always report as reconciled.

        Args:
            internal_positions: Open positions recorded in the local system.
            broker_positions: Raw positions list returned by the broker API.

        Returns:
            ReconciliationResult: Audit outcome with matched, unmatched, and discrepancies.
        """
        # Paper trading mode check
        if self.settings.is_paper_mode and broker_positions is None:
            logger.info(
                "OrderReconciler: Running in PAPER TRADING mode. "
                "{} internal positions verified and self-reconciled.",
                len(internal_positions),
            )
            return ReconciliationResult(
                matched=[p.model_dump() for p in internal_positions],
                unmatched_internal=[],
                unmatched_broker=[],
                discrepancies=[],
                is_reconciled=True,
                reconciled_at=datetime.now(),
                mode="PAPER",
            )

        # Live reconciliation against broker_positions
        broker_list = broker_positions or []
        matched: list[dict[str, Any]] = []
        unmatched_internal: list[Position] = []
        unmatched_broker: list[dict[str, Any]] = []
        discrepancies: list[dict[str, Any]] = []

        # Index broker positions by uppercase symbol
        broker_map: dict[str, dict[str, Any]] = {}
        for bp in broker_list:
            sym = (bp.get("tradingsymbol") or bp.get("symbol") or "").strip().upper()
            if sym:
                broker_map[sym] = bp

        matched_broker_symbols: set[str] = set()

        for internal_pos in internal_positions:
            sym = internal_pos.symbol.strip().upper()
            bp = broker_map.get(sym)

            if bp is None:
                logger.error(
                    "Reconciliation failure: Internal position [{}] {} has no corresponding broker position!",
                    internal_pos.id,
                    internal_pos.symbol,
                )
                unmatched_internal.append(internal_pos)
                continue

            matched_broker_symbols.add(sym)

            # Broker net quantity
            raw_broker_qty = bp.get("quantity", bp.get("net_quantity", 0))
            broker_qty = abs(raw_broker_qty)
            internal_qty = abs(internal_pos.quantity)

            # Direction inference from broker
            broker_dir = (
                TradeDirection.BUY.value if raw_broker_qty >= 0 else TradeDirection.SELL.value
            )

            # Check quantity match
            if internal_qty != broker_qty:
                disc = {
                    "symbol": internal_pos.symbol,
                    "issue": "QUANTITY_MISMATCH",
                    "internal_quantity": internal_qty,
                    "broker_quantity": broker_qty,
                    "internal_direction": internal_pos.direction.value,
                    "broker_direction": broker_dir,
                }
                logger.warning("Reconciliation discrepancy for {}: {}", internal_pos.symbol, disc)
                discrepancies.append(disc)
            elif internal_pos.direction.value != broker_dir:
                disc = {
                    "symbol": internal_pos.symbol,
                    "issue": "DIRECTION_MISMATCH",
                    "internal_direction": internal_pos.direction.value,
                    "broker_direction": broker_dir,
                    "quantity": internal_qty,
                }
                logger.warning("Reconciliation discrepancy for {}: {}", internal_pos.symbol, disc)
                discrepancies.append(disc)
            else:
                matched.append(
                    {
                        "symbol": internal_pos.symbol,
                        "quantity": internal_qty,
                        "internal_entry_price": internal_pos.entry_price,
                        "broker_avg_price": bp.get("average_price", bp.get("buy_price", 0.0)),
                    }
                )

        # Check for unrecorded positions residing at the broker
        for sym, bp in broker_map.items():
            if sym not in matched_broker_symbols:
                qty = bp.get("quantity", bp.get("net_quantity", 0))
                if qty != 0:
                    logger.error(
                        "Reconciliation failure: Broker position {} (qty: {}) not found in internal records!",
                        sym,
                        qty,
                    )
                    unmatched_broker.append(bp)

        is_reconciled = (
            len(unmatched_internal) == 0
            and len(unmatched_broker) == 0
            and len(discrepancies) == 0
        )

        mode_str = "LIVE" if self.settings.live_execution_enabled else "HYBRID"
        if is_reconciled:
            logger.info("Reconciliation SUCCESSFUL ({}) for {} positions.", mode_str, len(matched))
        else:
            logger.warning(
                "Reconciliation COMPLETED WITH WARNINGS ({}): {} matched, {} unmatched internal, "
                "{} unmatched broker, {} discrepancies",
                mode_str,
                len(matched),
                len(unmatched_internal),
                len(unmatched_broker),
                len(discrepancies),
            )

        return ReconciliationResult(
            matched=matched,
            unmatched_internal=unmatched_internal,
            unmatched_broker=unmatched_broker,
            discrepancies=discrepancies,
            is_reconciled=is_reconciled,
            reconciled_at=datetime.now(),
            mode=mode_str,
        )
