"""
Data access layer repository for the AI Trading Intelligence System.

Provides type-safe CRUD operations, Pydantic-to-SQLAlchemy model conversions,
and business querying logic using SQLAlchemy 2.0.
"""
from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import date, datetime, time, timedelta
from typing import Any, Generator, Sequence

from loguru import logger
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from core.models import (
    ApprovalRecord as CoreApprovalRecord,
    ApprovalStatus,
    Exchange,
    IronCondorSetup,
    OptionsLeg,
    OrderStatus,
    OrderTicket,
    OrderType,
    Position,
    Product,
    StrategySource,
    TradeDirection,
    TradeJournalEntry,
    TradeProposal,
    generate_id,
)
from database.database import get_session
from database.models import (
    ApprovalRecord as DBApprovalRecord,
    DailyPnLRecord,
    OrderRecord,
    PositionRecord,
    RiskEventRecord,
    TradeProposalRecord,
)


class TradingRepository:
    """
    Data access repository for all trading system database entities.

    Supports dependency-injected sessions or automatic session management
    via the get_session() context manager.
    """

    def __init__(self, session: Session | None = None) -> None:
        """
        Initialize the repository.

        Args:
            session: Optional existing SQLAlchemy session. If None,
                     sessions are created on-demand per operation.
        """
        self._session = session

    @contextmanager
    def _session_scope(self) -> Generator[Session, None, None]:
        """Context manager yielding the active or a newly opened session."""
        if self._session is not None:
            yield self._session
        else:
            with get_session() as session:
                yield session

    # ═══════════════════════════════════════════════════════════
    # Model Conversion Helpers
    # ═══════════════════════════════════════════════════════════

    @staticmethod
    def proposal_to_record(proposal: TradeProposal) -> TradeProposalRecord:
        """Convert a TradeProposal Pydantic model to a TradeProposalRecord ORM instance."""
        options_legs_json = None
        if proposal.options_legs:
            options_legs_json = json.dumps(
                [leg.model_dump(mode="json") for leg in proposal.options_legs]
            )

        iron_condor_json = None
        if proposal.iron_condor:
            iron_condor_json = json.dumps(
                proposal.iron_condor.model_dump(mode="json")
            )

        invalidation_json = json.dumps(proposal.invalidation_conditions)
        metadata_json = json.dumps(proposal.metadata)

        return TradeProposalRecord(
            id=proposal.id,
            symbol=proposal.symbol,
            exchange=proposal.exchange.value if isinstance(proposal.exchange, Exchange) else str(proposal.exchange),
            direction=proposal.direction.value if isinstance(proposal.direction, TradeDirection) else str(proposal.direction),
            entry_price=proposal.entry_price,
            stop_loss=proposal.stop_loss,
            target_price=proposal.target_price,
            quantity=proposal.quantity,
            risk_amount=proposal.risk_amount,
            risk_reward_ratio=proposal.risk_reward_ratio,
            confidence=proposal.confidence,
            reasoning=proposal.reasoning,
            strategy_source=proposal.strategy_source.value if isinstance(proposal.strategy_source, StrategySource) else str(proposal.strategy_source),
            status="PENDING",
            holding_period_days=proposal.holding_period_days,
            proposed_at=proposal.proposed_at,
            expires_at=proposal.expires_at,
            invalidation_conditions_json=invalidation_json,
            options_legs_json=options_legs_json,
            iron_condor_json=iron_condor_json,
            metadata_json=metadata_json,
        )

    @staticmethod
    def record_to_proposal(record: TradeProposalRecord) -> TradeProposal:
        """Convert a TradeProposalRecord ORM instance to a TradeProposal Pydantic model."""
        invalidation_conditions: list[str] = []
        if record.invalidation_conditions_json:
            try:
                invalidation_conditions = json.loads(record.invalidation_conditions_json)
            except Exception:
                invalidation_conditions = []

        options_legs: list[OptionsLeg] | None = None
        if record.options_legs_json:
            try:
                raw_legs = json.loads(record.options_legs_json)
                options_legs = [OptionsLeg(**leg) for leg in raw_legs]
            except Exception:
                options_legs = None

        iron_condor: IronCondorSetup | None = None
        if record.iron_condor_json:
            try:
                raw_condor = json.loads(record.iron_condor_json)
                iron_condor = IronCondorSetup(**raw_condor)
            except Exception:
                iron_condor = None

        metadata: dict[str, Any] = {}
        if record.metadata_json:
            try:
                metadata = json.loads(record.metadata_json)
            except Exception:
                metadata = {}

        return TradeProposal(
            id=record.id,
            symbol=record.symbol,
            exchange=Exchange(record.exchange) if record.exchange in Exchange._value2member_map_ else Exchange.NSE,
            direction=TradeDirection(record.direction) if record.direction in TradeDirection._value2member_map_ else TradeDirection.BUY,
            entry_price=record.entry_price,
            stop_loss=record.stop_loss,
            target_price=record.target_price,
            quantity=record.quantity,
            risk_amount=record.risk_amount,
            risk_reward_ratio=record.risk_reward_ratio,
            confidence=record.confidence,
            reasoning=record.reasoning,
            invalidation_conditions=invalidation_conditions,
            strategy_source=StrategySource(record.strategy_source) if record.strategy_source in StrategySource._value2member_map_ else StrategySource.EQUITY_SWING,
            holding_period_days=record.holding_period_days,
            proposed_at=record.proposed_at,
            expires_at=record.expires_at,
            options_legs=options_legs,
            iron_condor=iron_condor,
            metadata=metadata,
        )

    @staticmethod
    def position_to_record(position: Position) -> PositionRecord:
        """Convert a Position Pydantic model to a PositionRecord ORM instance."""
        option_legs_json = None
        if position.option_legs:
            option_legs_json = json.dumps(
                [leg.model_dump(mode="json") for leg in position.option_legs]
            )

        return PositionRecord(
            id=position.id,
            symbol=position.symbol,
            exchange=position.exchange.value if isinstance(position.exchange, Exchange) else str(position.exchange),
            direction=position.direction.value if isinstance(position.direction, TradeDirection) else str(position.direction),
            quantity=position.quantity,
            entry_price=position.entry_price,
            current_price=position.current_price,
            stop_loss=position.stop_loss,
            target_price=position.target_price,
            strategy_source=position.strategy_source.value if isinstance(position.strategy_source, StrategySource) else str(position.strategy_source),
            opened_at=position.opened_at,
            closed_at=None,
            pnl=position.unrealized_pnl,
            order_id=position.order_id,
            proposal_id=position.proposal_id,
            option_legs_json=option_legs_json,
        )

    @staticmethod
    def record_to_position(record: PositionRecord) -> Position:
        """Convert a PositionRecord ORM instance to a Position Pydantic model."""
        option_legs: list[OptionsLeg] | None = None
        if record.option_legs_json:
            try:
                raw_legs = json.loads(record.option_legs_json)
                option_legs = [OptionsLeg(**leg) for leg in raw_legs]
            except Exception:
                option_legs = None

        return Position(
            id=record.id,
            symbol=record.symbol,
            exchange=Exchange(record.exchange) if record.exchange in Exchange._value2member_map_ else Exchange.NSE,
            direction=TradeDirection(record.direction) if record.direction in TradeDirection._value2member_map_ else TradeDirection.BUY,
            quantity=record.quantity,
            entry_price=record.entry_price,
            current_price=record.current_price,
            stop_loss=record.stop_loss,
            target_price=record.target_price,
            strategy_source=StrategySource(record.strategy_source) if record.strategy_source in StrategySource._value2member_map_ else StrategySource.EQUITY_SWING,
            opened_at=record.opened_at,
            order_id=record.order_id,
            proposal_id=record.proposal_id,
            option_legs=option_legs,
        )

    @staticmethod
    def order_to_record(order: OrderTicket) -> OrderRecord:
        """Convert an OrderTicket Pydantic model to an OrderRecord ORM instance."""
        option_legs_json = None
        if order.option_legs:
            option_legs_json = json.dumps(
                [leg.model_dump(mode="json") for leg in order.option_legs]
            )

        return OrderRecord(
            id=order.id,
            proposal_id=order.proposal_id,
            approval_id=order.approval_id,
            symbol=order.symbol,
            exchange=order.exchange.value if isinstance(order.exchange, Exchange) else str(order.exchange),
            direction=order.direction.value if isinstance(order.direction, TradeDirection) else str(order.direction),
            order_type=order.order_type.value if isinstance(order.order_type, OrderType) else str(order.order_type),
            quantity=order.quantity,
            price=order.price,
            trigger_price=order.trigger_price,
            product=order.product.value if isinstance(order.product, Product) else str(order.product),
            status=order.status.value if isinstance(order.status, OrderStatus) else str(order.status),
            broker_order_id=order.broker_order_id,
            filled_quantity=order.filled_quantity,
            avg_fill_price=order.average_fill_price,
            created_at=order.created_at,
            filled_at=order.filled_at,
            rejection_reason=order.rejection_reason,
            option_legs_json=option_legs_json,
        )

    # ═══════════════════════════════════════════════════════════
    # Trade Proposals
    # ═══════════════════════════════════════════════════════════

    def save_proposal(self, proposal: TradeProposal | TradeProposalRecord) -> TradeProposalRecord:
        """
        Save or update a trade proposal record.

        Args:
            proposal: TradeProposal Pydantic model or TradeProposalRecord.

        Returns:
            TradeProposalRecord: The persisted ORM record.
        """
        record = proposal if isinstance(proposal, TradeProposalRecord) else self.proposal_to_record(proposal)

        with self._session_scope() as session:
            merged = session.merge(record)
            session.flush()
            logger.info(f"Saved TradeProposal: id={merged.id}, symbol={merged.symbol}, direction={merged.direction}")
            return merged

    def get_pending_proposals(self) -> list[TradeProposal]:
        """
        Retrieve all currently active, non-expired pending trade proposals.

        Automatically updates proposals that have expired past their expires_at date.

        Returns:
            list[TradeProposal]: List of active pending proposals.
        """
        now = datetime.now()
        with self._session_scope() as session:
            stmt = select(TradeProposalRecord).where(
                TradeProposalRecord.status == "PENDING"
            ).order_by(desc(TradeProposalRecord.proposed_at))
            records = session.scalars(stmt).all()

            active_proposals: list[TradeProposal] = []
            for rec in records:
                if rec.expires_at < now:
                    rec.status = "EXPIRED"
                    logger.debug(f"Marked proposal {rec.id} ({rec.symbol}) as EXPIRED")
                else:
                    active_proposals.append(self.record_to_proposal(rec))

            session.flush()
            return active_proposals

    def get_proposal_by_id(self, proposal_id: str) -> TradeProposalRecord | None:
        """
        Retrieve a trade proposal record by its unique ID.

        Args:
            proposal_id: Proposal identifier.

        Returns:
            TradeProposalRecord | None: The record if found, else None.
        """
        with self._session_scope() as session:
            return session.get(TradeProposalRecord, proposal_id)

    def update_proposal_status(
        self, proposal_id: str, status: str | ApprovalStatus
    ) -> TradeProposalRecord | None:
        """
        Update the lifecycle status of a trade proposal.

        Args:
            proposal_id: Unique proposal ID.
            status: New status (e.g., PENDING, APPROVED, REJECTED, EXPIRED).

        Returns:
            TradeProposalRecord | None: The updated record if found, else None.
        """
        status_str = status.value if isinstance(status, ApprovalStatus) else str(status).upper()

        with self._session_scope() as session:
            record = session.get(TradeProposalRecord, proposal_id)
            if record is None:
                logger.warning(f"TradeProposal with ID {proposal_id} not found for status update")
                return None

            record.status = status_str
            session.flush()
            logger.info(f"Updated TradeProposal {proposal_id} status to {status_str}")
            return record

    # ═══════════════════════════════════════════════════════════
    # Approvals
    # ═══════════════════════════════════════════════════════════

    def save_approval(
        self, approval: CoreApprovalRecord | DBApprovalRecord
    ) -> DBApprovalRecord:
        """
        Save a trade approval or rejection decision and sync proposal status.

        Args:
            approval: Pydantic or ORM approval record.

        Returns:
            DBApprovalRecord: Persisted approval record.
        """
        if isinstance(approval, DBApprovalRecord):
            db_record = approval
        else:
            db_record = DBApprovalRecord(
                id=approval.id,
                proposal_id=approval.proposal_id,
                status=approval.status.value if isinstance(approval.status, ApprovalStatus) else str(approval.status),
                approved_by=approval.approved_by,
                decided_at=approval.decided_at or datetime.now(),
                expires_at=approval.expires_at,
                bound_symbol=approval.bound_symbol,
                bound_quantity=approval.bound_quantity,
                bound_entry_price=approval.bound_entry_price,
                bound_direction=approval.bound_direction.value if approval.bound_direction else None,
                notes=approval.notes,
            )

        with self._session_scope() as session:
            merged = session.merge(db_record)

            # Synchronize status on corresponding TradeProposalRecord
            prop = session.get(TradeProposalRecord, merged.proposal_id)
            if prop:
                prop.status = merged.status
                logger.info(f"Synchronized TradeProposal {prop.id} status to {merged.status}")

            session.flush()
            logger.info(f"Saved ApprovalRecord: id={merged.id}, proposal_id={merged.proposal_id}, status={merged.status}")
            return merged

    # ═══════════════════════════════════════════════════════════
    # Orders
    # ═══════════════════════════════════════════════════════════

    def save_order(self, order: OrderTicket | OrderRecord) -> OrderRecord:
        """
        Save or update an order execution record.

        Args:
            order: OrderTicket Pydantic model or OrderRecord.

        Returns:
            OrderRecord: The persisted ORM record.
        """
        record = order if isinstance(order, OrderRecord) else self.order_to_record(order)

        with self._session_scope() as session:
            merged = session.merge(record)
            session.flush()
            logger.info(f"Saved OrderRecord: id={merged.id}, symbol={merged.symbol}, status={merged.status}")
            return merged

    def get_orders_by_date(self, target_date: datetime | date | str) -> list[OrderRecord]:
        """
        Retrieve all orders executed or placed on a specific calendar date.

        Args:
            target_date: Date as date, datetime, or ISO format string (YYYY-MM-DD).

        Returns:
            list[OrderRecord]: Orders matching the given date.
        """
        if isinstance(target_date, str):
            parsed_date = date.fromisoformat(target_date[:10])
        elif isinstance(target_date, datetime):
            parsed_date = target_date.date()
        else:
            parsed_date = target_date

        start_dt = datetime.combine(parsed_date, time.min)
        end_dt = datetime.combine(parsed_date, time.max)

        with self._session_scope() as session:
            stmt = select(OrderRecord).where(
                OrderRecord.created_at >= start_dt,
                OrderRecord.created_at <= end_dt,
            ).order_by(OrderRecord.created_at.asc())
            return list(session.scalars(stmt).all())

    # ═══════════════════════════════════════════════════════════
    # Positions
    # ═══════════════════════════════════════════════════════════

    def save_position(self, position: Position | PositionRecord) -> PositionRecord:
        """
        Save or update a trading position.

        Args:
            position: Position Pydantic model or PositionRecord.

        Returns:
            PositionRecord: Persisted position record.
        """
        record = position if isinstance(position, PositionRecord) else self.position_to_record(position)

        with self._session_scope() as session:
            merged = session.merge(record)
            session.flush()
            logger.info(f"Saved PositionRecord: id={merged.id}, symbol={merged.symbol}, qty={merged.quantity}")
            return merged

    def get_open_positions(self) -> list[Position]:
        """
        Retrieve all currently active open positions (closed_at is None and quantity > 0).

        Returns:
            list[Position]: Active open positions.
        """
        with self._session_scope() as session:
            stmt = select(PositionRecord).where(
                PositionRecord.closed_at.is_(None),
                PositionRecord.quantity > 0,
            ).order_by(PositionRecord.opened_at.asc())
            records = session.scalars(stmt).all()
            return [self.record_to_position(r) for r in records]

    def close_position(
        self, position_id: str, exit_price: float, pnl: float
    ) -> PositionRecord | None:
        """
        Mark an open position as closed and record realized P&L.

        Args:
            position_id: Position unique ID.
            exit_price: Final exit execution price.
            pnl: Realized profit or loss in INR.

        Returns:
            PositionRecord | None: The closed record if found, else None.
        """
        with self._session_scope() as session:
            record = session.get(PositionRecord, position_id)
            if record is None:
                logger.warning(f"Position with ID {position_id} not found to close")
                return None

            record.closed_at = datetime.now()
            record.current_price = exit_price
            record.pnl = pnl
            session.flush()
            logger.info(f"Closed Position {position_id} ({record.symbol}) at {exit_price}, PnL: ₹{pnl:,.2f}")
            return record

    # ═══════════════════════════════════════════════════════════
    # Daily P&L
    # ═══════════════════════════════════════════════════════════

    def save_daily_pnl(self, record_data: DailyPnLRecord | dict[str, Any]) -> DailyPnLRecord:
        """
        Record or update daily portfolio P&L figures for a specific date.

        Args:
            record_data: DailyPnLRecord instance or dict of field values.

        Returns:
            DailyPnLRecord: The persisted daily P&L record.
        """
        if isinstance(record_data, DailyPnLRecord):
            target_date = record_data.date
            realized = record_data.realized_pnl
            unrealized = record_data.unrealized_pnl
            total = record_data.total_pnl
            equity = record_data.equity_pnl
            options = record_data.options_pnl
            rec_id = record_data.id
        else:
            raw_date = record_data.get("date", date.today())
            if isinstance(raw_date, str):
                target_date = date.fromisoformat(raw_date[:10])
            elif isinstance(raw_date, datetime):
                target_date = raw_date.date()
            else:
                target_date = raw_date

            realized = float(record_data.get("realized_pnl", 0.0))
            unrealized = float(record_data.get("unrealized_pnl", 0.0))
            total = float(record_data.get("total_pnl", realized + unrealized))
            equity = float(record_data.get("equity_pnl", 0.0))
            options = float(record_data.get("options_pnl", 0.0))
            rec_id = record_data.get("id", generate_id())

        with self._session_scope() as session:
            stmt = select(DailyPnLRecord).where(DailyPnLRecord.date == target_date)
            existing = session.scalars(stmt).first()

            if existing:
                existing.realized_pnl = realized
                existing.unrealized_pnl = unrealized
                existing.total_pnl = total
                existing.equity_pnl = equity
                existing.options_pnl = options
                session.flush()
                logger.debug(f"Updated DailyPnLRecord for {target_date}: total=₹{total:,.2f}")
                return existing

            new_record = DailyPnLRecord(
                id=rec_id,
                date=target_date,
                realized_pnl=realized,
                unrealized_pnl=unrealized,
                total_pnl=total,
                equity_pnl=equity,
                options_pnl=options,
            )
            session.add(new_record)
            session.flush()
            logger.info(f"Created DailyPnLRecord for {target_date}: total=₹{total:,.2f}")
            return new_record

    def get_pnl_history(self, days: int = 30) -> list[DailyPnLRecord]:
        """
        Retrieve daily P&L snapshots for the specified trailing number of days.

        Args:
            days: Lookback window in calendar days. Defaults to 30.

        Returns:
            list[DailyPnLRecord]: Daily records ordered chronologically descending.
        """
        cutoff_date = date.today() - timedelta(days=days)

        with self._session_scope() as session:
            stmt = select(DailyPnLRecord).where(
                DailyPnLRecord.date >= cutoff_date
            ).order_by(desc(DailyPnLRecord.date))
            return list(session.scalars(stmt).all())

    # ═══════════════════════════════════════════════════════════
    # Risk Events
    # ═══════════════════════════════════════════════════════════

    def save_risk_event(
        self, event_type: str, description: str, details: str = ""
    ) -> RiskEventRecord:
        """
        Log an auditable risk event, limit alert, or circuit breaker activation.

        Args:
            event_type: Category of the event (e.g. LIMIT_BREACH, DRAWDOWN_WARNING).
            description: Concise summary of what occurred.
            details: Optional in-depth diagnostic or context string.

        Returns:
            RiskEventRecord: Persisted risk event record.
        """
        record = RiskEventRecord(
            id=generate_id(),
            event_type=event_type,
            description=description,
            details=details,
            created_at=datetime.now(),
        )

        with self._session_scope() as session:
            session.add(record)
            session.flush()
            logger.warning(f"RiskEvent logged: [{event_type}] {description}")
            return record

    def get_recent_risk_events(self, limit: int = 50) -> list[RiskEventRecord]:
        """
        Retrieve the most recent logged risk events.

        Args:
            limit: Maximum count to return.

        Returns:
            list[RiskEventRecord]: Most recent risk events.
        """
        with self._session_scope() as session:
            stmt = select(RiskEventRecord).order_by(
                desc(RiskEventRecord.created_at)
            ).limit(limit)
            return list(session.scalars(stmt).all())

    # ═══════════════════════════════════════════════════════════
    # Trade Journal
    # ═══════════════════════════════════════════════════════════

    def get_trade_journal(self, days: int = 30) -> list[TradeJournalEntry]:
        """
        Compile full trade lifecycle journal entries for the last N days.

        Args:
            days: Lookback window in calendar days. Defaults to 30.

        Returns:
            list[TradeJournalEntry]: Trade journal entries.
        """
        cutoff = datetime.now() - timedelta(days=days)

        with self._session_scope() as session:
            stmt = select(PositionRecord).where(
                PositionRecord.opened_at >= cutoff
            ).order_by(desc(PositionRecord.opened_at))
            positions = session.scalars(stmt).all()

            journal_entries: list[TradeJournalEntry] = []
            for pos in positions:
                direction_enum = (
                    TradeDirection(pos.direction)
                    if pos.direction in TradeDirection._value2member_map_
                    else TradeDirection.BUY
                )
                strategy_enum = (
                    StrategySource(pos.strategy_source)
                    if pos.strategy_source in StrategySource._value2member_map_
                    else StrategySource.EQUITY_SWING
                )

                planned_risk = abs(pos.entry_price - pos.stop_loss) * pos.quantity if pos.stop_loss else 0.0
                planned_target = pos.target_price

                # Determine exit / holding attributes
                is_closed = pos.closed_at is not None
                exit_price = pos.current_price if is_closed else None
                actual_pnl = pos.pnl if is_closed else (
                    (pos.current_price - pos.entry_price) * pos.quantity
                    if direction_enum == TradeDirection.BUY
                    else (pos.entry_price - pos.current_price) * pos.quantity
                )

                cost_basis = pos.entry_price * pos.quantity
                actual_pnl_pct = (actual_pnl / cost_basis * 100.0) if cost_basis > 0 else 0.0

                holding_days: int | None = None
                if is_closed and pos.closed_at:
                    holding_days = max(0, (pos.closed_at - pos.opened_at).days)
                elif not is_closed:
                    holding_days = max(0, (datetime.now() - pos.opened_at).days)

                exit_reason = ""
                if is_closed:
                    if pos.stop_loss and (
                        (direction_enum == TradeDirection.BUY and pos.current_price <= pos.stop_loss)
                        or (direction_enum == TradeDirection.SELL and pos.current_price >= pos.stop_loss)
                    ):
                        exit_reason = "Stop Loss breached"
                    elif pos.target_price and (
                        (direction_enum == TradeDirection.BUY and pos.current_price >= pos.target_price)
                        or (direction_enum == TradeDirection.SELL and pos.current_price <= pos.target_price)
                    ):
                        exit_reason = "Target reached"
                    else:
                        exit_reason = "Manual / System exit"

                journal_entries.append(
                    TradeJournalEntry(
                        id=pos.id,
                        proposal_id=pos.proposal_id or pos.id,
                        symbol=pos.symbol,
                        direction=direction_enum,
                        strategy_source=strategy_enum,
                        entry_price=pos.entry_price,
                        exit_price=exit_price,
                        quantity=pos.quantity,
                        planned_risk=planned_risk,
                        planned_target=planned_target,
                        actual_pnl=actual_pnl,
                        actual_pnl_pct=actual_pnl_pct,
                        holding_days=holding_days,
                        exit_reason=exit_reason,
                        lessons="",
                        opened_at=pos.opened_at,
                        closed_at=pos.closed_at,
                    )
                )

            return journal_entries
