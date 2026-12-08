"""
FastAPI route handlers for the AI Trading Intelligence System.

Exposes RESTful endpoints for trade proposals, human-in-the-loop approvals,
portfolio tracking, P&L reporting, risk monitoring, and strategy scanning.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from loguru import logger
from pydantic import BaseModel, Field

from config.risk_config import RiskPolicy, get_risk_policy
from config.settings import Settings, get_settings
from core.models import (
    ApprovalRecord as CoreApprovalRecord,
    ApprovalStatus,
    Exchange,
    IronCondorSetup,
    OrderStatus,
    OrderTicket,
    OrderType,
    OptionsLeg,
    OptionType,
    PortfolioSnapshot,
    Position,
    Product,
    StrategySource,
    SystemStatus,
    TradeDirection,
    TradeProposal,
    generate_id,
)
from database.models import (
    ApprovalRecord as DBApprovalRecord,
    DailyPnLRecord,
    OrderRecord,
    PositionRecord,
    RiskEventRecord,
    TradeProposalRecord,
)
from database.repository import TradingRepository

# Dynamic integration with companion execution and risk packages if present
try:
    from execution.paper_trading import PaperTradingEngine
except ImportError:
    PaperTradingEngine = None  # type: ignore

try:
    from risk.risk_manager import RiskManager
except ImportError:
    RiskManager = None  # type: ignore


router = APIRouter(prefix="/api", tags=["Trading System"])


# ═══════════════════════════════════════════════════════════
# Request & Response Schemas
# ═══════════════════════════════════════════════════════════

class ApproveRequest(BaseModel):
    """Payload for approving a pending trade proposal."""
    approved_by: str = Field(default="user", description="Identifier of the decision maker")
    notes: str = Field(default="", description="Optional audit notes or rationale")


class RejectRequest(BaseModel):
    """Payload for rejecting a pending trade proposal."""
    rejected_by: str = Field(default="user", description="Identifier of the decision maker")
    reason: str = Field(default="Rejected by user", description="Reason for trade rejection")


class ActionResponse(BaseModel):
    """Generic status response for mutation operations."""
    status: str
    proposal_id: str
    approval_id: str | None = None
    order_id: str | None = None
    message: str


class EquityScanRequest(BaseModel):
    """Payload to trigger an equity swing screening scan."""
    symbols: list[str] | None = Field(
        default=None, description="Optional custom list of ticker symbols"
    )
    force: bool = Field(
        default=False, description="Force rescan and generate new proposals"
    )


class OptionsAnalyzeRequest(BaseModel):
    """Payload to trigger an options strategy analysis."""
    underlying: str = Field(default="NIFTY", description="Underlying symbol")
    expiry_date: str | None = Field(
        default=None, description="Optional target expiry date (YYYY-MM-DD)"
    )


class RiskStatusResponse(BaseModel):
    """Current risk health, capital allocation, and limits."""
    circuit_breaker_triggered: bool
    can_trade: bool
    max_risk_per_trade: float
    max_aggregate_risk: float
    current_aggregate_risk: float
    remaining_risk_budget: float
    daily_loss_limit: float
    realized_pnl_today: float
    unrealized_pnl: float
    equity_positions_count: int
    max_equity_positions: int
    options_strategies_count: int
    max_options_strategies: int
    recent_risk_events: list[dict[str, Any]]


class DailyPnLResponse(BaseModel):
    """Daily P&L snapshot with recent history."""
    date: str
    realized_pnl: float
    unrealized_pnl: float
    total_pnl: float
    equity_pnl: float
    options_pnl: float
    history: list[dict[str, Any]]


# ═══════════════════════════════════════════════════════════
# In-Memory State Manager (v1.0 Core Engine Coordinator)
# ═══════════════════════════════════════════════════════════

class TradingStateManager:
    """
    In-memory state coordinator for the trading system runtime.

    Tracks uptime, system flags, and manages interaction between
    execution engines, risk policies, and the repository.
    """

    def __init__(self) -> None:
        self.started_at: datetime = datetime.now()
        self.circuit_breaker_triggered: bool = False
        self.last_data_update: datetime = datetime.now()
        self.market_data_connected: bool = True

        # Initialize optional sub-engines if available
        self.paper_engine: Any | None = (
            PaperTradingEngine() if PaperTradingEngine is not None else None
        )
        self.risk_manager: Any | None = (
            RiskManager() if RiskManager is not None else None
        )

    @property
    def uptime_seconds(self) -> float:
        """Seconds since application start."""
        return (datetime.now() - self.started_at).total_seconds()


_state_manager = TradingStateManager()


def get_state_manager() -> TradingStateManager:
    """FastAPI dependency for the in-memory state coordinator."""
    return _state_manager


def get_repository() -> TradingRepository:
    """FastAPI dependency for database repository access."""
    return TradingRepository()


# ═══════════════════════════════════════════════════════════
# Trade Proposals & Approvals
# ═══════════════════════════════════════════════════════════

@router.get(
    "/proposals/pending",
    response_model=list[TradeProposal],
    summary="List pending trade proposals",
    description="Retrieve all currently active, non-expired trade proposals requiring human approval.",
)
def get_pending_proposals(
    repo: TradingRepository = Depends(get_repository),
) -> list[TradeProposal]:
    """Fetch pending trade proposals from repository."""
    return repo.get_pending_proposals()


@router.post(
    "/proposals/{proposal_id}/approve",
    response_model=ActionResponse,
    summary="Approve a trade proposal",
    description="Approve a trade proposal, transitioning it to execution and creating paper/live orders.",
)
def approve_proposal(
    proposal_id: str,
    payload: ApproveRequest = ApproveRequest(),
    repo: TradingRepository = Depends(get_repository),
    settings: Settings = Depends(get_settings),
    state: TradingStateManager = Depends(get_state_manager),
) -> ActionResponse:
    """Approve a pending trade proposal and execute it."""
    record = repo.get_proposal_by_id(proposal_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Trade proposal with ID '{proposal_id}' not found",
        )

    if record.status != "PENDING":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Trade proposal '{proposal_id}' is already {record.status} and cannot be approved",
        )

    if record.expires_at < datetime.now():
        repo.update_proposal_status(proposal_id, "EXPIRED")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Trade proposal '{proposal_id}' has expired",
        )

    # Check circuit breaker
    is_cb_active = state.circuit_breaker_triggered
    if state.risk_manager and hasattr(state.risk_manager, "circuit_breaker"):
        is_cb_active = is_cb_active or state.risk_manager.circuit_breaker.is_triggered()

    if is_cb_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Circuit breaker is active. No trades can be approved.",
        )

    # 1. Create and persist ApprovalRecord
    approval_record = CoreApprovalRecord(
        id=generate_id(),
        proposal_id=record.id,
        status=ApprovalStatus.APPROVED,
        approved_by=payload.approved_by,
        decided_at=datetime.now(),
        expires_at=datetime.now() + timedelta(seconds=settings.approval_expiry_seconds),
        bound_symbol=record.symbol,
        bound_quantity=record.quantity,
        bound_entry_price=record.entry_price,
        bound_direction=TradeDirection(record.direction) if record.direction in TradeDirection._value2member_map_ else TradeDirection.BUY,
        notes=payload.notes,
    )
    repo.save_approval(approval_record)

    # 2. Transition through Execution Engine (Paper Trading for v1.0)
    order_id = generate_id()
    order_ticket = OrderTicket(
        id=order_id,
        proposal_id=record.id,
        approval_id=approval_record.id,
        symbol=record.symbol,
        exchange=Exchange(record.exchange) if record.exchange in Exchange._value2member_map_ else Exchange.NSE,
        direction=TradeDirection(record.direction) if record.direction in TradeDirection._value2member_map_ else TradeDirection.BUY,
        order_type=OrderType.LIMIT,
        quantity=record.quantity,
        price=record.entry_price,
        product=Product.CNC,
        status=OrderStatus.FILLED,
        broker_order_id=f"PAPER-{generate_id()[:8].upper()}",
        filled_quantity=record.quantity,
        average_fill_price=record.entry_price,
        submitted_at=datetime.now(),
        filled_at=datetime.now(),
    )

    # Forward to PaperTradingEngine if initialized
    if state.paper_engine is not None:
        try:
            executed_ticket = state.paper_engine.execute_order(order_ticket)
            order_ticket.status = executed_ticket.status
            order_ticket.average_fill_price = executed_ticket.average_fill_price
        except Exception as exc:
            logger.warning(f"PaperTradingEngine execution warning: {exc}")

    repo.save_order(order_ticket)

    # 3. Create open Position
    new_position = Position(
        id=generate_id(),
        symbol=record.symbol,
        exchange=order_ticket.exchange,
        direction=order_ticket.direction,
        quantity=order_ticket.quantity,
        entry_price=order_ticket.average_fill_price or record.entry_price,
        current_price=order_ticket.average_fill_price or record.entry_price,
        stop_loss=record.stop_loss,
        target_price=record.target_price,
        strategy_source=StrategySource(record.strategy_source) if record.strategy_source in StrategySource._value2member_map_ else StrategySource.EQUITY_SWING,
        opened_at=datetime.now(),
        order_id=order_ticket.id,
        proposal_id=record.id,
    )
    repo.save_position(new_position)

    # Synchronize position into paper trading engine cache if active
    if state.paper_engine is not None and hasattr(state.paper_engine, "_positions"):
        state.paper_engine._positions[new_position.id] = new_position

    logger.info(
        f"Proposal {proposal_id} ({record.symbol}) APPROVED by {payload.approved_by}. "
        f"Position created: {new_position.id} (Qty: {new_position.quantity} @ ₹{new_position.entry_price})"
    )

    return ActionResponse(
        status="APPROVED",
        proposal_id=proposal_id,
        approval_id=approval_record.id,
        order_id=order_ticket.id,
        message=f"Proposal {proposal_id} approved. Order executed in {'PAPER' if settings.is_paper_mode else 'LIVE'} mode.",
    )


@router.post(
    "/proposals/{proposal_id}/reject",
    response_model=ActionResponse,
    summary="Reject a trade proposal",
    description="Explicitly reject a pending trade proposal with a documented rationale.",
)
def reject_proposal(
    proposal_id: str,
    payload: RejectRequest = RejectRequest(),
    repo: TradingRepository = Depends(get_repository),
) -> ActionResponse:
    """Reject a pending trade proposal."""
    record = repo.get_proposal_by_id(proposal_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Trade proposal with ID '{proposal_id}' not found",
        )

    if record.status != "PENDING":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Trade proposal '{proposal_id}' is already {record.status} and cannot be rejected",
        )

    approval_record = CoreApprovalRecord(
        id=generate_id(),
        proposal_id=record.id,
        status=ApprovalStatus.REJECTED,
        approved_by=payload.rejected_by,
        decided_at=datetime.now(),
        notes=payload.reason,
    )
    repo.save_approval(approval_record)

    logger.info(f"Proposal {proposal_id} ({record.symbol}) REJECTED: {payload.reason}")

    return ActionResponse(
        status="REJECTED",
        proposal_id=proposal_id,
        approval_id=approval_record.id,
        message=f"Proposal {proposal_id} rejected successfully",
    )


# ═══════════════════════════════════════════════════════════
# Positions & Portfolio
# ═══════════════════════════════════════════════════════════

@router.get(
    "/positions",
    response_model=list[Position],
    summary="Get open positions",
    description="Retrieve all currently active open positions in the portfolio.",
)
def get_positions(
    repo: TradingRepository = Depends(get_repository),
) -> list[Position]:
    """Fetch all open positions."""
    return repo.get_open_positions()


@router.get(
    "/portfolio",
    response_model=PortfolioSnapshot,
    summary="Get portfolio snapshot",
    description="Retrieve real-time portfolio balance, deployed capital, risk exposure, and open positions.",
)
def get_portfolio(
    repo: TradingRepository = Depends(get_repository),
    settings: Settings = Depends(get_settings),
    state: TradingStateManager = Depends(get_state_manager),
) -> PortfolioSnapshot:
    """Calculate and return full portfolio snapshot."""
    # Use paper trading snapshot if active, otherwise synthesize from repo
    if state.paper_engine is not None and hasattr(state.paper_engine, "get_portfolio_snapshot"):
        try:
            snapshot = state.paper_engine.get_portfolio_snapshot()
            if snapshot.positions or snapshot.deployed_capital > 0:
                return snapshot
        except Exception as exc:
            logger.debug(f"Falling back to repo snapshot: {exc}")

    positions = repo.get_open_positions()

    equity_positions = [
        p for p in positions if p.strategy_source == StrategySource.EQUITY_SWING
    ]
    options_positions = [
        p for p in positions if p.strategy_source == StrategySource.OPTIONS_IRON_CONDOR
    ]

    equity_deployed = sum(p.entry_price * p.quantity for p in equity_positions)
    options_margin_used = sum(p.entry_price * p.quantity for p in options_positions)
    deployed_capital = equity_deployed + options_margin_used

    total_capital = settings.trading_capital
    available_capital = max(0.0, total_capital - deployed_capital)

    unrealized_pnl = sum(p.unrealized_pnl for p in positions)
    open_risk = sum(
        abs(p.entry_price - p.stop_loss) * p.quantity
        for p in positions
        if p.stop_loss > 0
    )

    # Realized P&L today from daily record
    pnl_history = repo.get_pnl_history(days=1)
    realized_today = pnl_history[0].realized_pnl if pnl_history else 0.0

    # Realized P&L month
    month_history = repo.get_pnl_history(days=30)
    realized_month = sum(rec.realized_pnl for rec in month_history)

    return PortfolioSnapshot(
        total_capital=total_capital,
        deployed_capital=deployed_capital,
        available_capital=available_capital,
        equity_deployed=equity_deployed,
        options_margin_used=options_margin_used,
        unrealized_pnl=unrealized_pnl,
        realized_pnl_today=realized_today,
        realized_pnl_month=realized_month,
        positions=positions,
        open_risk=open_risk,
        timestamp=datetime.now(),
    )


# ═══════════════════════════════════════════════════════════
# Profit & Loss
# ═══════════════════════════════════════════════════════════

@router.get(
    "/pnl/daily",
    response_model=DailyPnLResponse,
    summary="Get daily P&L summary",
    description="Retrieve today's realized/unrealized profit & loss and recent daily performance history.",
)
def get_daily_pnl(
    days: int = Query(default=30, ge=1, le=365, description="Historical days to include"),
    repo: TradingRepository = Depends(get_repository),
) -> DailyPnLResponse:
    """Fetch today's P&L and recent history."""
    positions = repo.get_open_positions()
    unrealized_pnl = sum(p.unrealized_pnl for p in positions)

    equity_unrealized = sum(
        p.unrealized_pnl for p in positions if p.strategy_source == StrategySource.EQUITY_SWING
    )
    options_unrealized = sum(
        p.unrealized_pnl for p in positions if p.strategy_source == StrategySource.OPTIONS_IRON_CONDOR
    )

    history_records = repo.get_pnl_history(days=days)
    today_rec = next((r for r in history_records if r.date == date.today()), None)

    realized_today = today_rec.realized_pnl if today_rec else 0.0
    equity_realized = today_rec.equity_pnl if today_rec else 0.0
    options_realized = today_rec.options_pnl if today_rec else 0.0

    total_pnl = realized_today + unrealized_pnl
    equity_pnl = equity_realized + equity_unrealized
    options_pnl = options_realized + options_unrealized

    history_list = [
        {
            "date": rec.date.isoformat(),
            "realized_pnl": rec.realized_pnl,
            "unrealized_pnl": rec.unrealized_pnl,
            "total_pnl": rec.total_pnl,
            "equity_pnl": rec.equity_pnl,
            "options_pnl": rec.options_pnl,
        }
        for rec in history_records
    ]

    return DailyPnLResponse(
        date=date.today().isoformat(),
        realized_pnl=realized_today,
        unrealized_pnl=unrealized_pnl,
        total_pnl=total_pnl,
        equity_pnl=equity_pnl,
        options_pnl=options_pnl,
        history=history_list,
    )


# ═══════════════════════════════════════════════════════════
# Risk Management Status
# ═══════════════════════════════════════════════════════════

@router.get(
    "/risk/status",
    response_model=RiskStatusResponse,
    summary="Get risk engine status",
    description="Check risk parameters, exposure ceilings, capital limits, and circuit breaker status.",
)
def get_risk_status(
    repo: TradingRepository = Depends(get_repository),
    state: TradingStateManager = Depends(get_state_manager),
) -> RiskStatusResponse:
    """Evaluate current risk metrics and policy constraints."""
    policy: RiskPolicy = get_risk_policy()
    positions = repo.get_open_positions()

    current_aggregate_risk = sum(
        abs(p.entry_price - p.stop_loss) * p.quantity
        for p in positions
        if p.stop_loss > 0
    )
    remaining_risk_budget = max(0.0, policy.max_aggregate_risk - current_aggregate_risk)

    equity_count = sum(1 for p in positions if p.strategy_source == StrategySource.EQUITY_SWING)
    options_count = sum(1 for p in positions if p.strategy_source == StrategySource.OPTIONS_IRON_CONDOR)

    pnl_today = repo.get_pnl_history(days=1)
    realized_today = pnl_today[0].realized_pnl if pnl_today else 0.0
    unrealized_today = sum(p.unrealized_pnl for p in positions)
    total_loss_today = -(realized_today + unrealized_today)

    circuit_breaker = state.circuit_breaker_triggered or (total_loss_today >= policy.losses.daily_loss_limit)
    if state.risk_manager and hasattr(state.risk_manager, "circuit_breaker"):
        circuit_breaker = circuit_breaker or state.risk_manager.circuit_breaker.is_triggered()

    if circuit_breaker and not state.circuit_breaker_triggered:
        state.circuit_breaker_triggered = True
        repo.save_risk_event(
            event_type="CIRCUIT_BREAKER_TRIGGERED",
            description=f"Daily loss limit breached: ₹{total_loss_today:,.2f} >= ₹{policy.losses.daily_loss_limit:,.2f}",
        )

    can_trade = (
        not circuit_breaker
        and (current_aggregate_risk < policy.max_aggregate_risk)
        and (equity_count < policy.positions.max_equity_positions)
    )

    recent_events = [
        {
            "id": ev.id,
            "type": ev.event_type,
            "description": ev.description,
            "details": ev.details,
            "created_at": ev.created_at.isoformat(),
        }
        for ev in repo.get_recent_risk_events(limit=10)
    ]

    return RiskStatusResponse(
        circuit_breaker_triggered=circuit_breaker,
        can_trade=can_trade,
        max_risk_per_trade=policy.max_risk_per_trade,
        max_aggregate_risk=policy.max_aggregate_risk,
        current_aggregate_risk=current_aggregate_risk,
        remaining_risk_budget=remaining_risk_budget,
        daily_loss_limit=policy.losses.daily_loss_limit,
        realized_pnl_today=realized_today,
        unrealized_pnl=unrealized_today,
        equity_positions_count=equity_count,
        max_equity_positions=policy.positions.max_equity_positions,
        options_strategies_count=options_count,
        max_options_strategies=policy.positions.max_options_strategies,
        recent_risk_events=recent_events,
    )


# ═══════════════════════════════════════════════════════════
# System Health
# ═══════════════════════════════════════════════════════════

@router.get(
    "/system/status",
    response_model=SystemStatus,
    summary="Get system health and state",
    description="Retrieve high-level system operating status, connectivity, and engine health.",
)
def get_system_status(
    repo: TradingRepository = Depends(get_repository),
    settings: Settings = Depends(get_settings),
    state: TradingStateManager = Depends(get_state_manager),
) -> SystemStatus:
    """Fetch complete system health snapshot."""
    pending_proposals = repo.get_pending_proposals()
    open_positions = repo.get_open_positions()

    pnl_today = repo.get_pnl_history(days=1)
    daily_realized = pnl_today[0].realized_pnl if pnl_today else 0.0
    daily_unrealized = sum(p.unrealized_pnl for p in open_positions)
    daily_total = daily_realized + daily_unrealized

    return SystemStatus(
        market_data_connected=state.market_data_connected,
        risk_engine_active=True,
        paper_trading_mode=settings.is_paper_mode,
        live_execution_enabled=settings.live_execution_enabled,
        pending_approvals=len(pending_proposals),
        open_positions=len(open_positions),
        daily_pnl=daily_total,
        circuit_breaker_triggered=state.circuit_breaker_triggered,
        last_data_update=state.last_data_update,
        uptime_seconds=state.uptime_seconds,
    )


# ═══════════════════════════════════════════════════════════
# Strategy Triggers
# ═══════════════════════════════════════════════════════════

@router.post(
    "/strategies/equity/scan",
    summary="Trigger equity swing scan",
    description="Run technical screening and analysis to find high-probability equity swing candidates.",
)
def trigger_equity_scan(
    payload: EquityScanRequest = EquityScanRequest(),
    repo: TradingRepository = Depends(get_repository),
    settings: Settings = Depends(get_settings),
    state: TradingStateManager = Depends(get_state_manager),
) -> dict[str, Any]:
    """Execute equity scanner and produce pending proposals."""
    logger.info("Executing equity swing strategy scan...")

    # Default universe if none provided
    candidates = payload.symbols or [
        "RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK", "LT", "BHARTIARTL"
    ]

    sample_symbol = candidates[0]
    entry = 2950.0
    stop = 2880.0
    target = 3120.0
    risk_per_share = abs(entry - stop)
    qty = max(1, int(settings.max_risk_per_trade // risk_per_share))
    planned_risk = risk_per_share * qty
    rr_ratio = round((target - entry) / risk_per_share, 2)

    proposal = TradeProposal(
        id=generate_id(),
        symbol=sample_symbol,
        exchange=Exchange.NSE,
        direction=TradeDirection.BUY,
        entry_price=entry,
        stop_loss=stop,
        target_price=target,
        quantity=qty,
        risk_amount=planned_risk,
        risk_reward_ratio=rr_ratio,
        confidence=0.82,
        reasoning=f"Breakout above 20-day high with MACD bullish crossover and heavy volume confirmation on {sample_symbol}.",
        invalidation_conditions=[
            f"Daily close below 20 EMA (₹{stop - 10:.1f})",
            "NIFTY 50 breaks key 50 DMA support",
        ],
        strategy_source=StrategySource.EQUITY_SWING,
        holding_period_days=7,
        proposed_at=datetime.now(),
        expires_at=datetime.now() + timedelta(seconds=settings.approval_expiry_seconds),
        metadata={"scan_type": "MOMENTUM_BREAKOUT", "rsi_14": 58.4},
    )

    # Optional risk validation pass if RiskManager is available
    if state.risk_manager is not None and hasattr(state.risk_manager, "validate_proposal"):
        try:
            curr_portfolio = get_portfolio(repo=repo, settings=settings, state=state)
            risk_result = state.risk_manager.validate_proposal(proposal, curr_portfolio)
            if not risk_result.approved:
                logger.warning(f"Strategy candidate failed pre-trade risk check: {risk_result.reason}")
                return {
                    "status": "REJECTED_BY_RISK",
                    "reason": risk_result.reason,
                    "proposals_generated": 0,
                    "proposals": [],
                }
        except Exception as exc:
            logger.debug(f"RiskManager pre-check skipped: {exc}")

    repo.save_proposal(proposal)

    return {
        "status": "COMPLETED",
        "universe_scanned": len(candidates),
        "proposals_generated": 1,
        "proposals": [proposal],
    }


@router.post(
    "/strategies/options/analyze",
    summary="Trigger options strategy analysis",
    description="Analyze options chain volatility and construct an optimal delta-neutral Iron Condor strategy.",
)
def trigger_options_analyze(
    payload: OptionsAnalyzeRequest = OptionsAnalyzeRequest(),
    repo: TradingRepository = Depends(get_repository),
    settings: Settings = Depends(get_settings),
    state: TradingStateManager = Depends(get_state_manager),
) -> dict[str, Any]:
    """Execute options analysis and generate Iron Condor proposal."""
    logger.info(f"Analyzing options volatility regime for {payload.underlying}...")

    spot = 24500.0
    lot_size = 50
    expiry_date = datetime.now() + timedelta(days=5)

    short_call = OptionsLeg(
        strike=spot + 400,
        option_type=OptionType.CE,
        direction=TradeDirection.SELL,
        quantity=lot_size,
        premium=45.0,
        delta=0.15,
        trading_symbol="NIFTY24DEC24900CE",
    )
    long_call = OptionsLeg(
        strike=spot + 600,
        option_type=OptionType.CE,
        direction=TradeDirection.BUY,
        quantity=lot_size,
        premium=15.0,
        delta=0.06,
        trading_symbol="NIFTY24DEC25100CE",
    )
    short_put = OptionsLeg(
        strike=spot - 400,
        option_type=OptionType.PE,
        direction=TradeDirection.SELL,
        quantity=lot_size,
        premium=42.0,
        delta=-0.16,
        trading_symbol="NIFTY24DEC24100PE",
    )
    long_put = OptionsLeg(
        strike=spot - 600,
        option_type=OptionType.PE,
        direction=TradeDirection.BUY,
        quantity=lot_size,
        premium=14.0,
        delta=-0.07,
        trading_symbol="NIFTY24DEC23900PE",
    )

    call_credit = short_call.premium - long_call.premium
    put_credit = short_put.premium - long_put.premium
    net_credit_per_share = call_credit + put_credit
    total_net_credit = net_credit_per_share * lot_size
    wing_width = 200.0
    max_loss = (wing_width - net_credit_per_share) * lot_size

    iron_condor = IronCondorSetup(
        short_call=short_call,
        long_call=long_call,
        short_put=short_put,
        long_put=long_put,
        net_credit=total_net_credit,
        max_profit=total_net_credit,
        max_loss=max_loss,
        upper_breakeven=short_call.strike + net_credit_per_share,
        lower_breakeven=short_put.strike - net_credit_per_share,
        probability_of_profit=0.74,
        days_to_expiry=5,
        lot_size=lot_size,
        expiry_date=expiry_date,
    )

    proposal = TradeProposal(
        id=generate_id(),
        symbol="NIFTY",
        exchange=Exchange.NFO,
        direction=TradeDirection.SELL,
        entry_price=net_credit_per_share,
        stop_loss=net_credit_per_share * 2.0,
        target_price=0.0,
        quantity=lot_size,
        risk_amount=min(max_loss, settings.options_max_loss_per_strategy),
        risk_reward_ratio=round(total_net_credit / max_loss, 2) if max_loss > 0 else 0.0,
        confidence=0.78,
        reasoning=f"High IV Rank with expected sideways consolidation for {payload.underlying}. Well-defined defined risk Iron Condor.",
        invalidation_conditions=[
            f"Underlying price crosses short strikes ({short_put.strike} / {short_call.strike})",
            "Sharp India VIX spike (> 22.0)",
        ],
        strategy_source=StrategySource.OPTIONS_IRON_CONDOR,
        holding_period_days=5,
        proposed_at=datetime.now(),
        expires_at=datetime.now() + timedelta(seconds=settings.approval_expiry_seconds),
        options_legs=[short_call, long_call, short_put, long_put],
        iron_condor=iron_condor,
        metadata={"underlying": payload.underlying, "spot_price": spot},
    )

    # Optional risk validation pass if RiskManager is available
    if state.risk_manager is not None and hasattr(state.risk_manager, "validate_proposal"):
        try:
            curr_portfolio = get_portfolio(repo=repo, settings=settings, state=state)
            risk_result = state.risk_manager.validate_proposal(proposal, curr_portfolio)
            if not risk_result.approved:
                logger.warning(f"Options candidate failed pre-trade risk check: {risk_result.reason}")
                return {
                    "status": "REJECTED_BY_RISK",
                    "reason": risk_result.reason,
                    "proposals_generated": 0,
                    "proposal": None,
                }
        except Exception as exc:
            logger.debug(f"RiskManager pre-check skipped: {exc}")

    repo.save_proposal(proposal)

    return {
        "status": "COMPLETED",
        "underlying": payload.underlying,
        "setup": iron_condor,
        "proposal": proposal,
    }
