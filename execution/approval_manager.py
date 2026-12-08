"""
Human-in-the-loop approval management.

Enforces human authorization for every trade proposal before order creation.
Tracks proposal bindings, expiration timers, and price drift tolerance.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any
from loguru import logger

from config.settings import Settings, get_settings
from core.models import (
    ApprovalRecord,
    ApprovalStatus,
    RiskCheckResult,
    TradeProposal,
)


class ApprovalManager:
    """
    Manages the queue of trade proposals awaiting human review and approval.

    Ensures that approved trades strictly match the authorized parameters
    and have not expired or experienced significant price deviation.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        """
        Initialize ApprovalManager with system settings.

        Args:
            settings: Optional system Settings. Defaults to get_settings().
        """
        self.settings: Settings = settings or get_settings()
        self._records: dict[str, ApprovalRecord] = {}
        self._proposals: dict[str, TradeProposal] = {}
        self._risk_results: dict[str, RiskCheckResult] = {}

    def submit_for_approval(
        self,
        proposal: TradeProposal,
        risk_result: RiskCheckResult,
    ) -> str:
        """
        Submit a risk-validated proposal to the human approval queue.

        Args:
            proposal: Trade proposal to be approved.
            risk_result: Completed risk validation result.

        Returns:
            str: Unique approval ID.

        Raises:
            ValueError: If risk check rejected the proposal.
        """
        if not risk_result.approved:
            logger.error(
                "Cannot submit rejected proposal [{}] for human approval: {}",
                proposal.id,
                risk_result.reason,
            )
            raise ValueError(f"Proposal failed risk validation: {risk_result.reason}")

        expiry_delta = timedelta(seconds=self.settings.approval_expiry_seconds)
        expires_at = datetime.now() + expiry_delta

        # Bind to exact approved parameters (incorporating risk-adjusted quantity if applicable)
        effective_qty = (
            risk_result.adjusted_quantity
            if risk_result.adjusted_quantity and risk_result.adjusted_quantity > 0
            else proposal.quantity
        )

        record = ApprovalRecord(
            proposal_id=proposal.id,
            status=ApprovalStatus.PENDING,
            expires_at=expires_at,
            bound_symbol=proposal.symbol,
            bound_quantity=effective_qty,
            bound_entry_price=proposal.entry_price,
            bound_direction=proposal.direction,
            notes="",
        )

        self._records[record.id] = record
        self._proposals[record.id] = proposal
        self._risk_results[record.id] = risk_result

        logger.info(
            "Submitted proposal [{}] for approval -> Approval ID: [{}] (Expires in {}s)",
            proposal.id,
            record.id,
            self.settings.approval_expiry_seconds,
        )
        return record.id

    def approve(
        self,
        approval_id: str,
        notes: str = "",
        approved_by: str = "user",
    ) -> ApprovalRecord:
        """
        Approve a pending trade proposal, binding the execution parameters.

        Args:
            approval_id: Unique approval record ID.
            notes: Optional operator remarks or execution instructions.
            approved_by: Identity of the approving user/operator.

        Returns:
            ApprovalRecord: Updated approval record with APPROVED status.

        Raises:
            KeyError: If approval_id is not found.
            ValueError: If proposal is already expired or not in PENDING state.
        """
        record = self._records.get(approval_id)
        if record is None:
            raise KeyError(f"Approval ID '{approval_id}' not found.")

        # Check expiration
        if record.is_expired:
            record.status = ApprovalStatus.EXPIRED
            logger.warning("Attempted to approve expired approval ID [{}]", approval_id)
            raise ValueError(f"Approval '{approval_id}' has expired and cannot be approved.")

        if record.status != ApprovalStatus.PENDING:
            raise ValueError(
                f"Approval '{approval_id}' is in state {record.status.value}, cannot approve."
            )

        record.status = ApprovalStatus.APPROVED
        record.approved_by = approved_by
        record.decided_at = datetime.now()
        record.notes = notes

        logger.info(
            "Approval [{}] APPROVED by '{}'. Bound: {} {} @ ₹{}",
            approval_id,
            approved_by,
            record.bound_quantity,
            record.bound_symbol,
            record.bound_entry_price,
        )
        return record

    def reject(
        self,
        approval_id: str,
        reason: str = "",
        decided_by: str = "user",
    ) -> ApprovalRecord:
        """
        Reject a trade proposal.

        Args:
            approval_id: Unique approval record ID.
            reason: Operator's reason for rejecting.
            decided_by: Identity of the rejecting user/operator.

        Returns:
            ApprovalRecord: Updated approval record with REJECTED status.

        Raises:
            KeyError: If approval_id is not found.
        """
        record = self._records.get(approval_id)
        if record is None:
            raise KeyError(f"Approval ID '{approval_id}' not found.")

        record.status = ApprovalStatus.REJECTED
        record.approved_by = decided_by
        record.decided_at = datetime.now()
        record.notes = reason

        logger.info("Approval [{}] REJECTED by '{}'. Reason: {}", approval_id, decided_by, reason)
        return record

    def get_pending(self) -> list[tuple[TradeProposal, RiskCheckResult]]:
        """
        Retrieve all currently active, non-expired pending approvals.

        Automatically sweeps and flags expired records.

        Returns:
            list[tuple[TradeProposal, RiskCheckResult]]: Pending proposal and risk check pairs.
        """
        pending_list: list[tuple[TradeProposal, RiskCheckResult]] = []

        for approval_id, record in self._records.items():
            if record.status == ApprovalStatus.PENDING:
                if record.is_expired:
                    record.status = ApprovalStatus.EXPIRED
                    logger.debug("Approval [{}] expired while pending.", approval_id)
                else:
                    proposal = self._proposals.get(approval_id)
                    risk_result = self._risk_results.get(approval_id)
                    if proposal and risk_result:
                        pending_list.append((proposal, risk_result))

        return pending_list

    def is_approval_valid(self, approval_id: str, current_price: float) -> bool:
        """
        Verify that an approval is active, unexpired, and within price tolerance.

        Checks:
            1. Record exists and is marked APPROVED
            2. Record has not expired past approval_expiry_seconds
            3. Current market price has not drifted beyond price_tolerance_percent (default 1.0%)

        Args:
            approval_id: ID of the approval record to validate.
            current_price: Latest market price of the instrument.

        Returns:
            bool: True if approval remains valid for immediate execution.
        """
        record = self._records.get(approval_id)
        if record is None:
            logger.warning("Approval validity check failed: ID [{}] not found", approval_id)
            return False

        if record.status != ApprovalStatus.APPROVED:
            logger.warning(
                "Approval [{}] invalid: status is {}", approval_id, record.status.value
            )
            return False

        if record.is_expired:
            logger.warning("Approval [{}] invalid: expired at {}", approval_id, record.expires_at)
            return False

        # Price tolerance check
        if record.bound_entry_price > 0.0 and current_price > 0.0:
            diff_pct = (
                abs(current_price - record.bound_entry_price) / record.bound_entry_price * 100.0
            )
            tolerance = self.settings.price_tolerance_percent
            if diff_pct > tolerance:
                logger.warning(
                    "Approval [{}] invalid: price moved {:.2f}% (current ₹{:.2f} vs approved ₹{:.2f}, limit {}%)",
                    approval_id,
                    diff_pct,
                    current_price,
                    record.bound_entry_price,
                    tolerance,
                )
                return False

        return True

    def get_record(self, approval_id: str) -> ApprovalRecord | None:
        """Retrieve an approval record by ID."""
        return self._records.get(approval_id)

    def get_proposal(self, approval_id: str) -> TradeProposal | None:
        """Retrieve the original proposal for an approval record."""
        return self._proposals.get(approval_id)

    def get_risk_result(self, approval_id: str) -> RiskCheckResult | None:
        """Retrieve the risk check result for an approval record."""
        return self._risk_results.get(approval_id)

    def get_all_records(self) -> list[ApprovalRecord]:
        """Return all approval records in history."""
        return list(self._records.values())
