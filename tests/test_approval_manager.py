"""
Unit tests for the Human-in-the-Loop Approval Manager.

Tests:
  - Submit proposal and approve workflow
  - Submit proposal and reject workflow
  - Approval expiry handling and simulation
  - Execution price tolerance validation
  - Invariant prevention against approving the same proposal twice
"""
from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from core.models import (
    ApprovalStatus,
    RiskCheckResult,
    TradeProposal,
)
from execution.approval_manager import ApprovalManager


@pytest.fixture
def dummy_risk_result(sample_trade_proposal: TradeProposal) -> RiskCheckResult:
    """Approved risk check result fixture."""
    return RiskCheckResult(
        proposal_id=sample_trade_proposal.id,
        approved=True,
        reason="Risk checks passed",
        checks_performed=["stop_loss", "risk_per_trade"],
        remaining_risk_budget=5000.0,
    )


def test_submit_and_approve(
    sample_trade_proposal: TradeProposal,
    dummy_risk_result: RiskCheckResult,
) -> None:
    """Submit proposal, approve it, and verify bound parameters and APPROVED status."""
    manager = ApprovalManager()
    approval_id = manager.submit_for_approval(sample_trade_proposal, dummy_risk_result)

    record = manager.get_record(approval_id)
    assert record is not None
    assert record.status == ApprovalStatus.PENDING

    approved_rec = manager.approve(approval_id, notes="Approved for execution", approved_by="trader_1")

    assert approved_rec.status == ApprovalStatus.APPROVED
    assert approved_rec.approved_by == "trader_1"
    assert approved_rec.notes == "Approved for execution"
    assert approved_rec.bound_symbol == sample_trade_proposal.symbol
    assert approved_rec.bound_quantity == sample_trade_proposal.quantity
    assert approved_rec.bound_entry_price == sample_trade_proposal.entry_price
    assert approved_rec.bound_direction == sample_trade_proposal.direction
    assert approved_rec.decided_at is not None


def test_submit_and_reject(
    sample_trade_proposal: TradeProposal,
    dummy_risk_result: RiskCheckResult,
) -> None:
    """Submit proposal, reject it, and verify REJECTED status and reason."""
    manager = ApprovalManager()
    approval_id = manager.submit_for_approval(sample_trade_proposal, dummy_risk_result)

    rejected_rec = manager.reject(approval_id, reason="Market broad index showing weakness")

    assert rejected_rec.status == ApprovalStatus.REJECTED
    assert rejected_rec.notes == "Market broad index showing weakness"
    assert rejected_rec.decided_at is not None


def test_approval_expiry(
    sample_trade_proposal: TradeProposal,
    dummy_risk_result: RiskCheckResult,
) -> None:
    """Expired approvals must be flagged as expired and fail validity check."""
    manager = ApprovalManager()
    approval_id = manager.submit_for_approval(sample_trade_proposal, dummy_risk_result)

    # Approve the proposal
    manager.approve(approval_id)

    # Simulate time passing beyond expiry threshold
    record = manager.get_record(approval_id)
    assert record is not None
    record.expires_at = datetime.now() - timedelta(seconds=10)

    assert record.is_expired is True
    # Validity check should return False
    assert manager.is_approval_valid(approval_id, current_price=sample_trade_proposal.entry_price) is False

    # Attempting to approve an expired pending proposal must raise ValueError
    pending_id = manager.submit_for_approval(sample_trade_proposal, dummy_risk_result)
    pending_record = manager.get_record(pending_id)
    assert pending_record is not None
    pending_record.expires_at = datetime.now() - timedelta(seconds=10)

    with pytest.raises(ValueError, match="expired"):
        manager.approve(pending_id)


def test_price_tolerance(
    sample_trade_proposal: TradeProposal,
    dummy_risk_result: RiskCheckResult,
) -> None:
    """
    Approval given at entry price 100.
    Tolerance is 1.0%. Price at 100.5 (0.5%) is valid; price at 102.0 (2.0%) is invalid.
    """
    prop = sample_trade_proposal.model_copy(update={"entry_price": 100.0})
    risk_res = dummy_risk_result.model_copy(update={"proposal_id": prop.id})

    manager = ApprovalManager()
    approval_id = manager.submit_for_approval(prop, risk_res)
    manager.approve(approval_id)

    # Within 1.0% tolerance
    assert manager.is_approval_valid(approval_id, current_price=100.5) is True
    assert manager.is_approval_valid(approval_id, current_price=99.5) is True

    # Beyond 1.0% tolerance (>1.0% move)
    assert manager.is_approval_valid(approval_id, current_price=102.0) is False
    assert manager.is_approval_valid(approval_id, current_price=98.5) is False


def test_cannot_approve_twice(
    sample_trade_proposal: TradeProposal,
    dummy_risk_result: RiskCheckResult,
) -> None:
    """Approving an already approved proposal must raise an error."""
    manager = ApprovalManager()
    approval_id = manager.submit_for_approval(sample_trade_proposal, dummy_risk_result)

    manager.approve(approval_id, notes="First approval")

    with pytest.raises(ValueError, match="cannot approve"):
        manager.approve(approval_id, notes="Second duplicate approval")
