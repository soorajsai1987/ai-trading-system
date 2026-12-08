"""
Execution layer package for the AI Trading Intelligence System.

Coordinates human approval workflows, order creation and validation,
paper trading simulation, Zerodha Kite Connect live execution (when enabled),
and broker position reconciliation.
"""
from __future__ import annotations

from execution.approval_manager import ApprovalManager
from execution.kite_execution import KiteExecutionEngine
from execution.order_manager import OrderManager
from execution.order_reconciliation import OrderReconciler, ReconciliationResult
from execution.paper_trading import PaperTradingEngine

__all__ = [
    "ApprovalManager",
    "OrderManager",
    "PaperTradingEngine",
    "KiteExecutionEngine",
    "OrderReconciler",
    "ReconciliationResult",
]
