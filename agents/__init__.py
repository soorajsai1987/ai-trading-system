"""
AI Agents for the AI Trading Intelligence System.

This package provides quantitative and LLM-powered intelligence agents built on PydanticAI:
- EquityResearchAgent: Fundamental and technical research for NSE equities.
- OptionsResearchAgent: Suitability and risk analysis for NIFTY Iron Condor setups.
- MarketRegimeAgent: Trend, volatility, and breadth classification for NSE/NIFTY.
- TradeReviewAgent: Risk-aware second-opinion trade proposal auditor.

All agents support deterministic, rule-based fallback when LLM API keys are not configured.
"""
from __future__ import annotations

from agents.equity_research_agent import (
    EquityAgentDeps,
    analyze_stock,
    create_equity_agent,
    get_equity_agent,
    rule_based_equity_analysis,
)
from agents.market_regime_agent import (
    MarketRegimeDeps,
    classify_regime,
    create_market_regime_agent,
    get_market_regime_agent,
    rule_based_regime_classification,
)
from agents.options_research_agent import (
    OptionsAgentDeps,
    analyze_options_setup,
    create_options_agent,
    get_options_agent,
    rule_based_options_analysis,
)
from agents.trade_review_agent import (
    TradeReviewDeps,
    TradeReviewResult,
    create_trade_review_agent,
    get_trade_review_agent,
    review_proposal,
    rule_based_trade_review,
)

__all__ = [
    # Equity Research
    "analyze_stock",
    "rule_based_equity_analysis",
    "get_equity_agent",
    "create_equity_agent",
    "EquityAgentDeps",
    # Options Research
    "analyze_options_setup",
    "rule_based_options_analysis",
    "get_options_agent",
    "create_options_agent",
    "OptionsAgentDeps",
    # Market Regime
    "classify_regime",
    "rule_based_regime_classification",
    "get_market_regime_agent",
    "create_market_regime_agent",
    "MarketRegimeDeps",
    # Trade Review
    "TradeReviewResult",
    "review_proposal",
    "rule_based_trade_review",
    "get_trade_review_agent",
    "create_trade_review_agent",
    "TradeReviewDeps",
]
