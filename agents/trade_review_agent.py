"""
Trade Review AI Agent.

Acts as a senior risk-aware trader reviewing proposed trades. Identifies potential
risks, conflicting signals, regime mismatches, or overlooked factors before a trade
reaches human approval or execution. Uses PydanticAI Agent with Gemini, falling back
to a comprehensive rule-based risk audit when LLM credentials are not configured
or API calls fail.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from loguru import logger
from pydantic import BaseModel, Field

from config.settings import get_settings
from core.models import (
    EquityResearchReport,
    MarketRegime,
    MarketTrend,
    OptionsResearchReport,
    TradeDirection,
    TradeProposal,
    VolatilityLevel,
)

try:
    from pydantic_ai import Agent, RunContext
    HAS_PYDANTIC_AI = True
except ImportError:
    Agent = None  # type: ignore
    RunContext = None  # type: ignore
    HAS_PYDANTIC_AI = False


# ═══════════════════════════════════════════════════════════
# Local Output Model
# ═══════════════════════════════════════════════════════════

class TradeReviewResult(BaseModel):
    """
    Structured outcome of a trade review evaluation.

    Provides a second opinion from a conservative, risk-aware perspective.
    """

    approved: bool = Field(
        description="Whether the reviewer recommends approving this trade proposal",
    )
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="Confidence score in this review assessment (0.0 to 1.0)",
    )
    concerns: list[str] = Field(
        default_factory=list,
        description="Identified risks, red flags, or conflicting factors",
    )
    suggestions: list[str] = Field(
        default_factory=list,
        description="Actionable recommendations or parameter adjustments",
    )
    summary: str = Field(
        description="Executive summary of the review decision",
    )
    reviewed_at: datetime = Field(
        default_factory=datetime.now,
        description="Timestamp when the review was conducted",
    )


# ═══════════════════════════════════════════════════════════
# Agent Dependencies
# ═══════════════════════════════════════════════════════════

@dataclass
class TradeReviewDeps:
    """Context dependencies injected into the Trade Review agent."""

    proposal: TradeProposal
    research_report: EquityResearchReport | OptionsResearchReport | None
    market: MarketRegime


# ═══════════════════════════════════════════════════════════
# System Prompt & Agent Setup
# ═══════════════════════════════════════════════════════════

REVIEW_SYSTEM_PROMPT = (
    "You are a senior risk-aware trader reviewing proposed trades. "
    "Identify potential risks, conflicting signals, or overlooked factors. "
    "Be skeptical and conservative."
)


def _ensure_api_key_env() -> bool:
    """Ensure Gemini / Google API key is set in environment if available."""
    settings = get_settings()
    if settings.gemini_api_key:
        os.environ.setdefault("GEMINI_API_KEY", settings.gemini_api_key)
        os.environ.setdefault("GOOGLE_API_KEY", settings.gemini_api_key)
        return True
    return bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))


def create_trade_review_agent(model_name: str | None = None) -> Agent[TradeReviewDeps, TradeReviewResult] | None:
    """Build and configure the PydanticAI trade review agent."""
    if not HAS_PYDANTIC_AI:
        logger.debug("PydanticAI not installed; trade review agent will use rule-based mode.")
        return None

    settings = get_settings()
    model = model_name or settings.llm_model

    try:
        agent: Agent[TradeReviewDeps, TradeReviewResult] = Agent(
            model,
            deps_type=TradeReviewDeps,
            output_type=TradeReviewResult,
            system_prompt=REVIEW_SYSTEM_PROMPT,
        )

        @agent.tool
        async def get_proposal_data(ctx: RunContext[TradeReviewDeps]) -> dict[str, Any]:
            """Retrieve the complete trade proposal parameters and risk specifications."""
            return ctx.deps.proposal.model_dump(mode="json")

        @agent.tool
        async def get_market_and_research(ctx: RunContext[TradeReviewDeps]) -> dict[str, Any]:
            """Retrieve the research report and prevailing market regime."""
            return {
                "market": ctx.deps.market.model_dump(mode="json"),
                "research_report": (
                    ctx.deps.research_report.model_dump(mode="json")
                    if ctx.deps.research_report else None
                ),
            }

        return agent

    except Exception as exc:
        logger.warning(f"Failed to instantiate PydanticAI trade review agent: {exc}")
        return None


# Module-level agent instance
_trade_review_agent: Agent[TradeReviewDeps, TradeReviewResult] | None = None


def get_trade_review_agent() -> Agent[TradeReviewDeps, TradeReviewResult] | None:
    """Return the singleton trade review agent instance or initialize lazily."""
    global _trade_review_agent
    if _trade_review_agent is None:
        _ensure_api_key_env()
        _trade_review_agent = create_trade_review_agent()
    return _trade_review_agent


# ═══════════════════════════════════════════════════════════
# Rule-Based Fallback
# ═══════════════════════════════════════════════════════════

def rule_based_trade_review(
    proposal: TradeProposal,
    research_report: EquityResearchReport | OptionsResearchReport | None,
    market: MarketRegime,
) -> TradeReviewResult:
    """
    Perform a conservative, rule-based risk review of a trade proposal.

    Checks:
    - Validity of price levels and stop-loss placement
    - Planned risk amount vs maximum single-trade policy
    - Risk-to-reward ratio (minimum 1.5 required for trend trades)
    - Expiration status of the proposal
    - Directional alignment with benchmark NIFTY trend
    - Market volatility level and breadth
    - Recommendation and risk findings from the research report
    """
    logger.info(f"Running rule-based trade review for proposal {proposal.id} ({proposal.symbol})")

    concerns: list[str] = []
    suggestions: list[str] = []
    fatal_flaw = False

    # 1. Proposal Expiration Check
    if proposal.is_expired:
        concerns.append("Trade proposal has already expired.")
        fatal_flaw = True

    # 2. Stop-Loss Integrity
    if proposal.stop_loss <= 0:
        concerns.append(f"Invalid stop-loss value: {proposal.stop_loss}. Stop-loss must be strictly positive.")
        fatal_flaw = True
    elif proposal.direction == TradeDirection.BUY and proposal.stop_loss >= proposal.entry_price:
        concerns.append(
            f"Illogical stop-loss for BUY: stop {proposal.stop_loss} >= entry {proposal.entry_price}."
        )
        fatal_flaw = True
    elif proposal.direction == TradeDirection.SELL and proposal.stop_loss <= proposal.entry_price:
        concerns.append(
            f"Illogical stop-loss for SELL: stop {proposal.stop_loss} <= entry {proposal.entry_price}."
        )
        fatal_flaw = True

    # 3. Risk-Reward Ratio
    if proposal.risk_reward_ratio < 1.4:
        concerns.append(
            f"Risk-reward ratio ({proposal.risk_reward_ratio:.2f}) is below standard 1.5:1 minimum threshold."
        )
    elif proposal.risk_reward_ratio >= 2.0:
        suggestions.append(f"Favorable risk-reward profile ({proposal.risk_reward_ratio:.2f}:1).")

    # 4. Planned Risk Amount
    settings = get_settings()
    max_risk = settings.max_risk_per_trade
    if proposal.risk_amount > max_risk:
        concerns.append(
            f"Planned risk of INR {proposal.risk_amount:,.2f} exceeds policy limit of INR {max_risk:,.2f}."
        )
        fatal_flaw = True
        suggestions.append(
            f"Trim quantity from {proposal.quantity} to "
            f"{max(1, int(proposal.quantity * (max_risk / proposal.risk_amount)))} shares."
        )

    # 5. Market Regime Alignment
    if proposal.direction == TradeDirection.BUY and market.trend == MarketTrend.TRENDING_DOWN:
        concerns.append("Counter-trend long proposal: Taking a long position in a declining benchmark market.")
    elif proposal.direction == TradeDirection.SELL and market.trend == MarketTrend.TRENDING_UP:
        concerns.append("Counter-trend short proposal: Taking a short position in a bullish benchmark market.")

    if market.volatility in (VolatilityLevel.HIGH, VolatilityLevel.EXTREME):
        concerns.append(
            f"Elevated market volatility (India VIX: {market.vix_level:.1f}). "
            f"Higher probability of slippage and whipsaws."
        )
        suggestions.append("Consider reducing position size by 30-50% due to elevated volatility.")

    if not market.breadth_strong:
        concerns.append("Market breadth is currently negative (more declining issues than advancing).")

    # 6. Research Report Alignment
    if isinstance(research_report, EquityResearchReport):
        if research_report.recommendation == "AVOID":
            concerns.append("Equity research agent issued an explicit AVOID recommendation.")
            fatal_flaw = True
        elif research_report.recommendation in ("HOLD", "REVIEW"):
            concerns.append(f"Equity research conviction is moderate ({research_report.recommendation}).")

        if research_report.overall_score < 50.0:
            concerns.append(
                f"Equity research score is low ({research_report.overall_score:.1f}/100)."
            )

        # Incorporate up to 2 specific risk factors from research
        for rf in research_report.risk_factors[:2]:
            concerns.append(f"Research risk noted: {rf}")

        if research_report.catalysts:
            suggestions.append(f"Monitor catalyst: {research_report.catalysts[0]}")

    elif isinstance(research_report, OptionsResearchReport):
        if research_report.recommendation == "AVOID":
            concerns.append("Options research agent issued an explicit AVOID recommendation.")
            fatal_flaw = True
        elif research_report.recommendation == "WAIT":
            concerns.append("Options research agent recommends WAITING for better conditions.")

        if research_report.suitability_score < 50.0:
            concerns.append(
                f"Iron Condor suitability score is poor ({research_report.suitability_score:.1f}/100)."
            )

        for rw in research_report.risk_warnings[:2]:
            concerns.append(f"Options warning: {rw}")

        for sa in research_report.suggested_adjustments[:2]:
            suggestions.append(sa)

    # 7. Options Iron Condor specific checks
    if proposal.iron_condor:
        if proposal.iron_condor.probability_of_profit < 0.60:
            concerns.append(
                f"Iron Condor PoP is low ({proposal.iron_condor.probability_of_profit * 100:.1f}%)."
            )
        if proposal.iron_condor.days_to_expiry < 5:
            concerns.append("Setup has less than 5 days to expiry; severe gamma risk.")

    # 8. Invalidation conditions
    if proposal.invalidation_conditions:
        suggestions.append(f"Honor invalidation trigger: {proposal.invalidation_conditions[0]}")

    # Decision synthesis
    approved = (not fatal_flaw) and (len(concerns) <= 2)

    # Confidence calculation
    base_confidence = proposal.confidence
    if fatal_flaw:
        confidence = 0.85  # high confidence in rejection
    elif approved:
        # Confidence scales with how clean the trade is
        confidence = max(0.60, min(0.95, base_confidence - (0.08 * len(concerns))))
    else:
        confidence = max(0.65, min(0.90, 0.70 + (0.05 * len(concerns))))

    if approved:
        summary = (
            f"PROPOSAL APPROVED: {proposal.symbol} {proposal.direction.value} setup demonstrates sound "
            f"risk parameters (Risk: INR {proposal.risk_amount:,.0f}, R:R: {proposal.risk_reward_ratio:.2f}:1). "
            f"Proceed with standard position sizing and enforce designated stop-loss at {proposal.stop_loss}."
        )
    else:
        reason_list = "; ".join(concerns[:3]) or "Unfavorable risk-to-reward or policy violation"
        summary = (
            f"PROPOSAL REJECTED: {proposal.symbol} {proposal.direction.value} setup does not meet "
            f"risk criteria. Key blockers: {reason_list}."
        )

    return TradeReviewResult(
        approved=approved,
        confidence=round(confidence, 2),
        concerns=concerns[:6] or ["No significant red flags identified"],
        suggestions=suggestions[:4] or ["Execute according to predefined trade plan"],
        summary=summary,
        reviewed_at=datetime.now(),
    )


# ═══════════════════════════════════════════════════════════
# Public Agent Function
# ═══════════════════════════════════════════════════════════

async def review_proposal(
    proposal: TradeProposal,
    research_report: EquityResearchReport | OptionsResearchReport | None,
    market: MarketRegime,
) -> TradeReviewResult:
    """
    Review a trade proposal from a senior risk-aware trader's perspective.

    Uses PydanticAI Agent backed by Google Gemini when configured.
    Falls back gracefully to the deterministic rule-based risk audit when LLM credentials
    are absent, network calls fail, or the agent is unconfigured.
    """
    settings = get_settings()
    has_credentials = _ensure_api_key_env() or settings.has_llm_credentials

    if not has_credentials:
        logger.info(f"No LLM credentials configured. Using rule-based review for proposal {proposal.id}")
        return rule_based_trade_review(proposal, research_report, market)

    agent = get_trade_review_agent()
    if agent is None:
        logger.warning(f"PydanticAI agent unavailable. Using rule-based review for proposal {proposal.id}")
        return rule_based_trade_review(proposal, research_report, market)

    # Format research report summary
    research_summary = "No prior research report provided."
    if isinstance(research_report, EquityResearchReport):
        research_summary = (
            f"Equity Research: Rec={research_report.recommendation}, "
            f"Score={research_report.overall_score}/100, "
            f"Fund={research_report.fundamental_score}, Tech={research_report.technical_score}, "
            f"Risks={', '.join(research_report.risk_factors[:3])}"
        )
    elif isinstance(research_report, OptionsResearchReport):
        research_summary = (
            f"Options Research: Rec={research_report.recommendation}, "
            f"Suitability={research_report.suitability_score}/100, "
            f"Warnings={', '.join(research_report.risk_warnings[:3])}"
        )

    prompt = (
        f"Review Proposed Trade as a Senior Risk-Aware Trader:\n\n"
        f"--- TRADE PROPOSAL ---\n"
        f"ID: {proposal.id} | Symbol: {proposal.symbol} | Side: {proposal.direction.value}\n"
        f"Entry Price: {proposal.entry_price} | Stop Loss: {proposal.stop_loss} | Target: {proposal.target_price}\n"
        f"Quantity: {proposal.quantity} | Planned Risk: INR {proposal.risk_amount:,.2f}\n"
        f"Risk/Reward: {proposal.risk_reward_ratio:.2f}:1 | Strategy Confidence: {proposal.confidence:.2f}\n"
        f"Strategy Source: {proposal.strategy_source.value}\n"
        f"Strategy Reasoning: {proposal.reasoning}\n"
        f"Invalidation Triggers: {', '.join(proposal.invalidation_conditions) or 'None'}\n\n"
        f"--- RESEARCH REPORT ---\n"
        f"{research_summary}\n\n"
        f"--- CURRENT MARKET REGIME ---\n"
        f"Trend: {market.trend.value} | NIFTY: {market.nifty_price} (Above 200 SMA: {market.nifty_above_200sma})\n"
        f"India VIX: {market.vix_level} ({market.volatility.value}) | Breadth Strong: {market.breadth_strong}\n\n"
        f"Provide your independent second opinion. Return TradeReviewResult with approved (bool), "
        f"confidence (0.0 to 1.0), concerns (list of red flags), suggestions (list of recommendations), "
        f"and summary."
    )

    deps = TradeReviewDeps(
        proposal=proposal,
        research_report=research_report,
        market=market,
    )

    try:
        logger.info(f"Running PydanticAI trade review agent for proposal {proposal.id}")
        result = await agent.run(prompt, deps=deps)
        output = getattr(result, "output", getattr(result, "data", None))

        if isinstance(output, TradeReviewResult):
            return output
        elif isinstance(output, dict):
            return TradeReviewResult(**output)

        logger.warning(f"Unexpected trade review output type {type(output)}. Falling back to rule-based.")
        return rule_based_trade_review(proposal, research_report, market)

    except Exception as exc:
        logger.warning(f"Trade review agent LLM call failed ({exc}). Falling back to rule-based.")
        return rule_based_trade_review(proposal, research_report, market)
