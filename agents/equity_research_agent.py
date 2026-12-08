"""
Equity Research AI Agent.

Analyzes fundamental and technical data for Indian NSE stocks to generate
a comprehensive EquityResearchReport using PydanticAI Agent with Gemini,
falling back to a rule-based evaluation when LLM credentials are not configured
or API calls fail.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from loguru import logger
from pydantic import BaseModel

from config.settings import get_settings
from core.models import (
    EquityResearchReport,
    MarketRegime,
    MarketTrend,
    StockFundamentals,
    TechnicalAnalysisResult,
)

try:
    from pydantic_ai import Agent, RunContext
    HAS_PYDANTIC_AI = True
except ImportError:
    Agent = None  # type: ignore
    RunContext = None  # type: ignore
    HAS_PYDANTIC_AI = False


# ═══════════════════════════════════════════════════════════
# Agent Dependencies
# ═══════════════════════════════════════════════════════════

@dataclass
class EquityAgentDeps:
    """Context dependencies injected into the Equity Research agent."""

    symbol: str
    fundamentals: StockFundamentals
    technicals: TechnicalAnalysisResult
    market: MarketRegime


# ═══════════════════════════════════════════════════════════
# System Prompt & Agent Setup
# ═══════════════════════════════════════════════════════════

EQUITY_SYSTEM_PROMPT = (
    "You are an expert equity research analyst for Indian NSE stocks. "
    "Analyze the provided fundamental and technical data to generate a "
    "comprehensive research report. Be objective and highlight both "
    "strengths and risks. Score each dimension from 0-100."
)


def _ensure_api_key_env() -> bool:
    """Ensure Gemini / Google API key is set in environment if available."""
    settings = get_settings()
    if settings.gemini_api_key:
        os.environ.setdefault("GEMINI_API_KEY", settings.gemini_api_key)
        os.environ.setdefault("GOOGLE_API_KEY", settings.gemini_api_key)
        return True
    return bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))


def create_equity_agent(model_name: str | None = None) -> Agent[EquityAgentDeps, EquityResearchReport] | None:
    """Build and configure the PydanticAI equity research agent."""
    if not HAS_PYDANTIC_AI:
        logger.debug("PydanticAI not installed; equity agent will use rule-based mode.")
        return None

    settings = get_settings()
    model = model_name or settings.llm_model

    try:
        agent: Agent[EquityAgentDeps, EquityResearchReport] = Agent(
            model,
            deps_type=EquityAgentDeps,
            output_type=EquityResearchReport,
            system_prompt=EQUITY_SYSTEM_PROMPT,
        )

        @agent.tool
        async def get_stock_fundamentals(ctx: RunContext[EquityAgentDeps]) -> dict[str, Any]:
            """Retrieve fundamental screening metrics and company profile."""
            return ctx.deps.fundamentals.model_dump(mode="json")

        @agent.tool
        async def get_technical_signals(ctx: RunContext[EquityAgentDeps]) -> dict[str, Any]:
            """Retrieve technical indicator signals, support/resistance, and score."""
            return ctx.deps.technicals.model_dump(mode="json")

        @agent.tool
        async def get_market_context(ctx: RunContext[EquityAgentDeps]) -> dict[str, Any]:
            """Retrieve market regime, NIFTY trend, and India VIX context."""
            return ctx.deps.market.model_dump(mode="json")

        return agent

    except Exception as exc:
        logger.warning(f"Failed to instantiate PydanticAI equity agent: {exc}")
        return None


# Module-level agent instance
_equity_agent: Agent[EquityAgentDeps, EquityResearchReport] | None = None


def get_equity_agent() -> Agent[EquityAgentDeps, EquityResearchReport] | None:
    """Return the singleton equity agent instance or initialize lazily."""
    global _equity_agent
    if _equity_agent is None:
        _ensure_api_key_env()
        _equity_agent = create_equity_agent()
    return _equity_agent


# ═══════════════════════════════════════════════════════════
# Rule-Based Fallback
# ═══════════════════════════════════════════════════════════

def rule_based_equity_analysis(
    symbol: str,
    fundamentals: StockFundamentals,
    technicals: TechnicalAnalysisResult,
    market: MarketRegime,
) -> EquityResearchReport:
    """
    Generate an objective, rule-based equity research report.

    Evaluates:
    - Fundamental strength (ROE, ROCE, D/E, growth, promoter pledge, OCF)
    - Valuation attractiveness (PE, PEG)
    - Technical setup (trend, support/resistance, volume, composite score)
    - Market regime alignment (NIFTY trend, VIX, breadth)
    """
    logger.info(f"Running rule-based equity research analysis for {symbol}")

    risk_factors: list[str] = []
    catalysts: list[str] = []

    # 1. Fundamental Scoring (0-100)
    fund_score = 50.0

    # ROE
    if fundamentals.roe_pct is not None:
        if fundamentals.roe_pct >= 20.0:
            fund_score += 15.0
            catalysts.append(f"High Return on Equity: {fundamentals.roe_pct:.1f}%")
        elif fundamentals.roe_pct >= 15.0:
            fund_score += 10.0
        elif fundamentals.roe_pct < 10.0:
            fund_score -= 10.0
            risk_factors.append(f"Subdued ROE: {fundamentals.roe_pct:.1f}%")

    # ROCE
    if fundamentals.roce_pct is not None:
        if fundamentals.roce_pct >= 22.0:
            fund_score += 15.0
            catalysts.append(f"Robust ROCE: {fundamentals.roce_pct:.1f}%")
        elif fundamentals.roce_pct >= 15.0:
            fund_score += 8.0
        elif fundamentals.roce_pct < 10.0:
            fund_score -= 10.0

    # Debt-to-Equity
    if fundamentals.debt_equity is not None:
        if fundamentals.debt_equity <= 0.3:
            fund_score += 12.0
            catalysts.append(f"Prudent capital structure: D/E of {fundamentals.debt_equity:.2f}")
        elif fundamentals.debt_equity <= 0.8:
            fund_score += 5.0
        elif fundamentals.debt_equity > 1.5:
            fund_score -= 15.0
            risk_factors.append(f"High financial leverage: Debt/Equity of {fundamentals.debt_equity:.2f}")

    # Growth
    if fundamentals.profit_growth_3y_pct is not None:
        if fundamentals.profit_growth_3y_pct >= 18.0:
            fund_score += 10.0
            catalysts.append(f"Strong 3Y profit CAGR: {fundamentals.profit_growth_3y_pct:.1f}%")
        elif fundamentals.profit_growth_3y_pct < 0.0:
            fund_score -= 15.0
            risk_factors.append(f"Negative 3Y profit growth: {fundamentals.profit_growth_3y_pct:.1f}%")

    if fundamentals.revenue_growth_3y_pct is not None:
        if fundamentals.revenue_growth_3y_pct >= 15.0:
            fund_score += 8.0
        elif fundamentals.revenue_growth_3y_pct < 0.0:
            fund_score -= 10.0
            risk_factors.append(f"Contracting revenue: {fundamentals.revenue_growth_3y_pct:.1f}% 3Y CAGR")

    # Promoter pledge
    if fundamentals.promoter_pledge_pct is not None:
        if fundamentals.promoter_pledge_pct > 15.0:
            fund_score -= 15.0
            risk_factors.append(f"Elevated promoter pledge: {fundamentals.promoter_pledge_pct:.1f}%")
        elif fundamentals.promoter_pledge_pct == 0.0:
            fund_score += 5.0

    # Operating Cash Flow
    if fundamentals.operating_cashflow_positive_3y is not None:
        if fundamentals.operating_cashflow_positive_3y:
            fund_score += 10.0
        else:
            fund_score -= 20.0
            risk_factors.append("Operating cash flow has not been consistently positive over 3 years")

    # Interest Coverage
    if fundamentals.interest_coverage is not None and fundamentals.interest_coverage < 2.5:
        fund_score -= 10.0
        risk_factors.append(f"Thin interest coverage ratio: {fundamentals.interest_coverage:.1f}x")

    fund_score = max(5.0, min(95.0, fund_score))

    # 2. Valuation Scoring (0-100)
    val_score = 50.0
    if fundamentals.pe_ratio is not None:
        if 10.0 <= fundamentals.pe_ratio <= 28.0:
            val_score += 18.0
        elif 28.0 < fundamentals.pe_ratio <= 40.0:
            val_score += 5.0
        elif fundamentals.pe_ratio > 50.0:
            val_score -= 18.0
            risk_factors.append(f"Stretched valuation: P/E of {fundamentals.pe_ratio:.1f}")
        elif fundamentals.pe_ratio <= 0:
            val_score -= 25.0
            risk_factors.append("Company is loss-making (negative P/E)")

    if fundamentals.peg_ratio is not None:
        if 0.5 <= fundamentals.peg_ratio <= 1.2:
            val_score += 18.0
            catalysts.append(f"Attractive PEG ratio: {fundamentals.peg_ratio:.2f}")
        elif 1.2 < fundamentals.peg_ratio <= 1.8:
            val_score += 5.0
        elif fundamentals.peg_ratio > 2.2:
            val_score -= 15.0
            risk_factors.append(f"PEG ratio rich: {fundamentals.peg_ratio:.2f}")

    val_score = max(5.0, min(95.0, val_score))

    # 3. Technical Scoring (0-100)
    tech_score = technicals.overall_score
    if technicals.volume_confirmation:
        tech_score += 5.0
        catalysts.append("Breakout confirmed by above-average volume")
    else:
        risk_factors.append("Lack of strong volume confirmation on recent move")

    if technicals.trend_direction == MarketTrend.TRENDING_UP:
        tech_score += 5.0
    elif technicals.trend_direction == MarketTrend.TRENDING_DOWN:
        tech_score -= 15.0
        risk_factors.append("Stock is in an active technical downtrend")

    if technicals.relative_strength_vs_nifty is not None:
        if technicals.relative_strength_vs_nifty > 0.0:
            tech_score += 5.0
            catalysts.append(f"Positive relative strength vs NIFTY (+{technicals.relative_strength_vs_nifty:.2f})")
        else:
            tech_score -= 5.0
            risk_factors.append("Underperforming benchmark NIFTY index")

    tech_score = max(5.0, min(95.0, tech_score))

    # 4. Market Environment Scoring (0-100)
    mkt_score = 50.0
    if market.trend == MarketTrend.TRENDING_UP:
        mkt_score += 20.0
    elif market.trend == MarketTrend.TRENDING_DOWN:
        mkt_score -= 25.0
        risk_factors.append("Broad market (NIFTY) is trending downward")

    if market.nifty_above_200sma:
        mkt_score += 10.0
    else:
        mkt_score -= 15.0
        risk_factors.append("NIFTY is trading below its 200-day simple moving average")

    if market.breadth_strong:
        mkt_score += 10.0
    else:
        mkt_score -= 10.0
        risk_factors.append("Market breadth is weak with more decliners than advancers")

    if market.vix_level > 20.0:
        mkt_score -= 12.0
        risk_factors.append(f"Elevated India VIX at {market.vix_level:.1f} creates broader market volatility")

    mkt_score = max(5.0, min(95.0, mkt_score))

    # 5. Composite Overall Score (0-100)
    overall = (
        0.30 * fund_score +
        0.35 * tech_score +
        0.20 * val_score +
        0.15 * mkt_score
    )
    overall = round(max(0.0, min(100.0, overall)), 1)

    # 6. Recommendation
    if overall >= 70.0 and tech_score >= 65.0 and fund_score >= 55.0 and mkt_score >= 45.0:
        recommendation = "BUY"
    elif overall >= 55.0:
        recommendation = "HOLD"
    elif overall >= 45.0:
        recommendation = "REVIEW"
    else:
        recommendation = "AVOID"

    # 7. Explanation
    explanation = (
        f"Research assessment for {symbol} ({fundamentals.company_name or 'NSE Equity'}). "
        f"The stock receives an overall quantitative score of {overall:.1f}/100 based on a synthesis of "
        f"fundamentals ({fund_score:.1f}/100), technical structure ({tech_score:.1f}/100), "
        f"valuation metrics ({val_score:.1f}/100), and market regime alignment ({mkt_score:.1f}/100).\n\n"
        f"Fundamental Quality: The company exhibits a return on equity of {fundamentals.roe_pct or 0.0:.1f}% "
        f"and ROCE of {fundamentals.roce_pct or 0.0:.1f}% with a debt-to-equity ratio of "
        f"{fundamentals.debt_equity or 0.0:.2f}. Three-year profit CAGR stands at "
        f"{fundamentals.profit_growth_3y_pct or 0.0:.1f}%. Capital allocation and balance sheet health "
        f"warrant a fundamental score of {fund_score:.1f}/100.\n\n"
        f"Technical & Market Positioning: The primary trend is {technicals.trend_direction.value} "
        f"with immediate support near {technicals.support_level or 'N/A'} and resistance at "
        f"{technicals.resistance_level or 'N/A'}. The benchmark NIFTY regime is {market.trend.value} "
        f"with India VIX at {market.vix_level:.1f}. Recommendation is {recommendation}."
    )

    return EquityResearchReport(
        symbol=symbol,
        fundamental_score=round(fund_score, 1),
        technical_score=round(tech_score, 1),
        market_score=round(mkt_score, 1),
        valuation_score=round(val_score, 1),
        overall_score=overall,
        recommendation=recommendation,
        explanation=explanation,
        risk_factors=risk_factors[:5] or ["General equity market drawdown risk"],
        catalysts=catalysts[:5] or ["Potential sector rotation into high-beta equities"],
        generated_at=datetime.now(),
    )


# ═══════════════════════════════════════════════════════════
# Public Agent Function
# ═══════════════════════════════════════════════════════════

async def analyze_stock(
    symbol: str,
    fundamentals: StockFundamentals,
    technicals: TechnicalAnalysisResult,
    market: MarketRegime,
) -> EquityResearchReport:
    """
    Generate an equity research report for an Indian NSE stock.

    Uses PydanticAI Agent backed by Google Gemini when configured.
    Falls back gracefully to the rule-based quantitative engine when LLM credentials
    are absent, network calls fail, or the agent is unconfigured.
    """
    settings = get_settings()
    has_credentials = _ensure_api_key_env() or settings.has_llm_credentials

    if not has_credentials:
        logger.info(f"No LLM credentials configured. Using rule-based equity research for {symbol}")
        return rule_based_equity_analysis(symbol, fundamentals, technicals, market)

    agent = get_equity_agent()
    if agent is None:
        logger.warning(f"PydanticAI agent unavailable. Using rule-based equity research for {symbol}")
        return rule_based_equity_analysis(symbol, fundamentals, technicals, market)

    # Format technical signals text
    signals_str = "\n".join(
        f"  - {s.name}: {s.signal.value} (value={s.value:.2f}, strength={s.strength:.2f}) {s.description}"
        for s in technicals.signals
    ) or "  - No explicit technical indicators recorded"

    prompt = (
        f"Analyze Indian NSE stock: {symbol} ({fundamentals.company_name or symbol})\n\n"
        f"--- FUNDAMENTAL DATA ---\n"
        f"Sector: {fundamentals.sector or 'N/A'} | Industry: {fundamentals.industry or 'N/A'}\n"
        f"Market Cap: {fundamentals.market_cap_cr or 'N/A'} Cr\n"
        f"ROE: {fundamentals.roe_pct}% | ROCE: {fundamentals.roce_pct}%\n"
        f"P/E Ratio: {fundamentals.pe_ratio} | PEG Ratio: {fundamentals.peg_ratio}\n"
        f"Debt/Equity: {fundamentals.debt_equity} | Interest Coverage: {fundamentals.interest_coverage}\n"
        f"Revenue Growth 3Y: {fundamentals.revenue_growth_3y_pct}% | Profit Growth 3Y: {fundamentals.profit_growth_3y_pct}%\n"
        f"Promoter Pledge: {fundamentals.promoter_pledge_pct}%\n"
        f"Operating Cash Flow Positive 3Y: {fundamentals.operating_cashflow_positive_3y}\n\n"
        f"--- TECHNICAL SIGNALS ---\n"
        f"Technical Score: {technicals.overall_score}/100 | Trend: {technicals.trend_direction.value}\n"
        f"Support: {technicals.support_level} | Resistance: {technicals.resistance_level}\n"
        f"Volume Confirmation: {technicals.volume_confirmation}\n"
        f"Relative Strength vs NIFTY: {technicals.relative_strength_vs_nifty}\n"
        f"Signals:\n{signals_str}\n\n"
        f"--- MARKET REGIME ---\n"
        f"NIFTY Trend: {market.trend.value} | NIFTY Price: {market.nifty_price}\n"
        f"NIFTY Above 200 SMA: {market.nifty_above_200sma}\n"
        f"India VIX: {market.vix_level} ({market.volatility.value})\n"
        f"Market Breadth Strong: {market.breadth_strong} | Advance/Decline: {market.advance_decline_ratio}\n\n"
        f"Generate a comprehensive EquityResearchReport with scores (0-100), recommendation "
        f"(BUY/HOLD/AVOID/REVIEW), multi-paragraph explanation, risk_factors, and catalysts."
    )

    deps = EquityAgentDeps(
        symbol=symbol,
        fundamentals=fundamentals,
        technicals=technicals,
        market=market,
    )

    try:
        logger.info(f"Running PydanticAI equity research agent for {symbol}")
        result = await agent.run(prompt, deps=deps)
        output = getattr(result, "output", getattr(result, "data", None))

        if isinstance(output, EquityResearchReport):
            return output
        elif isinstance(output, dict):
            return EquityResearchReport(**output)

        logger.warning(f"Unexpected agent output type {type(output)}. Falling back to rule-based.")
        return rule_based_equity_analysis(symbol, fundamentals, technicals, market)

    except Exception as exc:
        logger.warning(f"Equity research agent LLM call failed ({exc}). Falling back to rule-based.")
        return rule_based_equity_analysis(symbol, fundamentals, technicals, market)
