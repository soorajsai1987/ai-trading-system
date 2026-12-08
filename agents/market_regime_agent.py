"""
Market Regime Classification AI Agent.

Classifies the prevailing market regime for the Indian NSE/NIFTY index using PydanticAI
Agent with Gemini, falling back to a deterministic rule-based classifier based on
NIFTY vs 200-day SMA, India VIX, and advance/decline breadth when LLM credentials
are not configured or API calls fail.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from loguru import logger

from config.settings import get_settings
from core.models import (
    MarketRegime,
    MarketTrend,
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
# Agent Dependencies
# ═══════════════════════════════════════════════════════════

@dataclass
class MarketRegimeDeps:
    """Context dependencies injected into the Market Regime agent."""

    nifty_price: float
    nifty_sma200: float
    vix: float
    advance_decline: float
    sector_data: dict[str, Any]


# ═══════════════════════════════════════════════════════════
# System Prompt & Agent Setup
# ═══════════════════════════════════════════════════════════

REGIME_SYSTEM_PROMPT = (
    "You are a market analyst classifying the current market regime for NSE/NIFTY. "
    "Based on the provided data, determine if the market is trending up, down, or sideways, "
    "the volatility level, and overall market breadth."
)


def _ensure_api_key_env() -> bool:
    """Ensure Gemini / Google API key is set in environment if available."""
    settings = get_settings()
    if settings.gemini_api_key:
        os.environ.setdefault("GEMINI_API_KEY", settings.gemini_api_key)
        os.environ.setdefault("GOOGLE_API_KEY", settings.gemini_api_key)
        return True
    return bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))


def create_market_regime_agent(model_name: str | None = None) -> Agent[MarketRegimeDeps, MarketRegime] | None:
    """Build and configure the PydanticAI market regime agent."""
    if not HAS_PYDANTIC_AI:
        logger.debug("PydanticAI not installed; market regime agent will use rule-based mode.")
        return None

    settings = get_settings()
    model = model_name or settings.llm_model

    try:
        agent: Agent[MarketRegimeDeps, MarketRegime] = Agent(
            model,
            deps_type=MarketRegimeDeps,
            output_type=MarketRegime,
            system_prompt=REGIME_SYSTEM_PROMPT,
        )

        @agent.tool
        async def get_regime_inputs(ctx: RunContext[MarketRegimeDeps]) -> dict[str, Any]:
            """Retrieve current market indicators including benchmark price, moving average, VIX, and breadth."""
            return {
                "nifty_price": ctx.deps.nifty_price,
                "nifty_sma200": ctx.deps.nifty_sma200,
                "vix": ctx.deps.vix,
                "advance_decline": ctx.deps.advance_decline,
                "sector_data": ctx.deps.sector_data,
            }

        return agent

    except Exception as exc:
        logger.warning(f"Failed to instantiate PydanticAI market regime agent: {exc}")
        return None


# Module-level agent instance
_market_regime_agent: Agent[MarketRegimeDeps, MarketRegime] | None = None


def get_market_regime_agent() -> Agent[MarketRegimeDeps, MarketRegime] | None:
    """Return the singleton market regime agent instance or initialize lazily."""
    global _market_regime_agent
    if _market_regime_agent is None:
        _ensure_api_key_env()
        _market_regime_agent = create_market_regime_agent()
    return _market_regime_agent


# ═══════════════════════════════════════════════════════════
# Rule-Based Fallback
# ═══════════════════════════════════════════════════════════

def rule_based_regime_classification(
    nifty_price: float,
    nifty_sma200: float,
    vix: float,
    advance_decline: float,
    sector_data: dict[str, Any] | None = None,
) -> MarketRegime:
    """
    Deterministic market regime classifier based on quantitative rules.

    Rules:
    - Trend: Determined by NIFTY distance from 200 SMA and advance/decline ratio
    - Volatility: India VIX (<13 Low, 13-18 Medium, 18-24 High, >=24 Extreme)
    - Breadth: Advance/Decline ratio >= 1.0 indicates strong breadth
    - Sector Rotation: Synthesizes top performing and lagging sectoral indices
    """
    logger.info("Running rule-based market regime classification")
    sector_data = sector_data or {}

    # 1. NIFTY vs 200-day Simple Moving Average
    if nifty_sma200 > 0:
        nifty_above_200sma = nifty_price >= nifty_sma200
        sma_diff_pct = ((nifty_price - nifty_sma200) / nifty_sma200) * 100.0
    else:
        nifty_above_200sma = True
        sma_diff_pct = 0.0

    # 2. Trend Classification
    if sma_diff_pct > 2.0 and advance_decline >= 1.1:
        trend = MarketTrend.TRENDING_UP
    elif sma_diff_pct < -2.0 and advance_decline <= 0.9:
        trend = MarketTrend.TRENDING_DOWN
    elif sma_diff_pct > 4.5:
        trend = MarketTrend.TRENDING_UP
    elif sma_diff_pct < -4.5:
        trend = MarketTrend.TRENDING_DOWN
    else:
        trend = MarketTrend.SIDEWAYS

    # 3. Volatility Classification based on India VIX
    if vix < 13.0:
        volatility = VolatilityLevel.LOW
    elif vix < 18.0:
        volatility = VolatilityLevel.MEDIUM
    elif vix < 24.0:
        volatility = VolatilityLevel.HIGH
    else:
        volatility = VolatilityLevel.EXTREME

    # 4. Market Breadth
    breadth_strong = advance_decline >= 1.0

    # 5. Sector Rotation Analysis
    sector_rotation = ""
    if sector_data:
        try:
            # Sort sectors by percentage return if numeric
            valid_sectors = {
                k: float(v) for k, v in sector_data.items()
                if isinstance(v, (int, float)) or (isinstance(v, str) and v.replace(".", "", 1).replace("-", "", 1).isdigit())
            }
            if valid_sectors:
                sorted_sectors = sorted(valid_sectors.items(), key=lambda item: float(item[1]), reverse=True)
                top = [f"{k} ({v:+.1f}%)" for k, v in sorted_sectors[:2]]
                bottom = [f"{k} ({v:+.1f}%)" for k, v in sorted_sectors[-2:]]
                sector_rotation = f"Leaders: {', '.join(top)} | Laggards: {', '.join(bottom)}"
        except Exception as exc:
            logger.debug(f"Could not parse sector data details: {exc}")
            sector_rotation = "Sector rotation data active across key indices"

    if not sector_rotation:
        sector_rotation = "Broad sector participation neutral"

    # 6. Concise Narrative Description
    above_below = "above" if nifty_above_200sma else "below"
    description = (
        f"NIFTY 50 is trading at {nifty_price:,.2f}, {abs(sma_diff_pct):.1f}% {above_below} "
        f"its 200 SMA ({nifty_sma200:,.2f}), establishing a {trend.value} regime. "
        f"Volatility is {volatility.value} with India VIX at {vix:.2f}. "
        f"Market breadth is {'strong' if breadth_strong else 'weak'} "
        f"(A/D: {advance_decline:.2f}). {sector_rotation}."
    )

    return MarketRegime(
        trend=trend,
        volatility=volatility,
        breadth_strong=breadth_strong,
        vix_level=round(vix, 2),
        nifty_price=round(nifty_price, 2),
        nifty_above_200sma=nifty_above_200sma,
        advance_decline_ratio=round(advance_decline, 2),
        sector_rotation=sector_rotation,
        description=description,
        assessed_at=datetime.now(),
    )


# ═══════════════════════════════════════════════════════════
# Public Agent Function
# ═══════════════════════════════════════════════════════════

async def classify_regime(
    nifty_price: float,
    nifty_sma200: float,
    vix: float,
    advance_decline: float,
    sector_data: dict[str, Any] | None = None,
) -> MarketRegime:
    """
    Classify the current market regime for NSE/NIFTY.

    Uses PydanticAI Agent backed by Google Gemini when configured.
    Falls back gracefully to the deterministic rule-based classifier when LLM credentials
    are absent, network calls fail, or the agent is unconfigured.
    """
    sector_data = sector_data or {}
    settings = get_settings()
    has_credentials = _ensure_api_key_env() or settings.has_llm_credentials

    if not has_credentials:
        logger.info("No LLM credentials configured. Using rule-based market regime classification.")
        return rule_based_regime_classification(
            nifty_price=nifty_price,
            nifty_sma200=nifty_sma200,
            vix=vix,
            advance_decline=advance_decline,
            sector_data=sector_data,
        )

    agent = get_market_regime_agent()
    if agent is None:
        logger.warning("PydanticAI agent unavailable. Using rule-based market regime classification.")
        return rule_based_regime_classification(
            nifty_price=nifty_price,
            nifty_sma200=nifty_sma200,
            vix=vix,
            advance_decline=advance_decline,
            sector_data=sector_data,
        )

    sector_summary = ", ".join(f"{k}: {v}" for k, v in sector_data.items()) or "No sector breakdown provided"

    prompt = (
        f"Classify NSE / NIFTY Market Regime:\n\n"
        f"--- BENCHMARK DATA ---\n"
        f"NIFTY 50 Current Price: {nifty_price:,.2f}\n"
        f"NIFTY 200-day Simple Moving Average (SMA200): {nifty_sma200:,.2f}\n"
        f"India VIX: {vix:.2f}\n"
        f"Market Advance/Decline Ratio: {advance_decline:.2f}\n"
        f"Sector Performance:\n{sector_summary}\n\n"
        f"Determine trend (TRENDING_UP / TRENDING_DOWN / SIDEWAYS), "
        f"volatility (LOW / MEDIUM / HIGH / EXTREME), breadth_strong (bool), "
        f"nifty_above_200sma (bool), sector_rotation summary, and an executive description."
    )

    deps = MarketRegimeDeps(
        nifty_price=nifty_price,
        nifty_sma200=nifty_sma200,
        vix=vix,
        advance_decline=advance_decline,
        sector_data=sector_data,
    )

    try:
        logger.info("Running PydanticAI market regime classification agent")
        result = await agent.run(prompt, deps=deps)
        output = getattr(result, "output", getattr(result, "data", None))

        if isinstance(output, MarketRegime):
            return output
        elif isinstance(output, dict):
            return MarketRegime(**output)

        logger.warning(f"Unexpected regime agent output type {type(output)}. Falling back to rule-based.")
        return rule_based_regime_classification(
            nifty_price=nifty_price,
            nifty_sma200=nifty_sma200,
            vix=vix,
            advance_decline=advance_decline,
            sector_data=sector_data,
        )

    except Exception as exc:
        logger.warning(f"Market regime agent LLM call failed ({exc}). Falling back to rule-based.")
        return rule_based_regime_classification(
            nifty_price=nifty_price,
            nifty_sma200=nifty_sma200,
            vix=vix,
            advance_decline=advance_decline,
            sector_data=sector_data,
        )
