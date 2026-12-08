"""
Options Research AI Agent.

Specializes in NIFTY index options on the NSE. Evaluates proposed Iron Condor setups
against prevailing market regime, volatility surface, Greeks, and expiry timeline using
PydanticAI Agent with Gemini, falling back to a rule-based quantitative evaluator
when LLM credentials are not configured or API calls fail.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from loguru import logger

from config.settings import get_settings
from core.models import (
    IronCondorSetup,
    MarketRegime,
    MarketTrend,
    OptionsResearchReport,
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
class OptionsAgentDeps:
    """Context dependencies injected into the Options Research agent."""

    iron_condor: IronCondorSetup
    market: MarketRegime
    vix: float
    volatility_analysis: dict[str, Any]


# ═══════════════════════════════════════════════════════════
# System Prompt & Agent Setup
# ═══════════════════════════════════════════════════════════

OPTIONS_SYSTEM_PROMPT = (
    "You are an expert options strategist specializing in NIFTY index options on NSE. "
    "Evaluate whether the proposed iron condor setup is suitable given current market conditions. "
    "Be conservative and prioritize risk management."
)


def _ensure_api_key_env() -> bool:
    """Ensure Gemini / Google API key is set in environment if available."""
    settings = get_settings()
    if settings.gemini_api_key:
        os.environ.setdefault("GEMINI_API_KEY", settings.gemini_api_key)
        os.environ.setdefault("GOOGLE_API_KEY", settings.gemini_api_key)
        return True
    return bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))


def create_options_agent(model_name: str | None = None) -> Agent[OptionsAgentDeps, OptionsResearchReport] | None:
    """Build and configure the PydanticAI options research agent."""
    if not HAS_PYDANTIC_AI:
        logger.debug("PydanticAI not installed; options agent will use rule-based mode.")
        return None

    settings = get_settings()
    model = model_name or settings.llm_model

    try:
        agent: Agent[OptionsAgentDeps, OptionsResearchReport] = Agent(
            model,
            deps_type=OptionsAgentDeps,
            output_type=OptionsResearchReport,
            system_prompt=OPTIONS_SYSTEM_PROMPT,
        )

        @agent.tool
        async def get_iron_condor_details(ctx: RunContext[OptionsAgentDeps]) -> dict[str, Any]:
            """Retrieve the complete iron condor setup including all four legs and pricing."""
            return ctx.deps.iron_condor.model_dump(mode="json")

        @agent.tool
        async def get_volatility_context(ctx: RunContext[OptionsAgentDeps]) -> dict[str, Any]:
            """Retrieve India VIX level, historical/implied volatility, and market regime."""
            return {
                "vix": ctx.deps.vix,
                "volatility_analysis": ctx.deps.volatility_analysis,
                "market_regime": ctx.deps.market.model_dump(mode="json"),
            }

        return agent

    except Exception as exc:
        logger.warning(f"Failed to instantiate PydanticAI options agent: {exc}")
        return None


# Module-level agent instance
_options_agent: Agent[OptionsAgentDeps, OptionsResearchReport] | None = None


def get_options_agent() -> Agent[OptionsAgentDeps, OptionsResearchReport] | None:
    """Return the singleton options agent instance or initialize lazily."""
    global _options_agent
    if _options_agent is None:
        _ensure_api_key_env()
        _options_agent = create_options_agent()
    return _options_agent


# ═══════════════════════════════════════════════════════════
# Rule-Based Fallback
# ═══════════════════════════════════════════════════════════

def rule_based_options_analysis(
    iron_condor: IronCondorSetup,
    market: MarketRegime,
    vix: float,
    volatility_analysis: dict[str, Any],
) -> OptionsResearchReport:
    """
    Generate a conservative, rule-based options research report for an Iron Condor setup.

    Evaluates:
    - Market regime compatibility (SIDEWAYS is ideal; strong trends penalize)
    - India VIX regime (12-19 optimal for credit & margin safety)
    - Probability of Profit (PoP >= 65% preferred)
    - Days to Expiry (DTE 15-45 ideal for theta decay vs gamma risk)
    - Net Greeks profile (delta-neutrality, positive theta, negative vega)
    - Risk/Reward ratio and breakeven cushions
    """
    logger.info("Running rule-based options research evaluation for Iron Condor")

    risk_warnings: list[str] = []
    suggested_adjustments: list[str] = []

    suitability_score = 50.0

    # 1. Volatility & VIX Evaluation
    iv_pct = float(volatility_analysis.get("iv_percentile", 50.0))
    iv_rank = float(volatility_analysis.get("iv_rank", 50.0))
    hv = float(volatility_analysis.get("historical_volatility", vix))
    avg_iv = float(volatility_analysis.get("implied_volatility", vix))

    if 13.0 <= vix <= 19.0:
        suitability_score += 18.0
        iv_desc = f"India VIX at {vix:.1f} is in the optimal range for credit collection with controlled tail risk."
    elif 11.0 <= vix < 13.0:
        suitability_score += 5.0
        iv_desc = f"India VIX is relatively low at {vix:.1f}. Option premiums are lean, requiring tighter wings."
        risk_warnings.append(f"Low VIX ({vix:.1f}) offers thin premium cushion relative to tail risk.")
        suggested_adjustments.append("Consider narrower wing widths or waiting for an IV spike before entry.")
    elif 19.0 < vix <= 24.0:
        suitability_score -= 5.0
        iv_desc = f"India VIX is elevated at {vix:.1f}. Premium is rich, but intraday swings are wider."
        risk_warnings.append(f"Elevated India VIX ({vix:.1f}) increases odds of testing breakeven levels.")
        suggested_adjustments.append("Widen wings to at least 1.5 standard deviations to absorb wider swings.")
    else:  # vix > 24 or vix < 11
        suitability_score -= 25.0
        iv_desc = f"Extreme volatility environment: VIX at {vix:.1f} ({market.volatility.value})."
        risk_warnings.append(f"Hazardous VIX environment ({vix:.1f}). Iron Condor strategy is not recommended.")

    # IV vs HV premium spread
    if avg_iv > hv + 2.0:
        suitability_score += 8.0
        iv_desc += f" Implied Volatility ({avg_iv:.1f}%) trades at a premium over Historical Volatility ({hv:.1f}%), favoring option sellers."
    elif avg_iv < hv - 2.0:
        suitability_score -= 8.0
        risk_warnings.append(f"IV ({avg_iv:.1f}%) is underpriced relative to recent HV ({hv:.1f}%).")

    # 2. Market Trend Alignment
    if market.trend == MarketTrend.SIDEWAYS:
        suitability_score += 20.0
    elif market.trend == MarketTrend.TRENDING_UP:
        suitability_score -= 10.0
        risk_warnings.append("NIFTY is trending upward; call wing is vulnerable to breach.")
        suggested_adjustments.append("Shift short call strike further OTM or introduce an upward delta bias.")
    elif market.trend == MarketTrend.TRENDING_DOWN:
        suitability_score -= 15.0
        risk_warnings.append("NIFTY is in a confirmed downtrend; put wing is at heightened breach risk.")
        suggested_adjustments.append("Shift short put strike further OTM or delay entry until momentum stabilizes.")

    # 3. Probability of Profit (PoP)
    pop = iron_condor.probability_of_profit
    if pop >= 0.70:
        suitability_score += 15.0
    elif pop >= 0.60:
        suitability_score += 5.0
    else:
        suitability_score -= 15.0
        risk_warnings.append(f"Estimated Probability of Profit is marginal at {pop * 100:.1f}%.")
        suggested_adjustments.append("Sell strikes further out-of-the-money to increase PoP above 68%.")

    # 4. Days to Expiry (DTE)
    dte = iron_condor.days_to_expiry
    if 18 <= dte <= 45:
        suitability_score += 12.0
    elif 10 <= dte < 18:
        suitability_score += 5.0
    elif dte < 7:
        suitability_score -= 15.0
        risk_warnings.append(f"Short expiry window ({dte} DTE) exposes position to sharp gamma risk.")
        suggested_adjustments.append("Consider rolling out to next weekly/monthly contract with >= 15 DTE.")
    elif dte > 50:
        suitability_score -= 5.0
        suggested_adjustments.append("Theta decay is sluggish beyond 45 DTE; consider shorter duration.")

    # 5. Risk-Reward Structure
    if iron_condor.max_loss > 0 and iron_condor.max_profit > 0:
        loss_to_profit_ratio = iron_condor.max_loss / iron_condor.max_profit
        if loss_to_profit_ratio > 4.0:
            suitability_score -= 10.0
            risk_warnings.append(
                f"Asymmetric risk-to-reward: Max Loss (INR {iron_condor.max_loss:,.0f}) is "
                f"{loss_to_profit_ratio:.1f}x of Max Profit (INR {iron_condor.max_profit:,.0f})."
            )
        elif loss_to_profit_ratio <= 2.5:
            suitability_score += 8.0

    # 6. Greeks Aggregation
    sc = iron_condor.short_call
    lc = iron_condor.long_call
    sp = iron_condor.short_put
    lp = iron_condor.long_put
    qty = iron_condor.lot_size

    # Position delta: short call (-), long call (+), short put (+), long put (-)
    # Put deltas are negative; shorting a put yields positive delta: -1 * (-delta) = +delta
    net_delta = (-sc.delta + lc.delta - sp.delta + lp.delta) * qty
    net_theta = (abs(sc.theta) - abs(lc.theta) + abs(sp.theta) - abs(lp.theta)) * qty
    net_vega = (-abs(sc.vega) + abs(lc.vega) - abs(sp.vega) + abs(lp.vega)) * qty
    net_gamma = (-abs(sc.gamma) + abs(lc.gamma) - abs(sp.gamma) + abs(lp.gamma)) * qty

    greeks_summary = (
        f"Net Greeks (per setup): Delta={net_delta:+.2f}, "
        f"Theta={net_theta:+.1f} INR/day, "
        f"Vega={net_vega:+.1f} INR/% IV, "
        f"Gamma={net_gamma:+.4f}. "
        f"Upper Breakeven: {iron_condor.upper_breakeven:,.0f}, "
        f"Lower Breakeven: {iron_condor.lower_breakeven:,.0f}."
    )

    if abs(net_delta) > 0.15:
        risk_warnings.append(f"Position has directional delta bias ({net_delta:+.2f}). Re-center strikes.")

    # Clamp suitability score
    suitability_score = round(max(0.0, min(100.0, suitability_score)), 1)

    # Recommendation
    if suitability_score >= 68.0 and vix <= 22.0 and market.trend != MarketTrend.TRENDING_DOWN:
        recommendation = "ENTER"
    elif suitability_score >= 48.0:
        recommendation = "WAIT"
    else:
        recommendation = "AVOID"

    # Default adjustments if none added
    if not suggested_adjustments:
        suggested_adjustments = [
            "Target early profit taking at 50% of maximum credit.",
            "Establish a stop-loss at 1.5x of net premium received.",
            "Close or adjust if underlying reaches within 0.5% of either short strike.",
        ]

    return OptionsResearchReport(
        strategy_type="IRON_CONDOR",
        suitability_score=suitability_score,
        iv_analysis=iv_desc,
        greeks_summary=greeks_summary,
        recommendation=recommendation,
        risk_warnings=risk_warnings[:5] or ["Standard tail-risk inherent to multi-leg short options"],
        suggested_adjustments=suggested_adjustments[:4],
        generated_at=datetime.now(),
    )


# ═══════════════════════════════════════════════════════════
# Public Agent Function
# ═══════════════════════════════════════════════════════════

async def analyze_options_setup(
    iron_condor: IronCondorSetup,
    market: MarketRegime,
    vix: float,
    volatility_analysis: dict[str, Any],
) -> OptionsResearchReport:
    """
    Evaluate suitability of a proposed NIFTY Iron Condor options setup.

    Uses PydanticAI Agent backed by Google Gemini when configured.
    Falls back gracefully to the rule-based evaluator when LLM credentials
    are absent, network calls fail, or the agent is unconfigured.
    """
    settings = get_settings()
    has_credentials = _ensure_api_key_env() or settings.has_llm_credentials

    if not has_credentials:
        logger.info("No LLM credentials configured. Using rule-based options research evaluation.")
        return rule_based_options_analysis(iron_condor, market, vix, volatility_analysis)

    agent = get_options_agent()
    if agent is None:
        logger.warning("PydanticAI agent unavailable. Using rule-based options research evaluation.")
        return rule_based_options_analysis(iron_condor, market, vix, volatility_analysis)

    sc = iron_condor.short_call
    lc = iron_condor.long_call
    sp = iron_condor.short_put
    lp = iron_condor.long_put

    prompt = (
        f"Evaluate NIFTY Iron Condor Options Setup:\n\n"
        f"--- SETUP CONFIGURATION ---\n"
        f"Call Wing: Short {sc.strike} CE (prem: {sc.premium}, IV: {sc.iv}%, delta: {sc.delta}) "
        f"/ Long {lc.strike} CE (prem: {lc.premium}, IV: {lc.iv}%, delta: {lc.delta})\n"
        f"Put Wing: Short {sp.strike} PE (prem: {sp.premium}, IV: {sp.iv}%, delta: {sp.delta}) "
        f"/ Long {lp.strike} PE (prem: {lp.premium}, IV: {lp.iv}%, delta: {lp.delta})\n"
        f"Net Credit: INR {iron_condor.net_credit:,.2f} | Max Profit: INR {iron_condor.max_profit:,.2f}\n"
        f"Max Loss: INR {iron_condor.max_loss:,.2f} | Lot Size: {iron_condor.lot_size}\n"
        f"Upper Breakeven: {iron_condor.upper_breakeven:,.1f} | Lower Breakeven: {iron_condor.lower_breakeven:,.1f}\n"
        f"Probability of Profit (PoP): {iron_condor.probability_of_profit * 100:.1f}%\n"
        f"Days to Expiry (DTE): {iron_condor.days_to_expiry} days\n\n"
        f"--- MARKET & VOLATILITY ENVIRONMENT ---\n"
        f"NIFTY Spot: {market.nifty_price:,.1f} | NIFTY Trend: {market.trend.value}\n"
        f"India VIX: {vix:.2f} ({market.volatility.value})\n"
        f"IV Percentile: {volatility_analysis.get('iv_percentile', 'N/A')} | "
        f"IV Rank: {volatility_analysis.get('iv_rank', 'N/A')}\n"
        f"Implied Volatility: {volatility_analysis.get('implied_volatility', 'N/A')}% | "
        f"Historical Volatility: {volatility_analysis.get('historical_volatility', 'N/A')}%\n\n"
        f"Evaluate suitability_score (0-100), detailed iv_analysis, greeks_summary, "
        f"recommendation (ENTER/WAIT/AVOID), risk_warnings, and suggested_adjustments."
    )

    deps = OptionsAgentDeps(
        iron_condor=iron_condor,
        market=market,
        vix=vix,
        volatility_analysis=volatility_analysis,
    )

    try:
        logger.info("Running PydanticAI options research agent")
        result = await agent.run(prompt, deps=deps)
        output = getattr(result, "output", getattr(result, "data", None))

        if isinstance(output, OptionsResearchReport):
            return output
        elif isinstance(output, dict):
            return OptionsResearchReport(**output)

        logger.warning(f"Unexpected options agent output type {type(output)}. Falling back to rule-based.")
        return rule_based_options_analysis(iron_condor, market, vix, volatility_analysis)

    except Exception as exc:
        logger.warning(f"Options research agent LLM call failed ({exc}). Falling back to rule-based.")
        return rule_based_options_analysis(iron_condor, market, vix, volatility_analysis)
