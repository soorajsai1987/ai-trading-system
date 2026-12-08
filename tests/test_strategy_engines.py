"""
Comprehensive tests for all Strategy Engines:
- StockScreener (Quality, Growth, Solvency, Missing Data Handling)
- TechnicalAnalyzer (Indicators, Signals, Scoring)
- SwingStrategy (Proposal generation, ATR sizing, Invalidation)
- VolatilityAnalyzer (VIX Percentile, HV Ratio, Regime Classification, IC suitability)
- GreeksAnalyzer (Black-Scholes pricing, net Greeks, Scenarios, Theta Decay)
- IronCondorStrategy (Strike selection, Lot size 75, POP, 50% profit target rule)
"""
from __future__ import annotations

from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import pytest

from core.models import (
    Exchange,
    MarketRegime,
    MarketTrend,
    OptionType,
    OptionsLeg,
    StockFundamentals,
    StrategySource,
    TradeDirection,
    VolatilityLevel,
)
from strategies.equity.stock_screener import ScreenerCriteria, StockScreener
from strategies.equity.swing_strategy import SwingStrategy
from strategies.equity.technical_signals import TechnicalAnalyzer
from strategies.options.greeks_analysis import GreeksAnalyzer
from strategies.options.iron_condor import IronCondorStrategy
from strategies.options.volatility_analysis import VolatilityAnalyzer


# ═══════════════════════════════════════════════════════════════════
# 1. Stock Screener Tests
# ═══════════════════════════════════════════════════════════════════

def test_stock_screener_passes_high_quality_stock() -> None:
    """Verify that a stock meeting all criteria passes the screen and scores high."""
    screener = StockScreener()

    good_stock = StockFundamentals(
        symbol="EXCELLENT_LTD",
        company_name="Excellent Industries",
        market_cap_cr=25000.0,
        revenue_growth_3y_pct=22.0,
        profit_growth_3y_pct=24.0,
        eps_growth_pct=21.0,
        roe_pct=22.5,
        roce_pct=26.0,
        debt_equity=0.15,
        promoter_pledge_pct=0.0,
        pe_ratio=24.0,
        peg_ratio=1.1,
        interest_coverage=12.0,
        operating_cashflow_positive_3y=True,
    )

    passed = screener.screen_stocks([good_stock])
    assert len(passed) == 1
    assert passed[0].symbol == "EXCELLENT_LTD"

    score = screener.score_fundamental_quality(good_stock)
    assert 70.0 <= score <= 100.0


def test_stock_screener_fails_violating_criteria() -> None:
    """Verify that failing any quantitative filter disqualifies the stock."""
    screener = StockScreener()

    # High debt & poor ROE
    bad_stock = StockFundamentals(
        symbol="HIGH_DEBT_LTD",
        company_name="High Debt Corp",
        market_cap_cr=15000.0,
        revenue_growth_3y_pct=16.0,
        profit_growth_3y_pct=16.0,
        eps_growth_pct=16.0,
        roe_pct=12.0,  # Below 18% threshold
        roce_pct=14.0,  # Below 20% threshold
        debt_equity=1.8,  # Exceeds 0.5 threshold
        promoter_pledge_pct=15.0,  # Exceeds 5% threshold
        pe_ratio=45.0,  # Exceeds 35
        peg_ratio=2.2,  # Exceeds 1.5
        interest_coverage=2.0,  # Below 5.0
        operating_cashflow_positive_3y=False,
    )

    passed = screener.screen_stocks([bad_stock])
    assert len(passed) == 0

    eval_res = screener.evaluate_stock(bad_stock)
    assert not eval_res.passed
    assert len(eval_res.failed_filters) > 0


def test_stock_screener_flags_missing_data_for_review() -> None:
    """Missing critical metrics must NOT auto-pass; they must be flagged for review."""
    screener = StockScreener()

    incomplete_stock = StockFundamentals(
        symbol="INCOMPLETE_LTD",
        company_name="Incomplete Data Co",
        market_cap_cr=20000.0,
        revenue_growth_3y_pct=20.0,
        profit_growth_3y_pct=None,  # Missing critical field
        eps_growth_pct=18.0,
        roe_pct=22.0,
        roce_pct=None,  # Missing critical field
        debt_equity=0.2,
        promoter_pledge_pct=0.0,
        pe_ratio=22.0,
        peg_ratio=1.0,
        interest_coverage=8.0,
        operating_cashflow_positive_3y=True,
    )

    passed = screener.screen_stocks([incomplete_stock])
    # Must NOT auto-pass
    assert len(passed) == 0

    flagged = screener.get_flagged_for_review()
    assert len(flagged) == 1
    assert flagged[0].symbol == "INCOMPLETE_LTD"
    assert "profit_growth_3y_pct" in flagged[0].missing_fields
    assert "roce_pct" in flagged[0].missing_fields


# ═══════════════════════════════════════════════════════════════════
# 2. Swing Strategy Tests
# ═══════════════════════════════════════════════════════════════════

def test_swing_strategy_generates_proposal() -> None:
    """Verify SwingStrategy creates valid TradeProposal with 2:1+ RR and ATR stop loss."""
    strategy = SwingStrategy(min_combined_score=65.0)

    # 60 days of synthetic bullish data
    n_bars = 60
    dates = pd.date_range("2024-01-01", periods=n_bars, freq="B")
    base = 1000.0
    closes = [base + (i * 8.0) for i in range(n_bars)]
    highs = [c + 12.0 for c in closes]
    lows = [c - 8.0 for c in closes]
    opens = [c - 2.0 for c in closes]
    volumes = [1_000_000 + (i * 15_000) for i in range(n_bars)]

    df = pd.DataFrame({
        "open": opens, "high": highs, "low": lows, "close": closes, "volume": volumes
    }, index=dates)

    stock = StockFundamentals(
        symbol="GROWTH_STAR",
        market_cap_cr=35000.0,
        revenue_growth_3y_pct=25.0,
        profit_growth_3y_pct=28.0,
        eps_growth_pct=26.0,
        roe_pct=24.0,
        roce_pct=28.0,
        debt_equity=0.05,
        promoter_pledge_pct=0.0,
        pe_ratio=22.0,
        peg_ratio=0.8,
        interest_coverage=25.0,
        operating_cashflow_positive_3y=True,
    )

    market_regime = MarketRegime(
        trend=MarketTrend.TRENDING_UP,
        volatility=VolatilityLevel.MEDIUM,
        vix_level=14.5,
    )

    proposals = strategy.generate_proposals(
        screened_stocks=[stock],
        market_regime=market_regime,
        historical_data={"GROWTH_STAR": df},
    )

    assert len(proposals) == 1
    p = proposals[0]

    assert p.symbol == "GROWTH_STAR"
    assert p.direction == TradeDirection.BUY
    assert p.strategy_source == StrategySource.EQUITY_SWING
    assert p.entry_price > 0
    assert p.stop_loss < p.entry_price
    assert p.target_price > p.entry_price
    assert p.risk_reward_ratio >= 2.0
    assert p.quantity > 0
    assert p.risk_amount > 0
    assert len(p.invalidation_conditions) > 0


# ═══════════════════════════════════════════════════════════════════
# 3. Volatility Analysis Tests
# ═══════════════════════════════════════════════════════════════════

def test_volatility_analyzer_regime() -> None:
    """Verify VIX regime classification, percentile calculation, and condor suitability."""
    analyzer = VolatilityAnalyzer()

    # Simulated 252 days of VIX between 11 and 20 (median ~14.5)
    hist_vix = [12.0 + (i % 8) * 1.0 for i in range(252)]

    res = analyzer.analyze_regime(
        vix=15.5,
        historical_vix_data=hist_vix,
    )

    assert res["vix"] == 15.5
    assert res["regime"] == VolatilityLevel.MEDIUM
    assert 40.0 <= res["iv_percentile"] <= 75.0
    assert res["hv_ratio"] > 0.0
    assert "suitability_assessment" in res
    assert isinstance(res["iron_condor_favorable"], bool)


# ═══════════════════════════════════════════════════════════════════
# 4. Greeks Analysis Tests
# ═══════════════════════════════════════════════════════════════════

def test_black_scholes_pricing_and_greeks() -> None:
    """Verify Black-Scholes formulas for Call and Put options."""
    analyzer = GreeksAnalyzer(risk_free_rate=0.065)

    spot = 24000.0
    strike = 24000.0  # ATM
    t_years = 30 / 365.0
    iv = 0.15  # 15% IV

    call_price = analyzer.black_scholes_price(spot, strike, t_years, iv, OptionType.CE)
    put_price = analyzer.black_scholes_price(spot, strike, t_years, iv, OptionType.PE)

    assert call_price > 0.0
    assert put_price > 0.0
    # Put-Call parity approximately: Call - Put ≈ Spot - Strike * exp(-r*T)
    discount = np.exp(-0.065 * t_years)
    assert abs((call_price - put_price) - (spot - strike * discount)) < 1.0

    call_greeks = analyzer.calculate_greeks(spot, strike, t_years, iv, OptionType.CE)
    put_greeks = analyzer.calculate_greeks(spot, strike, t_years, iv, OptionType.PE)

    # ATM Call delta ~ 0.50 - 0.55
    assert 0.48 <= call_greeks["delta"] <= 0.58
    # ATM Put delta ~ -0.42 to -0.52
    assert -0.52 <= put_greeks["delta"] <= -0.42
    # Gamma should be positive and equal
    assert call_greeks["gamma"] > 0
    assert abs(call_greeks["gamma"] - put_greeks["gamma"]) < 1e-6
    # Theta should be negative for buyers
    assert call_greeks["theta"] < 0
    assert put_greeks["theta"] < 0
    # Vega should be positive and equal
    assert call_greeks["vega"] > 0
    assert abs(call_greeks["vega"] - put_greeks["vega"]) < 1e-4


def test_position_greeks_and_scenarios() -> None:
    """Verify multi-leg net Greeks and scenario simulation."""
    analyzer = GreeksAnalyzer()

    # Construct a bull call spread (Buy 24000 CE, Sell 24200 CE)
    long_call = OptionsLeg(
        strike=24000.0,
        option_type=OptionType.CE,
        direction=TradeDirection.BUY,
        quantity=75,
        premium=250.0,
        iv=0.15,
        delta=0.52,
        gamma=0.0003,
        theta=-15.0,
        vega=18.0,
    )
    short_call = OptionsLeg(
        strike=24200.0,
        option_type=OptionType.CE,
        direction=TradeDirection.SELL,
        quantity=75,
        premium=150.0,
        iv=0.145,
        delta=0.35,
        gamma=0.00025,
        theta=-12.0,
        vega=14.0,
    )

    net_greeks = analyzer.calculate_position_greeks([long_call, short_call])
    # Net delta: (0.52 - 0.35) * 75 = 0.17 * 75 = 12.75
    assert net_greeks["net_delta"] > 0
    # Net debit: (-250 + 150) * 75 = -7500
    assert net_greeks["net_credit_debit"] == -7500.0

    scenarios = analyzer.scenario_analysis(
        legs=[long_call, short_call],
        spot_price=24000.0,
        spot_changes=[-2.0, 0.0, 2.0],
        days_forward=0,
    )
    assert len(scenarios) == 3
    # Bull spread profits when spot moves up (+2%) and loses when spot drops (-2%)
    assert scenarios[2]["net_pnl"] > scenarios[0]["net_pnl"]


# ═══════════════════════════════════════════════════════════════════
# 5. Iron Condor Strategy Tests
# ═══════════════════════════════════════════════════════════════════

def test_iron_condor_find_setup_and_proposal() -> None:
    """Verify IronCondorStrategy selects strikes, calculates wings, and creates TradeProposal."""
    strategy = IronCondorStrategy(lot_size=75)

    spot = 24000.0
    vix = 15.0
    dte = 7

    # Synthetic options chain with 50-point intervals around 24000
    strikes = list(range(23200, 24850, 50))
    chain: list[dict] = []
    g_analyzer = GreeksAnalyzer()

    for s in strikes:
        g_ce = g_analyzer.calculate_greeks(spot, float(s), dte / 365.0, 0.15, OptionType.CE)
        g_pe = g_analyzer.calculate_greeks(spot, float(s), dte / 365.0, 0.15, OptionType.PE)
        chain.append({
            "strike": float(s),
            "ce_ltp": max(1.0, round(g_analyzer.black_scholes_price(spot, float(s), dte / 365.0, 0.15, OptionType.CE), 2)),
            "ce_iv": 15.0,
            "ce_delta": g_ce["delta"],
            "ce_gamma": g_ce["gamma"],
            "ce_theta": g_ce["theta"],
            "ce_vega": g_ce["vega"],
            "pe_ltp": max(1.0, round(g_analyzer.black_scholes_price(spot, float(s), dte / 365.0, 0.15, OptionType.PE), 2)),
            "pe_iv": 15.0,
            "pe_delta": g_pe["delta"],
            "pe_gamma": g_pe["gamma"],
            "pe_theta": g_pe["theta"],
            "pe_vega": g_pe["vega"],
        })

    setup = strategy.find_setup(
        options_chain=chain,
        spot_price=spot,
        vix=vix,
        days_to_expiry=dte,
    )

    assert setup is not None
    assert setup.lot_size == 75
    assert setup.net_credit > 0
    assert setup.max_profit == setup.net_credit
    assert setup.max_loss > 0
    assert setup.upper_breakeven > setup.short_call.strike
    assert setup.lower_breakeven < setup.short_put.strike
    assert 0.50 <= setup.probability_of_profit <= 0.95

    # Wing sanity checks
    assert setup.long_put.strike < setup.short_put.strike < spot
    assert setup.long_call.strike > setup.short_call.strike > spot

    # Test proposal generation
    market_regime = MarketRegime(
        trend=MarketTrend.SIDEWAYS,
        volatility=VolatilityLevel.MEDIUM,
        vix_level=15.0,
    )

    proposal = strategy.generate_proposal(setup, market_regime)
    assert proposal.symbol == "NIFTY"
    assert proposal.strategy_source == StrategySource.OPTIONS_IRON_CONDOR
    assert proposal.direction == TradeDirection.SELL
    assert proposal.quantity == 75
    assert proposal.risk_amount == setup.max_loss
    assert proposal.iron_condor is not None
    assert len(proposal.options_legs) == 4
    # Profit booking rule: exit at 50% credit
    expected_target = round((setup.net_credit / setup.lot_size) * 0.50, 2)
    assert proposal.target_price == expected_target
