"""
Unit tests for AI Agents in the AI Trading Intelligence System.

Tests cover:
- agents/equity_research_agent.py
- agents/options_research_agent.py
- agents/market_regime_agent.py
- agents/trade_review_agent.py
- agents/__init__.py package exports
"""
from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from agents import (
    TradeReviewResult,
    analyze_options_setup,
    analyze_stock,
    classify_regime,
    review_proposal,
    rule_based_equity_analysis,
    rule_based_options_analysis,
    rule_based_regime_classification,
    rule_based_trade_review,
)
from core.models import (
    EquityResearchReport,
    Exchange,
    IronCondorSetup,
    MarketRegime,
    MarketTrend,
    OptionType,
    OptionsLeg,
    OptionsResearchReport,
    SignalStrength,
    StockFundamentals,
    StrategySource,
    TechnicalAnalysisResult,
    TechnicalSignal,
    TradeDirection,
    TradeProposal,
    VolatilityLevel,
)


# ═══════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════

@pytest.fixture
def mock_market_regime() -> MarketRegime:
    return MarketRegime(
        trend=MarketTrend.TRENDING_UP,
        volatility=VolatilityLevel.MEDIUM,
        breadth_strong=True,
        vix_level=15.5,
        nifty_price=24500.0,
        nifty_above_200sma=True,
        advance_decline_ratio=1.45,
        sector_rotation="Leaders: NIFTY IT (+1.8%), NIFTY AUTO (+1.2%)",
        description="NIFTY is trading 5.2% above 200 SMA in a bullish regime.",
    )


@pytest.fixture
def mock_stock_fundamentals() -> StockFundamentals:
    return StockFundamentals(
        symbol="RELIANCE",
        company_name="Reliance Industries Limited",
        market_cap_cr=1950000.0,
        revenue_growth_3y_pct=16.5,
        profit_growth_3y_pct=19.2,
        eps_growth_pct=18.0,
        roe_pct=16.8,
        roce_pct=17.5,
        debt_equity=0.42,
        promoter_pledge_pct=0.0,
        pe_ratio=24.5,
        peg_ratio=1.1,
        interest_coverage=7.8,
        operating_cashflow_positive_3y=True,
        sector="Energy & Conglomerate",
        industry="Oil & Gas / Retail / Telecom",
    )


@pytest.fixture
def mock_technical_analysis() -> TechnicalAnalysisResult:
    return TechnicalAnalysisResult(
        symbol="RELIANCE",
        signals=[
            TechnicalSignal(
                name="RSI_14",
                value=58.5,
                signal=SignalStrength.BULLISH,
                strength=0.75,
                description="RSI in bullish expansion zone above 55",
            ),
            TechnicalSignal(
                name="EMA_20_CROSS",
                value=2810.0,
                signal=SignalStrength.STRONG_BULLISH,
                strength=0.85,
                description="Price closed above 20-day EMA with expanding volume",
            ),
        ],
        overall_score=78.0,
        trend_direction=MarketTrend.TRENDING_UP,
        support_level=2750.0,
        resistance_level=2950.0,
        relative_strength_vs_nifty=1.2,
        volume_confirmation=True,
    )


# ═══════════════════════════════════════════════════════════
# Equity Research Agent Tests
# ═══════════════════════════════════════════════════════════

class TestEquityResearchAgent:
    """Tests for Equity Research Agent and rule-based fallback."""

    def test_rule_based_equity_analysis_bullish(
        self,
        mock_stock_fundamentals: StockFundamentals,
        mock_technical_analysis: TechnicalAnalysisResult,
        mock_market_regime: MarketRegime,
    ):
        report = rule_based_equity_analysis(
            symbol="RELIANCE",
            fundamentals=mock_stock_fundamentals,
            technicals=mock_technical_analysis,
            market=mock_market_regime,
        )

        assert isinstance(report, EquityResearchReport)
        assert report.symbol == "RELIANCE"
        assert 0.0 <= report.fundamental_score <= 100.0
        assert 0.0 <= report.technical_score <= 100.0
        assert 0.0 <= report.valuation_score <= 100.0
        assert 0.0 <= report.market_score <= 100.0
        assert 0.0 <= report.overall_score <= 100.0
        assert report.recommendation in ("BUY", "HOLD", "AVOID", "REVIEW")
        assert len(report.explanation) > 50
        assert len(report.catalysts) > 0

    def test_rule_based_equity_analysis_bearish_deterioration(
        self,
        mock_market_regime: MarketRegime,
    ):
        weak_fundamentals = StockFundamentals(
            symbol="WEAKCO",
            company_name="Weak Corp",
            market_cap_cr=500.0,
            revenue_growth_3y_pct=-8.0,
            profit_growth_3y_pct=-25.0,
            roe_pct=3.5,
            roce_pct=4.0,
            debt_equity=2.8,
            promoter_pledge_pct=45.0,
            pe_ratio=75.0,
            peg_ratio=3.5,
            interest_coverage=1.2,
            operating_cashflow_positive_3y=False,
        )
        weak_technicals = TechnicalAnalysisResult(
            symbol="WEAKCO",
            overall_score=25.0,
            trend_direction=MarketTrend.TRENDING_DOWN,
            volume_confirmation=False,
            relative_strength_vs_nifty=-2.5,
        )

        report = rule_based_equity_analysis(
            symbol="WEAKCO",
            fundamentals=weak_fundamentals,
            technicals=weak_technicals,
            market=mock_market_regime,
        )

        assert report.recommendation in ("AVOID", "REVIEW")
        assert report.overall_score < 50.0
        assert len(report.risk_factors) >= 3

    @pytest.mark.asyncio
    async def test_analyze_stock_public_api(
        self,
        mock_stock_fundamentals: StockFundamentals,
        mock_technical_analysis: TechnicalAnalysisResult,
        mock_market_regime: MarketRegime,
    ):
        report = await analyze_stock(
            symbol="RELIANCE",
            fundamentals=mock_stock_fundamentals,
            technicals=mock_technical_analysis,
            market=mock_market_regime,
        )
        assert isinstance(report, EquityResearchReport)
        assert report.symbol == "RELIANCE"
        assert report.overall_score > 0


# ═══════════════════════════════════════════════════════════
# Options Research Agent Tests
# ═══════════════════════════════════════════════════════════

class TestOptionsResearchAgent:
    """Tests for Options Research Agent and rule-based fallback."""

    def test_rule_based_options_analysis_optimal(
        self,
        sample_options_proposal: TradeProposal,
        mock_market_regime: MarketRegime,
    ):
        assert sample_options_proposal.iron_condor is not None
        condor = sample_options_proposal.iron_condor

        # Modify market regime to SIDEWAYS for ideal condor test
        market = mock_market_regime.model_copy(update={"trend": MarketTrend.SIDEWAYS, "vix_level": 14.8})
        vol_analysis = {
            "iv_percentile": 62.0,
            "iv_rank": 58.0,
            "historical_volatility": 13.5,
            "implied_volatility": 16.0,
        }

        report = rule_based_options_analysis(
            iron_condor=condor,
            market=market,
            vix=14.8,
            volatility_analysis=vol_analysis,
        )

        assert isinstance(report, OptionsResearchReport)
        assert report.strategy_type == "IRON_CONDOR"
        assert 0.0 <= report.suitability_score <= 100.0
        assert report.recommendation in ("ENTER", "WAIT", "AVOID")
        assert "Net Greeks" in report.greeks_summary
        assert len(report.suggested_adjustments) > 0

    def test_rule_based_options_analysis_high_vix_warning(
        self,
        sample_options_proposal: TradeProposal,
        mock_market_regime: MarketRegime,
    ):
        condor = sample_options_proposal.iron_condor
        market = mock_market_regime.model_copy(update={"trend": MarketTrend.TRENDING_DOWN, "vix_level": 28.5})

        report = rule_based_options_analysis(
            iron_condor=condor,
            market=market,
            vix=28.5,
            volatility_analysis={"iv_percentile": 92.0, "iv_rank": 89.0},
        )

        assert report.recommendation == "AVOID"
        assert any("VIX" in w for w in report.risk_warnings)

    @pytest.mark.asyncio
    async def test_analyze_options_setup_public_api(
        self,
        sample_options_proposal: TradeProposal,
        mock_market_regime: MarketRegime,
    ):
        condor = sample_options_proposal.iron_condor
        report = await analyze_options_setup(
            iron_condor=condor,
            market=mock_market_regime,
            vix=15.5,
            volatility_analysis={"iv_percentile": 55.0},
        )
        assert isinstance(report, OptionsResearchReport)
        assert report.suitability_score >= 0.0


# ═══════════════════════════════════════════════════════════
# Market Regime Agent Tests
# ═══════════════════════════════════════════════════════════

class TestMarketRegimeAgent:
    """Tests for Market Regime Agent and rule-based classifier."""

    def test_rule_based_regime_classification_uptrend(self):
        regime = rule_based_regime_classification(
            nifty_price=24800.0,
            nifty_sma200=23500.0,  # ~5.5% above
            vix=14.2,
            advance_decline=1.6,
            sector_data={"NIFTY_IT": 2.1, "NIFTY_AUTO": 1.4, "NIFTY_PHARMA": -0.5},
        )

        assert isinstance(regime, MarketRegime)
        assert regime.trend == MarketTrend.TRENDING_UP
        assert regime.volatility == VolatilityLevel.MEDIUM
        assert regime.breadth_strong is True
        assert regime.nifty_above_200sma is True
        assert "Leaders" in regime.sector_rotation
        assert len(regime.description) > 30

    def test_rule_based_regime_classification_downtrend_extreme_vix(self):
        regime = rule_based_regime_classification(
            nifty_price=22000.0,
            nifty_sma200=23500.0,  # -6.3% below
            vix=27.5,
            advance_decline=0.45,
            sector_data={"NIFTY_BANK": -3.2, "NIFTY_METAL": -2.8},
        )

        assert regime.trend == MarketTrend.TRENDING_DOWN
        assert regime.volatility == VolatilityLevel.EXTREME
        assert regime.breadth_strong is False
        assert regime.nifty_above_200sma is False

    @pytest.mark.asyncio
    async def test_classify_regime_public_api(self):
        regime = await classify_regime(
            nifty_price=24200.0,
            nifty_sma200=23800.0,
            vix=15.0,
            advance_decline=1.1,
            sector_data={"NIFTY_IT": 0.8},
        )
        assert isinstance(regime, MarketRegime)
        assert regime.nifty_price == 24200.0


# ═══════════════════════════════════════════════════════════
# Trade Review Agent Tests
# ═══════════════════════════════════════════════════════════

class TestTradeReviewAgent:
    """Tests for Trade Review Agent and second-opinion auditor."""

    def test_rule_based_trade_review_clean_proposal(
        self,
        sample_trade_proposal: TradeProposal,
        mock_market_regime: MarketRegime,
    ):
        result = rule_based_trade_review(
            proposal=sample_trade_proposal,
            research_report=None,
            market=mock_market_regime,
        )

        assert isinstance(result, TradeReviewResult)
        assert result.approved is True
        assert result.confidence >= 0.60
        assert "PROPOSAL APPROVED" in result.summary

    def test_rule_based_trade_review_fatal_flaws(
        self,
        sample_trade_proposal: TradeProposal,
        mock_market_regime: MarketRegime,
    ):
        # Stop loss above entry for BUY
        flawed = sample_trade_proposal.model_copy(
            update={"stop_loss": 2900.0, "entry_price": 2800.0}
        )
        result = rule_based_trade_review(
            proposal=flawed,
            research_report=None,
            market=mock_market_regime,
        )

        assert result.approved is False
        assert any("stop-loss" in c.lower() for c in result.concerns)

    def test_rule_based_trade_review_with_research_report(
        self,
        sample_trade_proposal: TradeProposal,
        mock_market_regime: MarketRegime,
    ):
        avoid_report = EquityResearchReport(
            symbol="RELIANCE",
            fundamental_score=35.0,
            technical_score=40.0,
            market_score=50.0,
            valuation_score=30.0,
            overall_score=38.0,
            recommendation="AVOID",
            explanation="Poor risk-reward setup with deterioration in operational metrics.",
            risk_factors=["Severe debt burden", "Underperforming peers"],
        )

        result = rule_based_trade_review(
            proposal=sample_trade_proposal,
            research_report=avoid_report,
            market=mock_market_regime,
        )

        assert result.approved is False
        assert any("AVOID" in c for c in result.concerns)

    @pytest.mark.asyncio
    async def test_review_proposal_public_api(
        self,
        sample_trade_proposal: TradeProposal,
        mock_market_regime: MarketRegime,
    ):
        result = await review_proposal(
            proposal=sample_trade_proposal,
            research_report=None,
            market=mock_market_regime,
        )
        assert isinstance(result, TradeReviewResult)
        assert isinstance(result.approved, bool)
